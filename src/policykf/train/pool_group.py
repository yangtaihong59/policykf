"""Fixed-pool multi-candidate training: grouped forward/backward with per-candidate AdamW, cosine, holdout, and checkpoints.

Only organizes the candidate and trajectory batch axes; filter, network, and loss all reuse existing implementations.
All candidates in a group must share architecture, pool, loss, batch size, and TBPTT; init checkpoint, seed, lr, and
epoch limit may vary.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from copy import deepcopy
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from policykf.accel.ensemble import EnsembleNet
from policykf.bench.metrics import position_metrics
from policykf.bench.pools import check_forbidden
from policykf.core.checkpoint import (
    CHECKPOINT_SCHEMA,
    atomic_write_bytes,
    save_checkpoint,
    sha256_file,
    state_dict_sha256,
)
from policykf.core.run import RunConfig, run
from policykf.core.state import Out
from policykf.train import loop
from policykf.train.loss import NLL_DELTA, policykf_loss
from policykf.train.pool import effective_weights, initialize, load_pool, split_indices
from policykf.train.recipe import load_recipe


def load_candidates(path: str | Path, recipe: str | Path, overrides: list[str]) -> list[dict]:
    """Load explicit candidate manifest without generating/selecting hyperparams; dry-run only parses configs."""
    raw = json.loads(check_forbidden(path).read_text())
    if raw.get("schema") != "policykf.train_group.v1" or not raw.get("candidates"):
        raise ValueError("Non-empty policykf.train_group.v1 candidate manifest required")
    if any(
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", r["name"]) for r in raw["candidates"]
    ):
        raise ValueError("Candidate name must be a simple identifier without path separators")
    rows = [
        dict(
            name=r["name"],
            seed=int(r["seed"]),
            recipe=load_recipe(recipe, [*overrides, *r["overrides"]]),
        )
        for r in raw["candidates"]
    ]
    if len({r["name"] for r in rows}) != len(rows):
        raise ValueError("Duplicate candidate name")
    signature = None
    for row in rows:
        r = deepcopy(row["recipe"])
        if (
            r["data"]["source"] != "pool"
            or r["data"]["push_prob"]
            or r["data"]["bias_step_prob"]
            or r["loss"]["cal_exclude_families"]
        ):
            raise ValueError(
                "Candidate packing only supports fixed pools without injected random perturbations"
            )
        r.pop("init")
        for key in ["lr", "epochs"]:
            r["optim"].pop(key)
        if signature is None:
            signature = r
        if r != signature:
            raise ValueError(
                "Candidates in a group must match on all fields except init, seed, lr, and epochs"
            )
    return rows


def slices(out: Out, index: int, batch: int) -> Out:
    """Return a slice view of flattened outputs without re-executing or altering core."""
    return Out(
        **{
            f.name: None
            if getattr(out, f.name) is None
            else getattr(out, f.name)[index * batch : (index + 1) * batch]
            for f in fields(Out)
        }
    )


@torch.no_grad()
def group_errors(net: EnsembleNet, model: object, data: dict, batch: int) -> np.ndarray:
    """Full-length c100_fb holdout; returns [candidate, trajectory, T] with fixed denominator per candidate."""
    net.eval()
    result = []
    for start in range(0, len(data["z"]), batch):
        d = {k: v[start : start + batch] for k, v in data.items()}
        expanded = {k: v.repeat((net.count,) + (1,) * (v.ndim - 1)) for k, v in d.items()}
        out = run(net, model, expanded["z"], expanded["x0_hat"], RunConfig(influence_cap=100))
        if not torch.isfinite(out.x).all() or not torch.isfinite(out.P).all():
            raise FloatingPointError("Non-finite holdout output in candidate group")
        err = ((out.x[..., :2] - expanded["x_true"][..., :2]) ** 2).sum(-1)
        result.append(err.reshape(net.count, len(d["z"]), -1).cpu().numpy())
    net.train()
    return np.concatenate(result, axis=1)


def train_group(
    candidates: list[dict], out: str | Path, max_updates: int | None = None, resume: bool = False
) -> dict:
    """Per-candidate early stopping with fixed group shape for graph replay; stopped members skip clip/step/scheduler."""
    out = check_forbidden(out)
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError(
            f"Candidate group output directory is non-empty; pass --resume explicitly: {out}"
        )
    out.mkdir(parents=True, exist_ok=True)
    recipes = [c["recipe"] for c in candidates]
    recipe = recipes[0]
    dc, op, stop = (recipe[k] for k in ("data", "optim", "early_stop"))
    model, arrays, cell = load_pool(dc["pool"])
    tr, ho = split_indices(cell["n"], dc["train_count"], dc["holdout_count"], dc["split_seed"])
    tensor = {k: torch.as_tensor(v, device=recipe["device"]) for k, v in arrays.items()}
    holdout = {k: v[ho] for k, v in tensor.items()}
    from policykf.train.window import training_windows

    cropped, window_lookup, window_record = training_windows(arrays, cell, tr, dc.get("window"))
    training = (
        tensor
        if window_lookup is None
        else {k: torch.as_tensor(v, device=recipe["device"]) for k, v in cropped.items()}
    )
    weights, disabled = effective_weights(arrays, recipe["loss"])
    nets, parents = [], []
    for c in candidates:
        torch.manual_seed(c["seed"])
        net, parent = initialize(c["recipe"])
        nets.append(net)
        parents.append(parent)
    net = EnsembleNet(nets)
    del nets
    views = [net.parameter_views(i) for i in range(net.count)]
    opts = [
        torch.optim.AdamW(v.values(), lr=r["optim"]["lr"], weight_decay=r["optim"]["weight_decay"])
        for v, r in zip(views, recipes, strict=True)
    ]
    limits = [r["optim"]["epochs"] * dc["steps_per_epoch"] for r in recipes]
    maxima = [limit if max_updates is None else min(limit, max_updates) for limit in limits]
    if any(m < 0 or m % dc["steps_per_epoch"] for m in maxima):
        raise ValueError("max_updates must be a non-negative whole-epoch update count")
    scheds = [
        torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=limit)
        for o, limit in zip(opts, limits, strict=True)
    ]
    src = Path(__file__).parent.parent
    sources = {
        str(p.relative_to(src)): sha256_file(p)
        for group in ("core", "train", "accel", "bench")
        for p in sorted((src / group).glob("*.py"))
    }
    identity = dict(
        candidates=candidates, max_updates=max_updates, source_sha256=sources, pool=cell
    )
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    write = loop.atomic_write_json
    start = time.perf_counter()
    states = []
    for i, c in enumerate(candidates):
        directory = out / c["name"]
        directory.mkdir(exist_ok=resume)
        config = dict(
            recipe=c["recipe"],
            seed=c["seed"],
            model=recipe["model"],
            net=net.config(),
            torch=str(torch.__version__),
            pool=cell,
            train_indices=tr.tolist(),
            holdout_indices=ho.tolist(),
            disabled_losses=disabled,
            effective_loss_weights=weights.__dict__,
            parent_state_dict_sha256=parents[i]["state_dict_sha256"],
            source_sha256=sources,
            executor=dict(
                name="vmap-fused-kf",
                candidates=net.count,
                candidate_index=i,
                logical_batch=dc["batch"],
                microbatch=op["microbatch"],
            ),
        )
        if window_record is not None:
            config["training_window"] = window_record
        if not resume:
            write(directory / "config.json", config)
            (directory / "train_log.jsonl").touch(exist_ok=False)
        states.append(
            dict(
                epoch=0,
                updates=0,
                stale=0,
                history=[],
                best_update=0,
                best=None,
                initial=None,
                checkpoint=None,
                best_payload=None,
            )
        )

    def save(index):
        s = states[index]
        sd = net.member_state(index)
        payload = dict(
            schema=CHECKPOINT_SCHEMA,
            epoch=s["epoch"],
            updates=s["updates"],
            net_config=net.config(),
            nll=dict(mode=recipe["loss"]["nll"], delta=NLL_DELTA),
            config=json.loads((out / candidates[index]["name"] / "config.json").read_text()),
            state_dict=sd,
            state_dict_sha256=state_dict_sha256(sd),
            optimizer=deepcopy(opts[index].state_dict()),
            scheduler=deepcopy(scheds[index].state_dict()),
            val_history=list(s["history"]),
        )
        path = out / candidates[index]["name"] / "best.pt"
        digest = save_checkpoint(path, payload)
        s["best_payload"] = payload
        s["checkpoint"] = dict(path=str(path), sha256=digest)

    epoch, previous_elapsed = 0, 0.0
    if resume:
        # Contains all current weights, per-candidate optimizer/stopping states, and committed logs; no rollback to best needed.
        saved = torch.load(out / "group-last.pt", weights_only=False, map_location="cpu")
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Candidate group resume fingerprint mismatch (source/config/pool)")
        if state_dict_sha256(saved["state_dict"]) != saved["state_dict_sha256"]:
            raise ValueError("Candidate group resume state_dict SHA mismatch")
        net.load_state_dict(saved["state_dict"], strict=True)
        states, epoch, previous_elapsed = saved["states"], saved["epoch"], saved["elapsed_seconds"]
        for i, (opt, sched) in enumerate(zip(opts, scheds, strict=True)):
            opt.load_state_dict(saved["optimizers"][i])
            sched.load_state_dict(saved["schedulers"][i])
            directory = out / candidates[i]["name"]
            # Trim any uncommitted trailing epoch lines in this resumable log only; never delete data or artifacts.
            lines = (directory / "train_log.jsonl").read_text().splitlines()
            atomic_write_bytes(
                directory / "train_log.jsonl",
                (
                    "\n".join(lines[: states[i]["epoch"]]) + ("\n" if states[i]["epoch"] else "")
                ).encode(),
            )
            payload = states[i]["best_payload"]
            digest = save_checkpoint(directory / "best.pt", payload)
            states[i]["checkpoint"] = dict(path=str(directory / "best.pt"), sha256=digest)
    else:
        ep = group_errors(net, model, holdout, dc["batch"])
        for i, s in enumerate(states):
            s["initial"] = position_metrics(ep[i])
            s["best"] = s["initial"]["armse_m"]
            s["history"].append(s["best"])
            write(out / candidates[i]["name"] / "baseline_init.json", s["initial"])
            save(i)

    def durable():
        import io

        sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        payload = dict(
            fingerprint=fingerprint,
            epoch=epoch,
            states=states,
            state_dict=sd,
            state_dict_sha256=state_dict_sha256(sd),
            optimizers=[o.state_dict() for o in opts],
            schedulers=[s.state_dict() for s in scheds],
            elapsed_seconds=previous_elapsed + time.perf_counter() - start,
        )
        stream = io.BytesIO()
        torch.save(payload, stream)
        atomic_write_bytes(out / "group-last.pt", stream.getvalue())

    durable()
    while True:
        active = [
            i
            for i, s in enumerate(states)
            if s["stale"] < stop["patience"] and s["updates"] < maxima[i]
        ]
        if not active:
            break
        epoch += 1
        order = np.stack(
            [
                np.random.Generator(
                    np.random.PCG64(np.random.SeedSequence([c["seed"], epoch]))
                ).permutation(tr)
                for c in candidates
            ]
        )
        acc = {i: {} for i in active}
        norms = {i: [] for i in active}
        for begin in range(0, len(tr), dc["batch"]):
            net.zero_grad(set_to_none=True)
            mb = op["microbatch"] or dc["batch"]
            for offset in range(0, dc["batch"], mb):
                ids = order[:, begin + offset : begin + offset + mb]
                train_ids = ids if window_lookup is None else window_lookup[ids]
                d = {k: v[train_ids].flatten(0, 1) for k, v in training.items()}
                result = run(
                    net,
                    model,
                    d["z"],
                    d["x0_hat"],
                    RunConfig(truncate=op["truncate"]),
                    compiled=recipe["compile"],
                )
                losses = []
                for i in active:
                    one = {k: v[i * mb : (i + 1) * mb] for k, v in d.items()}
                    loss, parts = policykf_loss(
                        slices(result, i, mb),
                        one,
                        weights,
                        nll=recipe["loss"]["nll"],
                        mse_reference=net.loss_mse_reference,
                        cal_mask=None,
                        label_weight=None,
                    )
                    if not math.isfinite(parts["total"]):
                        raise FloatingPointError("Non-finite loss in packed candidate group")
                    losses.append(loss * (mb / dc["batch"]))
                    for k, value in parts.items():
                        acc[i][k] = (
                            acc[i].get(k, 0.0) + value * (mb / dc["batch"]) / dc["steps_per_epoch"]
                        )
                sum(losses).backward()
            for i in active:
                net.copy_gradients(i, views[i])
                filt = [p for k, p in views[i].items() if not k.startswith(loop.CAL_PREFIXES)]
                cal = [p for k, p in views[i].items() if k.startswith(loop.CAL_PREFIXES)]
                gn = float(torch.nn.utils.clip_grad_norm_(filt, op["clip"]))
                gc = float(torch.nn.utils.clip_grad_norm_(cal, op["clip"]))
                if not math.isfinite(gn + gc):
                    raise FloatingPointError("Non-finite gradient in packed candidate group")
                norms[i].append([gn, gc])
                opts[i].step()
                scheds[i].step()
                states[i]["updates"] += 1
            progress = os.environ.get("POLICYKF_PROGRESS_PATH")
            if progress:
                write(
                    progress,
                    dict(
                        status="training_group",
                        epoch=epoch,
                        updates=sum(s["updates"] for s in states),
                        active=len(active),
                        candidate_updates=[s["updates"] for s in states],
                        pid=os.getpid(),
                        utc=time.time(),
                    ),
                )
        ep = group_errors(net, model, holdout, dc["batch"])
        for i in active:
            s = states[i]
            s["epoch"] = epoch
            metric = position_metrics(ep[i])
            value = metric["armse_m"]
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite holdout ARMSE in packed candidate group")
            old_best = s["best"]
            s["history"].append(value)
            if value < old_best:
                s["best"], s["best_update"] = value, s["updates"]
                save(i)
            s["stale"] = 0 if value < old_best - stop["min_delta"] else s["stale"] + 1
            row = dict(
                epoch=epoch,
                updates=s["updates"],
                lr=scheds[i].get_last_lr()[0],
                train_loss=acc[i],
                grad_norm_mean=np.mean(norms[i], axis=0).tolist(),
                holdout=metric,
                best_armse_m=s["best"],
                best_update=s["best_update"],
                stale_epochs=s["stale"],
                elapsed_seconds=previous_elapsed + time.perf_counter() - start,
            )
            with (out / candidates[i]["name"] / "train_log.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        durable()
        print(
            json.dumps(
                dict(epoch=epoch, active=len(active), updates=[s["updates"] for s in states])
            ),
            flush=True,
        )
    # Re-evaluate each best model via the standalone network and c100_fb so packed errors never substitute for final evaluation.
    from policykf.core.checkpoint import load_checkpoint
    from policykf.train.pool import errors

    summaries = []
    cuda = recipe["device"].startswith("cuda")
    for i, s in enumerate(states):
        directory = out / candidates[i]["name"]
        selected, _ = load_checkpoint(directory / "best.pt")
        selected.to(recipe["device"])
        ep = errors(selected, model, holdout, dc["batch"])
        np.savez(
            directory / "holdout_summary.npz",
            trajectory_rmse_m=np.sqrt(ep.mean(1)),
            mean_err2_by_step=ep.mean(0),
            trajectory_indices=ho,
        )
        if recipe["output"]["holdout_errors"] == "full":
            np.savez(directory / "holdout.npz", err2_pos=ep, trajectory_indices=ho)
        early = s["stale"] >= stop["patience"]
        summary = dict(
            updates=s["updates"],
            early_stopped=early,
            stop_reason="holdout_patience" if early else "max_updates",
            epochs_completed=s["epoch"],
            recipe_updates=limits[i],
            max_updates=maxima[i],
            final_checkpoint=s["checkpoint"],
            best_update=s["best_update"],
            best_holdout_armse_m=s["best"],
            initial_holdout=s["initial"],
            disabled_losses=disabled,
            elapsed_seconds=previous_elapsed + time.perf_counter() - start,
            runtime_memory=dict(
                logical_batch=dc["batch"],
                final_microbatch=op["microbatch"],
                oom_retries=0,
                group_size=net.count,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if cuda else None,
            ),
        )
        write(directory / "summary.json", summary)
        summaries.append(summary)
    write(
        out / "group-summary.json",
        dict(
            status="completed",
            fingerprint=fingerprint,
            candidates=[c["name"] for c in candidates],
            summaries=summaries,
            elapsed_seconds=previous_elapsed + time.perf_counter() - start,
        ),
    )
    return dict(status="completed", candidates=len(candidates))
