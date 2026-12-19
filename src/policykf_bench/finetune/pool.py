"""Fixed tune-pool adaptation: registered pool -> fixed split -> warm start -> per-epoch holdout ARMSE early stopping.

Does not call data generators and never accepts dev/confirm pools as training input. Reuses core.run and the
training loss/backward pass; initialization includes the calibration head while rebuilding the optimizer.
Zero-update runs save the full initial model for bit-exact warm-start contract verification.
"""

from __future__ import annotations

import json
import math
import os
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import policykf
from policykf.core.checkpoint import (
    CHECKPOINT_SCHEMA,
    load_checkpoint,
    save_checkpoint,
    sha256_file,
    state_dict_sha256,
)
from policykf.core.net import PolicyKFNet
from policykf.core.run import RunConfig, run
from policykf.train.loss import NLL_DELTA, LossWeights
from policykf_bench.metrics import position_metrics
from policykf_bench.pools import check_forbidden, get_pool, record_digests, verify_file
from policykf_bench.rollout import load_batch


def source_digests() -> dict[str, str]:
    """SHA-256 of the method sources (core, train, accel) and the bench sources a fine-tune run executes."""
    method = Path(policykf.__file__).resolve().parent
    bench = Path(__file__).resolve().parents[1]
    files = [(method, g) for g in ("core", "train", "accel")] + [(bench, "."), (bench, "finetune")]
    return {
        f"{pkg.name}/{p.relative_to(pkg).as_posix()}": sha256_file(p)
        for pkg, group in files
        for p in sorted((pkg / group).glob("*.py"))
    }


def split_indices(
    n: int, train_count: int, holdout_count: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Permute via PCG64(SeedSequence(seed)): first train_count for training, remainder for holdout (no label stratification)."""
    if train_count <= 0 or holdout_count <= 0 or train_count + holdout_count != n:
        raise ValueError("Train and holdout splits must partition the tune pool without overlap")
    ids = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed))).permutation(n)
    return ids[:train_count], ids[train_count:]


def load_pool(name: str, config_dir: str | Path | None = None) -> tuple[object, dict, dict]:
    """Load registered tune/native pool through the bench read gate; map author-injected labels verbatim without threshold inference."""
    cell = get_pool(name, config_dir)
    if cell["kind"] != "tune" or cell.get("format") != "native":
        raise ValueError("Fixed-pool training only accepts kind=tune and format=native")
    if len(cell["records"]) != cell["n"]:
        raise ValueError("Registered trajectory count mismatch")
    batch = load_batch(cell, 0, cell["n"])
    data = dict(z=batch["z"], x_true=batch["truth"], x0_hat=batch["x0"])
    labels = []
    common = {"meas_contam", "proc_contam", "q_scale", "r_scale"}
    for record in cell["records"]:
        with np.load(verify_file(record["path"], record_digests(record)), allow_pickle=False) as a:
            for key in ("F", "H", "Q0", "R0", "P0"):
                if not np.array_equal(a[key], getattr(batch["model"], key)):
                    raise ValueError("Inconsistent nominal model within pool")
            row = {k: a[k] for k in common if k in a}
            if "r_event" in a:
                row["meas_contam"] = a["r_event"]
            if "q_event" in a:
                row["proc_contam"] = a["q_event"].any(-1)
            common &= row.keys()
            labels.append(row)
    # If any trajectory lacks a field, disable that supervision across the entire pool and report it; never synthesize clean labels.
    for key in sorted(common):
        data[key] = np.concatenate([row[key] for row in labels])
    n, T = cell["n"], cell["T"]
    shapes = dict(
        z=(n, T, 2),
        x_true=(n, T, 4),
        x0_hat=(n, 4),
        meas_contam=(n, T, 2),
        proc_contam=(n, T),
        q_scale=(n, T, 4),
        r_scale=(n, T, 2),
    )
    for key, value in data.items():
        if value.shape != shapes[key] or not np.isfinite(value).all():
            raise ValueError(f"Fixed-pool field {key!r} has invalid shape or non-finite values")
        if key in ("meas_contam", "proc_contam") and value.dtype != np.bool_:
            raise ValueError("Author contamination labels must have bool dtype")
        if key in ("q_scale", "r_scale") and np.any(value <= 0):
            raise ValueError("Scale labels must be positive")
    return batch["model"], data, cell


def initialize(recipe: dict) -> tuple[PolicyKFNet, dict]:
    """Load full checkpoint strictly preserving network and calibration head; forbid changing architecture or nominal training R."""
    init = recipe["init"]
    path = verify_file(check_forbidden(init["checkpoint"]), init["sha256"])
    net, payload = load_checkpoint(path)
    if net.config() != PolicyKFNet(**recipe["net"]).config():
        raise ValueError("Warm-start network config does not match recipe")
    if payload["config"]["model"] != recipe["model"]:
        raise ValueError("Warm-start nominal model does not match recipe")
    return net.to(recipe["device"]), payload


def effective_weights(data: dict, loss: dict) -> tuple[LossWeights, list[str]]:
    """Zero out supervision losses when author labels are absent; never infer contamination from truth errors."""
    w = LossWeights(**{k: loss["w_" + k] for k in ("mse", "label", "reg", "scale", "cal")})
    disabled = []
    if not all(k in data for k in ("meas_contam", "proc_contam")):
        w = replace(w, label=0.0, reg=0.0)
        disabled += ["label", "reg"]
    if not all(k in data for k in ("meas_contam", "proc_contam", "q_scale", "r_scale")):
        w = replace(w, scale=0.0)
        disabled += ["scale"]
    return w, disabled


@torch.no_grad()
def errors(net: PolicyKFNet, model: object, data: dict, batch: int) -> np.ndarray:
    """Native full-length c100_fb forward pass; ARMSE is computed by bench.metrics with fixed denominator."""
    net.eval()
    result = []
    for start in range(0, len(data["z"]), batch):
        d = {k: v[start : start + batch] for k, v in data.items()}
        out = run(net, model, d["z"], d["x0_hat"], RunConfig(influence_cap=100))
        e = ((out.x[..., :2] - d["x_true"][..., :2]) ** 2).sum(-1)
        if not torch.isfinite(out.x).all() or not torch.isfinite(out.P).all():
            raise FloatingPointError("Non-finite output on fixed-pool holdout")
        result.append(e.cpu().numpy())
    net.train()
    return np.concatenate(result)


def train_pool(recipe: dict, seed: int, out: str | Path, max_updates: int | None = None) -> dict:
    """Iterate without replacement per epoch; cosine period is frozen by recipe, and only holdout selects best.pt."""
    from policykf.train import loop

    # Resource policy is decoupled from scientific recipe; retry the same logical batch only when explicitly authorized.
    retry_oom = os.environ.get("POLICYKF_POOL_OOM_MICROBATCH") == "1"
    runtime_recipe = deepcopy(recipe)
    op, dc, lc, stop = (recipe[k] for k in ("optim", "data", "loss", "early_stop"))
    limit = op["epochs"] * dc["steps_per_epoch"]
    maximum = limit if max_updates is None else max_updates
    if maximum < 0 or maximum > limit or maximum % dc["steps_per_epoch"]:
        raise ValueError("max_updates must be a whole-epoch update count in [0, recipe_limit]")
    model, arrays, cell = load_pool(dc["pool"])
    tr, ho = split_indices(cell["n"], dc["train_count"], dc["holdout_count"], dc["split_seed"])
    weights, disabled = effective_weights(arrays, lc)
    torch.manual_seed(seed)
    cuda = recipe["device"].startswith("cuda")
    net, parent = initialize(recipe)
    if cuda:
        torch.cuda.reset_peak_memory_stats(recipe["device"])
    out = check_forbidden(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"Training output directory is non-empty; refusing to overwrite: {out}"
        )
    out.mkdir(parents=True, exist_ok=True)
    write = loop.atomic_write_json
    tensor = {k: torch.as_tensor(v, device=recipe["device"]) for k, v in arrays.items()}
    holdout = {k: v[ho] for k, v in tensor.items()}
    from policykf_bench.finetune.window import training_windows

    cropped, window_lookup, window_record = training_windows(arrays, cell, tr, dc.get("window"))
    training = (
        tensor
        if window_lookup is None
        else {k: torch.as_tensor(v, device=recipe["device"]) for k, v in cropped.items()}
    )
    opt = torch.optim.AdamW(net.parameters(), lr=op["lr"], weight_decay=op["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=limit)
    filt = [p for k, p in net.named_parameters() if not k.startswith(loop.CAL_PREFIXES)]
    cal = [p for k, p in net.named_parameters() if k.startswith(loop.CAL_PREFIXES)]
    config = dict(
        recipe=recipe,
        seed=seed,
        model=recipe["model"],
        net=net.config(),
        torch=str(torch.__version__),
        pool=cell,
        train_indices=tr.tolist(),
        holdout_indices=ho.tolist(),
        disabled_losses=disabled,
        effective_loss_weights=weights.__dict__,
        parent_state_dict_sha256=parent["state_dict_sha256"],
        source_sha256=source_digests(),
    )
    config["runtime_memory"] = dict(
        oom_microbatch_enabled=retry_oom,
        allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        logical_batch=dc["batch"],
    )
    if window_record is not None:
        config["training_window"] = window_record
    write(out / "config.json", config)
    t0 = time.perf_counter()
    initial = position_metrics(errors(net, model, holdout, dc["batch"]))
    write(out / "baseline_init.json", initial)
    updates, best_update, epoch, stale = 0, 0, 0, 0
    best = initial["armse_m"]
    history = [best]

    def save() -> dict:
        sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        path = out / "best.pt"
        digest = save_checkpoint(
            path,
            dict(
                schema=CHECKPOINT_SCHEMA,
                epoch=epoch,
                updates=updates,
                net_config=net.config(),
                nll=dict(mode=lc["nll"], delta=NLL_DELTA),
                config=config,
                state_dict=sd,
                state_dict_sha256=state_dict_sha256(sd),
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                val_history=list(history),
            ),
        )
        return dict(path=str(path), sha256=digest)

    checkpoint = (
        save()
    )  # Epoch 0 is a valid candidate so fine-tuning regression never loses the parent model.
    log = out / "train_log.jsonl"
    log.touch(exist_ok=False)
    progress = os.environ.get("POLICYKF_PROGRESS_PATH")
    memory_events = []
    for epoch in range(1, maximum // dc["steps_per_epoch"] + 1):
        order = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([seed, epoch]))
        ).permutation(tr)
        acc, norms = {}, []
        for start in range(0, len(tr), dc["batch"]):
            ids = order[start : start + dc["batch"]]
            train_ids = ids if window_lookup is None else window_lookup[ids]
            d = {k: v[train_ids] for k, v in training.items()}
            while True:
                cpu_rng = torch.get_rng_state() if retry_oom and cuda else None
                cuda_rng = (
                    torch.cuda.get_rng_state(recipe["device"]) if cpu_rng is not None else None
                )
                try:
                    parts = loop.backward(net, model, d, weights, runtime_recipe, opt)
                    break
                except torch.cuda.OutOfMemoryError:
                    if not retry_oom or not cuda:
                        raise
                    previous = runtime_recipe["optim"]["microbatch"] or dc["batch"]
                    if previous <= 1:
                        raise
                    smaller = max(m for m in range(1, previous) if dc["batch"] % m == 0)
                    memory_events.append(
                        dict(
                            signature="cuda_out_of_memory",
                            epoch=epoch,
                            updates=updates,
                            microbatch_before=previous,
                            microbatch_after=smaller,
                            logical_batch=dc["batch"],
                            optimizer_advanced=False,
                            utc=time.time(),
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(recipe["device"]),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(recipe["device"]),
                        )
                    )
                    write(out / "memory_events.json", dict(events=memory_events))
                    runtime_recipe["optim"]["microbatch"] = smaller
                    opt.zero_grad(set_to_none=True)
                    torch.set_rng_state(cpu_rng)
                    torch.cuda.set_rng_state(cuda_rng, recipe["device"])
                # After leaving except, release traceback/failed graph and retry with the same batch and RNG state.
                torch.cuda.empty_cache()
            gn = float(torch.nn.utils.clip_grad_norm_(filt, op["clip"]))
            gc = float(torch.nn.utils.clip_grad_norm_(cal, op["clip"]))
            if not math.isfinite(gn + gc):
                raise FloatingPointError("Non-finite gradient during fixed-pool training")
            norms.append([gn, gc])
            opt.step()
            sched.step()
            updates += 1
            if progress:
                write(
                    Path(progress),
                    dict(
                        status="training",
                        epoch=epoch,
                        updates=updates,
                        loss=parts["total"],
                        loss_parts=parts,
                        pid=os.getpid(),
                        utc=time.time(),
                    ),
                )
            for key, value in parts.items():
                acc[key] = acc.get(key, 0.0) + value / dc["steps_per_epoch"]
        metric = position_metrics(errors(net, model, holdout, dc["batch"]))
        armse = metric["armse_m"]
        if not math.isfinite(armse):
            raise FloatingPointError("Non-finite holdout ARMSE")
        history.append(armse)
        if armse < best:
            best, best_update, checkpoint = armse, updates, save()
        # min_delta only governs patience; best.pt always tracks the strict minimum.
        improved = history[-1] < min(history[:-1]) - stop["min_delta"]
        stale = 0 if improved else stale + 1
        row = dict(
            epoch=epoch,
            updates=updates,
            lr=sched.get_last_lr()[0],
            train_loss=acc,
            grad_norm_mean=np.mean(norms, axis=0).tolist(),
            holdout=metric,
            best_armse_m=best,
            best_update=best_update,
            stale_epochs=stale,
            elapsed_seconds=time.perf_counter() - t0,
        )
        with log.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if stale >= stop["patience"]:
            break
    selected, _ = load_checkpoint(out / "best.pt")
    selected.to(recipe["device"])
    best_errors = errors(selected, model, holdout, dc["batch"])
    np.savez(
        out / "holdout_summary.npz",
        trajectory_rmse_m=np.sqrt(best_errors.mean(1)),
        mean_err2_by_step=best_errors.mean(0),
        trajectory_indices=ho,
    )
    if recipe["output"]["holdout_errors"] == "full":
        np.savez(out / "holdout.npz", err2_pos=best_errors, trajectory_indices=ho)
    if recipe["device"].startswith("cuda"):
        torch.cuda.synchronize()
    summary = dict(
        updates=updates,
        early_stopped=stale >= stop["patience"],
        stop_reason="holdout_patience" if stale >= stop["patience"] else "max_updates",
        epochs_completed=epoch,
        recipe_updates=limit,
        max_updates=maximum,
        final_checkpoint=checkpoint,
        best_update=best_update,
        best_holdout_armse_m=best,
        initial_holdout=initial,
        disabled_losses=disabled,
        elapsed_seconds=time.perf_counter() - t0,
    )
    summary["runtime_memory"] = dict(
        logical_batch=dc["batch"],
        final_microbatch=runtime_recipe["optim"]["microbatch"],
        oom_retries=len(memory_events),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(recipe["device"]) if cuda else None,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(recipe["device"]) if cuda else None,
    )
    write(out / "summary.json", summary)
    return summary


def verify_stop(job: dict, out: Path, summary: dict) -> int:
    """Replay fixed-pool early stopping and best selection so truncated/interrupted runs cannot masquerade as completed."""
    config = json.loads((out / "config.json").read_text())
    recipe = config["recipe"]
    if recipe["data"].get("source") != "pool":
        raise ValueError("holdout completion requires pool recipe")
    stop = recipe["early_stop"]
    if stop["metric"] != "armse_m" or stop["arm"] != "c100_fb":
        raise ValueError("holdout completion requires c100_fb ARMSE")
    maximum = job["expected_updates"]
    steps = recipe["data"]["steps_per_epoch"]
    if (
        summary["max_updates"] != maximum
        or summary["recipe_updates"] != maximum
        or recipe["optim"]["epochs"] * steps != maximum
    ):
        raise ValueError("pool training budget mismatch")
    best, best_update, stale = summary["initial_holdout"]["armse_m"], 0, 0
    rows = [json.loads(x) for x in (out / "train_log.jsonl").read_text().splitlines()]
    if not rows:
        raise ValueError("pool training needs completed epochs")
    for epoch, row in enumerate(rows, 1):
        if stale >= stop["patience"]:
            raise ValueError("pool training continued past early stop")
        if row["epoch"] != epoch or row["updates"] != epoch * steps:
            raise ValueError("pool training epoch/update sequence mismatch")
        armse = row["holdout"]["armse_m"]
        improved = armse < best - stop["min_delta"]
        if armse < best:
            best, best_update = armse, row["updates"]
        stale = 0 if improved else stale + 1
        if (
            row["best_armse_m"] != best
            or row["best_update"] != best_update
            or row["stale_epochs"] != stale
        ):
            raise ValueError("pool training best/stale replay mismatch")
    early = stale >= stop["patience"]
    if (
        summary["updates"] != len(rows) * steps
        or summary["updates"] > maximum
        or summary["epochs_completed"] != len(rows)
        or summary["early_stopped"] != early
        or (not early and summary["updates"] != maximum)
        or summary["stop_reason"] != ("holdout_patience" if early else "max_updates")
        or summary["best_holdout_armse_m"] != best
        or summary["best_update"] != best_update
    ):
        raise ValueError("pool training stop/selection mismatch")
    return best_update
