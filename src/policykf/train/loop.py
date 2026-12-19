"""Main training loop: python -m policykf.train --recipe R.yaml --seed S --out DIR [--override section.key=val ...] [--dry-run]

Recipe -> network (zero-initialized heads) -> AdamW + cosine -> per batch: on-device generator
-> core.run (TBPTT, training push) ->
loss.policykf_loss -> backward (optional microbatch accumulation) -> separate filter/cal grad clipping -> step.
Before training, evaluates the zero-initialized network (nominal KF) on the validation set; logs one line to
train_log.jsonl after each epoch and prints one human-readable progress line to stdout; saves checkpoints
(core.checkpoint) every 5 epochs and on the final epoch. Plot the log with `python -m policykf plot-train DIR`.
When POLICYKF_PROGRESS_PATH is set, writes progress JSON on every update.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from policykf.core.checkpoint import (
    CHECKPOINT_SCHEMA,
    atomic_write_bytes,
    save_checkpoint,
    sha256_file,
    state_dict_sha256,
)
from policykf.core.net import PolicyKFNet
from policykf.core.run import RunConfig, run, train_push
from policykf.datagen.data import fixed_set, val_families
from policykf.datagen.data import sample_batch as numpy_batch
from policykf.datagen.gpu_gen import sample_batch
from policykf.datagen.gpu_gen_graph import DeviceGenerator
from policykf.datagen.measurement import Measurement
from policykf.datagen.model import trackset
from policykf.datagen.noise import FAMILY_IDS
from policykf.paths import resource_path, with_resource_locations
from policykf.train.loss import NLL_DELTA, LossWeights, nll_terms, policykf_loss
from policykf.train.recipe import load_recipe

# Inductor's decompositions still call the deprecated torch._prims_common.check; silence only that one.
warnings.filterwarnings(
    "ignore", message=r"`torch\._prims_common\.check` is deprecated", category=FutureWarning
)

CAL_PREFIXES = ("cal_mlp.", "head_cal.")


def atomic_write_json(path, obj) -> None:
    obj = with_resource_locations(obj) if isinstance(obj, dict) else obj
    atomic_write_bytes(path, (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode())


# ---------------------------------------------------------------- Batch masks, pushes, and loss
def cal_mask(d: dict, exclude: tuple) -> torch.Tensor | None:
    """Trajectories included in L_cal: outside excluded families; if F5 is excluded, also exclude bias-step trajectories."""
    mask = None
    if exclude:
        ids = torch.as_tensor([FAMILY_IDS[f] for f in exclude], device=d["family_id"].device)
        mask = ~torch.isin(d["family_id"], ids)
    if "bias_step_t" in d and "F5" in exclude:
        mask = ~(d["bias_step_t"] >= 0) if mask is None else mask & ~(d["bias_step_t"] >= 0)
    return mask


def push_label_weight(d: dict, window: int) -> torch.Tensor | None:
    """Recovery-window weights [B,T]: 0 on [t_p+1, t_p+window] for pushed trajectories, T/n_eff elsewhere (1 if unpushed)."""
    if window <= 0 or "push_t" not in d:
        return None
    T = int(d["z"].shape[1])
    steps = torch.arange(T, device=d["push_t"].device)[None, :]
    pt = d["push_t"][:, None]
    masked = (pt >= 0) & (steps > pt) & (steps <= pt + window)
    n_eff = (T - masked.sum(-1, keepdim=True)).to(torch.float64)
    return torch.where(masked, torch.zeros((), dtype=torch.float64, device=steps.device), T / n_eff)


def batch_loss(
    net, model, d, weights, recipe, cfg: RunConfig, label_window: int, scale_cal: float = 1.0
):
    push = (
        None
        if "push_t" not in d
        else train_push(
            d["push_t"],
            d["push_offset"],
            d["push_scale"],
            int(d["z"].shape[1]),
            int(d["x_true"].shape[-1]),
            pos=model.pos,
        )
    )
    out = run(
        net,
        model,
        d["z"],
        d["x0_hat"],
        cfg,
        P0=d.get("P0_filter"),
        push=push,
        compiled=recipe["compile"],
    )
    return out, *policykf_loss(
        out,
        d,
        replace(weights, cal=weights.cal * scale_cal),
        nll=recipe["loss"]["nll"],
        mse_reference=net.loss_mse_reference,
        cal_mask=cal_mask(d, tuple(recipe["loss"]["cal_exclude_families"])),
        label_weight=push_label_weight(d, label_window),
        blocks=model.blocks,
    )


def backward(net, model, d, weights, recipe, opt) -> dict[str, float]:
    """Zero grads and run backward (full batch, or equal microbatches accumulated by count with L_cal reweighted to full-batch denominator)."""
    mb, cfg = recipe["optim"]["microbatch"], RunConfig(truncate=recipe["optim"]["truncate"])
    window = recipe["loss"]["push_label_mask"]
    opt.zero_grad(set_to_none=True)
    if not mb:
        _, loss, parts = batch_loss(net, model, d, weights, recipe, cfg, window)
        if not math.isfinite(parts["total"]):
            raise FloatingPointError(f"Non-finite loss: {parts}")
        loss.backward()
        return parts
    batch = recipe["data"]["batch"]
    if mb <= 0 or batch % mb:
        raise ValueError("microbatch must evenly divide batch")
    count = batch // mb
    scale = 1.0 / count
    exclude = tuple(recipe["loss"]["cal_exclude_families"])
    full, parts = cal_mask(d, exclude), {}
    for begin in range(0, batch, mb):
        md = {k: v[begin : begin + mb] for k, v in d.items()}
        factor = (
            1.0
            if full is None
            else count * float(cal_mask(md, exclude).sum()) / max(1.0, float(full.sum()))
        )
        _, loss, mparts = batch_loss(net, model, md, weights, recipe, cfg, window, factor)
        if not math.isfinite(mparts["total"]):
            raise FloatingPointError(f"Non-finite microbatch loss: {mparts}")
        (loss * scale).backward()
        for key, value in mparts.items():
            parts[key] = parts.get(key, 0.0) + value * scale * (factor if key == "cal" else 1.0)
        del loss
    return parts


# ---------------------------------------------------------------- Validation
@torch.no_grad()
def evaluate(net, model, val: dict, weights: LossWeights, recipe: dict) -> dict:
    """Validation loss components (no push, no recovery window) and per-family RMSE_pos/RMSE_vel, ANEES (P+), anees_rep (P_rep)."""
    net.eval()
    N, parts_sum, cols = int(val["z"].shape[0]), {}, {k: [] for k in ("rp", "rv", "an", "ar")}
    for s in range(0, N, 4096):
        d = {k: v[s : s + 4096] for k, v in val.items()}
        out, _, parts = batch_loss(net, model, d, weights, recipe, RunConfig(), 0)
        for k, v in parts.items():
            parts_sum[k] = parts_sum.get(k, 0.0) + v * int(d["z"].shape[0])
        e = d["x_true"] - out.x
        cols["rp"].append(torch.sqrt((e[..., model.pos] ** 2).sum(-1).mean(-1)))
        cols["rv"].append(torch.sqrt((e[..., model.vel] ** 2).sum(-1).mean(-1)))
        cols["an"].append(nll_terms(d["x_true"], out.x, out.P)[0].mean(-1) / model.nx)
        cols["ar"].append(nll_terms(d["x_true"], out.x, out.P_rep)[0].mean(-1) / model.nx)
    rp, rv, an, ar = (torch.cat(cols[k]).cpu().numpy() for k in ("rp", "rv", "an", "ar"))
    fam, inv = val["family_id"].cpu().numpy(), {v: k for k, v in FAMILY_IDS.items()}
    per_family = {
        inv[int(f)]: {
            "n": int((fam == f).sum()),
            "rmse_pos_median_m": float(np.median(rp[fam == f])),
            "rmse_pos_mean_m": float(np.mean(rp[fam == f])),
            "rmse_vel_median_mps": float(np.median(rv[fam == f])),
            "rmse_vel_mean_mps": float(np.mean(rv[fam == f])),
            "anees": float(np.mean(an[fam == f])),
            "anees_rep": float(np.mean(ar[fam == f])),
        }
        for f in np.unique(fam)
    }
    net.train()
    return {"loss": {k: v / N for k, v in parts_sum.items()}, "per_family": per_family}


# ---------------------------------------------------------------- Training
class RadarBatches(torch.utils.data.Dataset):
    """CPU prefetch with independent, index-derived seeds. Never run CUDA in workers."""

    def __init__(self, model, dc, seed, epochs):
        self.model, self.dc, self.seed, self.epochs = model, dc, seed, epochs

    def __len__(self):
        return self.dc["steps_per_epoch"] * self.epochs

    def __getitem__(self, idx):
        dc = self.dc
        epoch, step = divmod(idx, dc["steps_per_epoch"])
        batch = numpy_batch(
            self.model,
            dc["batch"],
            dc["T"],
            self.seed,
            epoch,
            step,
            mix=dc["mix"],
            p0_profile=dc["p0_profile"],
            push_prob=dc["push_prob"],
            bias_step_prob=dc["bias_step_prob"],
        )
        return batch.to_torch("cpu")


def _make_batch_source(model, dc, seed: int, epochs: int, device: torch.device):
    """Build per-step batch iterator or on-device/NumPy sampler for online training."""
    if model.measurement is Measurement.RADAR:
        loader = torch.utils.data.DataLoader(
            RadarBatches(model, dc, seed, epochs),
            batch_size=None,
            num_workers=6,
            pin_memory=device.type == "cuda",
            prefetch_factor=2,
        )
        return iter(loader), None, {}
    if model.measurement is Measurement.LINEAR:
        return None, sample_batch, dict(device=device, generator=DeviceGenerator(model, device))
    return None, numpy_batch, {}


def mean_val_rmse(row: dict) -> float:
    """Mean over validation families of the per-family median position RMSE (m), from a train_log row."""
    return float(np.mean([f["rmse_pos_median_m"] for f in row["val"]["per_family"].values()]))


def progress_line(row: dict, epochs: int, epoch_seconds: float, elapsed_seconds: float) -> str:
    """One human-readable stdout line per epoch; the full record goes to train_log.jsonl."""
    eta = elapsed_seconds / row["epoch"] * (epochs - row["epoch"])
    eta_text = f"{eta / 60:.0f} min" if eta >= 60 else f"{eta:.0f} s"
    return (
        f"epoch {row['epoch']}/{epochs} | train {row['train_loss']['total']:.0f}"
        f" | val {row['val']['loss']['total']:.0f}"
        f" | val pos RMSE {mean_val_rmse(row):.1f} m"
        f" | {epoch_seconds:.1f} s/epoch | ETA {eta_text}"
    )


def train(recipe: dict, seed: int, out, max_updates: int | None = None) -> dict:
    if recipe["data"].get("source") == "pool":
        raise SystemExit(
            "data.source=pool is fixed-pool fine-tuning; use: python -m policykf_bench finetune"
        )
    out = resource_path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"Training output directory is non-empty; refusing to overwrite: {out}"
        )
    out.mkdir(parents=True, exist_ok=True)
    op, dc, lc = recipe["optim"], recipe["data"], recipe["loss"]
    epochs = op["epochs"]
    if max_updates is not None:
        if (
            not 0 < max_updates <= epochs * dc["steps_per_epoch"]
            or max_updates % dc["steps_per_epoch"]
        ):
            raise ValueError(
                "max_updates must be a whole-epoch update count not exceeding the recipe; cosine period keeps recipe value"
            )
        epochs = max_updates // dc["steps_per_epoch"]
    device = torch.device(recipe["device"])
    torch.manual_seed(seed)
    model = trackset(**recipe["model"])
    w = LossWeights(
        mse=lc["w_mse"], label=lc["w_label"], reg=lc["w_reg"], scale=lc["w_scale"], cal=lc["w_cal"]
    )
    net = PolicyKFNet(**recipe["net"]).to(device)
    if model.measurement is Measurement.LINEAR:
        net.r_train = float(recipe["model"]["r"])
    opt = torch.optim.AdamW(net.parameters(), lr=op["lr"], weight_decay=op["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=op["epochs"] * dc["steps_per_epoch"]
    )
    cal_params = [p for n, p in net.named_parameters() if n.startswith(CAL_PREFIXES)]
    filt_params = [p for n, p in net.named_parameters() if not n.startswith(CAL_PREFIXES)]
    src = Path(__file__).resolve().parents[1]
    config = {
        "recipe": recipe,
        "seed": seed,
        "model": recipe["model"],
        "net": net.config(),
        "torch": str(torch.__version__),
        "source_sha256": {
            str(p.relative_to(src)): sha256_file(p)
            for p in sorted(
                p
                for group in ("core", "train", "accel", "datagen")
                for p in (src / group).glob("*.py")
            )
        },
    }
    atomic_write_json(out / "config.json", config)
    val = fixed_set(
        model,
        val_families(dc["mix"]),
        recipe["val"]["per_family"],
        dc["T"],
        recipe["val"]["seed"],
        p0_profile=dc["p0_profile"],
    ).to_torch(device)
    atomic_write_json(out / "baseline_identity.json", evaluate(net, model, val, w, recipe))
    batches, sampler, kwargs = _make_batch_source(model, dc, seed, epochs, device)

    progress, updates, history, ckpt = os.environ.get("POLICYKF_PROGRESS_PATH"), 0, [], None
    (out / "train_log.jsonl").write_text("")
    train_t0 = time.time()
    for epoch in range(1, epochs + 1):
        t0, acc, gn, gc = time.time(), {}, [], []
        for step in range(dc["steps_per_epoch"]):
            if max_updates and device.type == "cuda":
                torch.cuda.synchronize(device)
            update_start = time.perf_counter()
            if batches is not None:
                d = {k: v.to(device, non_blocking=True) for k, v in next(batches).items()}
            else:
                d = sampler(
                    model,
                    dc["batch"],
                    dc["T"],
                    seed,
                    epoch - 1,
                    step,
                    mix=dc["mix"],
                    p0_profile=dc["p0_profile"],
                    **kwargs,
                    push_prob=dc["push_prob"],
                    bias_step_prob=dc["bias_step_prob"],
                ).to_torch(device)
            parts = backward(net, model, d, w, recipe, opt)
            gn.append(float(torch.nn.utils.clip_grad_norm_(filt_params, op["clip"])))
            gc.append(float(torch.nn.utils.clip_grad_norm_(cal_params, op["clip"])))
            if batches is not None and not (math.isfinite(gn[-1]) and math.isfinite(gc[-1])):
                raise FloatingPointError(f"nonfinite gradient at {updates}")
            opt.step()
            sched.step()
            updates += 1
            if max_updates and device.type == "cuda":
                torch.cuda.synchronize(device)
            update_seconds = time.perf_counter() - update_start
            if progress:
                atomic_write_json(
                    Path(progress),
                    dict(
                        status="training",
                        epoch=epoch,
                        updates=updates,
                        loss=parts["total"],
                        pid=os.getpid(),
                        utc=time.time(),
                        loss_parts=parts,
                        update_seconds=update_seconds,
                    ),
                )
            if model.measurement is not Measurement.LINEAR:
                radius = torch.linalg.vector_norm(d["x_true"][..., model.pos], dim=-1)
                entry = dict(
                    update=updates,
                    seconds=update_seconds,
                    loss=parts,
                    min_range=float(radius.min()),
                )
                if batches is not None:
                    entry.update(redraws=int(d["redraws"].sum()), max_range=float(radius.max()))
                print(json.dumps(entry), flush=True)
            for k, v in parts.items():
                acc[k] = acc.get(k, 0.0) + v / dc["steps_per_epoch"]
        ev = evaluate(net, model, val, w, recipe)
        history.append(ev["loss"]["total"])
        row = {
            "epoch": epoch,
            "updates": updates,
            "lr": sched.get_last_lr()[0],
            "train_loss": acc,
            "grad_norm_mean": float(np.mean(gn)),
            "grad_norm_cal_mean": float(np.mean(gc)),
            "val": ev,
            "sec_per_update": (time.time() - t0) / dc["steps_per_epoch"],
        }
        if epoch % 5 == 0 or epoch == epochs:
            sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
            path = out / f"epoch_{epoch:03d}.pt"
            ckpt = row["checkpoint"] = {
                "path": str(path),
                "sha256": save_checkpoint(
                    path,
                    {
                        "schema": CHECKPOINT_SCHEMA,
                        "epoch": epoch,
                        "updates": updates,
                        "net_config": net.config(),
                        "nll": {"mode": lc["nll"], "delta": NLL_DELTA},
                        "config": config,
                        "state_dict": sd,
                        "state_dict_sha256": state_dict_sha256(sd),
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(),
                        "val_history": list(history),
                    },
                ),
            }
        with open(out / "train_log.jsonl", "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(progress_line(row, epochs, time.time() - t0, time.time() - train_t0), flush=True)
    summary = {
        "updates": updates,
        "epochs_completed": epochs,
        "recipe_updates": op["epochs"] * dc["steps_per_epoch"],
        "final_checkpoint": ckpt,
        "final_val_loss": ev["loss"],
    }
    atomic_write_json(out / "summary.json", summary)
    return summary


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(
        prog="python -m policykf train",
        description="PolicyKF training (all parameters come from recipe YAML)",
    )
    p.add_argument("--recipe", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--max-updates",
        type=int,
        help="Short-run update cap (whole epochs), preserving original cosine period",
    )
    p.add_argument("--override", action="append", default=[], metavar="SECTION.KEY=VALUE")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved recipe only, without writing any files",
    )
    a = p.parse_args(argv)
    recipe = load_recipe(a.recipe, a.override)
    if a.dry_run:
        print(
            json.dumps(
                {"recipe": recipe, "seed": a.seed, "out": a.out, "max_updates": a.max_updates},
                ensure_ascii=False,
                indent=2,
            )
        )
        return recipe
    return train(recipe, a.seed, a.out, a.max_updates)
