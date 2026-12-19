"""Training curves: python -m policykf plot-train RUN_DIR [RUN_DIR ...] [--out fig.png] [--ref-ckpt CKPT ...]

Reads each RUN_DIR/train_log.jsonl (one JSON row per epoch, written by policykf.train.loop) and draws
three panels: total train/val loss (log scale), validation loss zoomed on the later epochs, and the
validation position RMSE (mean over validation families of the per-family median RMSE). Several runs
are overlaid and labelled by directory name. --ref-ckpt overlays the per-epoch validation loss stored
in a checkpoint's val_history (e.g. a released model). Needs matplotlib: pip install "policykf[plot]".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MATPLOTLIB_HINT = 'plot-train needs matplotlib, which is not installed. Install it with: pip install "policykf[plot]"'


def read_log(run_dir: str | Path) -> dict[str, np.ndarray]:
    """Per-epoch arrays from RUN_DIR/train_log.jsonl: epoch, train, val (total loss), rmse (m)."""
    path = Path(run_dir) / "train_log.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} has no epochs yet")
    return {
        "epoch": np.array([r["epoch"] for r in rows]),
        "train": np.array([r["train_loss"]["total"] for r in rows], dtype=float),
        "val": np.array([r["val"]["loss"]["total"] for r in rows], dtype=float),
        "rmse": np.array(
            [
                np.mean([f["rmse_pos_median_m"] for f in r["val"]["per_family"].values()])
                for r in rows
            ],
            dtype=float,
        ),
    }


def read_ref_history(ckpt: str | Path) -> np.ndarray:
    """Per-epoch validation total loss stored in a checkpoint (val_history)."""
    from policykf.core.checkpoint import load_payload

    history = load_payload(ckpt).get("val_history")
    if not history:
        raise ValueError(f"{ckpt} has no val_history")
    return np.asarray(history, dtype=float)


def _zoom_window(series: list[np.ndarray]) -> tuple[int, float, float]:
    """Start epoch and y-limits for the late-epoch validation panel (skips the first 10% of epochs)."""
    n = max(len(s) for s in series)
    start = max(1, int(round(0.1 * n)))
    tail = np.concatenate([s[start - 1 :] for s in series if len(s) >= start])
    lo, hi = float(np.min(tail)), float(np.percentile(tail, 98))
    pad = 0.05 * (hi - lo) if hi > lo else 0.05 * abs(hi) + 1e-9
    return start, lo - pad, hi + pad


def plot_runs(run_dirs, out, ref_ckpts=()) -> Path:
    try:
        import matplotlib
    except ImportError as exc:
        raise SystemExit(MATPLOTLIB_HINT) from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {Path(d).resolve().name: read_log(d) for d in run_dirs}
    refs = {f"{Path(c).stem} (val_history)": read_ref_history(c) for c in ref_ckpts}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, (name, log) in enumerate(runs.items()):
        color = f"C{i}"
        ax[0].plot(log["epoch"], log["train"], c=color, lw=1, ls=":", label=f"{name} train")
        ax[0].plot(log["epoch"], log["val"], c=color, lw=1.6, label=f"{name} val")
        ax[1].plot(log["epoch"], log["val"], c=color, lw=1.6, label=name)
        ax[2].plot(log["epoch"], log["rmse"], c=color, lw=1.4, label=name)
    for j, (name, hist) in enumerate(refs.items()):
        color = f"C{len(runs) + j}"
        epochs = np.arange(1, len(hist) + 1)
        ax[0].plot(epochs, hist, c=color, lw=0.9, alpha=0.7, label=name)
        ax[1].plot(epochs, hist, c=color, lw=0.9, alpha=0.7, label=name)
    start, lo, hi = _zoom_window([r["val"] for r in runs.values()] + list(refs.values()))
    n = max([len(r["val"]) for r in runs.values()] + [len(h) for h in refs.values()])
    ax[0].set_yscale("log")
    ax[0].set_title("Total loss (log scale)")
    ax[0].set_ylabel("loss")
    ax[1].set_xlim(start, n)
    ax[1].set_ylim(lo, hi)
    ax[1].set_title(f"Validation loss, epoch {start}-{n}")
    ax[2].set_yscale("log")
    ax[2].set_title("Val position RMSE (mean of family medians)")
    ax[2].set_ylabel("m")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(
        prog="python -m policykf plot-train",
        description="Plot training curves from one or more run directories (train_log.jsonl).",
    )
    ap.add_argument("run_dirs", nargs="+", metavar="RUN_DIR")
    ap.add_argument("--out", default=None, help="Output image (default: RUN_DIR/train_curves.png)")
    ap.add_argument(
        "--ref-ckpt",
        action="append",
        default=[],
        metavar="CKPT",
        help="Overlay val_history from a checkpoint (repeatable)",
    )
    a = ap.parse_args(argv)
    out = a.out or Path(a.run_dirs[0]) / "train_curves.png"
    path = plot_runs(a.run_dirs, out, a.ref_ckpt)
    print(path)
    return path
