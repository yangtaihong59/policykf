"""Independent preview and deterministic data splits for the 40-D experiment."""

import argparse
from pathlib import Path

import numpy as np

from policykf_bench.l96.lorenz import evaluation
from policykf_bench.l96.model import D

SPLITS = {
    "preview": (2026121364, 3),
    "tune": (2026121365, 50),
    "eval": (2026121363, 200),
    "clean": (2026121366, 50),
}


def draw(dest, split):
    seed, count = SPLITS[split]
    dest.mkdir(exist_ok=False, parents=True)
    for i in range(count):
        d = evaluation(i, seed, dim=D, clean=split == "clean")
        assert all(np.isfinite(v).all() and v.shape == (1000, D) for v in d.values())
        assert np.array_equal(d["z"] == 100, d["mask"])
        np.savez(dest / f"{i}.npz", **d)
        print(split, seed, i, d["mask"].sum(), d["mask"].any(-1).sum(), np.abs(d["x"]).max())
    if split == "preview":
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(9, 4), layout="constrained", sharex=True)
        with np.load(dest / "0.npz") as d:
            for ax, k in zip(axes, ("x", "z")):
                ax.imshow(
                    d[k].T, aspect="auto", vmin=-10, vmax=10, cmap="RdBu_r", interpolation="nearest"
                )
                ax.set_ylabel(k + " component")
            t, j = np.where(d["mask"])
            axes[1].scatter(
                t, j, facecolors="none", edgecolors="black", s=22, lw=0.9, label="replaced by 100"
            )
            axes[1].legend(loc="upper right")
        axes[1].set_xlabel("Step")
        axes[0].set_title("Lorenz-96   |   D = 40   |   independent preview 2026121364, track 0")
        fig.savefig(dest / "preview.png", dpi=120)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("split", choices=SPLITS)
    a = p.parse_args()
    draw(a.dest / a.split, a.split)
