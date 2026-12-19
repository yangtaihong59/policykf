"""OOFU sample plots and per-cell ratio dot plots. Time axis starts at 1; position plane has equal aspect ratio."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.patches import Patch
from preview import OUT

from policykf_bench.baselines.kf import kf

FIGS = OUT / "figs"
INK = "#142F48"
MUTED = "#455E70"
BLUE = "#17669A"
TEAL = "#008777"
RUST = "#C55224"
NAMES = {
    "U1": "Meas t -> Correlated contam -> Mild turn",
    "U2": "F13 -> Range-dep R -> Two-sided t",
    "U3": "Strong turn + F6 colored noise",
    "U4": "Correlated contam + Range-dep R",
    "U5": "F13 persistent contam + F7 slow drift",
    "O6a": "F13 -> F6",
    "O6b": "F13 -> F6 -> F7",
}
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Sans CJK SC"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#9BAEBA",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "axes.axisbelow": True,
        "grid.color": "#D6E1E7",
        "grid.linewidth": 0.65,
        "savefig.dpi": 185,
    }
)


def innovation(a, i, z):
    F, H, P, Q, R = (a["model_" + key] for key in ("F", "H", "P0", "Q0", "R0"))
    x, P = a["x0_hat"][i : i + 1], P[None]
    values = []
    for obs in z:
        resid = obs - H @ F @ x[0]
        S = H @ (F @ P[0] @ F.T + Q) @ H.T + R
        values.append(np.sqrt(resid @ np.linalg.solve(S, resid)))
        x, P = kf(x, P, F, H, obs[None], Q, R)
    return np.array(values)


def shade(ax, mask, color):
    # Contiguous spans of a boolean mask; each sampling step spans one unit centered at the step index.
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for lo, hi in edges.reshape(-1, 2):
        ax.axvspan(lo + 0.5, hi + 0.5, color=color, linewidth=0, zorder=0)


def backgrounds(ax, key, a, i, events):
    handles = []

    def layer(mask, color, label):
        shade(ax, mask, color)
        handles.append(Patch(facecolor=color, label=label))

    if key in ("U1", "U2"):
        names = (
            ("O1a  Meas t", "O2a  Corr contam", "O3a  Mild turn")
            if key == "U1"
            else ("F13  Persistent contam", "O4a  Range-dep R", "O1b  Two-sided t")
        )
        for j, label in enumerate(names):
            layer(a["label_segment"][i] == j, ("#DEEBFA", "#FBEBCF", "#DFF4EE")[j], label)
    else:
        base = {
            "U3": "F6  Full-track colored meas",
            "U4": "O2a corr + O4a range scaling (full track)",
            "U5": "F7  Full-track slow Q/R drift",
        }[key]
        layer(np.ones_like(events), "#E2EFF9", base)
    if key in ("U1", "U3"):
        layer(a["label_turn"][i], "#8CD3C2", "Active turn")
    label = {
        "U1": "O2a contam step",
        "U2": "F13 contam step",
        "U3": "F6 driving contam step",
        "U4": "O2a contam step",
        "U5": "F13 contam step",
    }[key]
    layer(events, "#F6A68D", label)
    return handles


def draw_plane(plane, z, truth):
    plane.scatter(
        *z.T,
        s=17,
        facecolors="none",
        edgecolors=RUST,
        linewidth=0.95,
        alpha=0.73,
        label="Measurements",
    )
    plane.plot(*truth.T, color=BLUE, lw=2, label="Ground truth")
    plane.scatter(*truth[0], color=TEAL, edgecolor="white", s=68, zorder=4, label="Start")
    plane.scatter(*truth[-1], color=INK, marker="D", edgecolor="white", s=54, zorder=4, label="End")
    plane.set_aspect("equal", adjustable="datalim")
    plane.set(xlabel="x  (m)", ylabel="y  (m)")
    plane.grid()
    plane.xaxis.set_major_locator(ticker.MaxNLocator(7))
    plane.yaxis.set_major_locator(ticker.MaxNLocator(5))


def draw_innovation(ax, values):
    ax.plot(np.arange(1, 201), values, color=INK, lw=1.35, marker="o", ms=2.35)
    ax.set(
        xlim=(0.5, 200.5),
        xlabel="Time step",
        ylabel=r"$\sqrt{\nu_k^\top S_k^{-1}\nu_k}$",
        yscale="log",
        xticks=[1, *range(20, 201, 20)],
    )
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 3)))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(ticker.NullLocator())


def sample_plot(cell):
    key = cell.split("-")[1][:2]
    mask_key = {
        "U1": "meas_contam",
        "U2": "f13_meas_contam",
        "U3": "f6_meas_contam",
        "U4": "meas_contam",
        "U5": "f13_meas_contam",
    }[key]
    with np.load(OUT / "data" / (cell + ".npz")) as a:
        masks = a["label_" + mask_key]
        if masks.ndim == 3:
            masks = masks.any(-1)
        i = int(np.flatnonzero(masks.any(1))[0])
        z, truth = a["z"][i], a["x_true"][i, :, :2]
        values = innovation(a, i, z)
        fig = plt.figure(figsize=(10.6, 7.9))
        plane = fig.add_axes([0.09, 0.545, 0.555, 0.33])
        ax = fig.add_axes([0.09, 0.095, 0.875, 0.293])
        handles = backgrounds(ax, key, a, i, masks[i])

    fig.text(0.045, 0.947, key + "    " + NAMES[key], fontsize=18, fontweight="bold")
    fig.text(
        0.965, 0.947, f"T = 200    /    Trajectory #{i + 1}", ha="right", color=MUTED, fontsize=11
    )
    draw_plane(plane, z, truth)
    fig.text(0.695, 0.84, "Position Plane", fontsize=13, fontweight="bold")
    plane.legend(
        loc="upper left",
        bbox_to_anchor=(0.685, 0.823),
        bbox_transform=fig.transFigure,
        ncol=2,
        handlelength=1.6,
        columnspacing=1.25,
        labelspacing=0.85,
    )
    fig.text(0.695, 0.684, "Innovation Shading", fontsize=13, fontweight="bold")
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.685, 0.665),
        bbox_transform=fig.transFigure,
        handlelength=1.6,
        labelspacing=0.43,
    )
    fig.text(0.045, 0.418, "Nominal KF Normalized Innovation Norm", fontsize=13, fontweight="bold")
    fig.text(0.965, 0.418, "Logarithmic y-axis", ha="right", color=MUTED)
    draw_innovation(ax, values)
    ax.grid(axis="y", color="white", lw=1)
    fig.savefig(FIGS / f"{key}.png")
    plt.close(fig)
    return dict(cell=cell, pid=os.getpid())


def ratio_plot(rows, models):
    values = {
        (r["cell"].split("-")[1].split("_")[0], r["T"]): [r[m + "_over_best54"] for m in models]
        for r in rows
    }
    x = np.array([[values[k, t] for k in NAMES] for t in (200, 1000)])
    note = "U1-U5: 64 trajectories/cell (directional preview only). Shaded band: existing P3 O6a, O6b (1000 trajectories/cell)."
    draw_ratios(x, models, NAMES, note, FIGS / "ratios.png")


def draw_ratios(x, models, labels, note, path, ci=None, reference="best54"):
    n = len(labels)
    lo, hi = min(1, x.min()), max(1, x.max())
    if ci is not None:
        lo, hi = min(lo, ci.min()), max(hi, ci.max())
    pad = 0.075 * (hi - lo)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5 + (n - 7) * 0.55), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.265, bottom=0.157, right=0.966, top=0.797, wspace=0.085)
    fig.text(
        0.035, 0.921, f"5-Seed Mean ARMSE / Per-Cell {reference}", fontsize=18, fontweight="bold"
    )
    fig.text(
        0.035,
        0.865,
        "Values < 1 indicate lower mean error for that model tier",
        fontsize=11,
        color=MUTED,
    )
    for panel, (ax, t) in enumerate(zip(axes, (200, 1000))):
        ax.set_title(f"T = {t}", fontsize=13, pad=9)
        ax.axvline(1, color=INK, ls="--", lw=1.4)
        for start in range(5, n, 4):
            ax.axhspan(start - 0.5, start + 1.5, fc="#EDF3F6", zorder=-3)
        for j in range(n):
            ax.axhline(j + 0.5, color="#D9E4E9", lw=0.8, zorder=-1)
        for j, (name, color, shape) in enumerate(zip(models, [BLUE, RUST, TEAL], ["o", "^", "s"])):
            y = np.arange(n) + (j - 1) * 0.235
            if ci is not None:
                a, b = ci[panel, :, j].T
                ax.hlines(y, a, b, color=color, lw=1.5, zorder=2)
                for edge in (a, b):
                    ax.vlines(edge, y - 0.06, y + 0.06, color=color, lw=1.2, zorder=2)
            ax.scatter(
                x[panel, :, j],
                y,
                marker=shape,
                color=color,
                edgecolor="white",
                linewidth=0.65,
                s=65,
                label=name,
                zorder=3,
            )
        ax.set(xlim=(lo - pad, hi + pad), ylim=(n - 0.5, -0.5))
        ax.tick_params(axis="y", length=0, pad=12)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
        ax.grid(axis="x", alpha=0.8)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(n), [f"{k}   {v}" for k, v in labels.items()])
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.965, 0.959),
        columnspacing=1.35,
        handletextpad=0.4,
        fontsize=11,
    )
    fig.text(0.035, 0.042, note, color=MUTED, fontsize=10.5)
    fig.savefig(path)
    plt.close(fig)
