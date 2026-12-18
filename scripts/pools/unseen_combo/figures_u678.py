"""Reuse U1-U5 position, innovation, and ratio dot plots."""

import csv
import os

import numpy as np
from figures import (
    BLUE,
    MUTED,
    NAMES,
    RUST,
    TEAL,
    draw_innovation,
    draw_plane,
    draw_ratios,
    innovation,
    plt,
)
from preview import OUT, U678

FIGS = U678 / "figs"
TITLES = {"U6": "Random Series", "U7": "Full-Track Stack", "U8": "Random Switching"}
MECHANISMS = {
    "F1": "Meas outlier",
    "F2": "Proc outlier",
    "F5": "Meas bias",
    "F6": "Colored meas",
    "F7": "Slow Q/R drift",
    "F8": "Skewed noise",
    "F13": "Persistent contam",
    "F14": "Q/R step",
    "O1a": "Meas t",
    "O1b": "Two-sided t",
    "O2a": "Corr contam",
    "O3a": "Mild turn",
    "O4a": "Range-dep R",
}
COLORS = dict(
    zip(
        MECHANISMS,
        (
            "#358CBB",
            "#7765A1",
            "#B87926",
            "#4E9B94",
            BLUE,
            "#8C5880",
            "#526B8D",
            "#405D84",
            "#8F6431",
            "#896283",
            RUST,
            "#59763A",
            TEAL,
        ),
    )
)


def sample_plot(cell):
    key = cell.split("-")[1][:2]
    with np.load(U678 / "data" / f"{cell}.npz") as a:
        names, selected = a["label_names"], a["label_selected"]
        i = int(np.flatnonzero(selected[:, np.isin(names, ["O4a", "O2a"])].all(1))[0])
        z, truth = a["z"][i], a["x_true"][i, :, :2]
        values = innovation(a, i, z)
        active = a["label_active"][i]
        indices = np.flatnonzero(selected[i])
        if key == "U6":
            indices = indices[np.argsort(active[:, indices].argmax(0))]

    fig = plt.figure(figsize=(11.2, 9.15))
    fig.text(0.045, 0.944, f"{key}-A    {TITLES[key]}", fontsize=18, fontweight="bold")
    fig.text(
        0.965, 0.944, f"T = 200    /    Trajectory #{i + 1}", ha="right", color=MUTED, fontsize=11
    )
    plane = fig.add_axes([0.1, 0.615, 0.545, 0.275])
    draw_plane(plane, z, truth)
    fig.text(0.688, 0.858, "Position Plane", fontsize=13, fontweight="bold")
    plane.legend(
        loc="upper left",
        bbox_to_anchor=(0.678, 0.842),
        bbox_transform=fig.transFigure,
        ncol=2,
        handlelength=1.55,
        columnspacing=1.2,
        labelspacing=0.85,
    )
    fig.text(0.688, 0.725, "Mechanism Switches", fontsize=13, fontweight="bold")
    fig.text(
        0.688,
        0.697,
        f"{len(indices)} mechanisms sampled in this track.\nColored bars mark active spans; blank = off.\nWhen active, contamination fires only on a subset of steps.",
        va="top",
        color=MUTED,
        linespacing=1.55,
    )
    fig.text(0.045, 0.531, "Nominal KF Normalized Innovation Norm", fontsize=13, fontweight="bold")
    fig.text(0.965, 0.531, "Logarithmic y-axis", ha="right", color=MUTED)
    ax = fig.add_axes([0.16, 0.309, 0.802, 0.194])
    draw_innovation(ax, values)
    ax.set_xlabel("")
    ax.tick_params(labelbottom=False)
    ax.grid()
    bars = fig.add_axes([0.16, 0.083, 0.802, 0.202], sharex=ax)
    for j, k in enumerate(indices):
        edges = np.flatnonzero(np.diff(np.r_[False, active[:, k], False]))
        spans = [(lo + 0.5, hi - lo) for lo, hi in edges.reshape(-1, 2)]
        bars.barh(j, 200, left=0.5, height=0.63, color="#EBF0F4")
        bars.broken_barh(spans, (j - 0.315, 0.63), facecolors=COLORS[names[k]])
    bars.set_yticks(range(len(indices)), [f"{names[k]}   {MECHANISMS[names[k]]}" for k in indices])
    bars.set(xlabel="Time step", ylim=(len(indices) - 0.5, -0.5))
    bars.tick_params(axis="y", length=0, pad=9)
    bars.spines["left"].set_visible(False)
    bars.grid(axis="x", lw=0.7)
    fig.savefig(FIGS / f"{key}.png")
    plt.close(fig)
    return dict(cell=cell, pid=os.getpid())


def ratio_plot(rows, models):
    with (OUT / "preview.csv").open() as f:
        earlier = list(csv.DictReader(f))
    values = {}
    for row in earlier + rows:
        name, T = row["cell"].removeprefix("OOFU-").rsplit("_T", 1)
        key = name.split("_")[0] + ("-" + name[-1] if "-" in name else "")
        values[key, int(T)] = [float(row[m + "_over_best54"]) for m in models]
    labels = {k: NAMES[k] for k in ("U1", "U2", "U3", "U4", "U5")}
    labels.update({f"{key}-{lib}": title for key, title in TITLES.items() for lib in ("S", "A")})
    x = np.array([[values[k, t] for k in labels] for t in (200, 1000)])
    note = "64 trajectories/cell (directional preview only). S = seen library; A adds 5 unseen mechanisms to S. U1-U5 from previous preview."
    draw_ratios(x, models, labels, note, FIGS / "ratios.png")
