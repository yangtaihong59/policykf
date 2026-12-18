"""Plot from the per-cell wide table used in Figure 5 right column; column names, markers, and >=5% hollow markers match the original figure."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

GROUPS = (
    ("All out-of-family", ("U1", "U4", "U6-O", "U7-O", "U8-O")),
    ("Mixed", ("U2", "U3", "U6-A", "U7-A", "U8-A")),
    ("Training families only", ("U5", "U6-S", "U7-S", "U8-S")),
)
LABELS = [
    "t → corr → turn",
    "Burst → R → t",
    "Turn + AR(1)",
    "Corr. + range",
    "Burst + scales",
    "Chain",
    "Full stack",
    "On/off",
]
MODELS = ("W16-L2", "W32-L2", "W64-L2")
COLORS = ("#607FC8", "#192D62")
MARKERS = ("o", "s", "^")


def code(cell):
    name = cell.removeprefix("OOFU-").rsplit("_T", 1)[0]
    return name[:2] + (name[-2:] if "-" in name else "")


def draw(csv_path: Path, destination: Path):
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    lookup = {(code(r["cell"]), int(r["T"])): r for r in rows}
    groups = [(g, [c for c in codes if (c, 200) in lookup]) for g, codes in GROUPS]
    groups = [(g, codes) for g, codes in groups if codes]
    order = [c for _, codes in groups for c in codes]
    assert len(order) * 2 == len(rows) == len(lookup)
    n = int(rows[0]["n"])
    values = [float(r[m + "_over_best54"]) for r in rows for m in MODELS]
    assert np.isfinite(values).all() and min(values) > 0
    low, high = min(0.4, min(values) / 1.09), max(2.5, max(values) * 1.09)
    ticks = [
        v
        for v in (
            0.01,
            0.02,
            0.04,
            0.06,
            0.1,
            0.15,
            0.25,
            0.4,
            0.6,
            1,
            1.5,
            2.5,
            4,
            6,
            10,
            15,
            25,
            40,
            60,
            100,
        )
        if low <= v <= high
    ]
    height = 1.9 + len(order) * 0.81 + len(groups) * 0.37
    fig = plt.figure(figsize=(7.6, height))
    ax = fig.add_axes((0.367, 0.69 / height, 0.595, 1 - 1.75 / height))
    ax.set(xscale="log", xlim=(low, high), ylim=(len(order) + 0.5 * len(groups) - 0.45, -0.6))
    ax.set_xticks(ticks, labels=[f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.axvspan(low, 1, color="#EAF1FA")
    ax.axvline(1, color="#596573", lw=1, ls="--")
    ax.set_xlabel("Position ARMSE / per-cell best of 54", labelpad=7)
    transform = ax.get_yaxis_transform()
    y = 0
    ax.text(0.025, -0.28, "PolicyKF better", color=COLORS[1], transform=transform, va="center")
    for title, codes in groups:
        if y:
            ax.axhline(y - 0.75, color="#A9B4C0", lw=0.7, xmin=-0.55, clip_on=False)
        ax.text(
            -0.56, y - 0.28, title, va="center", transform=transform, weight="bold", color="#162941"
        )
        y += 0.5
        for c in codes:
            ax.text(-0.56, y, c, va="center", transform=transform)
            ax.text(-0.045, y, LABELS[int(c[1]) - 1], va="center", ha="right", transform=transform)
            ax.axhline(y, color="#C9D5E4", lw=0.6)
            for t, offset, color in zip((200, 1000), (-0.215, 0.215), COLORS):
                r = lookup[c, t]
                for m, marker, dy in zip(MODELS, MARKERS, (-0.12, 0, 0.12)):
                    ratio = float(r[m + "_over_best54"])
                    hollow = float(r[m + "_div_per_seed"]) / int(r["n"]) >= 0.05
                    ax.plot(
                        ratio,
                        y + offset + dy,
                        marker=marker,
                        ms=5.2,
                        mec=color,
                        mew=1.05,
                        mfc="white" if hollow else color,
                        ls="none",
                    )
            y += 1
    preview = "Preview" if n == 16 else "Composite noise"
    fig.text(0.034, 1 - 0.28 / height, preview, weight="bold", fontsize=14, color="#162941")
    fig.text(
        0.965,
        1 - 0.28 / height,
        f"{n:,} trajectories per cell   /   5 seeds",
        ha="right",
        color="#455669",
    )
    keys = [(f"T = {t}", "o", col, col) for t, col in zip((200, 1000), COLORS)]
    keys.extend((m[:3], marker, "#626973", "#626973") for m, marker in zip(MODELS, MARKERS))
    keys.append(("≥5% divergent", "o", "#626973", "white"))
    handles = [
        Line2D([], [], label=lab, marker=mk, mec=ec, mfc=fc, ls="none", ms=6)
        for lab, mk, ec, fc in keys
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 1 - 0.65 / height),
        ncol=6,
        frameon=False,
        handlelength=0.9,
        columnspacing=1.35,
        handletextpad=0.42,
        fontsize=9.5,
    )
    fig.savefig(destination, dpi=175)
    plt.close(fig)
