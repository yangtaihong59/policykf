"""Plot PolicyKF against real VB / classical robust baselines; reuses formal 54-cell accuracy and same-machine timing."""

import hashlib
import json

import matplotlib

from policykf.paths import resource_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = resource_path(__file__).resolve().parents[2]
OUT = ROOT / "docs/assets/policykf-vb-comparison"
RUN = resource_path("$POLICYKF_DATA/bayes_ref/shared")
LEARNED = ["fast", "shared_fast", "window", "shared_window"]
NAMES = {
    "fast": "PolicyKF Indep Fast",
    "shared_fast": "PolicyKF Shared Fast",
    "window": "PolicyKF Indep Window",
    "shared_window": "PolicyKF Shared Window",
}


def color(m):
    return "#d36c39" if m.startswith("shared") else "#236fa4" if m in LEARNED else "#667786"


def number(x):
    return f"{x:.4f}" if np.isfinite(x) else "∞"


def main():
    mp = RUN / "metrics.json"
    tp = OUT / "timing.json"
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    audit = json.loads((RUN / "completion_audit.json").read_text())
    assert sha(mp) == audit["fingerprints"][str(mp)]
    results = json.loads(mp.read_text())["results"]
    time = json.loads(tp.read_text())
    baselines = sorted(set(next(iter(results.values()))) - set(LEARNED) - {"v12", "v13"})
    assert len(results) == 54 and len(baselines) == 10
    scores = {}
    for m in baselines + LEARNED:
        scores[m] = {"time_ms": time["results"][m]["median_ms_per_step"]}
        for k, field in [("median", "rmse_pos_median_m"), ("p95", "rmse_pos_p95_m")]:
            values = [v[m][field] / min(v[b][field] for b in baselines) for v in results.values()]
            scores[m][k] = float(np.exp(np.mean(np.log(values))))
            scores[m][k + "_nonfinite_cells"] = int(np.count_nonzero(~np.isfinite(values)))
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK SC",
            "font.size": 11,
            "axes.unicode_minus": False,
            "svg.fonttype": "path",
            "text.color": "#233342",
            "axes.labelcolor": "#33475a",
            "xtick.color": "#72818e",
            "ytick.color": "#72818e",
        }
    )
    fig, ax = plt.subplots(figsize=(11.8, 7.5), facecolor="white")
    fig.subplots_adjust(left=0.09, right=0.965, bottom=0.205, top=0.80)
    fig.text(0.09, 0.938, "PolicyKF vs VB / Classical Robust Filters", fontsize=23, weight="bold")
    fig.text(
        0.09,
        0.892,
        "Same-CPU measured runtime x completed 54-cell accuracy evaluation",
        fontsize=12,
        color="#6b7d8d",
    )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            color="#236fa4",
            markersize=8,
            label="PolicyKF Independent",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            color="#d36c39",
            markersize=8,
            label="PolicyKF Shared",
        ),
        Line2D(
            [],
            [],
            marker="D",
            linestyle="None",
            color="#667786",
            markersize=6,
            label="VB / Classical Baseline",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.97, 0.893),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    positions = {
        "KF-nominal": (0.11, 1.84),
        "Huber-KF": (0.19, 1.29),
        "SSMKF": (1.52, 1.58),
        "SSMKF-S": (1.80, 1.32),
        "AORKF": (0.59, 1.10),
        "RSTKF": (2.11, 2.21),
        "IVBKF": (1.27, 2.47),
        "SWRKF": (1.33, 1.05),
        "SSMKF-multi": (0.91, 1.42),
        "fast": (0.13, 0.983),
        "shared_fast": (0.60, 0.775),
        "window": (1.97, 0.985),
        "shared_window": (2.18, 0.775),
    }
    ax.axhline(1, color="#cad4dc", linestyle=(0, (4, 4)), lw=1, zorder=0)
    for m, s in scores.items():
        if not np.isfinite(s["median"]):
            continue
        x, y = s["time_ms"], s["median"]
        lr = m in LEARNED
        marker = ("o" if m.endswith("fast") else "s") if lr else "D"
        ts = time["results"][m]
        ax.errorbar(
            x,
            y,
            xerr=[[x - ts["min_ms_per_step"]], [ts["max_ms_per_step"] - x]],
            fmt="none",
            color=color(m),
            lw=1,
            capsize=2,
            zorder=3,
            alpha=0.8,
        )
        ax.scatter(
            x,
            y,
            s=100 if lr else 52,
            marker=marker,
            color=color(m),
            edgecolor="white",
            lw=0.9,
            zorder=4,
        )
        ax.annotate(
            NAMES.get(m, m),
            xy=(x, y),
            xytext=positions[m],
            textcoords="data",
            fontsize=10 if lr else 10.5,
            color=color(m),
            va="center",
            arrowprops={"arrowstyle": "-", "color": color(m), "lw": 0.65, "alpha": 0.7},
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
            zorder=5,
        )
    ax.set(
        xlim=(-0.02, 3.05),
        ylim=(0.73, 2.68),
        xticks=np.arange(0, 3.1, 0.5),
        yticks=[1, 1.5, 2, 2.5],
        xlabel="CPU runtime (ms/step)",
        ylabel="Composite median error ratio  /  lower is better",
    )
    ax.text(
        0.985,
        0.96,
        "← faster    ↓ more accurate",
        transform=ax.transAxes,
        ha="right",
        fontsize=11,
        color="#53697b",
    )
    ax.text(2.78, 1.015, "ref = 1", fontsize=9, color="#9aa7b1")
    ax.grid(axis="y", color="#edf1f4", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c8d2da")
    fig.text(
        0.09,
        0.095,
        "Accuracy: 54 cells, 1000 trajectories/cell; equal-weight geometric mean relative to best classical baseline per cell.",
        fontsize=9.5,
        color="#738391",
    )
    fig.text(
        0.09,
        0.055,
        "Same-machine single-threaded F4 / B1 / T200, 3 timings; new_stkf contains non-finite results, see table.",
        fontsize=9.5,
        color="#738391",
    )
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"overview.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    # Companion plot: tail ranking of all methods, explicitly retaining failed methods.
    order = sorted(scores, key=lambda m: scores[m]["p95"])
    fig, ax = plt.subplots(figsize=(10, 7.2), facecolor="white")
    fig.subplots_adjust(left=0.25, right=0.94, top=0.83, bottom=0.13)
    fig.text(
        0.065, 0.94, "Tail Error: PolicyKF and All Classical Baselines", fontsize=21, weight="bold"
    )
    fig.text(
        0.065,
        0.89,
        "Per-condition P95 ratio to best classical baseline · equal-weight geomean over 54 cells · lower is better",
        fontsize=11,
        color="#738391",
    )
    for i, m in enumerate(order):
        value = scores[m]["p95"]
        if np.isfinite(value):
            ax.hlines(i, 0, value, color=color(m), lw=3, alpha=0.35)
            ax.scatter(value, i, color=color(m), s=55, zorder=3)
            ax.text(value + 0.08, i, f"{value:.3f}", va="center", fontsize=10, color=color(m))
        else:
            ax.text(
                0.10,
                i,
                "∞  ·  non-finite P95 in 21/54 cells (failures retained)",
                va="center",
                color="#a34b3b",
                fontsize=10,
            )
    ax.set_yticks(range(len(order)), [NAMES.get(m, m) for m in order])
    ax.invert_yaxis()
    ax.set(xlim=(0, 5.75), xlabel="Composite P95 ratio")
    ax.axvline(1, color="#c8d3dc", lw=1, ls="--")
    ax.grid(axis="x", color="#edf1f4")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c8d2da")
    ax.tick_params(axis="y", length=0)
    fig.text(
        0.065,
        0.045,
        "Point estimate from a single training seed; not a pooled P95 across concatenated trajectories, and does not replace per-condition divergence/ANEES.",
        fontsize=9,
        color="#738391",
    )
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"tail.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    record = {
        "schema": "policykf.direct_baseline_figure.v1",
        "inputs": {str(p): sha(p) for p in (mp, tp)},
        "aggregation": "exp(mean(log(method metric / min among 10 baseline metrics))); equal 54 cells",
        "baselines": baselines,
        "scores": {
            m: {
                k: (v if not isinstance(v, float) or np.isfinite(v) else None) for k, v in s.items()
            }
            for m, s in scores.items()
        },
        "unavailable_policy": "None score denotes infinity caused by retained failed cells; not missing experiment",
        "script_sha256": sha(resource_path(__file__)),
    }
    (OUT / "data.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    lines = [
        "| Method | Same-CPU ms/step | Composite Median Ratio | Composite P95 Ratio |",
        "|---|---:|---:|---:|",
    ]
    for m in sorted(scores, key=lambda m: scores[m]["median"]):
        s = scores[m]
        lines.append(
            f"| {NAMES.get(m, m)} | {s['time_ms']:.3f} | {number(s['median'])} | {number(s['p95'])} |"
        )
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
