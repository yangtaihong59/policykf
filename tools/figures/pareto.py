"""Accuracy-versus-cost Pareto figure for the README.

Reads the B1-B8 position ARMSE table from docs/results.md and the per-step
MAC table from docs/hardware.md (both copied from the paper) and plots the
mean B1-B8 ARMSE against MAC/step.

    python tools/figures/pareto.py [--out-dir docs/figures]

Writes pareto.png and pareto.svg. Requires matplotlib (``pip install .[plot]``).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = [f"B{i}" for i in range(1, 9)]
SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")

# Categorical slots in fixed order (blue, orange, aqua, yellow, magenta).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _rows(path: Path, header_start: str) -> list[list[str]]:
    """Return the cell rows of the first Markdown table whose header starts with header_start."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(header_start))
    out = []
    for ln in lines[start:]:
        if not ln.startswith("|"):
            break
        out.append([c.strip() for c in ln.strip().strip("|").split("|")])
    return [out[0]] + out[2:]  # drop the |---| separator


def _num(cell: str) -> float:
    cell = cell.replace("*", "").replace("†", "").replace(",", "").strip()
    m = re.fullmatch(r"([0-9.]+)×10([0-9-]+)", cell.translate(SUPERSCRIPT))
    return float(m.group(1)) * 10 ** int(m.group(2)) if m else float(cell)


def _span(cell: str) -> tuple[float, float]:
    """Parse "a", "a–b" or "a / b" (two methods in one row) into (min, max)."""
    vals = [_num(v) for v in re.split(r"–| / ", cell)]
    return min(vals), max(vals)


def load_accuracy(path: Path) -> dict[str, float]:
    """Mean B1-B8 ARMSE per column of the paper's benchmark table."""
    rows = _rows(path, "| Scenario | 54 configs")
    head, body = rows[0], [r for r in rows[1:] if r[0] in SCENARIOS]
    assert [r[0] for r in body] == SCENARIOS, "expected rows B1..B8"
    means = {}
    for j, name in enumerate(head[1:], start=1):
        vals = [r[j] for r in body]
        if any(v in ("", "–") for v in vals):
            continue  # column undefined on some scenario (R-prior)
        means[name] = sum(_num(v) for v in vals) / len(vals)
    return means


def load_cost(path: Path) -> dict[str, tuple[float, float]]:
    """MAC/step (min, max) per row of the paper's per-step cost table."""
    rows = _rows(path, "| Method | MAC/step")
    return {r[0]: _span(r[1]) for r in rows[1:]}


def build_points(acc: dict[str, float], cost: dict[str, tuple[float, float]]) -> dict:
    vb_def = [v for k, v in cost.items() if k.startswith("Default VB")]
    return {
        "policykf": [
            (cost[f"PolicyKF W{w}-L2"][0], acc[f"PolicyKF W{w}"], f"W{w}") for w in (16, 32, 64)
        ],
        "kf": (cost["Nominal KF"][0], acc["KF"]),
        "vb_def": (min(v[0] for v in vb_def), max(v[1] for v in vb_def), acc["VB def."]),
        "vb_tun": (*cost["Tuned VB (18)"], acc["VB tun."]),
        "gpb2": (*cost["GPB2"], acc["GPB2"]),
        "min54": acc["54 configs, Min."],
        "med54": acc["54 configs, Med."],
    }


def plot(p: dict, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "svg.fonttype": "none",
            "svg.hashsalt": "pareto",
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.set_xscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    refs = (
        (p["min54"], "54 configs, per-scenario best"),
        (p["med54"], "54 configs, per-scenario median"),
    )
    for y, label in refs:
        ax.axhline(y, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
        ax.text(
            2.2e2,
            y * 1.015,
            f"{label} ({y:.2f} m)",
            color=INK2,
            ha="left",
            va="bottom",
            fontsize=8.5,
        )

    def span(key, color, label, hollow=False):
        lo, hi, y = p[key]
        ls = (0, (2, 2)) if hollow else "-"
        ax.plot(
            [lo, hi],
            [y, y],
            color=color,
            linewidth=2,
            linestyle=ls,
            solid_capstyle="round",
            zorder=2,
            label=label,
        )
        for x in (lo, hi):
            ax.plot(x, y, marker="|", markersize=10, markeredgewidth=2, color=color, zorder=2)

    span("vb_def", AQUA, f"Default VB, 20 filters ({p['vb_def'][2]:.2f} m)")
    span("vb_tun", YELLOW, f"Tuned VB, 18 filters ({p['vb_tun'][2]:.2f} m)")
    span("gpb2", MAGENTA, f"GPB2* ({p['gpb2'][2]:.2f} m)", hollow=True)

    x, y = p["kf"]
    ax.plot(
        x,
        y,
        "o",
        markersize=8,
        color=ORANGE,
        markeredgecolor="white",
        markeredgewidth=1.5,
        zorder=3,
        label=f"Nominal KF ({y:.2f} m)",
    )

    xs, ys, names = zip(*p["policykf"])
    ax.plot(
        xs,
        ys,
        "-o",
        color=BLUE,
        linewidth=2,
        markersize=9,
        markeredgecolor="white",
        markeredgewidth=1.5,
        zorder=4,
        label="PolicyKF W16/W32/W64",
    )
    for xi, yi, n in p["policykf"]:
        ax.annotate(
            f"{n}\n{yi:.2f} m",
            (xi, yi),
            textcoords="offset points",
            xytext=(0, -10),
            ha="center",
            va="top",
            fontsize=8.5,
            color=INK,
        )

    ax.set_xlim(2e2, 3e5)
    ax.set_yscale("log")
    ax.set_ylim(9, 50)
    ticks = [10, 12, 15, 20, 30, 40]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Multiply–accumulate operations per filter step (log scale)")
    ax.set_ylabel("Position ARMSE, mean of B1–B8 (m, log scale)")
    ax.set_title(
        "Accuracy vs. per-step cost on benchmark scenarios B1–B8",
        color=INK,
        fontsize=11,
        loc="left",
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), frameon=False, fontsize=8.5)
    fig.text(
        0.01,
        0.01,
        "Bars span the MAC range of each filter family; ARMSE is the mean of the family's published "
        "filter per scenario.\n*GPB2 uses a mismatched reference on B6–B8. R-prior (10⁷–10⁸ MAC) is "
        "undefined on B6–B8 and not shown.\nData: docs/results.md and docs/hardware.md "
        "(copied from the paper); script: tools/figures/pareto.py.",
        fontsize=7.5,
        color=INK2,
        va="bottom",
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "pareto.png", out_dir / "pareto.svg"]
    fig.savefig(paths[0], dpi=200, metadata={"Software": None})
    fig.savefig(paths[1], metadata={"Date": None})
    plt.close(fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "docs" / "results.md")
    ap.add_argument("--hardware", type=Path, default=ROOT / "docs" / "hardware.md")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "figures")
    args = ap.parse_args()
    p = build_points(load_accuracy(args.results), load_cost(args.hardware))
    for xi, yi, n in p["policykf"]:
        print(f"PolicyKF {n}: {xi:.0f} MAC/step, mean ARMSE {yi:.2f} m")
    for k in ("kf", "vb_def", "vb_tun", "gpb2"):
        print(f"{k}: {p[k]}")
    print(f"54 configs min {p['min54']:.2f} m, median {p['med54']:.2f} m")
    for path in plot(p, args.out_dir):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
