"""timing.csv -> timing.md: per-step latency table across 4 C builds alongside existing paper evidence-B timings (same inputs).

Usage: python3 timing_report.py $POLICYKF_DATA/c-bench/timing [macs.json]
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

EVID = Path(os.environ.get("POLICYKF_DATA", "$POLICYKF_DATA") + "/c-bench/reference-timing.csv")
ORDER = ("KF", "GPB1", "R-prior", "AORKF", "SSMKF-S", "SWRKF", "ASTF", "RSTKF")
BUILDS = ("O2-fp64", "O2-fp32", "O3native-fp64", "O3native-fp32")
HOMES = ("YH10", "YH16", "YH21", "YH22")
EVID_NAME = {
    "KF": ("kf_nominal",),
    "GPB1": ("GPB1",),
    "R-prior": ("R-prior",),
    "AORKF": ("AORKF", "AORKF-author"),
    "SSMKF-S": ("SSMKF-S",),
    "SWRKF": ("SWRKF", "SWRKF-author"),
    "ASTF": ("new_stkf", "ASTF"),
    "RSTKF": ("RSTKF",),
}


def fmt_ns(v: float) -> str:
    if v >= 1e6:
        return f"{v / 1e6:.2f} ms"
    if v >= 1e3:
        return f"{v / 1e3:.2f} µs"
    return f"{v:.0f} ns"


def main(d: Path, macs_path: Path | None):
    rows = list(csv.DictReader(open(d / "timing.csv")))
    best = {}
    for r in rows:  # Keep the last completed attempt per cell
        key = (r["build"], r["tag"], r["traj"].split("-")[0])
        if r["status"] == "completed" or key not in best:
            best[key] = r
    ev = {}
    if EVID.exists():
        for r in csv.DictReader(open(EVID)):
            ev.setdefault((r["method"], r["home"]), []).append(r)
    macs = {}
    if macs_path and macs_path.exists():
        for r in json.loads(macs_path.read_text()):
            macs[(r["method"], r["input"].split("-")[0])] = r
    L = ["# C Implementation Per-Step Latency (Single-Threaded, B=1, Full Trajectory; Median)\n"]
    m = json.loads((d / "machine.json").read_text())
    L.append(
        f"Machine: {m['cpu_model']}; timing core cpu{m['timing_cpu']} (SMT sibling cpu{m['sibling']}), "
        f"CPU affinity pinned, nice 10; cpufreq {m['driver']} / {m['governor']} / EPP {m['epp']}, boost={m['boost']}. "
        f"Compiler {m['gcc_version']}; {m['glibc']}.\n"
    )
    for b in BUILDS:
        L.append(f"## {b}\n")
        L.append("| Method | " + " | ".join(HOMES) + " |")
        L.append("|---|" + "---:|" * len(HOMES))
        for meth in ORDER:
            cells = []
            for h in HOMES:
                r = best.get((b, meth, h))
                if r is None:
                    cells.append("—")
                    continue
                flag = "" if r["status"] == "completed" else " (contaminated)"
                cells.append(f"{fmt_ns(float(r['ns_per_step_median']))}{flag}")
            L.append(f"| {meth} | " + " | ".join(cells) + " |")
        L.append("")
    # Ratios across FP64, FP32, and O3 builds
    L.append("## Build Ratios (Same Input, ns/step Ratio)\n")
    L.append(
        "| Method | Input | O2-fp32 / O2-fp64 | O3native-fp64 / O2-fp64 | O3native-fp32 / O2-fp64 |"
    )
    L.append("|---|---|---:|---:|---:|")
    for meth in ORDER:
        for h in HOMES:
            base = best.get(("O2-fp64", meth, h))
            if base is None:
                continue
            v0 = float(base["ns_per_step_median"])
            vals = []
            for b in ("O2-fp32", "O3native-fp64", "O3native-fp32"):
                r = best.get((b, meth, h))
                vals.append(f"{float(r['ns_per_step_median']) / v0:.2f}" if r else "—")
            L.append(f"| {meth} | {h} | " + " | ".join(vals) + " |")
    L.append("")
    # Comparison against paper evidence-B timings
    L.append(
        "## Comparison with Paper Evidence-B Reference Timings (Same Inputs, B=1 Single-Threaded; Evidence-B on cpu20)\n"
    )
    L.append("| Method | Input | C O2-fp64 | Evidence-B (impl: ms/step) | Ref / C |")
    L.append("|---|---|---:|---|---:|")
    for meth in ORDER:
        for h in ("YH10", "YH16", "YH21"):
            base = best.get(("O2-fp64", meth, h))
            evs = [r for n in EVID_NAME[meth] for r in ev.get((n, h), [])]
            if base is None or not evs:
                continue
            v0 = float(base["ns_per_step_median"]) / 1e6
            txt = "; ".join(
                f"{r['method']} {r['implementation']}: {float(r['ms_per_step']):.4g}" for r in evs
            )
            rat = "; ".join(f"{float(r['ms_per_step']) / v0:.1f}x" for r in evs)
            L.append(f"| {meth} | {h} | {v0:.4g} ms | {txt} | {rat} |")
    L.append("")
    if macs:
        L.append("## Per-Step MACs and Latency\n")
        L.append(
            "| Method | Input | MACs/step (inst) | MACs/step (formula) | Upper | Mean Iters | O2-fp64 ns/step | ns/MAC |"
        )
        L.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for meth in ORDER:
            for h in HOMES:
                r, t = macs.get((meth, h)), best.get(("O2-fp64", meth, h))
                if r is None or t is None:
                    continue
                ns = float(t["ns_per_step_median"])
                it = r.get("mean_iter", r.get("mean_alive_labels", 0))
                if meth == "SSMKF-S":
                    it = f"{r['mean_iter']:.2f}+{r['mean_iter_Q']:.2f}"
                elif meth == "ASTF":
                    it = f"{r['mean_iter']:.2f} (match {r['mean_match']:.1f})"
                elif meth in ("GPB1", "R-prior"):
                    it = f"alive labels {r['mean_alive_labels']:.1f}"
                else:
                    it = f"{it:.2f}"
                L.append(
                    f"| {meth} | {h} | {r['macs_instrumented']:.0f} | {r['macs_formula']:.0f} | "
                    f"{r['upper_bound']} | {it} | {ns:.0f} | {ns / r['macs_instrumented']:.3f} |"
                )
        L.append("")
    (d / "timing.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
