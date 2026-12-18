"""PolicyKF (C2) timing table: timing_policykf/timing.csv + macs/macs_policykf.json -> timing_policykf/timing.md and summary.json.

Primary builds: O2 (fp64, fp32, plus mixed); supplementary builds: O3native (fp64, fp32, matching C1).

    python3 timing_report_policykf.py $POLICYKF_DATA/c-bench/timing_policykf \
        $POLICYKF_DATA/c-bench/macs/macs_policykf.json $POLICYKF_DATA/c-bench/timing

Same-session anchors (KF, AORKF) are compared against C1 timings (3rd arg: C1 timing directory);
E11 PyTorch eager CPU timings (B=1, single-threaded, analysis/timing.csv) are shown for order-of-magnitude
comparison only, as the timing harness and machine state differ.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

E11 = Path(
    os.environ.get("POLICYKF_DATA", "$POLICYKF_DATA") + "/c-bench/policykf-reference-timing.csv"
)
BUILDS = (
    "O2-fp64",
    "O2-fp32",
    "O2-mixed",
    "O3native-fp64",
    "O3native-fp32",
)  # Last two are supplementary builds
HOMES = ("YH10", "YH16", "YH21", "YH22")
ORDER = ("W64-L1", "W64-L2-resln", "W64-L4-resln", "W64-L4-plain", "W256-L1", "W256-L2-resln")


def best_rows(path: Path) -> dict:
    best = {}
    for r in csv.DictReader(open(path)):
        key = (r["build"], r["tag"], r["traj"].split("-")[0])
        if r["status"] == "completed" or key not in best:
            best[key] = r
    return best


def us(v: float) -> str:
    return f"{v / 1e3:.2f}" if v < 1e5 else f"{v / 1e3:.1f}"


def main(d: Path, macs_path: Path, c1_dir: Path | None):
    best = best_rows(d / "timing.csv")
    macs = {}
    for r in json.loads(macs_path.read_text()):
        macs[(r["model"], r["input"].split("-")[0])] = r
    e11 = (
        {r["model"]: float(r["ms_median"]) for r in csv.DictReader(open(E11))}
        if E11.exists()
        else {}
    )
    models = sorted(
        {k[1] for k in best if k[1] not in ("KF", "AORKF")},
        key=lambda m: (ORDER.index(m.rsplit("-", 1)[0]), m),
    )
    m = json.loads((d / "machine.json").read_text())
    L = [
        "# PolicyKF (C2) C Implementation Per-Step Latency (Single-Threaded, B=1, Full Trajectory; Median, us/step)\n"
    ]
    L.append(
        f"Machine: {m['cpu_model']}; timing core cpu{m['timing_cpu']} (SMT sibling cpu{m['sibling']}), CPU affinity pinned, "
        f"nice 10; cpufreq {m['driver']} / {m['governor']} / EPP {m['epp']}, boost={m['boost']}. "
        f"{m['gcc_version']}; {m['glibc']}. O2-mixed = KF double, network float.\n"
    )
    n_bad = sum(r["status"] != "completed" for r in best.values())
    L.append(f"Total {len(best)} cells, {n_bad} contaminated.\n")
    summ = {}
    for b in BUILDS:
        L.append(f"## {b}\n")
        L.append("| Model | " + " | ".join(HOMES) + " |")
        L.append("|---|" + "---:|" * len(HOMES))
        for mo in models:
            cells = []
            for h in HOMES:
                r = best.get((b, mo, h))
                cells.append(
                    "—"
                    if r is None
                    else us(float(r["ns_per_step_median"]))
                    + ("" if r["status"] == "completed" else " (contaminated)")
                )
            L.append(f"| {mo} | " + " | ".join(cells) + " |")
        L.append("")
    # Summary: median across the four inputs
    L.append("## Summary (Median Across 4 Inputs) and MAC Counts\n")
    L.append(
        "| Model | Params | MACs/step (C inst) | E11 closed-form | O2-fp64 us | O2-fp32 us | O2-mixed us | "
        "O3n-fp64 us (supp) | O3n-fp32 us (supp) | fp64 ns/MAC | PyTorch eager (E11) ms | PyTorch / C O2-fp64 |"
    )
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mo in models:
        t = {
            b: float(
                np.median(
                    [
                        float(best[(b, mo, h)]["ns_per_step_median"])
                        for h in HOMES
                        if (b, mo, h) in best
                    ]
                )
            )
            for b in BUILDS
            if any((b, mo, h) in best for h in HOMES)
        }
        rng = [
            float(best[("O2-fp64", mo, h)]["ns_per_step_median"])
            for h in HOMES
            if ("O2-fp64", mo, h) in best
        ]
        mr = macs[(mo, "YH21")]
        tot = mr["macs_instrumented"]
        e11ms = e11.get(mo)
        summ[mo] = dict(
            ns_per_step=t,
            fp64_range=(min(rng), max(rng)),
            macs=tot,
            macs_net=mr["net_instrumented"],
            macs_kf=mr["kf_instrumented"],
            e11_total=mr["formula"]["e11_total"],
            n_params=mr["n_params"],
            pytorch_e11_ms=e11ms,
        )
        pt = f"{e11ms:.4f} | {e11ms * 1e6 / t['O2-fp64']:.1f}x" if e11ms else "— | —"
        o3 = " | ".join(us(t[b]) if b in t else "—" for b in ("O3native-fp64", "O3native-fp32"))
        L.append(
            f"| {mo} | {mr['n_params']} | {tot:.0f} | {mr['formula']['e11_total']} | {us(t['O2-fp64'])} | "
            f"{us(t['O2-fp32'])} | {us(t['O2-mixed'])} | {o3} | {t['O2-fp64'] / tot:.3f} | {pt} |"
        )
    L.append("")
    L.append(
        "Per-step MACs are taken from YH21 (T=5000, first step has 8 fewer); C instrumented = dense network matmuls "
        "(E11 closed-form) + LN variance dot L*H (for pre-LN residual) + KF-side 333 (actual count); "
        "E11 closed-form = network + 320. Primary results use O2; O3n (-O3 -march=native) is supplementary "
        "and bit-identical to O2. PyTorch eager timings from E11 report are for order-of-magnitude reference only.\n"
    )
    # Same-session anchors
    if c1_dir is not None and (c1_dir / "timing.csv").exists():
        c1 = best_rows(c1_dir / "timing.csv")
        L.append("## Same-Session Anchors (vs C1 Timings, ns/step)\n")
        L.append("| Method | Build | " + " | ".join(f"{h} session / C1" for h in HOMES) + " |")
        L.append("|---|---|" + "---|" * len(HOMES))
        for meth in ("KF", "AORKF"):
            for b in ("O2-fp64", "O2-fp32", "O3native-fp64", "O3native-fp32"):
                cells = []
                for h in HOMES:
                    a, c = best.get((b, meth, h)), c1.get((b, meth, h))
                    cells.append(
                        "—"
                        if a is None or c is None
                        else f"{float(a['ns_per_step_median']):.0f} / {float(c['ns_per_step_median']):.0f}"
                    )
                L.append(f"| {meth} | {b} | " + " | ".join(cells) + " |")
        L.append("")
    (d / "timing.md").write_text("\n".join(L) + "\n")
    (d / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
