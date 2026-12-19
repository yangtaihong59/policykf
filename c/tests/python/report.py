"""Summarize parity.py summary.json -> summary.md (FP64 parity table, ASTF divergence analysis, descriptive FP32 distribution).

Usage: python3 report.py $POLICYKF_DATA/c-bench/parity
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

METHODS = ("KF", "GPB1", "R-prior", "AORKF", "SSMKF-S", "SWRKF", "ASTF", "RSTKF")


def g(v, fmt="{:.2e}"):
    return "—" if v is None else fmt.format(v)


def tier_ok(m: str, f: dict) -> bool:
    """Descriptive FP32 tier criterion (design trade-off C1-2)."""
    rr = f["rmse_rel_diff_c32_vs_ref"]
    if f["nonfinite_c32"] > 0 or rr is None:
        return False
    if m == "KF":
        return f["P_l2"] <= 1e-6
    if m == "RSTKF":
        return f["x_l2"] <= 1e-2 and rr <= 1e-3
    return f["P_l2"] <= 1e-2 and rr <= 1e-3


def grp(name: str) -> str:
    return "OOF-A" if name.startswith("OOFA") else name.split("-")[0]


def main(d: Path):
    S = json.loads((d / "summary.json").read_text())
    errs = [r for r in S if "error" in r]
    by = defaultdict(list)
    for r in S:
        if "error" not in r:
            by[r["method"]].append(r)
    L = []
    L.append(
        "# C Implementation Parity Check (C1; FP64 tol 1e-10, ASTF teacher-forced; FP32 descriptive)\n"
    )
    man = json.loads((d / "manifest.json").read_text())
    L.append(
        f"Inputs: {len(man['inputs'])} (selection1000: first 8 each of YH10/YH16/YH22, first 1 of YH21; "
        f"OOF-A: first 2 of each of 24 cells), {len(S)} jobs, {len(errs)} failed; "
        f"{man['workers']} workers, cores {man['cpus']}.\n"
    )
    L.append(
        "Criterion: full-tensor L2 relative diff <= 1e-10 for x and P (over mutually finite entries, "
        "with identical non-finite positions). References: policykf_bench.baselines (NumPy, author defaults) "
        "for Huang et al. methods, numba gpb_bank for GPB1/R-prior, and kf_run (kf.m port) for KF.\n"
    )

    # ---------- FP64 summary table ----------
    L.append("## FP64 Summary\n")
    L.append(
        "| Method | Jobs | Pass | x L2 max | P L2 max | Teacher x max | Teacher P max | "
        "Iter mismatch steps / total | C/Ref mean iters | Ref 1-ulp self-pert P L2 max |"
    )
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in METHODS:
        rs = by.get(m, [])
        if not rs:
            continue
        f = [r["fp64"] for r in rs]
        npass = sum(x["pass"] for x in f)
        t = [r["teacher"] for r in rs if "teacher" in r]
        tx = max((x["x_step_max"] or 0) for x in t) if t else None
        tP = max((x["P_step_max"] or 0) for x in t) if t else None
        steps = sum(r["T"] for r in rs)
        if "iter_mismatch_steps" in f[0]:
            im = f"{sum(x['iter_mismatch_steps'] for x in f)} / {steps}"
            it = (
                f"{np.mean([x['iter_mean_c'] for x in f]):.2f} / "
                f"{np.mean([x['iter_mean_ref'] for x in f]):.2f}"
            )
        else:
            im, it = "—", "—"
        ss = [r["self_sensitivity_1ulp"]["P_l2"] for r in rs if "self_sensitivity_1ulp" in r]
        if (
            m == "ASTF"
        ):  # Design trade-off C1-1: ASTF uses step-wise teacher forcing; free-run is descriptive only
            npass = f"{sum(r['teacher']['pass'] for r in rs)} (teacher-forced); free-run {npass}"
        L.append(
            f"| {m} | {len(rs)} | {npass} | {max(x['x_l2'] for x in f):.2e} | "
            f"{max(x['P_l2'] for x in f):.2e} | {g(tx)} | {g(tP)} | {im} | {it} | "
            f"{g(max(ss) if ss else None)} |"
        )
    L.append("")

    # ---------- Breakdown by input group ----------
    L.append("## FP64 by Input Group (x/P L2 max, pass/total)\n")
    groups = ("YH10", "YH16", "YH22", "YH21", "OOF-A")
    L.append(
        "YH21 (T=5000) is an extra long-trajectory check matching the paper evidence-B timing input (included in totals).\n"
    )
    L.append("| Method | " + " | ".join(groups) + " |")
    L.append("|---|" + "---|" * len(groups))
    for m in METHODS:
        rs = by.get(m, [])
        if not rs:
            continue
        cells = []
        for gname in groups:
            q = [r for r in rs if grp(r["input"]) == gname]
            if not q:
                cells.append("—")
                continue
            cells.append(
                f"{max(r['fp64']['x_l2'] for r in q):.1e}/{max(r['fp64']['P_l2'] for r in q):.1e}"
                f" ({sum(r['fp64']['pass'] for r in q)}/{len(q)})"
            )
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L.append("")

    # ---------- GPB ----------
    L.append("## GPB1 / R-prior: Label Bank and Pruning Branches\n")
    L.append(
        "| Method | Jobs | Bit-identical w/ Python bank | Alive-label mismatch steps | C bank x/P L2 max | logZ max abs diff |"
    )
    L.append("|---|---:|---:|---:|---:|---:|")
    for m in ("GPB1", "R-prior"):
        rs = by.get(m, [])
        if not rs:
            continue
        f = [r["fp64"] for r in rs]
        ex = sum(x["pybank_exact_x"] and x["pybank_exact_P"] for x in f)
        L.append(
            f"| {m} | {len(rs)} | {ex}/{len(rs)} | {sum(x['alive_mismatch_steps'] for x in f)} | "
            f"{max(x['x_l2'] for x in f):.2e}/{max(x['P_l2'] for x in f):.2e} | "
            f"{max(abs(x['logZ_c'] - x['logZ_ref']) for x in f):.2e} |"
        )
    L.append("")

    # ---------- KF vs numba ----------
    k = by.get("KF", [])
    if k:
        L.append(
            f"Nominal KF vs bayes_ref kf_nominal (numba, per-step symmetrization): x L2 max "
            f"{max(r['kf_numba']['x_l2'] for r in k):.2e}, P L2 max {max(r['kf_numba']['P_l2'] for r in k):.2e}.\n"
        )

    # ---------- Iteration counts ----------
    L.append("## Iteration Count Differences (C vs Reference Per Step)\n")
    L.append("| Method | Equal | Diff 1 | Diff >=2 | Max diff | Teacher-forced mismatch steps |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for m in ("AORKF", "SSMKF-S", "SWRKF", "ASTF", "RSTKF"):
        rs = by.get(m, [])
        if not rs:
            continue
        h = [r["fp64"]["iter_hist"] for r in rs]
        tm = (
            sum(r["teacher"]["iter_mismatch_steps"] for r in rs if "teacher" in r)
            if "teacher" in rs[0]
            else None
        )
        L.append(
            f"| {m} | {sum(x['eq'] for x in h)} | {sum(x['diff1'] for x in h)} | "
            f"{sum(x['diff_ge2'] for x in h)} | {max(x['max_abs'] for x in h)} | "
            f"{'—' if tm is None else tm} |"
        )
    L.append("")

    # ---------- ASTF ----------
    a = by.get("ASTF", [])
    if a:
        L.append("## ASTF Free-Run Failures: Case-by-Case Diagnosis\n")
        L.append(
            "| Input | T | x L2 | P L2 | First step > 1e-10 | Ref first non-PD | C first non-PD | "
            "Pre-breakdown x/P L2 | Ref 1-ulp self-pert x/P L2 | Teacher x/P max (PD steps) | Teacher P max on non-PD input |"
        )
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in sorted(a, key=lambda r: r["input"]):
            f = r["fp64"]
            if f["pass"]:
                continue
            t = r["teacher"]
            pre = (
                f"{g(f.get('x_l2_pre_breakdown'))}/{g(f.get('P_l2_pre_breakdown'))}"
                if "x_l2_pre_breakdown" in f
                else "—"
            )
            ss = r["self_sensitivity_1ulp"]
            L.append(
                f"| {r['input']} | {r['T']} | {f['x_l2']:.2e} | {f['P_l2']:.2e} | "
                f"{f['first_step_over_tol']} | {f['first_nonpd_ref']} | {f['first_nonpd_c']} | {pre} | "
                f"{ss['x_l2']:.2e}/{ss['P_l2']:.2e} | {g(t['x_step_max'])}/{g(t['P_step_max'])}"
                f" ({t['steps_checked']}) | {g(t['P_step_max_nonpd'])} |"
            )
        L.append("")
        npass = sum(r["fp64"]["pass"] for r in a)
        tpass = sum(r["teacher"]["pass"] for r in a)
        L.append(
            f"ASTF: free-run passed {npass}/{len(a)}; teacher-forced (PD reference inputs only) passed {tpass}/{len(a)}.\n"
        )

    # ---------- FP32 ----------
    L.append("## FP32 (Descriptive, vs Python FP64 Reference)\n")
    L.append(
        "FP32 is informational only (design trade-off C1-2). Descriptive tier criteria: nominal KF P L2 <= 1e-6; "
        "GPB1/R-prior, AORKF, SSMKF-S, SWRKF P L2 <= 1e-2 and position RMSE rel diff <= 1e-3; RSTKF x L2 <= 1e-2 "
        "and RMSE rel diff <= 1e-3 (P reported for disclosure); all require zero non-finite values. ASTF has no FP32 build.\n"
    )
    L.append(
        "| Method | Jobs | Tier met | x L2 median | x L2 max | P L2 median | P L2 P95 | P L2 max | "
        "Median of step P rel P95 | RMSE rel median | RMSE rel max | C64 RMSE rel max | Mean iters FP32/FP64 | C32 non-finite |"
    )
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in METHODS:
        rs = by.get(m, [])
        if m == "ASTF":
            if rs and rs[0]["fp32"].get("provided", True) is not False:
                n_bad = sum(r["fp32"]["nonfinite_c32"] > 0 for r in rs)
                L.append(
                    f"| ASTF | — | Not provided (design trade-off C1-2; {n_bad}/{len(rs)} non-finite in initial run) |"
                    + " — |" * 11
                )
            continue
        if not rs or rs[0]["fp32"].get("provided", True) is False:
            continue
        f = [r["fp32"] for r in rs]
        xl = np.array([x["x_l2"] for x in f])
        Pl = np.array([x["P_l2"] for x in f])
        sp = np.array([x["P_step"]["p95"] if x["P_step"]["p95"] is not None else np.nan for x in f])
        rr = np.array(
            [
                x["rmse_rel_diff_c32_vs_ref"]
                if x["rmse_rel_diff_c32_vs_ref"] is not None
                else np.nan
                for x in f
            ]
        )
        r64 = np.array(
            [
                x["rmse_rel_diff_c64_vs_ref"]
                if x["rmse_rel_diff_c64_vs_ref"] is not None
                else np.nan
                for x in f
            ]
        )
        if "iter_mean" in f[0]:
            itx = f"{np.mean([x['iter_mean'] for x in f]):.2f}/{np.mean([r['fp64']['iter_mean_c'] for r in rs]):.2f}"
        else:
            itx = "—"
        ok = sum(tier_ok(m, x) for x in f)
        L.append(
            f"| {m} | {len(rs)} | {ok}/{len(rs)} | {np.nanmedian(xl):.2e} | {np.nanmax(xl):.2e} | {np.nanmedian(Pl):.2e} | "
            f"{np.nanpercentile(Pl, 95):.2e} | {np.nanmax(Pl):.2e} | {np.nanmedian(sp):.2e} | "
            f"{np.nanmedian(rr):.2e} | {np.nanmax(rr):.2e} | {np.nanmax(r64):.2e} | {itx} | "
            f"{sum(x['nonfinite_c32'] > 0 for x in f)} |"
        )
    L.append("")
    (d / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
