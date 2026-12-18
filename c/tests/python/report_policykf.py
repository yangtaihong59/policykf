"""Generate parity_policykf/summary.md and report.json from summary.json (plus null_pt32p.json, lanes.json, trials/).

python3 report_policykf.py $POLICYKF_DATA/c-bench/parity_policykf
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

Q = (
    "x_l2",
    "P_l2",
    "Prep_l2",
    "db_max",
    "dloglam_max",
    "dlogalpha_max",
    "dloggamma_max",
    "rmse_rel",
)
QN = dict(
    x_l2="x L2",
    P_l2="P+ L2",
    Prep_l2="P_rep L2",
    db_max="max|db|/sigma_R",
    dloglam_max="max|d log_lam|",
    dlogalpha_max="max|d log_alpha|",
    dloggamma_max="max|d log_gamma|",
    rmse_rel="RMSE rel diff",
)
SE = ("h_l2", "log_lam", "log_alpha", "db_unit", "log_s", "log_gamma")
ORDER = (
    "W16-L2-resln",
    "W32-L2-resln",
    "W64-L1",
    "W64-L2-resln",
    "W64-L4-resln",
    "W64-L4-plain",
    "W256-L1",
    "W256-L2-resln",
)


def group(name: str) -> str:
    if name.startswith("E8"):
        return "E8 " + name.split("-")[-1]
    if name.startswith("OOFA"):
        return "OOF-A"
    if name.startswith("YH21"):
        return "YH21 (extra)"
    return name.split("-")[0]


def arch(model: str) -> str:
    return model.rsplit("-", 1)[0]


def e(v: float) -> str:
    return "0" if v == 0 else f"{v:.1e}"


def stats(v) -> tuple[float, float, float]:
    a = np.asarray(v, dtype=float)
    return float(np.median(a)), float(np.quantile(a, 0.95)), float(a.max())


def main(d: Path):
    rs = [r for r in json.loads((d / "summary.json").read_text()) if "error" not in r]
    n_err = len(json.loads((d / "summary.json").read_text())) - len(rs)
    null = {
        (r["model"], r["input"]): r
        for r in json.loads((d / "null_pt32p.json").read_text())["items"]
    }
    models = sorted({r["model"] for r in rs}, key=lambda m: (ORDER.index(arch(m)), m))
    rep: dict = dict(n_items=len(rs), n_error=n_err)
    L = ["# PolicyKF (C2) C vs PyTorch Parity Report\n"]
    L.append(
        f"{len(rs)} items ({len(models)} models x {len(rs) // len(models)} inputs), {n_err} failed. "
        "See tests/parity_policykf.py for references and criteria; PT32 = policykf.core.step (FP32 network), "
        "PT64 = replica with FP64 network, PT64u = PT64 with x0_hat + 1 ulp, PT32p = PT32 with x0_hat + 2^-23 * sigma_0.\n"
    )
    rc = Counter(r.get("replica_fp32_bitwise") for r in rs if "replica_fp32_bitwise" in r)
    L.append(
        f"Replica FP32 bit-identical to policykf.core.step: {rc.get(True, 0)}/{sum(rc.values())}; "
        f"single-eval reproduces h and log_gamma on PT32 trajectories: {sum(r['single_eval_pt32_reproduces'] for r in rs)}/{len(rs)}.\n"
    )
    groups = Counter(group(r["input"]) for r in rs if r["model"] == models[0])
    L.append("Inputs: " + "; ".join(f"{g} {n}" for g, n in groups.items()) + ".\n")

    # ---- Calibration ----
    L.append(
        "## 1. Calibration: PyTorch FP32 vs FP64 Network (PT32 vs PT64), Median / P95 / Max per Model\n"
    )
    L.append("| Model | " + " | ".join(QN[q] for q in Q) + " |")
    L.append("|---|" + "---:|" * len(Q))
    for m in models:
        x = [r for r in rs if r["model"] == m]
        L.append(
            f"| {m} | "
            + " | ".join(
                "{} / {} / {}".format(*map(e, stats([r["pt64_vs_pt32"][q] for r in x]))) for q in Q
            )
            + " |"
        )
    L.append("")
    allpt = {q: stats([r["pt64_vs_pt32"][q] for r in rs]) for q in Q}
    allu = {q: max(r["pt64u_vs_pt64"][q] for r in rs) for q in Q}
    rep["pt32_vs_pt64"] = allpt
    rep["pt64u_vs_pt64_max"] = allu
    L.append(
        f"All {len(rs)} items: "
        + "; ".join(f"{QN[q]} {e(allpt[q][0])} / {e(allpt[q][1])} / {e(allpt[q][2])}" for q in Q)
        + ".\n"
    )
    L.append(
        "FP64 self-amplification (PT64u vs PT64, max): "
        + "; ".join(f"{QN[q]} {e(allu[q])}" for q in Q)
        + ".\n"
    )

    # ---- Criterion (1) ----
    L.append("## 2. Criterion (1): C64 vs PT64 (x, P+, P_rep L2 <= 1e-10; others <= 1e-9)\n")
    c64 = {q: max(r["c_fp64_vs_pt64"][q] for r in rs) for q in Q}
    rep["c64_vs_pt64_max"] = c64
    rep["pass_c64"] = sum(r["pass_c64_vs_pt64"] for r in rs)
    L.append(
        f"Passed {rep['pass_c64']}/{len(rs)}; overall max: "
        + "; ".join(f"{QN[q]} {e(c64[q])}" for q in Q)
        + "."
    )
    L.append(
        f"Non-finite entries: C64 {sum(r['c_fp64_vs_pt64']['nonfinite_a'] for r in rs)}, "
        f"PT64 {sum(r['c_fp64_vs_pt64']['nonfinite_b'] for r in rs)}.\n"
    )

    # ---- Criterion (2) ----
    L.append("## 3. Criterion (2): Cmixed (KF FP64, Network FP32)\n")
    L.append(
        "Rule: per item and metric, q(Cmixed, PT64) <= 3 * max(q(PT32, PT64), model median of q(PT32, PT64)). "
        "Two null controls under the same rule: mirror (PT32 tested against Cmixed) and PT32p (C-independent, alternate PyTorch rounding).\n"
    )
    L.append(
        "| Model | Cmixed within bound | Mirror (PT32 vs Cmixed) | PT32p (PyTorch null) | Median ratio x / P+ / b / RMSE |"
    )
    L.append("|---|---:|---:|---:|---|")
    tot = dict(mixed=0, mirror=0, null=0)
    for m in models:
        x = [r for r in rs if r["model"] == m]
        a = sum(r["pass_mixed"] for r in x)
        b = sum(r["mirror_pass"] for r in x)
        c = sum(null[(m, r["input"])]["passes_rule2"] for r in x)
        tot["mixed"] += a
        tot["mirror"] += b
        tot["null"] += c
        med = [
            np.median([r["ratio_vs_pytorch_fp32_error"]["mixed"][q] for r in x])
            for q in ("x_l2", "P_l2", "db_max", "rmse_rel")
        ]
        L.append(
            f"| {m} | {a}/{len(x)} | {b}/{len(x)} | {c}/{len(x)} | "
            + " / ".join(f"{v:.2f}" for v in med)
            + " |"
        )
    L.append(
        f"| **Total** | **{tot['mixed']}/{len(rs)}** | {tot['mirror']}/{len(rs)} | {tot['null']}/{len(rs)} | |"
    )
    L.append("")
    rep["rule2"] = tot
    n_c, n_p = len(rs) - tot["mixed"], len(rs) - tot["null"]
    rep["rule2_formal"] = dict(
        rule="Total Cmixed exceedances <= total PT32p exceedances (2026-11-03 post-hoc revision)",
        cmixed_exceed=n_c,
        pt32p_exceed=n_p,
        passed=bool(n_c <= n_p),
    )
    L.append(
        f"**Formal criterion (revised post-hoc 2026-11-03)**: total exceedances no worse than PyTorch's own null "
        f"(PT32p) -- Cmixed {n_c}/{len(rs)}, PT32p {n_p}/{len(rs)}, {'PASS' if n_c <= n_p else 'FAIL'}. "
        "The pre-registered strict per-item form does not hold even for PT32p itself and was revised accordingly; per-item counts remain tabulated above.\n"
    )
    L.append("Ratio distribution (all items, median / P95 / max; Cmixed vs PT32p):\n")
    L.append("| Metric | Cmixed | PT32p | Cmixed > 3x | PT32p > 3x |")
    L.append("|---|---|---|---:|---:|")
    rep["rule2_ratio"] = {}
    for q in Q:
        a = [r["ratio_vs_pytorch_fp32_error"]["mixed"][q] for r in rs]
        b = [null[(r["model"], r["input"])]["ratio"][q] for r in rs]
        rep["rule2_ratio"][q] = dict(
            cmixed=stats(a),
            pt32p=stats(b),
            cmixed_exceed=int(sum(v > 3 for v in a)),
            pt32p_exceed=int(sum(v > 3 for v in b)),
        )
        L.append(
            f"| {QN[q]} | {'{:.2f} / {:.2f} / {:.2f}'.format(*stats(a))} | {'{:.2f} / {:.2f} / {:.2f}'.format(*stats(b))} | "
            f"{sum(v > 3 for v in a)} | {sum(v > 3 for v in b)} |"
        )
    L.append("")
    g_fail, g_null, g_n = Counter(), Counter(), Counter()
    for r in rs:
        g = group(r["input"])
        g_n[g] += 1
        g_fail[g] += not r["pass_mixed"]
        g_null[g] += not null[(r["model"], r["input"])]["passes_rule2"]
    L.append(
        "Exceedances by input group (Cmixed / PT32p / total): "
        + "; ".join(f"{g} {g_fail[g]} / {g_null[g]} / {g_n[g]}" for g in g_n)
        + ".\n"
    )

    # ---- C32 ----
    L.append("## 4. C32 (Both KF and Network in Float, Descriptive)\n")
    L.append(
        "| Metric | Ratio (vs PT32 self-error) median / P95 / max | Raw diff (vs PT32) median / P95 / max |"
    )
    L.append("|---|---|---|")
    rep["c32"] = {}
    for q in Q:
        a = stats([r["ratio_vs_pytorch_fp32_error"]["fp32"][q] for r in rs])
        b = stats([r["c_fp32_vs_pt32"][q] for r in rs])
        rep["c32"][q] = dict(ratio=a, raw_vs_pt32=b)
        L.append(
            f"| {QN[q]} | {a[0]:.1f} / {a[1]:.1f} / {a[2]:.0f} | {e(b[0])} / {e(b[1])} / {e(b[2])} |"
        )
    L.append(f"\nNon-finite entries: C32 {sum(r['c_fp32_vs_pt32']['nonfinite_a'] for r in rs)}.\n")
    t32 = dict(x_l2=1e-6, P_l2=1e-3, db_max=1e-2, rmse_rel=1e-4)
    ok32 = sum(
        all(r["c_fp32_vs_pt32"][q] <= v for q, v in t32.items())
        and r["c_fp32_vs_pt32"]["nonfinite_a"] == 0
        for r in rs
    )
    rep["c32_descriptive_tiers"] = dict(
        tiers=t32, satisfied=ok32, n=len(rs), set_after_seeing_data=True
    )
    L.append(
        f"Descriptive tiers (set post-hoc, for reporting only): vs PT32 xhat+ L2 <= 1e-6, P+ L2 <= 1e-3, "
        f"max|db|/sigma_R <= 1e-2, RMSE rel diff <= 1e-4, zero non-finite -- {ok32}/{len(rs)}.\n"
    )

    # ---- Raw differences ----
    L.append(
        "## 5. Raw Differences of C Builds vs PT32 (Official Reference; All Items, Median / P95 / Max)\n"
    )
    L.append("| Metric | PT64 | C64 | Cmixed | C32 |")
    L.append("|---|---|---|---|---|")
    rep["raw_vs_pt32"] = {}
    for q in Q:
        cols = [stats([r["pt64_vs_pt32"][q] for r in rs])] + [
            stats([r[f"c_{p}_vs_pt32"][q] for r in rs]) for p in ("fp64", "mixed", "fp32")
        ]
        rep["raw_vs_pt32"][q] = dict(zip(("pt64", "c64", "cmixed", "c32"), cols, strict=True))
        L.append(f"| {QN[q]} | " + " | ".join(" / ".join(map(e, c)) for c in cols) + " |")
    L.append("")
    L.append(
        "Position RMSE (vs truth): "
        + "; ".join(
            f"{p} median {np.median([r[k] for r in rs]):.4g} m"
            for p, k in (
                ("PT32", "rmse_pt32"),
                ("C64", "rmse_c_fp64"),
                ("Cmixed", "rmse_c_mixed"),
                ("C32", "rmse_c_fp32"),
            )
        )
        + ".\n"
    )

    # ---- Single-eval ----
    L.append(
        "## 6. Network Single-Step Eval (Teacher-Forced vs PT64 Net; Median of Medians / Median of P99 / Max)\n"
    )
    L.append("| Model | Source | " + " | ".join(SE) + " |")
    L.append("|---|---|" + "---|" * len(SE))
    rep["single_eval"] = {}
    for m in models:
        x = [r for r in rs if r["model"] == m]
        rep["single_eval"][m] = {}
        for src in ("pt32", "c_mixed", "c_fp64"):
            cells = []
            rep["single_eval"][m][src] = {}
            for g in SE:
                a = float(np.median([r["single_eval_vs_pt64net"][src][g]["median"] for r in x]))
                b = float(np.median([r["single_eval_vs_pt64net"][src][g]["p99"] for r in x]))
                c = float(max(r["single_eval_vs_pt64net"][src][g]["max"] for r in x))
                rep["single_eval"][m][src][g] = (a, b, c)
                cells.append(f"{e(a)} / {e(b)} / {e(c)}")
            L.append(f"| {m} | {src} | " + " | ".join(cells) + " |")
    L.append("")
    rat = defaultdict(list)
    for m in models:
        for g in SE:
            rat[g].append(
                rep["single_eval"][m]["c_mixed"][g][0] / rep["single_eval"][m]["pt32"][g][0]
            )
    L.append(
        "Cmixed / PT32 median single-eval error ratio (range across 12 models): "
        + "; ".join(f"{g} {min(v):.2f}-{max(v):.2f}" for g, v in rat.items())
        + ".\n"
    )
    rep["single_eval_ratio_range"] = {g: (min(v), max(v)) for g, v in rat.items()}

    # ---- Accumulation lanes ----
    lp = d / "lanes.json"
    if lp.exists():
        ln = json.loads(lp.read_text())
        L.append(
            "## 7. Dot-Product Accumulation Lanes (mixed single-eval vs PT64 net; h L2 rel diff median / P99)\n"
        )
        keys = ["pt32"] + [f"c_lanes{n}" for n in ln["lanes"]]
        L.append("| Model | " + " | ".join(keys) + " |")
        L.append("|---|" + "---|" * len(keys))
        for m, v in ln["results"].items():
            L.append(
                f"| {m} | "
                + " | ".join(
                    f"{e(v[k]['h_l2']['median'])} / {e(v[k]['h_l2']['p99'])}" for k in keys
                )
                + " |"
            )
        L.append(
            f"\nInputs: {', '.join(ln['inputs'])}. lanes1 is sequential accumulation (trial 1); finalized at 8 lanes.\n"
        )

    # ---- Trial runs ----
    tp = d / "trials"
    if tp.exists():
        L.append("## 8. Pre-Finalization Trial Runs (2 models x 46 inputs)\n")
        for f in sorted(tp.glob("trial*-summary.json")):
            t = [r for r in json.loads(f.read_text()) if "error" not in r]
            L.append(
                f"- {f.name}: criterion (1) {sum(r['pass_c64_vs_pt64'] for r in t)}/{len(t)}, "
                f"criterion (2) {sum(r['pass_mixed'] for r in t)}/{len(t)}"
            )
        L.append("")
    (d / "summary.md").write_text("\n".join(L) + "\n")
    (d / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
