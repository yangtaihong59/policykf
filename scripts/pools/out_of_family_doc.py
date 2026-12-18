#!/usr/bin/env python3
# ruff: noqa: E501
"""Format OOF-B summary into Section 8 (Results) Markdown snippets: primary verdict table and per-condition tables."""

from __future__ import annotations

import sys

from policykf.paths import resource_path

HERE = resource_path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from native_home_common import read  # noqa: E402

OUT = resource_path(HERE.parents[1] / "outputs/evaluations/out_of_family_20260930")
NAMES = {
    "v10fix_fast": "Fast v10fix",
    "fast11": "Fast 1.1",
    "shared_fast11": "Shared Fast 1.1",
    "joint_fast": "Joint Fast",
    "kf_nominal": "Nominal KF",
    "iid_p3k3_L1": "i.i.d. p3k3 L1",
    "lib_deploy": "Family-agnostic lib (deploy)",
    "lib_ref": "Family-agnostic lib (ref)",
    "oracle_model": "oracle-model",
}


def nm(k):
    if k.startswith("huang_"):
        return k.replace("huang_", "").replace("_default", " (default)")
    return NAMES.get(k, k)


def f(x, d=2):
    return "—" if x is None else f"{x:+.{d}f}"


def main():
    s = read(OUT / "summary-B.json")["cells"]
    # native_home_common.write serializes non-finite values as strings; restore floats before display
    # so failed rows are retained and sorted/formatted cleanly without altering summary or verdicts.
    for v in s.values():
        for row in v["rows"].values():
            for key, value in row.items():
                if isinstance(value, str) and value in ("inf", "-inf", "nan"):
                    row[key] = float(value)
    L = [
        "| Cell | Preselected Huang et al. (OOF-A) | v10fix | Baseline | Family-agnostic deploy lib | v10fix-Huang per-traj MSE diff [95%] (Bonferroni) | Verdict | v10fix-Lib [95%] (Bonferroni) | Verdict |",
        "|---|---|---:|---:|---:|---|---|---|---|",
    ]
    cnt = {}
    for cell, v in s.items():
        R = v["rows"]
        bh = v["best_huang_preselected"]
        p1 = v["pairs"].get("v10fix_fast__vs__best_huang", {})
        p2 = v["pairs"].get("v10fix_fast__vs__lib_deploy", {})
        tag = "" if v["primary"] else " (combo extrap, reported separately)"

        def ci(p):
            if not p or p["ci95"][0] is None:
                return "undetermined"
            return (
                f"{f(p['mean_mse_diff'], 1)} [{f(p['ci95'][0], 1)}, {f(p['ci95'][1], 1)}]"
                f" ({f(p['bonferroni'][0], 1)}, {f(p['bonferroni'][1], 1)})"
            )

        L.append(
            f"| {cell}{tag} | {nm(bh)} | {R['v10fix_fast']['armse']:.2f} | "
            f"{R[bh]['armse']:.2f} | {R['lib_deploy']['armse']:.2f} | {ci(p1)} | "
            f"{v['verdict']['best_huang']} | {ci(p2)} | {v['verdict']['lib_deploy']} |"
        )
        if v["primary"]:
            for k, x in v["verdict"].items():
                cnt[(k, x)] = cnt.get((k, x), 0) + 1
    L.append("")
    L.append(
        "Primary verdict counts (20 OOF & boundary cells; 40 Bonferroni tests): "
        + "; ".join(
            f"{'vs best Huang et al.' if k == 'best_huang' else 'vs family-agnostic deploy lib'} {x}: {n}"
            for (k, x), n in sorted(cnt.items())
        )
        + "."
    )
    L.append("")
    for cell, v in s.items():
        L.append(f"#### {cell} ({v['condition']}, T={v['T']})")
        L.append("")
        L.append("| Method | ARMSE | Median | Mean | P95 | Div | NonFin | ANEES | CPU s/traj |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k, r in sorted(v["rows"].items(), key=lambda kv: kv[1]["armse"]):
            an = f"{r['anees']:.2f}" if r["anees"] is not None else "—"
            L.append(
                f"| {nm(k)} | {r['armse']:.3f} | {r['rmse_median']:.3f} | {r['rmse_mean']:.3f}"
                f" | {r['rmse_p95']:.3f} | {r['n_divergent']} | {r['n_nonfinite']} | {an} | "
                f"{r['cpu_seconds_per_traj']:.3f} |"
            )
        L.append("")
    (OUT / "results-B.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main()
