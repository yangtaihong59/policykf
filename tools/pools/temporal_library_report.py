#!/usr/bin/env python3
"""Family-agnostic library: dev-pool convergence, B1 timing, cost of unknown family, and config freeze (library-frozen.json).

Freeze rules (Section 11 of temporal confirmation contract):
    Reference version: ref grid, smallest L such that relative ARMSE change L -> L+1 is < 0.5% across all 20 cells;
    Deployable version: deploy grid, candidate L in {1, 2}, requiring B1 median runtime <= Fast v10fix on all 20 cells;
        among eligible candidates, select the one with the lowest geometric-mean ARMSE across the 20 cells (one unified config, not per-cell).
"""

from __future__ import annotations

import sys

import numpy as np

from policykf.paths import resource_path

HERE = resource_path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
sys.path.insert(0, str(HERE))
import temporal_report as R  # noqa: E402
from native_home_common import read, sha, stats, write  # noqa: E402


def main():
    plan = read(R.DEV / "plan.json")
    summ = read(R.DEV / "summary.json")["cells"]
    tim = {
        (r["cell"], r["method"]): r["median"]
        for f in ("library.json", "fast.json")
        for r in read(R.DEV / "timing" / f)["rows"]
    }
    rng = np.random.default_rng(R.SEED)
    idx = rng.integers(0, 256, size=(R.NBOOT, 256))
    A, out = {}, {}
    for cell in plan["cells"]:
        rows = {}
        for mid in ("lib_deploy_L1", "lib_deploy_L2", "lib_ref_L1", "lib_ref_L2", "lib_ref_L3"):
            d = R.load(cell, mid)
            rows[mid] = dict(stats({k: d[k] for k in R.KEYS}), b1=tim.get((cell, mid)))
        A[cell] = rows
    # Reference version L
    ref_L = None
    for L in (1, 2):
        ch = [
            abs(A[c][f"lib_ref_L{L}"]["armse"] - A[c][f"lib_ref_L{L + 1}"]["armse"])
            / A[c][f"lib_ref_L{L + 1}"]["armse"]
            for c in A
        ]
        if max(ch) < 0.005:
            ref_L = L
            break
    ref_L = ref_L or 3
    # Deployable version
    elig = []
    for L in (1, 2):
        ok = all(
            A[c][f"lib_deploy_L{L}"]["b1"] is not None
            and A[c][f"lib_deploy_L{L}"]["b1"] <= tim[(c, "v10fix_fast")]
            for c in A
        )
        if ok:
            gm = float(np.exp(np.mean([np.log(A[c][f"lib_deploy_L{L}"]["armse"]) for c in A])))
            elig.append((gm, L))
    dep_L = min(elig)[1] if elig else None
    for cell, rows in A.items():
        s = summ[cell]
        rep = s["representative_prior"]
        known = s["rows"][rep]["armse"]
        v10 = s["rows"]["v10fix_fast"]["armse"]
        dm = R.traj_mse(R.load(cell, f"lib_deploy_L{dep_L}")) if dep_L else None
        pairs = {}
        if dm is not None:
            for name, other in (
                ("lib_minus_known_rep", R.traj_mse(R.load(cell, rep))),
                ("v10fix_minus_lib", None),
            ):
                if name == "v10fix_minus_lib":
                    dff = R.traj_mse(R.load(cell, "v10fix_fast")) - dm
                else:
                    dff = dm - other
                pairs[name] = dict(
                    mean=float(dff.mean()) if np.isfinite(dff).all() else None,
                    ci95=R.boot_ci(dff, idx),
                )
        out[cell] = dict(
            rows=rows,
            known_family_representative=rep,
            known_rep_armse=known,
            v10fix_armse=v10,
            fast_b1=tim[(cell, "v10fix_fast")],
            cost_of_unknown_family_rel=(rows[f"lib_deploy_L{dep_L}"]["armse"] / known - 1)
            if dep_L
            else None,
            pairs=pairs,
        )
        print(
            cell,
            {k: round(v["armse"], 3) for k, v in rows.items()},
            "known",
            round(known, 3),
            "v10",
            round(v10, 3),
            flush=True,
        )
    frozen = dict(
        deploy=dict(kind="t_lib", level="deploy", L=dep_L),
        ref=dict(kind="t_lib", level="ref", L=ref_L),
        rule=__doc__,
        grids="See policykf_bench.baselines.bayes_ref.temporal.LIB_GRIDS",
        sources={
            p: sha(p)
            for p in (
                str(SRC / "policykf_bench/baselines/bayes_ref/temporal.py"),
                str(SRC / "policykf_bench/baselines/bayes_ref/kernels_gsm.py"),
                str(SRC / "policykf_bench/baselines/bayes_ref/api.py"),
            )
        },
        frozen_before_oof_results=True,
    )
    write(R.DEV / "library-summary.json", dict(cells=out, frozen=frozen))
    write(R.DEV / "library-frozen.json", frozen)
    print("frozen", frozen["deploy"], frozen["ref"], sha(R.DEV / "library-frozen.json"))


if __name__ == "__main__":
    main()
