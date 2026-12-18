"""Null distribution for criterion (2) (C-independent): how many trajectories exceed the 3x rule under an alternate PyTorch FP32 rounding realization.

    python3 null_policykf.py --parity $POLICYKF_DATA/c-bench/parity_policykf

Method: re-run PT32 on each (model, input) with initial estimate perturbed to x0_hat + 2^-23 * sqrt(diag(P0))
(an FP32-scale perturbation that induces a different rounding trajectory at every subsequent step), yielding PT32p;
apply the same parity_policykf rule:
    q(PT32p, PT64) <= 3 * max(q(PT32, PT64), model median of q(PT32, PT64))
to count exceedances (taking q(PT32, PT64) and medians from parity_policykf/summary.json). This post-hoc
calibration defines the formal criterion (2) used by report_policykf.py from 2026-11-03 onward:
total Cmixed exceedances <= total PT32p exceedances.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import parity_policykf as PL  # noqa: E402

_ITEMS: dict = {}


def _init():
    import policykf_ref  # noqa: F401

    _ITEMS.update({it.name: it for it in PL.build_inputs(8, 2, 4)})


def work(job):
    import policykf_ref as R
    import torch

    model, name = job
    it = _ITEMS[name]
    ck = json.loads((PL.WEIGHTS / f"{model}.json").read_text())["checkpoint"]
    x0p = it.x0_hat + 2.0**-23 * np.sqrt(np.diag(it.P0))
    pt32p = R.run_official(replace(it, x0_hat=x0p), ck)
    pt64 = R.run_replica(it, ck, torch.float64)
    return dict(
        model=model,
        input=name,
        pt32p_vs_pt64=PL.compare(pt32p, pt64, np.sqrt(np.diag(it.R0)), it.truth()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity", required=True)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    par = Path(args.parity)
    summ = [r for r in json.loads((par / "summary.json").read_text()) if "error" not in r]
    jobs = [(r["model"], r["input"]) for r in summ]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as ex:
        res = list(ex.map(work, jobs, chunksize=4))
    by = {(r["model"], r["input"]): r for r in res}
    k = PL.CRITERIA["mixed_ratio"]
    out, n_fail = [], 0
    for r in summ:
        med = r["floor_median_pt32_error"]
        q = by[(r["model"], r["input"])]["pt32p_vs_pt64"]
        ratio = {m: q[m] / max(r["pt64_vs_pt32"][m], med[m], 1e-300) for m in PL.METRICS}
        ok = all(v <= k for v in ratio.values())
        n_fail += not ok
        out.append(
            dict(model=r["model"], input=r["input"], ratio=ratio, passes_rule2=ok, pt32p_vs_pt64=q)
        )
    (par / "null_pt32p.json").write_text(
        json.dumps(
            dict(
                perturbation="x0_hat + 2^-23 * sqrt(diag P0)",
                rule="parity_policykf CRITERIA mixed_ratio",
                n=len(out),
                n_exceed=n_fail,
                items=out,
            ),
            ensure_ascii=False,
            indent=1,
        )
    )
    print(f"PT32p under criterion (2) rule: {len(out) - n_fail}/{len(out)} within bound")


if __name__ == "__main__":
    main()
