#!/usr/bin/env python3
"""Family-agnostic multi-model library: design, convergence checks, and timing on the 20 temporal dev cells.

Usage:
    python scripts/pools/temporal_library.py run 20
    python scripts/pools/temporal_library.py time

The library does not take condition names; all cells share one library with priors from the training mix.
"""

from __future__ import annotations

import os

from policykf.paths import resource_path

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"

# ruff: noqa: E402
import sys
import time

import numpy as np

sys.path.insert(0, str(resource_path(__file__).resolve().parent))
import temporal_confirm as TC

LIB_CONFIGS = [
    dict(
        id=f"lib_{lv}_L{L}",
        kind="t_lib",
        level=lv,
        L=L,
        role="library-deploy" if lv == "deploy" else "library-ref",
    )
    for lv, Ls in (("deploy", (1, 2)), ("ref", (1, 2, 3)))
    for L in Ls
]


def job(item: dict) -> dict:
    from policykf_bench.baselines.bayes_ref import api, inputs

    cell, cfg, k = item["cell"], item["cfg"], item["chunk"]
    dest = TC.DEV / "results" / cell / cfg["id"] / f"c{k:02d}.npz"
    mp = dest.with_suffix(".json")
    ps = TC.sha(TC.DEV / "plan.json")
    if mp.exists():
        m = TC.read(mp)
        if TC.sha(dest) == m["sha256"]:
            return m
    rec = TC.read(TC.DEV / "plan.json")["cells"][cell]
    if TC.sha(rec["path"]) != rec["sha256"]:
        raise ValueError(rec["path"])
    ids = list(range(k * TC.CHUNK, min((k + 1) * TC.CHUNK, TC.N_DEV)))
    allin = inputs.load_evalset_inputs(rec["path"], TC.N_DEV)
    xs, Ps, secs = [], [], []
    for i in ids:
        x, P, info = api.run_library(allin[i], cfg)
        xs.append(x)
        Ps.append(P)
        secs.append(info["seconds"])
    truth = inputs.load_evalset_truth(rec["path"], TC.N_DEV)[ids]
    d = TC.terms(np.stack(xs), np.stack(Ps), truth)
    TC.save(
        dest,
        err2_pos=d["err2_pos"].astype(np.float32),
        err2_vel=d["err2_vel"].astype(np.float32),
        maha=d["maha"].astype(np.float32),
        finite=d["finite"],
        pd=d["pd"],
        seconds=np.array(secs),
    )
    m = dict(
        cell=cell,
        config=cfg["id"],
        chunk=k,
        ids=ids,
        sha256=TC.sha(dest),
        plan_sha256=ps,
        pid=os.getpid(),
        seconds=float(sum(secs)),
    )
    TC.write(mp, m)
    return m


def run(workers: int) -> None:
    import multiprocessing
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    if not set(os.sched_getaffinity(0)) <= TC.ALLOWED or not 2 <= workers <= 24:
        raise SystemExit("CPUs must be in allowed set (16-55 excl. 31) and workers in 2..24")
    plan = TC.read(TC.DEV / "plan.json")
    TC.write(
        TC.DEV / "plan-library.json",
        dict(
            configs=LIB_CONFIGS,
            sources={str(p): TC.sha(p) for p in TC.SOURCES},
            design="Family-agnostic library: i.i.d.(F9/F1/F2/F10) + F13 + F7/F12 + F14 + F6 (augmented sub-bank), "
            "family prior = training mixture weights; "
            "4-D and 6-D sub-banks each run GPB-L and combine via cumulative step marginal likelihood",
        ),
    )
    items = [
        dict(cell=c, cfg=cfg, chunk=k, T=r["T"])
        for c, r in plan["cells"].items()
        for cfg in LIB_CONFIGS
        for k in range(TC.N_DEV // TC.CHUNK)
    ]
    items.sort(
        key=lambda it: -it["T"] * 4 ** it["cfg"]["L"] * (6 if it["cfg"]["level"] == "ref" else 1)
    )
    done, fails, t0 = 0, [], time.monotonic()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pend = {pool.submit(job, it): it for it in items}
        while pend:
            ready, _ = wait(pend, timeout=30, return_when=FIRST_COMPLETED)
            for f in ready:
                it = pend.pop(f)
                try:
                    f.result()
                except Exception as e:
                    fails.append(dict(cell=it["cell"], config=it["cfg"]["id"], error=repr(e)))
                done += 1
            TC.write(
                TC.DEV / "state-library.json",
                dict(done=done, total=len(items), seconds=time.monotonic() - t0, failures=fails),
            )
            if ready:
                print(
                    f"[{time.strftime('%H:%M:%S')}] library {done}/{len(items)} failed="
                    f"{len(fails)}",
                    flush=True,
                )


def time_b1() -> None:
    from policykf_bench.baselines.bayes_ref import api, inputs

    aff = sorted(os.sched_getaffinity(0))
    if len(aff) != 1 or aff[0] == 31 or not 16 <= aff[0] <= 55:
        raise SystemExit("Requires a single CPU core in 16..55 excluding 31")
    plan = TC.read(TC.DEV / "plan.json")
    rows = []
    for cell, rec in plan["cells"].items():
        inp = inputs.load_evalset_inputs(rec["path"], 1)[0]
        for cfg in LIB_CONFIGS:
            if cfg["level"] != "deploy" and cfg["L"] > 1:
                continue
            d = []
            for _ in range(9):
                t = time.perf_counter()
                api.run_library(inp, cfg)
                d.append(time.perf_counter() - t)
            rows.append(
                dict(
                    cell=cell,
                    method=cfg["id"],
                    median=float(np.median(d[2:])),
                    timed=d[2:],
                    warmup=d[:2],
                )
            )
            print(cell, cfg["id"], round(rows[-1]["median"], 4), flush=True)
    TC.write(
        TC.DEV / "timing" / "library.json",
        dict(rows=rows, cpu=aff, protocol="Single-thread single-trajectory, 2 warmup + 7 timed"),
    )


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]))
    else:
        time_b1()
