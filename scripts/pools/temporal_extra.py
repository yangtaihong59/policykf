#!/usr/bin/env python3
"""Supplementary budget tiers for the temporally correlated noise dev pool (added per convergence criteria after round 1; dev pool only).

Reasons for round-1 non-convergence and corresponding additions:
    * R-prior parameter grid: ref vs fine differed >= 0.5% (C1a, C1b T1000, C3a, C3b, C3c) -> add xfine grid;
    * R-prior RBPF not yet stabilized (C1a T200, C1d, C3b T1000) -> add N=65536;
    * C1d (two-sided d=5, kappa=1000) GPB ladder still decreasing at L=6 -> add L=7,8 for R-gen and L=5,6 for R-prior.
Reuses temporal_confirm.job (same plan.json fingerprint and artifact format). temporal.py only adds the "xfine" grid key;
before launching, re-verifies one completed chunk bit-for-bit to confirm existing configs are unchanged.
"""

from __future__ import annotations

import os
import sys

from policykf.paths import resource_path

sys.path.insert(0, str(resource_path(__file__).resolve().parent))
import temporal_confirm as TC  # noqa: E402


def extra() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for cond in TC.temporal.CONDITIONS:
        fam = TC.temporal.CONDITIONS[cond]["family"]
        c = []
        if fam == "F13":
            for g in ("fine", "xfine"):
                c.append(
                    dict(
                        id=f"rprior_{g}_L2",
                        kind="t_gpb",
                        level="rprior",
                        grid=g,
                        L=2,
                        role="ref-rprior",
                        ladder="grid",
                    )
                )
        if cond == "C1d_both_d5_k1000":
            for L in (7, 8):
                c.append(
                    dict(
                        id=f"rgen_L{L}",
                        kind="t_gpb",
                        level="rgen",
                        L=L,
                        role="ref-rgen",
                        ladder="L",
                    )
                )
            for L in (5, 6):
                c.append(
                    dict(
                        id=f"rprior_ref_L{L}",
                        kind="t_gpb",
                        level="rprior",
                        grid="ref",
                        L=L,
                        role="ref-rprior",
                        ladder="L",
                    )
                )
        if cond in ("C1a_meas_d20_k1000", "C1d_both_d5_k1000", "C3b_async_step"):
            c.append(
                dict(
                    id="rprior_rbpf_N65536_s1",
                    kind="t_rbpf",
                    level="rprior",
                    grid="ref",
                    N=65536,
                    s=1,
                    role="xcheck-rprior",
                    ladder="N",
                )
            )
        if fam in ("F7", "F12"):
            c.append(
                dict(
                    id="rprior_xfine",
                    kind="t_gpb",
                    level="rprior",
                    grid="xfine",
                    L=0,
                    role="ref-rprior",
                    ladder="grid",
                )
            )
        if fam == "F14":
            for g in ("fine", "xfine"):
                c.append(
                    dict(
                        id=f"rprior_{g}_L1",
                        kind="t_gpb",
                        level="rprior",
                        grid=g,
                        L=1,
                        role="ref-rprior",
                        ladder="grid",
                    )
                )
        if c:
            out[cond] = c
    return out


def extra_tiny() -> dict[str, list[dict]]:
    """C3b R-prior small-grid L1 single-core time slightly exceeds Fast (0.10 vs 0.092 s; 0.50 vs 0.46 s);
    add a smaller deployable candidate using 1 log-GL node per level (geometric midpoint sqrt(2*32)=8), weighted by training prior."""
    c = [
        dict(
            id=f"rprior_tiny_L{L}",
            kind="t_gpb",
            level="rprior",
            grid="tiny",
            L=L,
            role="deploy-rprior",
        )
        for L in (1, 2)
    ]
    return {"C3b_async_step": c}


def extra_xxfine() -> dict[str, list[dict]]:
    """Cosine families (C3a, C3c) still differ by 0.4-0.53% between fine and xfine: add (17, 9) grid (46818 KFs total)."""
    c = [
        dict(
            id="rprior_xxfine",
            kind="t_gpb",
            level="rprior",
            grid="xxfine",
            L=0,
            role="ref-rprior",
            ladder="grid",
        )
    ]
    return {"C3a_cos": c, "C3c_wide_cos": c}


def verify_unchanged() -> None:
    """Recompute one completed chunk (C1a T200 rprior_ref_L2 chunk 0); must match stored result bit-for-bit."""
    import numpy as np

    from policykf_bench.baselines.bayes_ref import api, inputs

    cell, cond = "C1a_meas_d20_k1000_T200", "C1a_meas_d20_k1000"
    rec = TC.read(TC.DEV / "plan.json")["cells"][cell]
    ins = inputs.load_evalset_inputs(rec["path"], TC.N_DEV)[: TC.CHUNK]
    cfg = next(
        c for c in TC.read(TC.DEV / "plan.json")["configs"][cond] if c["id"] == "rprior_ref_L2"
    )
    xs, Ps = zip(*[api.run_temporal(cond, i, cfg)[:2] for i in ins], strict=True)
    truth = inputs.load_evalset_truth(rec["path"], TC.N_DEV)[: TC.CHUNK]
    d = TC.terms(np.stack(xs), np.stack(Ps), truth)
    with np.load(resource_path(TC.DEV / "results" / cell / "rprior_ref_L2" / "c00.npz")) as a:
        if not np.array_equal(a["err2_pos"], d["err2_pos"].astype(np.float32)):
            raise SystemExit("Existing config output changed; aborting")
    print("verify_unchanged: bitwise match")


def main(workers: int, which: str = "extra") -> None:
    import multiprocessing
    import time
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    if not set(os.sched_getaffinity(0)) <= TC.ALLOWED or not 2 <= workers <= 24:
        raise SystemExit("CPUs must be in allowed set (16-55 excl. 31) and workers in 2..24")
    verify_unchanged()
    plan = TC.read(TC.DEV / "plan.json")
    ex = {"extra": extra, "tiny": extra_tiny, "xxfine": extra_xxfine}[which]()
    TC.write(
        TC.DEV / f"plan-{which}.json",
        dict(
            configs=ex,
            reason={"extra": __doc__, "tiny": extra_tiny.__doc__, "xxfine": extra_xxfine.__doc__}[
                which
            ],
            sources={str(p): TC.sha(p) for p in TC.SOURCES},
        ),
    )
    items = []
    for cell, rec in plan["cells"].items():
        for cfg in ex.get(rec["condition"], []):
            for k in range(TC.N_DEV // TC.CHUNK):
                items.append(dict(cell=cell, cond=rec["condition"], cfg=cfg, chunk=k, T=rec["T"]))
    items.sort(
        key=lambda it: (
            -it["T"]
            * (
                it["cfg"].get("N", 1)
                + 4 ** it["cfg"].get("L", 0) * (100 if it["cfg"].get("level") == "rprior" else 1)
            )
        )
    )
    start, done, fails = time.monotonic(), 0, []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pend = {pool.submit(TC.job, it): it for it in items}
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
                TC.DEV / f"state-{which}.json",
                dict(done=done, total=len(items), seconds=time.monotonic() - start, failures=fails),
            )
            if ready:
                print(
                    f"[{time.strftime('%H:%M:%S')}] extra {done}/{len(items)} failed={len(fails)}",
                    flush=True,
                )


if __name__ == "__main__":
    main(
        int(sys.argv[1]) if len(sys.argv) > 1 else 22, sys.argv[2] if len(sys.argv) > 2 else "extra"
    )
