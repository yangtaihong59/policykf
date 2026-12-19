#!/usr/bin/env python3
"""Temporally correlated noise fair confirmation experiment (temporal-noise-confirmation-contract.md).

    gen      Generate dev pool (256/cell) and confirmation pool (1000/cell); confirmation pool receives structural/hash checks only, then remains read-only
    plan     Write dev pool plan (reference ladder, cross-checks, deployable candidates, baselines)
    run      Dev pool filtering (process pool, CPUs 16-55 excluding 31)

Fast identities: see temporal_fast.py (frozen source, separate process); summary/representative selection: temporal_report.py;
B1 timing: temporal_timing.py.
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

# ruff: noqa: E402, E501
import argparse
import multiprocessing
import shutil
import stat
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

HERE = resource_path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from native_home_common import ROOT, read, save, sha, terms, write

from policykf_bench.baselines.bayes_ref import api, inputs, temporal

BASE = resource_path(ROOT / "outputs/evaluations/temporal_confirm_20260930")
DEV = BASE / "dev"
CONFIRM_ROOT = (
    BASE / "confirm_sealed"
)  # Confirmation pool directory (name retained from existing data)
CONFIRM_MANIFEST = (
    CONFIRM_ROOT / "confirm-manifest.json"
)  # Earlier generated data used legacy filename
N_DEV, N_CONF = 256, 1000
CHUNK = 32
ALLOWED = set(os.sched_getaffinity(0))
SOURCES = [
    ROOT / "src/policykf_bench/baselines/bayes_ref" / n
    for n in (
        "__init__.py",
        "inputs.py",
        "prior.py",
        "kernels.py",
        "kernels_gsm.py",
        "temporal.py",
        "api.py",
    )
] + [
    resource_path(__file__).resolve(),
    HERE / "native_home_common.py",
    ROOT / "src/policykf/datagen/noise.py",
    ROOT / "src/policykf/datagen/sim.py",
    ROOT / "src/policykf/datagen/model.py",
]


def cmd_gen() -> None:
    free = shutil.disk_usage(BASE.parent).free / 2**30
    if free < 10:
        raise SystemExit(f"Insufficient free disk space: {free:.1f} GB remaining")
    rows = {"dev": [], "confirm": []}
    for pool, n, root in (("dev", N_DEV, DEV / "data"), ("confirm", N_CONF, CONFIRM_ROOT)):
        root.mkdir(parents=True, exist_ok=True)
        for cond, T in temporal.cells():
            cid = temporal.cell_id(cond, T)
            p = root / f"{cid}.npz"
            if p.exists():
                raise SystemExit(f"{p} already exists; refusing to overwrite")
            d = temporal.generate(cond, T, pool, n)
            save(p, **d)
            # Structural check (no filtering)
            with np.load(resource_path(p)) as a:
                assert a["z"].shape == (n, T, 2) and a["x_true"].shape == (n, T, 4)
                assert a["x0_hat"].shape == (n, 4) and np.isfinite(a["z"]).all()
            rows[pool].append(
                dict(
                    cell=cid,
                    condition=cond,
                    T=T,
                    n=n,
                    path=str(p),
                    sha256=sha(p),
                    bytes=p.stat().st_size,
                )
            )
            print(pool, cid, flush=True)
    write(DEV / "data-manifest.json", dict(pool="dev", rows=rows["dev"]))
    man = dict(
        pool="confirm",
        read_only=True,
        rows=rows["confirm"],
        rule="Generation and structural/hash verification only; no filtering or plotting before contract freeze",
        seed_rule="SeedSequence([0x54454D50434F4E46, 0xC0, cond_idx, T, chunk_idx]), chunk size 64",
    )
    write(CONFIRM_MANIFEST, man)
    for r in rows["confirm"]:
        os.chmod(r["path"], stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    os.chmod(CONFIRM_MANIFEST, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print("confirmation pool manifest sha256", sha(CONFIRM_MANIFEST))


def configs(cond: str) -> list[dict]:
    fam = temporal.CONDITIONS[cond]["family"]
    K = {"F13": 4, "F6": 2, "F7": 1, "F12": 1, "F14": 4}[fam]
    c = [
        dict(id="kf_nominal", kind="kf_nominal", role="baseline"),
        dict(id="iid_p3k3_L1", kind="gpb_rprior", Kp=3, Kk=3, L=1, role="deploy-iid-mismatch"),
        dict(id="swrkf", kind="swrkf", role="author"),
    ]
    if K == 1:
        c.append(dict(id="rgen_exact", kind="t_gpb", level="rgen", L=0, role="ref-rgen"))
        c.append(
            dict(
                id="rprior_ref",
                kind="t_gpb",
                level="rprior",
                grid="ref",
                L=0,
                role="ref-rprior",
                ladder="grid",
            )
        )
        c.append(
            dict(
                id="rprior_fine",
                kind="t_gpb",
                level="rprior",
                grid="fine",
                L=0,
                role="ref-rprior",
                ladder="grid",
            )
        )
        c.append(
            dict(
                id="rprior_small",
                kind="t_gpb",
                level="rprior",
                grid="small",
                L=0,
                role="deploy-rprior",
            )
        )
        c.append(
            dict(
                id="rprior_ref_rbpf_N04096_s1",
                kind="t_rbpf",
                level="rprior",
                grid="ref",
                N=4096,
                s=1,
                role="xcheck-rprior",
            )
        )
        return c
    Lmax = 6 if K == 4 else 8
    for L in range(1, Lmax + 1):
        c.append(
            dict(
                id=f"rgen_L{L}",
                kind="t_gpb",
                level="rgen",
                L=L,
                role="ref-rgen" if L > 2 else "deploy-rgen",
                ladder="L",
            )
        )
    for N, s in ((1024, 1), (4096, 1), (16384, 1), (16384, 2)):
        c.append(
            dict(
                id=f"rgen_rbpf_N{N:05d}_s{s}",
                kind="t_rbpf",
                level="rgen",
                N=N,
                s=s,
                role="xcheck-rgen",
                ladder="N",
            )
        )
    Lp = (1, 2, 3, 4) if K == 4 else (1, 2, 3, 4, 6)
    for L in Lp:
        c.append(
            dict(
                id=f"rprior_ref_L{L}",
                kind="t_gpb",
                level="rprior",
                grid="ref",
                L=L,
                role="ref-rprior" if L > 2 else "deploy-rprior",
                ladder="L",
            )
        )
    c.append(
        dict(
            id="rprior_fine_L3",
            kind="t_gpb",
            level="rprior",
            grid="fine",
            L=3,
            role="ref-rprior",
            ladder="grid",
        )
    )
    for L in (1, 2):
        c.append(
            dict(
                id=f"rprior_small_L{L}",
                kind="t_gpb",
                level="rprior",
                grid="small",
                L=L,
                role="deploy-rprior",
            )
        )
    for N, s in ((4096, 1), (16384, 1)):
        c.append(
            dict(
                id=f"rprior_rbpf_N{N:05d}_s{s}",
                kind="t_rbpf",
                level="rprior",
                grid="ref",
                N=N,
                s=s,
                role="xcheck-rprior",
                ladder="N",
            )
        )
    return c


def cmd_plan() -> None:
    if (DEV / "plan.json").exists():
        raise SystemExit("plan.json already exists")
    man = read(DEV / "data-manifest.json")
    write(
        DEV / "plan.json",
        dict(
            stage="temporal_confirm_dev",
            cells={r["cell"]: r for r in man["rows"]},
            configs={c: configs(c) for c in temporal.CONDITIONS},
            chunk=CHUNK,
            sources={str(p): sha(p) for p in SOURCES},
            prune_rel=api.PRUNE_REL,
            allowed_cpus=sorted(ALLOWED),
            rule="Dev pool is used only for budget convergence, cross-checks, deployable representative selection, and timing; confirmation pool is never read",
        ),
    )
    print("plan written")


def seed_of(cell: str, s: int, i: int) -> int:
    return (s * 1_000_003 + sum(map(ord, cell)) * 10_007 + i) % (2**32)


def job(item: dict) -> dict:
    cell, cond, cfg, k = item["cell"], item["cond"], item["cfg"], item["chunk"]
    dest = DEV / "results" / cell / cfg["id"] / f"c{k:02d}.npz"
    mp = dest.with_suffix(".json")
    ps = sha(DEV / "plan.json")
    if mp.exists():
        m = read(mp)
        if m["plan_sha256"] == ps and sha(dest) == m["sha256"]:
            return m
    rec = read(DEV / "plan.json")["cells"][cell]
    if sha(rec["path"]) != rec["sha256"]:
        raise ValueError(rec["path"])
    ids = list(range(k * CHUNK, min((k + 1) * CHUNK, N_DEV)))
    allin = inputs.load_evalset_inputs(rec["path"], N_DEV)
    xs, Ps, secs = [], [], []
    if cfg["kind"] == "swrkf":
        from policykf.datagen.model import trackset
        from policykf_bench.baselines.swrkf import swrkf_run

        z = np.stack([allin[i].z for i in ids])
        x0 = np.stack([allin[i].x0_hat for i in ids])
        t0 = time.perf_counter()
        r = swrkf_run(trackset(), z, x0)
        el = time.perf_counter() - t0
        xs, Ps = list(r.x), list(r.P)
        secs = [el / len(ids)] * len(ids)
    else:
        for i in ids:
            inp = allin[i]
            if cfg["kind"].startswith("t_"):
                x, P, info = api.run_temporal(
                    cond, inp, cfg, seed=seed_of(cell, cfg.get("s", 0), i)
                )
            else:
                x, P, info = api.run("GENERIC", inp, cfg)
            xs.append(x)
            Ps.append(P)
            secs.append(info["seconds"])
    truth = inputs.load_evalset_truth(rec["path"], N_DEV)[
        ids
    ]  # Read ground truth only after filtering finishes
    d = terms(np.stack(xs), np.stack(Ps), truth)
    save(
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
        sha256=sha(dest),
        plan_sha256=ps,
        pid=os.getpid(),
        seconds=float(sum(secs)),
    )
    write(mp, m)
    return m


def cmd_run(workers: int, pattern: str | None) -> None:
    import re

    if not 2 <= workers <= 24:
        raise SystemExit("workers must be in 2..24")
    plan = read(DEV / "plan.json")
    for p, h in plan["sources"].items():
        if sha(p) != h:
            raise SystemExit(f"Source file changed: {p}")
    items = []
    for cell, rec in plan["cells"].items():
        for cfg in plan["configs"][rec["condition"]]:
            if pattern and not re.search(pattern, f"{cell}/{cfg['id']}"):
                continue
            for k in range(N_DEV // CHUNK):
                items.append(dict(cell=cell, cond=rec["condition"], cfg=cfg, chunk=k, T=rec["T"]))

    def w(it):
        c = it["cfg"]
        K = 4 if "C1" in it["cond"] or "C3b" in it["cond"] else 2
        base = K ** c.get("L", 0) * K
        if c.get("level") == "rprior":
            base *= {"ref": 150, "fine": 600, "small": 20}[c.get("grid", "ref")]
        base = max(base, c.get("N", 1) * K)
        return -it["T"] * base

    items.sort(key=w)
    state = DEV / f"state-run{('-' + pattern.replace('/', '_')) if pattern else ''}.json"
    start = time.monotonic()
    done, fails, pids = 0, [], set()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pend = {pool.submit(job, it): it for it in items}
        while pend:
            ready, _ = wait(pend, timeout=30, return_when=FIRST_COMPLETED)
            for f in ready:
                it = pend.pop(f)
                try:
                    pids.add(f.result()["pid"])
                except Exception as e:
                    fails.append(
                        dict(
                            cell=it["cell"],
                            config=it["cfg"]["id"],
                            chunk=it["chunk"],
                            error=repr(e),
                        )
                    )
                done += 1
            write(
                state,
                dict(
                    status="running",
                    done=done,
                    total=len(items),
                    workers=workers,
                    pids=len(pids),
                    seconds=time.monotonic() - start,
                    failures=fails,
                ),
            )
            if ready:
                print(
                    f"[{time.strftime('%H:%M:%S')}] {done}/{len(items)} failed={len(fails)}",
                    flush=True,
                )
    write(
        state,
        dict(
            status="complete" if not fails else "failed",
            done=done,
            total=len(items),
            workers=workers,
            pids=len(pids),
            seconds=time.monotonic() - start,
            failures=fails,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["gen", "plan", "run"])
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--pattern")
    a = ap.parse_args()
    {"gen": cmd_gen, "plan": cmd_plan}.get(a.action, lambda: None)()
    if a.action == "run":
        cmd_run(a.workers, a.pattern)
