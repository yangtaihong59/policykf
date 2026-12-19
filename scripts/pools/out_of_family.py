#!/usr/bin/env python3
"""Out-of-family noise zero-shot evaluation (out-of-family-contract.md).

    gen                Generate OOF-A (256/cell) and OOF-B (1000/cell), recording SHA-256
    run POOL W         Python/numba methods (nominal KF, i.i.d. p3k3 L1, family-agnostic library, oracle-model)
    fast POOL          Frozen 4 Fast identities (CPU eager, single process; same entry as temporal_fast)

Artifacts use a compact layout: per-step position squared error (float32, for stats() ARMSE/P95/divergence),
finite/PD flags, per-trajectory mean NEES (ANEES matches full-step mean), per-trajectory velocity MSE, and timing.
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
import fcntl
import json
import multiprocessing
import shutil
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

HERE = resource_path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from native_home_common import ROOT, read, save, sha, terms, write

OUT = resource_path(ROOT / "outputs/evaluations/out_of_family_20260930")
N = {"A": 256, "B": 1000}
ALLOWED = set(os.sched_getaffinity(0))
LIB_FROZEN = resource_path(
    ROOT / "outputs/evaluations/temporal_confirm_20260930/dev/library-frozen.json"
)


PY_METHODS = [
    dict(id="kf_nominal", kind="kf_nominal"),
    dict(id="iid_p3k3_L1", kind="gpb_rprior", Kp=3, Kk=3, L=1),
    dict(id="oracle_model", kind="oracle"),
]


def lib_methods() -> list[dict]:
    fz = read(LIB_FROZEN)
    return [dict(fz["deploy"], id="lib_deploy"), dict(fz["ref"], id="lib_ref")]


def cmd_gen() -> None:
    from policykf_bench.baselines.bayes_ref import oof

    if shutil.disk_usage(OUT).free / 2**30 < 10:
        raise SystemExit("Insufficient disk space")
    freeze = read(OUT / "contract-freeze.json")
    rows = []
    for pool in ("A", "B"):
        root = OUT / f"data_{pool}"
        root.mkdir(parents=True, exist_ok=True)
        for cond, T in oof.cells():
            cid = oof.cell_id(cond, T)
            p = root / f"{cid}.npz"
            if p.exists():
                raise SystemExit(f"{p} already exists")
            d = oof.generate(cond, T, pool, N[pool])
            save(p, **d)
            rows.append(
                dict(
                    pool=pool, cell=cid, condition=cond, T=T, n=N[pool], path=str(p), sha256=sha(p)
                )
            )
            print(pool, cid, flush=True)
    write(
        OUT / "data-manifest.json",
        dict(
            rows=rows,
            contract_freeze=freeze,
            seed_rule="SeedSequence([0x4F4F464556414C30, pool(A=0xA1,B=0xB1), cond_idx, T, chunk])",
        ),
    )


def compact(x, P, truth, secs) -> dict:
    d = terms(x, P, truth)
    m = d["maha"]
    maha_traj = np.where(
        np.isfinite(m).all(1), np.nanmean(np.where(np.isfinite(m), m, 0), 1), np.nan
    )
    return dict(
        err2_pos=d["err2_pos"].astype(np.float32),
        finite=d["finite"],
        pd=d["pd"],
        maha_traj=maha_traj,
        mse_vel=np.nanmean(d["err2_vel"], 1),
        seconds=np.asarray(secs, dtype=float),
    )


def _manifest(pool):
    return {r["cell"]: r for r in read(OUT / "data-manifest.json")["rows"] if r["pool"] == pool}


def py_job(item: dict) -> dict:
    pool, cell, cfg, k = item["pool"], item["cell"], item["cfg"], item["chunk"]
    dest = OUT / f"results_{pool}" / cell / cfg["id"] / f"c{k:02d}.npz"
    done = _done(dest)
    if done is not None:
        return done
    fd = _claim(OUT / "locks" / pool / cell / cfg["id"] / f"c{k:02d}.lock")
    if fd is None:
        return dict(skipped="locked-by-other-runner")
    try:
        done = _done(dest)
        return done if done is not None else _py_job_locked(item, dest)
    finally:
        os.close(fd)


def _py_job_locked(item: dict, dest) -> dict:
    from policykf_bench.baselines.bayes_ref import api, inputs, oof

    pool, cell, cfg, k, ch = item["pool"], item["cell"], item["cfg"], item["chunk"], item["size"]
    rec = _manifest(pool)[cell]
    if sha(rec["path"]) != rec["sha256"]:
        raise ValueError(rec["path"])
    n = N[pool]
    ids = list(range(k * ch, min((k + 1) * ch, n)))
    allin = inputs.load_evalset_inputs(rec["path"], n)
    xs, Ps, secs = [], [], []
    for i in ids:
        t0 = time.perf_counter()
        if cfg["kind"] == "t_lib":
            x, P, _ = api.run_library(allin[i], cfg)
        elif cfg["kind"] == "oracle":
            r = oof.oracle_run(rec["condition"], allin[i])
            if r is None:
                return dict(skipped=True)
            x, P = r
        else:
            x, P, _ = api.run("GENERIC", allin[i], cfg)
        secs.append(time.perf_counter() - t0)
        xs.append(x)
        Ps.append(P)
    truth = inputs.load_evalset_truth(rec["path"], n)[ids]
    save(dest, **compact(np.stack(xs), np.stack(Ps), truth, secs))
    m = dict(
        pool=pool, cell=cell, config=cfg["id"], chunk=k, ids=ids, sha256=sha(dest), pid=os.getpid()
    )
    write(dest.with_suffix(".json"), m)
    return m


def _done(dest):
    if dest.with_suffix(".json").exists():
        m = read(dest.with_suffix(".json"))
        if sha(dest) == m["sha256"]:
            return m
    return None


def _claim(lock):
    """Acquire a non-blocking exclusive flock per chunk. Kernel auto-releases on exit/kill, preventing stale locks."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    os.ftruncate(fd, 0)
    os.write(fd, json.dumps(dict(pid=os.getpid(), ppid=os.getppid(), t=time.time())).encode())
    return fd


def _pool_run(fn, items, workers, state):
    done, fails, t0 = 0, [], time.monotonic()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pend = {pool.submit(fn, it): it for it in items}
        while pend:
            ready, _ = wait(pend, timeout=30, return_when=FIRST_COMPLETED)
            for f in ready:
                it = pend.pop(f)
                try:
                    f.result()
                except Exception as e:
                    fails.append(
                        dict(
                            cell=it["cell"],
                            item=str(it.get("cfg", it.get("meth"))["id"]),
                            chunk=it["chunk"],
                            error=repr(e),
                        )
                    )
                done += 1
            write(
                state,
                dict(
                    done=done,
                    total=len(items),
                    workers=workers,
                    seconds=time.monotonic() - t0,
                    failures=fails,
                ),
            )
            if ready:
                print(
                    f"[{time.strftime('%H:%M:%S')}] {state.stem} {done}/{len(items)} failed={len(fails)}",
                    flush=True,
                )


def cmd_run(pool: str, workers: int, order: str = "heavy", only: str = "") -> None:
    if not 2 <= workers <= 31:
        raise SystemExit("workers must be in 2..31")
    methods = PY_METHODS + lib_methods()
    if only:
        methods = [m for m in methods if m["id"] in only.split(",")]
    write(
        OUT / f"plan-python-{pool}.json",
        dict(
            methods=methods, library_frozen=str(LIB_FROZEN), library_frozen_sha256=sha(LIB_FROZEN)
        ),
    )
    ch = 32 if pool == "A" else 40
    items = [
        dict(pool=pool, cell=c, cfg=m, chunk=k, size=ch, T=r["T"])
        for c, r in _manifest(pool).items()
        for m in methods
        for k in range((N[pool] + ch - 1) // ch)
    ]
    items.sort(
        key=lambda it: (
            -it["T"]
            * (50 if it["cfg"]["id"] == "lib_ref" else 5 if it["cfg"]["kind"] == "t_lib" else 1)
        ),
        reverse=(order == "light"),
    )
    tag = ("" if order == "heavy" else "-light") + (f"-{only.replace(',', '+')}" if only else "")
    state = OUT / f"state-python-{pool}{tag}.json"
    _pool_run(py_job, items, workers, state)
    # Sweep remaining chunks skipped due to another runner's lock; exclude oracle on O3/O5/O6 which produce no output
    while rest := [
        it
        for it in items
        if _done(OUT / f"results_{pool}" / it["cell"] / it["cfg"]["id"] / f"c{it['chunk']:02d}.npz")
        is None
        and not (it["cfg"]["kind"] == "oracle" and oof_oracle_none(it["cell"], pool))
    ]:
        print(f"[{time.strftime('%H:%M:%S')}] Sweep: {len(rest)} incomplete chunk(s)", flush=True)
        time.sleep(60)
        _pool_run(py_job, rest, max(2, min(workers, len(rest))), state)


def oof_oracle_none(cell: str, pool: str) -> bool:
    return _manifest(pool)[cell]["condition"].split("_")[0][:2] in ("O3", "O5", "O6")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "gen":
        cmd_gen()
    elif a[0] == "run":
        cmd_run(a[1], int(a[2]), a[3] if len(a) > 3 else "heavy", a[4] if len(a) > 4 else "")
