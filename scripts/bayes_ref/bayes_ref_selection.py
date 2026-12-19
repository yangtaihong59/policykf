#!/usr/bin/env python3
"""High-precision Bayesian reference: selection1000 formal evaluation (A) and breadth diagnostic (C).

Usage:
    python scripts/bayes_ref/bayes_ref_selection.py plan
    python scripts/bayes_ref/bayes_ref_selection.py run --group sel --workers 16
    python scripts/bayes_ref/bayes_ref_selection.py run --group breadth --workers 8
    python scripts/bayes_ref/bayes_ref_selection.py compare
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
import argparse
import multiprocessing
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

HERE = resource_path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from native_home_common import ROOT, read, save, sha, terms, write

from policykf_bench.baselines.bayes_ref import api, homes, inputs

BASE = resource_path(ROOT / "outputs/evaluations/bayes_reference_20260929")
SEL = BASE / "selection"
BRD = BASE / "breadth_diag"
DEV = BASE / "dev"
ALLOWED_CPUS = set(os.sched_getaffinity(0))
IID = ["YH10", "YH22", "YH16", "YH09", "YH21"]
SEL_HOMES = IID + ["YH12", "YH13", "YH07"]
CHUNK = {"sel": 40, "breadth": 32}
SOURCES = [
    ROOT / "src/policykf_bench/baselines/bayes_ref" / n
    for n in ("__init__.py", "inputs.py", "homes.py", "prior.py", "skew.py", "kernels.py", "api.py")
] + [resource_path(__file__).resolve(), HERE.parent / "pools/native_home_common.py"]

# Historical dev data (all used during PolicyKF design iterations); primarily T=200, with T=1000 added for persistent contamination L20 kappa1000.
EVAL = resource_path(ROOT / "outputs/eval")
SERIES = resource_path("$POLICYKF_DATA/bayes_ref/evaluation_data")
BREADTH = {
    "F9_clean": EVAL / "F9_T200.npz",
    "F1_meas_iid": EVAL / "F1_T200.npz",
    "F2_proc_iid": EVAL / "F2_T200.npz",
    "F3_per_channel": EVAL / "F3_T200.npz",
    "F4_segmented": EVAL / "F4_T200.npz",
    "F5_bias": EVAL / "F5_T200.npz",
    "F6_colored": EVAL / "F6_T200.npz",
    "F7_cos_scale": EVAL / "F7_T200.npz",
    "F8_skew": EVAL / "F8_T200.npz",
    "F11_rate_switch": EVAL / "F11_T200.npz",
    "H1_dense_heavy": EVAL / "H1_T200.npz",
    "H2_strong_colored": EVAL / "H2_T200.npz",
    "H3_triangle_bias": EVAL / "H3_T200.npz",
    "H4_dense_segment": EVAL / "H4_T200.npz",
    "O_MARKOV_20_1000": SERIES / "confirm_O_MARKOV_20_1000_T200.npz",
    "O_MARKOV_20_1000_T1000": SERIES / "confirm_O_MARKOV_20_1000_T1000.npz",
    "O_MARKOV_5_100": SERIES / "confirm_O_MARKOV_5_100_T200.npz",
    "O_GM_1000": SERIES / "confirm_O_GM_1000_T200.npz",
    "O_LAPLACE_100": SERIES / "confirm_O_LAPLACE_100_T200.npz",
    "O_ASYNC_STEP_16": SERIES / "confirm_O_ASYNC_STEP_16_T200.npz",
    "O_PROC_AR_09": SERIES / "confirm_O_PROC_AR_09_T200.npz",
    "O_MEAS_NEGCORR_09": SERIES / "confirm_O_MEAS_NEGCORR_09_T200.npz",
}
N_BREADTH = 256


def sel_configs() -> dict[str, list[dict]]:
    out = {}
    for h in SEL_HOMES:
        c = [
            dict(id="kf_nominal", kind="kf_nominal", role="baseline"),
            dict(id="kf_mixcov", kind="kf_mixcov", role="R-gen-linear"),
        ]
        if h == "YH07":
            c.append(dict(id="ref_rgen_G08_L2", kind="gpb_rgen", G=8, L=2, role="reference-R-gen"))
            c.append(dict(id="dep_rgen_G08_L1", kind="gpb_rgen", G=8, L=1, role="deployable"))
        else:
            L = 3 if h == "YH13" else 6
            c.append(dict(id=f"ref_rgen_L{L}", kind="gpb_rgen", L=L, role="reference-R-gen"))
            c.append(dict(id="dep_rgen_L1", kind="gpb_rgen", L=1, role="deployable"))
        if h in IID:
            L = 3 if h == "YH21" else 4
            c.append(
                dict(
                    id=f"ref_rprior_p5k5_L{L}",
                    kind="gpb_rprior",
                    Kp=5,
                    Kk=5,
                    L=L,
                    role="reference-R-prior",
                )
            )
        for Kp, Kk in ((5, 5), (3, 3)):
            for L in (1, 2):
                c.append(
                    dict(
                        id=f"dep_rprior_p{Kp}k{Kk}_L{L}",
                        kind="gpb_rprior",
                        Kp=Kp,
                        Kk=Kk,
                        L=L,
                        role="deployable" if h in IID else "deployable-misspecified",
                    )
                )
        out[h] = c
    return out


def breadth_configs() -> list[dict]:
    return [
        dict(id="kf_nominal", kind="kf_nominal", role="baseline"),
        dict(id="rprior_p5k5_L3", kind="gpb_rprior", Kp=5, Kk=5, L=3, role="R-prior-iid"),
        dict(id="rprior_p5k5_L1", kind="gpb_rprior", Kp=5, Kk=5, L=1, role="deployable"),
    ]


def cmd_plan() -> None:
    for d in (SEL, BRD):
        if (d / "plan.json").exists():
            raise SystemExit(f"{d}/plan.json already exists; refusing to overwrite")
    SEL.mkdir(parents=True, exist_ok=True)
    BRD.mkdir(parents=True, exist_ok=True)
    man = {}
    for h in SEL_HOMES:
        man[h] = [dict(path=str(p), sha256=sha(p)) for p in homes.selection_paths(h, approved=True)]
    write(SEL / "inputs-manifest.json", man)
    src = {str(p): sha(p) for p in SOURCES}
    write(
        SEL / "plan.json",
        dict(
            stage="bayes_reference_selection1000",
            pool="selection1000 (opened after contract freeze); confirmation pool not read",
            approval="Approved after contract review on 2026-09-29; YH21 R-prior uses L=3; GPB primary implementation only",
            configs=sel_configs(),
            chunk=CHUNK["sel"],
            sources=src,
            skew_gmm=str(DEV / "skew-gmm.json"),
            skew_gmm_sha256=sha(DEV / "skew-gmm.json"),
            inputs_manifest_sha256=sha(SEL / "inputs-manifest.json"),
            rprior_label_prune_rel=api.PRUNE_REL,
        ),
    )
    write(
        BRD / "plan.json",
        dict(
            stage="bayes_reference_breadth_diagnostic",
            label="Historical dev data diagnostic: these eval sets participated in PolicyKF design iterations, not confirmatory",
            conditions={k: dict(path=str(v), sha256=sha(v)) for k, v in BREADTH.items()},
            n_per_condition=N_BREADTH,
            configs=breadth_configs(),
            chunk=CHUNK["breadth"],
            sources=src,
            rprior_label_prune_rel=api.PRUNE_REL,
            note="R-prior retains the i.i.d. subclass prior without non-i.i.d. customization; L=3 (<=0.24% diff vs L4 on dev)",
        ),
    )
    print("plans written")


def _gmm():
    g = read(DEV / "skew-gmm.json")["8"]
    return tuple(np.asarray(g[k]) for k in ("w", "mu", "var"))


def job(item: dict) -> dict:
    group, cfg, k = item["group"], item["cfg"], item["chunk"]
    out = SEL if group == "sel" else BRD
    key = item["key"]
    dest = out / "results" / key / cfg["id"] / f"c{k:02d}.npz"
    meta_p = dest.with_suffix(".json")
    plan_sha = sha(out / "plan.json")
    if meta_p.exists():
        m = read(meta_p)
        if m["plan_sha256"] == plan_sha and sha(dest) == m["sha256"]:
            return m
    run_cfg = dict(cfg)
    if group == "sel":
        man = read(SEL / "inputs-manifest.json")[key]
        ids = list(range(k * CHUNK["sel"], min((k + 1) * CHUNK["sel"], len(man))))
        home = key
        if home == "YH07":
            run_cfg["skew_gmm"] = _gmm()
        inps = []
        for i in ids:
            p = resource_path(man[i]["path"])
            if sha(p) != man[i]["sha256"]:
                raise ValueError(f"Input changed: {p}")
            inps.append(inputs.load_filter_input(p))
    else:
        cond = read(BRD / "plan.json")["conditions"][key]
        if sha(cond["path"]) != cond["sha256"]:
            raise ValueError(f"Input changed: {cond['path']}")
        ids = list(range(k * CHUNK["breadth"], min((k + 1) * CHUNK["breadth"], N_BREADTH)))
        allin = inputs.load_evalset_inputs(cond["path"], N_BREADTH)
        inps = [allin[i] for i in ids]
        home = "GENERIC"
    xs, Ps, infos = [], [], []
    for inp in inps:
        x, P, info = api.run(home, inp, run_cfg, seed=0)
        xs.append(x)
        Ps.append(P)
        infos.append(info)
    # Load ground truth only after all filtering finishes (for evaluation only).
    if group == "sel":
        truth = np.stack([inputs.load_truth(man[i]["path"]) for i in ids])
    else:
        truth = inputs.load_evalset_truth(cond["path"], N_BREADTH)[ids]
    d = terms(np.stack(xs), np.stack(Ps), truth)
    # Save per-step errors in float32 to control disk usage (relative ARMSE rounding ~1e-7).
    save(
        dest,
        err2_pos=d["err2_pos"].astype(np.float32),
        err2_vel=d["err2_vel"].astype(np.float32),
        maha=d["maha"].astype(np.float32),
        finite=d["finite"],
        pd=d["pd"],
        seconds=np.array([f["seconds"] for f in infos]),
    )
    m = dict(
        key=key,
        config=cfg["id"],
        chunk=k,
        ids=ids,
        sha256=sha(dest),
        plan_sha256=plan_sha,
        pid=os.getpid(),
        seconds=float(sum(f["seconds"] for f in infos)),
    )
    write(meta_p, m)
    return m


def cmd_run(group: str, workers: int) -> None:
    aff = set(os.sched_getaffinity(0))
    if not aff <= ALLOWED_CPUS:
        raise SystemExit(f"CPU affinity {sorted(aff)} outside allowed set")
    if not 2 <= workers <= 24:
        raise SystemExit("workers must be in 2..24")
    out = SEL if group == "sel" else BRD
    plan = read(out / "plan.json")
    for p, d in plan["sources"].items():
        if sha(p) != d:
            raise SystemExit(f"Source file changed: {p}")
    items = []
    if group == "sel":
        for h, cfgs in plan["configs"].items():
            T = homes.HOMES[h]["T"]
            for cfg in cfgs:
                for k in range((1000 + CHUNK["sel"] - 1) // CHUNK["sel"]):
                    items.append(dict(group=group, key=h, cfg=cfg, chunk=k, T=T))
    else:
        for cname in plan["conditions"]:
            T = 1000 if cname.endswith("T1000") else 200
            for cfg in plan["configs"]:
                for k in range(N_BREADTH // CHUNK["breadth"]):
                    items.append(dict(group=group, key=cname, cfg=cfg, chunk=k, T=T))

    def weight(it):
        c = it["cfg"]
        w = 4 ** c.get("L", 0) * (
            300 * c.get("Kp", 1) * c.get("Kk", 1) / 25 if c["kind"] == "gpb_rprior" else 1
        )
        if it["key"] == "YH13" and c["kind"] == "gpb_rgen":
            w = 16 ** c["L"] * 4
        if it["key"] == "YH07" and c["kind"] == "gpb_rgen":
            w = 128 ** (c["L"] + 1)
        return -it["T"] * w

    items.sort(key=weight)
    state = out / f"state-{group}.json"
    start = time.monotonic()
    done, failures, pids = 0, [], set()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(job, it): it for it in items}
        while pending:
            ready, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for f in ready:
                it = pending.pop(f)
                try:
                    pids.add(f.result()["pid"])
                except Exception as e:  # Keep failures without shrinking the denominator
                    failures.append(
                        dict(
                            key=it["key"], config=it["cfg"]["id"], chunk=it["chunk"], error=repr(e)
                        )
                    )
                done += 1
            el = time.monotonic() - start
            write(
                state,
                dict(
                    status="running",
                    group=group,
                    done=done,
                    total=len(items),
                    workers=workers,
                    distinct_pids=len(pids),
                    seconds=el,
                    failures=failures,
                ),
            )
            if ready:
                print(
                    f"[{time.strftime('%H:%M:%S')}] {group} {done}/{len(items)} "
                    f"failed={len(failures)}",
                    flush=True,
                )
    write(
        state,
        dict(
            status="complete" if not failures else "failed",
            group=group,
            done=done,
            total=len(items),
            workers=workers,
            distinct_pids=len(pids),
            seconds=time.monotonic() - start,
            failures=failures,
        ),
    )
    if failures:
        raise SystemExit(f"{len(failures)} work item(s) failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["plan", "run"])
    ap.add_argument("--group", choices=["sel", "breadth"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.action == "plan":
        cmd_plan()
    else:
        cmd_run(a.group, a.workers)
