#!/usr/bin/env python3
"""High-precision Bayesian reference: development pool (search256) budget ladder, RBPF cross-check, and audit.

Reads only the development pool; selection1000 and confirmation pools are unreachable here.
Filter inputs are loaded via policykf_bench.baselines.bayes_ref.inputs.load_filter_input; truth is
loaded only after filtering to compute fixed-protocol metrics via native_home_common.

Usage:
    python scripts/bayes_ref/bayes_ref_dev.py plan
    python scripts/bayes_ref/bayes_ref_dev.py run --workers 8
    python scripts/bayes_ref/bayes_ref_dev.py audit --workers 8
    python scripts/bayes_ref/bayes_ref_dev.py report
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
from pathlib import Path

import numpy as np

HERE = resource_path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from native_home_common import ROOT, read, save, sha, stats, terms, write

from policykf_bench.baselines.bayes_ref import api, homes, inputs, skew

OUT = resource_path(ROOT / "outputs/evaluations/bayes_reference_20260929/dev")
ALLOWED_CPUS = set(os.sched_getaffinity(0))
CHUNK = 32
IID = ["YH10", "YH22", "YH16", "YH09", "YH21"]
STRUCT = ["YH12", "YH13"]
ALL = IID + STRUCT + ["YH07"]
SKEW_K = [1, 2, 4, 8, 16]
SOURCES = [
    ROOT / "src/policykf_bench/baselines/bayes_ref" / n
    for n in ("__init__.py", "inputs.py", "homes.py", "prior.py", "skew.py", "kernels.py", "api.py")
] + [resource_path(__file__).resolve(), HERE.parent / "pools/native_home_common.py"]


def configs() -> dict[str, list[dict]]:
    """Budget ladder. Primary implementation is GPB-L (merge history length L, K^L slots);
    RBPF provides a cross-check; pure-pruning GSF is for pruning-bias diagnosis only and does
    not participate in convergence judgment."""
    out: dict[str, list[dict]] = {}
    for h in IID + STRUCT:
        T = homes.HOMES[h]["T"]
        short = T <= 200
        c = [
            dict(id="kf_nominal", kind="kf_nominal", level="baseline"),
            dict(id="kf_mixcov", kind="kf_mixcov", level="R-gen-linear"),
        ]
        Ls = [0, 1, 2, 3, 4] if h == "YH13" else list(range(0, 9 if short else 8))
        for L in Ls:
            c.append(dict(id=f"rgen_gpb_L{L}", kind="gpb_rgen", L=L, level="R-gen", ladder="L"))
        Ns = [(1024, 1), (4096, 1), (16384, 1), (16384, 2)] + ([(65536, 1)] if short else [])
        for N, s in Ns:
            c.append(
                dict(
                    id=f"rgen_rbpf_N{N:05d}_s{s}",
                    kind="rbpf_rgen",
                    N=N,
                    s=s,
                    level="R-gen",
                    ladder="N",
                )
            )
        for M in (256, 4096):
            c.append(
                dict(
                    id=f"rgen_prune_M{M:05d}",
                    kind="gsf_rgen",
                    M=M,
                    level="R-gen-prune-diagnostic",
                    ladder="M",
                )
            )
        if h in IID:
            for L in [0, 1, 2, 3, 4] + ([5] if short else []):
                c.append(
                    dict(
                        id=f"rprior_gpb_p5k5_L{L}",
                        kind="gpb_rprior",
                        L=L,
                        Kp=5,
                        Kk=5,
                        level="R-prior",
                        ladder="L",
                    )
                )
            for Kp, Kk in ((3, 3), (9, 5), (5, 9)):
                c.append(
                    dict(
                        id=f"rprior_gpb_p{Kp}k{Kk}_L3",
                        kind="gpb_rprior",
                        L=3,
                        Kp=Kp,
                        Kk=Kk,
                        level="R-prior",
                        ladder="grid",
                    )
                )
            Ns = [(1024, 1), (4096, 1), (16384, 1), (4096, 2)] + ([(65536, 1)] if short else [])
            for N, s in Ns:
                c.append(
                    dict(
                        id=f"rprior_rbpf_k5_N{N:05d}_s{s}",
                        kind="rbpf_rprior",
                        N=N,
                        Kk=5,
                        s=s,
                        level="R-prior",
                        ladder="N",
                    )
                )
        else:
            c.append(
                dict(
                    id="rpriordiag_gpb_p5k5_L3",
                    kind="gpb_rprior",
                    L=3,
                    Kp=5,
                    Kk=5,
                    level="R-prior-iid-misspecified",
                    ladder="L",
                )
            )
        out[h] = c
    c = [
        dict(id="kf_nominal", kind="kf_nominal", level="baseline"),
        dict(id="kf_mixcov", kind="kf_mixcov", G=1, level="R-gen-linear"),
    ]
    for G, Ls in [
        (1, [0, 1, 2, 3, 4, 5]),
        (2, [0, 1, 2, 3, 4]),
        (4, [0, 1, 2, 3]),
        (8, [0, 1, 2]),
        (16, [0, 1]),
    ]:
        for L in Ls:
            c.append(
                dict(
                    id=f"rgen_gpb_G{G:02d}_L{L}",
                    kind="gpb_rgen",
                    G=G,
                    L=L,
                    level="R-gen",
                    ladder="L" if G == 8 else "G",
                )
            )
    for N, s in [(1024, 1), (4096, 1), (16384, 1), (16384, 2), (65536, 1)]:
        c.append(
            dict(
                id=f"rgen_rbpfexact_N{N:05d}_s{s}",
                kind="rbpf_yh07",
                N=N,
                s=s,
                level="R-gen",
                ladder="N",
            )
        )
    out["YH07"] = c
    return out


def seed_of(home: str, s: int, i: int) -> int:
    return (s * 1_000_003 + int(home[2:]) * 10_007 + i) % (2**32)


def cmd_plan(out: Path) -> None:
    if (out / "plan.json").exists():
        raise SystemExit("plan.json already exists; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    inputs_manifest = {}
    for h in ALL:
        ps = homes.dev_paths(h, verify=True)
        inputs_manifest[h] = [dict(path=str(p), sha256=sha(p)) for p in ps]
    write(out / "inputs-manifest.json", inputs_manifest)
    gmm = {}
    for K in SKEW_K:
        w, mu, var = skew.yh07_gmm(K)
        gmm[str(K)] = dict(w=w.tolist(), mu=mu.tolist(), var=var.tolist(), error=skew.gmm_error(K))
    write(out / "skew-gmm.json", gmm)
    plan = dict(
        stage="bayes_reference_dev",
        pool="search256 (dev pool); selection1000 and confirmation pools are never read",
        homes=ALL,
        configs=configs(),
        chunk=CHUNK,
        seed_policy="(s*1000003 + home_number*10007 + traj_index) mod 2^32, used by RBPF only",
        inputs_manifest_sha256=sha(out / "inputs-manifest.json"),
        skew_gmm_sha256=sha(out / "skew-gmm.json"),
        rbpf_ess_resample_fraction=api.ESS_FRAC,
        rprior_label_prune_rel=api.PRUNE_REL,
        sources={str(p): sha(p) for p in SOURCES},
        allowed_cpus=sorted(ALLOWED_CPUS),
        metrics="native_home_common.terms()/stats(): ARMSE, per-traj RMSE median/mean/P95, divergence, "
        "ANEES, fixed denominator 256",
        convergence_rule="Relative ARMSE change between adjacent budgets < 0.5%, and relative ARMSE "
        "difference between top RBPF and corresponding GSF < 0.5%",
    )
    write(out / "plan.json", plan)
    print(f"plan: {sum(len(v) for v in plan['configs'].values())} configs")


def _gmm(out: Path, G: int):
    g = read(out / "skew-gmm.json")[str(G)]
    return tuple(np.asarray(g[k]) for k in ("w", "mu", "var"))


def job(item: dict) -> dict:
    out = resource_path(item["out"])
    home, cfg, k = item["home"], item["cfg"], item["chunk"]
    dest = out / "results" / home / cfg["id"] / f"c{k:02d}.npz"
    meta_p = dest.with_suffix(".json")
    plan_sha = sha(out / "plan.json")
    if meta_p.exists():
        meta = read(meta_p)
        if meta["plan_sha256"] == plan_sha and sha(dest) == meta["sha256"]:
            return meta
    man = read(out / "inputs-manifest.json")[home]
    ids = list(range(k * CHUNK, min((k + 1) * CHUNK, len(man))))
    run_cfg = dict(cfg)
    if home == "YH07" and "G" in cfg:
        run_cfg["skew_gmm"] = _gmm(out, cfg["G"])
    xs, Ps, infos = [], [], []
    for i in ids:
        p = resource_path(man[i]["path"])
        if sha(p) != man[i]["sha256"]:
            raise ValueError(f"Input changed: {p}")
        inp = inputs.load_filter_input(p)  # Whitelist: F/H/Q0/R0/P0/x0_hat/z only
        x, P, info = api.run(home, inp, run_cfg, seed=seed_of(home, cfg.get("s", 0), i))
        xs.append(x)
        Ps.append(P)
        infos.append(info)
    # Load ground truth only after all filtering finishes (for evaluation only).
    truth = np.stack([inputs.load_truth(man[i]["path"]) for i in ids])
    d = terms(np.stack(xs), np.stack(Ps), truth)
    save(
        dest,
        err2_pos=d["err2_pos"],
        err2_vel=d["err2_vel"].astype(np.float32),
        maha=d["maha"].astype(np.float32),
        finite=d["finite"],
        pd=d["pd"],
        seconds=np.array([f["seconds"] for f in infos]),
    )
    if k == 0:
        save(dest.with_name("trace.npz"), x=np.stack(xs[:2]), P=np.stack(Ps[:2]), truth=truth[:2])
    meta = dict(
        home=home,
        config=cfg["id"],
        chunk=k,
        ids=ids,
        sha256=sha(dest),
        plan_sha256=plan_sha,
        pid=os.getpid(),
        cpu=sorted(os.sched_getaffinity(0)),
        seconds=float(sum(f["seconds"] for f in infos)),
        info={kk: [f.get(kk) for f in infos] for kk in infos[0] if kk != "seconds"},
    )
    write(meta_p, meta)
    return meta


def cmd_run(
    out: Path,
    workers: int,
    only: list[str] | None,
    pattern: str | None = None,
    chunks: int | None = None,
) -> None:
    if workers > 24 or workers < 2:
        raise SystemExit("workers must be in 2..24")
    plan = read(out / "plan.json")
    for p, d in plan["sources"].items():
        if sha(p) != d:
            raise SystemExit(f"Source file changed; re-run plan: {p}")
    items = []
    for h, cfgs in plan["configs"].items():
        if only and h not in only:
            continue
        for cfg in cfgs:
            if pattern and not __import__("re").search(pattern, cfg["id"]):
                continue
            for k in range(chunks or 256 // CHUNK):
                items.append(dict(out=str(out), home=h, cfg=cfg, chunk=k))
    # Dispatch long trajectories and large budgets first to minimize tail idling.
    cost = {h: homes.HOMES[h]["T"] for h in ALL}

    def weight(it):
        c = it["cfg"]
        w = max(c.get("M", 1), c.get("N", 1), 4 ** c.get("L", 0))
        if c["kind"] == "gpb_rprior":
            w *= 300 * c.get("Kp", 1) * c.get("Kk", 1) / 25
        if it["home"] == "YH13" and c["kind"] == "gpb_rgen":
            w = 16 ** c["L"] * 4
        return -cost[it["home"]] * w

    items.sort(key=weight)
    start = time.monotonic()
    done, failures, pids = 0, [], set()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(job, it): it for it in items}
        while pending:
            ready, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for f in ready:
                it = pending.pop(f)
                try:
                    pids.add(f.result()["pid"])
                except Exception as e:  # Keep failures without shrinking the denominator
                    failures.append(
                        dict(
                            home=it["home"],
                            config=it["cfg"]["id"],
                            chunk=it["chunk"],
                            error=repr(e),
                        )
                    )
                done += 1
            el = time.monotonic() - start
            rate = done / el if el else 0.0
            write(
                out / "state.json",
                dict(
                    status="running",
                    done=done,
                    total=len(items),
                    workers=workers,
                    distinct_worker_pids=len(pids),
                    seconds=el,
                    eta_seconds=(len(items) - done) / rate if rate else None,
                    failures=failures,
                ),
            )
            if ready:
                print(
                    f"[{time.strftime('%H:%M:%S')}] {done}/{len(items)} failed={len(failures)} "
                    f"workers={len(pids)} rate={rate:.3f}/s",
                    flush=True,
                )
    write(
        out / "state.json",
        dict(
            status="complete" if not failures else "failed",
            done=done,
            total=len(items),
            workers=workers,
            distinct_worker_pids=len(pids),
            seconds=time.monotonic() - start,
            failures=failures,
        ),
    )
    if failures:
        raise SystemExit(f"{len(failures)} work item(s) failed")


def _load_terms(out: Path, home: str, cid: str):
    parts, secs = [], []
    for k in range(256 // CHUNK):
        p = out / "results" / home / cid / f"c{k:02d}.npz"
        m = read(p.with_suffix(".json"))
        if sha(p) != m["sha256"]:
            raise ValueError(f"Result hash mismatch: {p}")
        with np.load(resource_path(p)) as d:
            parts.append(
                {
                    kk: d[kk].astype(np.float64) if d[kk].dtype.kind == "f" else d[kk]
                    for kk in ("err2_pos", "err2_vel", "maha", "finite", "pd")
                }
            )
            secs.append(d["seconds"])
    t = {kk: np.concatenate([q[kk] for q in parts]) for kk in parts[0]}
    return t, np.concatenate(secs)


def cmd_audit(out: Path) -> None:
    """(1) Trajectory-by-trajectory comparison of Python KF vs author Octave kf.m;
    (2) YH17/YH20 oracle is exact KF;
    (3) YH07 empirical measurement-noise moments (uses dev-pool truth strictly to verify
        the data-generation spec; never fed into any reference)."""
    from policykf_bench.baselines.bayes_ref.api import _run_table, _single

    res = {}
    for h in ["YH07", "YH09", "YH12", "YH17", "YH20"]:
        rows = []
        for p in homes.dev_paths(h):
            inp = inputs.load_filter_input(p)
            T = inp.z.shape[0]
            tr = inputs.load_truth(p)
            with np.load(resource_path(p.parent / "metrics.npz")) as m:
                met = {k: m[k] for k in m.files}
            r = {}
            if h in ("YH17", "YH20"):
                Q, R = homes.deterministic_schedule(h, T)
                x, _, _ = _run_table(inp, _single(T, Q, R), 1)
                e = ((x[:, :2] - tr[:, :2]) ** 2).sum(1)
                key = "KF_oracle" if h == "YH20" else "KF_oracle@alpha005"
                r["oracle_rel"] = float(np.max(np.abs(e - met[key]) / (met[key] + 1e-12)))
            if h != "YH17":
                x, _, _ = api.run(h, inp, dict(kind="kf_nominal"))
                e = ((x[:, :2] - tr[:, :2]) ** 2).sum(1)
                r["nominal_rel"] = float(
                    np.max(np.abs(e - met["KF_nominal"]) / (met["KF_nominal"] + 1e-12))
                )
            if h == "YH09":
                x, _, _ = api.run(h, inp, dict(kind="kf_mixcov"))
                e = ((x[:, :2] - tr[:, :2]) ** 2).sum(1)
                r["mixture_rel"] = float(
                    np.max(np.abs(e - met["KF_mixture"]) / (met["KF_mixture"] + 1e-12))
                )
            if h == "YH07":
                r["v"] = (inp.z - tr[:, :2]).ravel().tolist()
            rows.append(r)
        s = {k: float(max(r[k] for r in rows)) for k in rows[0] if k != "v"}
        if h == "YH07":
            v = np.concatenate([r["v"] for r in rows])
            m, var = skew.exact_moments()
            from scipy.special import gammaln

            alt = 5 * np.sqrt(2 / np.pi) * np.exp(gammaln(2.0) - gammaln(2.5)) / np.sqrt(0.4)
            s.update(
                v_n=int(v.size),
                v_mean=float(v.mean()),
                v_var=float(v.var()),
                exact_mean=m,
                exact_var=var,
                mean_if_scale_2_over_nu=float(alt),
            )
        res[h] = s
        print(h, s, flush=True)
    write(out / "audit.json", res)


def _external(out: Path) -> dict:
    """Existing author-default results on the dev pool (5 legacy homes from native_tuning c00; 7 new homes from search input dirs)."""
    ext = {}
    tun = read(resource_path(ROOT / "outputs/evaluations/native_tuning_20260929/summary.json"))[
        "rows"
    ]
    for h, alias in homes.OLD_ALIAS.items():
        ext[h] = {
            f"author_default:{r['method']}": r["armse"]
            for r in tun
            if r["home"] == alias and r["candidate"] == "c00"
        }
        best = {}
        for r in tun:
            if r["home"] == alias and r["n_nonfinite"] == 0:
                if r["method"] not in best or r["armse"] < best[r["method"]][0]:
                    best[r["method"]] = (r["armse"], r["candidate"])
        for m, (a, c) in best.items():
            ext[h][f"search32_best:{m}({c})"] = a
    for h in ("YH07", "YH09", "YH12"):
        acc = {}
        for p in homes.dev_paths(h, verify=False):
            with np.load(resource_path(p.parent / "metrics.npz")) as m:
                for k in m.files:
                    acc.setdefault(k, []).append(m[k])
        ext[h] = {}
        for k, eps in acc.items():
            ep = np.stack(eps)
            ok = np.isfinite(ep).all(1)
            ep = np.where(ok[:, None], ep, np.inf)
            ext[h][f"author_octave:{k}"] = float(np.sqrt(ep.mean(0)).mean())
    return ext


def _slots(home: str, r: dict) -> int:
    if r["kind"] == "gpb_rgen":
        K = 16 if home == "YH13" else (2 * r["G"] ** 2 if home == "YH07" else 4)
        return K ** r["L"]
    if r["kind"] == "gpb_rprior":
        return 4 ** r["L"]
    return r.get("N") or r.get("M") or 1


def _judge(gpb: list, rb: list, rb2: float | None, extra: dict) -> dict:
    """gpb/rb: ascending [(budget, ARMSE)]. Convergence criterion per contract item 4."""
    changes = [abs(a1 - a2) / a2 for (_, a1), (_, a2) in zip(gpb, gpb[1:], strict=False)]
    first = next((i for i in range(len(changes)) if all(c < 0.005 for c in changes[i:])), None)
    frozen = gpb[first + 1] if first is not None else None
    top = gpb[-1][1] if gpb else None
    rb_top = rb[-1][1] if rb else None
    rb_changes = [abs(a1 - a2) / a2 for (_, a1), (_, a2) in zip(rb, rb[1:], strict=False)]
    cross = abs(rb_top - top) / top if (rb_top is not None and top) else None
    ok = (
        frozen is not None
        and cross is not None
        and cross < 0.005
        and bool(rb_changes)
        and rb_changes[-1] < 0.005
        and all(v < 0.005 for v in extra.values())
    )
    return dict(
        gpb_ladder=gpb,
        adjacent_rel_changes=changes,
        rbpf_ladder=rb,
        rbpf_adjacent_rel_changes=rb_changes,
        rbpf_top_seed2=rb2,
        frozen_budget=frozen[0] if frozen else None,
        reference_armse_at_frozen=frozen[1] if frozen else None,
        top_gpb_armse=top,
        rbpf_vs_gpb_top_rel=cross,
        sensitivity=extra,
        converged=ok,
    )


def cmd_report(out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plan = read(out / "plan.json")
    ext = _external(out)
    rows = []
    missing = []
    for h, cfgs in plan["configs"].items():
        for cfg in cfgs:
            try:
                t, secs = _load_terms(out, h, cfg["id"])
            except FileNotFoundError:
                missing.append((h, cfg["id"]))
                continue
            m = stats(t)
            r = dict(
                home=h,
                config=cfg["id"],
                level=cfg["level"],
                kind=cfg["kind"],
                L=cfg.get("L"),
                M=cfg.get("M"),
                N=cfg.get("N"),
                Kp=cfg.get("Kp"),
                Kk=cfg.get("Kk"),
                G=cfg.get("G"),
                seed=cfg.get("s"),
                cpu_seconds_total=float(secs.sum()),
                cpu_seconds_per_traj=float(secs.mean()),
                **m,
            )
            r["budget"] = _slots(h, r)
            rows.append(r)
    conv = {}
    for h in plan["homes"]:
        R = [r for r in rows if r["home"] == h]

        def lad(pred, R=R):
            v = sorted([r for r in R if pred(r)], key=lambda r: r["budget"])
            return [(r["budget"], r["armse"]) for r in v]

        def one(pred, R=R):
            v = [r for r in R if pred(r)]
            return v[0]["armse"] if v else None

        res = {}
        if h == "YH07":
            g = lad(lambda r: r["kind"] == "gpb_rgen" and r["G"] == 8)
            rb = lad(lambda r: r["kind"] == "rbpf_yh07" and r["seed"] == 1)
            rb2 = one(lambda r: r["kind"] == "rbpf_yh07" and r["seed"] == 2)
            sens = {}
            for other in ("rgen_gpb_G16_L1", "rgen_gpb_G04_L2"):
                a = one(lambda r, o=other: r["config"] == o)
                b = one(
                    lambda r, o=other: (
                        r["config"] == ("rgen_gpb_G08_L1" if "G16" in o else "rgen_gpb_G08_L2")
                    )
                )
                if a is not None and b is not None:
                    sens[f"{other} vs G=8 same L"] = abs(a - b) / b
            res["R-gen"] = _judge(g, rb, rb2, sens)
            res["R-gen"]["reference_config"] = "rgen_gpb_G08_L*"
        else:
            g = lad(lambda r: r["kind"] == "gpb_rgen")
            rb = lad(lambda r: r["kind"] == "rbpf_rgen" and r["seed"] == 1)
            rb2 = one(lambda r: r["kind"] == "rbpf_rgen" and r["seed"] == 2)
            res["R-gen"] = _judge(g, rb, rb2, {})
            if h in IID:
                g = lad(lambda r: r["kind"] == "gpb_rprior" and r["Kp"] == 5 and r["Kk"] == 5)
                rb = lad(lambda r: r["kind"] == "rbpf_rprior" and r["seed"] == 1)
                rb2 = one(lambda r: r["kind"] == "rbpf_rprior" and r["seed"] == 2)
                base = one(lambda r: r["config"] == "rprior_gpb_p5k5_L3")
                sens = {}
                for o in ("rprior_gpb_p3k3_L3", "rprior_gpb_p9k5_L3", "rprior_gpb_p5k9_L3"):
                    a = one(lambda r, o=o: r["config"] == o)
                    if a is not None and base:
                        sens[o] = abs(a - base) / base
                # (3,3) is shown for coarse-grid bias diagnostics only, excluded from judgment.
                judged = {k: v for k, v in sens.items() if "p3k3" not in k}
                res["R-prior"] = _judge(g, rb, rb2, judged)
                res["R-prior"]["sensitivity_all"] = sens
        conv[h] = res
        fig, ax = plt.subplots(figsize=(6.6, 4.3))
        for lvl, mk in (("R-gen", "o"), ("R-prior", "s")):
            if lvl in res:
                x, y = zip(*res[lvl]["gpb_ladder"], strict=True)
                ax.plot(x, y, "-" + mk, label=f"{lvl} GPB-L (slots K^L)")
                if res[lvl]["rbpf_ladder"]:
                    x, y = zip(*res[lvl]["rbpf_ladder"], strict=True)
                    ax.plot(x, y, "--" + mk, label=f"{lvl} RBPF (particles N)")
        pr = sorted([r for r in R if r["kind"] == "gsf_rgen"], key=lambda r: r["budget"])
        if pr:
            ax.plot(
                [r["budget"] for r in pr],
                [r["armse"] for r in pr],
                ":x",
                label="R-gen pure pruning (diag)",
            )
        for name, color in (("kf_mixcov", "k"),):
            r = next((r for r in R if r["config"] == name), None)
            if r and np.isfinite(r["armse"]):
                ax.axhline(
                    r["armse"], color=color, ls=":", lw=0.8, label="Moment-matched linear KF"
                )
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Budget: GPB slots K^L / RBPF particles N / pruning M")
        ax.set_ylabel("Position ARMSE (m), search256")
        ax.set_title(f"{h} Reference Filter Convergence (dev pool)")
        ax.legend(fontsize=7)
        (out / "figures").mkdir(exist_ok=True)
        fig.tight_layout()
        fig.savefig(out / "figures" / f"{h}-convergence.png", dpi=120)
        plt.close(fig)
    write(
        out / "summary.json",
        dict(
            rows=rows,
            convergence=conv,
            external=ext,
            missing=missing,
            pool="search256",
            plan_sha256=sha(out / "plan.json"),
        ),
    )
    for h, c in conv.items():
        for k, v in c.items():
            print(
                h,
                k,
                "frozen",
                v["frozen_budget"],
                "ref_ARMSE",
                v["reference_armse_at_frozen"],
                "top",
                v["top_gpb_armse"],
                "RBPF_diff",
                v["rbpf_vs_gpb_top_rel"],
                "converged",
                v["converged"],
            )
    print("missing:", missing)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["plan", "run", "audit", "report"])
    ap.add_argument("--output", type=resource_path, default=OUT)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--only", nargs="*")
    ap.add_argument(
        "--pattern", help="Run only configs whose id matches this regex (for smoke tests)"
    )
    ap.add_argument("--chunks", type=int, help="Run only the first N chunks (for smoke tests)")
    a = ap.parse_args()
    o = a.output.resolve()
    if a.action == "plan":
        cmd_plan(o)
    elif a.action == "run":
        cmd_run(o, a.workers, a.only, a.pattern, a.chunks)
    elif a.action == "audit":
        cmd_audit(o)
    else:
        cmd_report(o)
