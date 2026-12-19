"""CT7 prior tuning. Only the synthetic tuning population is accessible here."""

import argparse
import json
import math
import os
import resource
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import optuna

from policykf.core.checkpoint import sha256_file
from policykf.core.features import evidence_threshold
from policykf.datagen.data import fixed_set
from policykf.datagen.model import radar_model
from policykf.datagen.turn import visible
from policykf_bench.baselines.wolf import EXAMPLE_C
from policykf_bench.metrics import fixed_errors
from policykf_bench.radar import BASELINES, FAMILIES, STEPS, WOLF
from policykf_bench.stats import bootstrap_block
from policykf_bench.tune import distance, stopped, suggest, warm_starts
from policykf_bench.tune.cohort import local_points

ALL = {**BASELINES, **WOLF}
FAMS = FAMILIES[:-1]
SEED = 2026121391
MODEL = radar_model()
DATA = None


def space(method):
    def log(low, high, default=1.0, kind="float"):
        return dict(type=kind, low=low, high=high, default=default, scale="log")

    noise = dict(q=log(0.01, 1000), r=log(0.01, 1000))
    iterations = log(1, 50, 50, "int")
    extras = {
        "WoLF-IMQ": dict(c=log(0.1, 1e5, EXAMPLE_C)),
        "WoLF-MD": dict(c=log(0.1, 100, EXAMPLE_C)),
        "EKF": {},
        "CKF": {},
        "Gate": dict(gate=log(3, 1e5, evidence_threshold(3))),
        "Huber": dict(gama=log(0.1, 100, 1.345), N=iterations),
        "VB": dict(
            v1=log(0.05, 1000, 5.0), v2=log(0.05, 1000, 5.0), tao=log(0.01, 1000, 4.0), N=iterations
        ),
        "Sage-Husa": dict(forgetting=dict(type="float", low=0.8, high=0.9999, default=0.99)),
    }
    return dict(params={**noise, **extras[method]})


def draw(family, n, seed):
    d = fixed_set(MODEL, (family,), n, STEPS, seed, p0_profile="random_p0_v1")
    if not (
        d.x_true.shape == (n, STEPS, 7)
        and visible(d.x_true).all()
        and np.isfinite(d.x_true).all()
        and np.isfinite(d.z).all()
        and ((d.z[:, :, 1] > -np.pi) & (d.z[:, :, 1] <= np.pi)).all()
    ):
        raise ValueError(family)
    return d.z, d.x0_hat, d.P0_filter, d.x_true


def errors(method, params, data):
    z, x0, P0, truth = data
    kw = params.copy()
    m = replace(MODEL, Q0=MODEL.Q0 * kw.pop("q"), R0=MODEL.R0 * kw.pop("r"))
    res = ALL[method](m, z, x0, P0=P0, **kw)
    err = (res.x - truth)[..., m.pos]
    return fixed_errors(np.square(err).sum(-1), np.isfinite(res.x).all((1, 2)))


def work(method, params, ids):
    start = time.monotonic()
    result = errors(method, params, tuple(a[ids] for a in DATA))
    return (
        result,
        os.getpid(),
        time.monotonic() - start,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def pilot(out, pool, methods):
    from matplotlib import pyplot as plt

    ids = np.arange(len(DATA[0]))
    jobs = {name: pool.submit(work, name, warm_starts(space(name))[0], ids) for name in methods}
    fig, ax = plt.subplots(figsize=(8, 4))
    rows = {}
    for name, job in jobs.items():
        ep, pid, elapsed, mem = job.result()
        rmse = np.sqrt(ep.mean(1))
        if not np.isfinite(ep).all():
            raise ValueError(name)
        rows[name] = dict(
            pid=pid,
            seconds=elapsed,
            rss_mib=mem / 1024,
            median=float(np.median(rmse)),
            maximum=float(rmse.max()),
            rmse=rmse.tolist(),
        )
        print(name, pid, elapsed, mem / 1024, np.median(rmse), rmse.max(), flush=True)
        ax.semilogy(rmse, marker=".", label=name)
    if len({r["pid"] for r in rows.values()}) < 2:
        raise RuntimeError("no concurrency")
    ref = errors("EKF", warm_starts(space("EKF"))[0], DATA)
    np.testing.assert_array_equal(ref, jobs["EKF"].result()[0])
    ax.legend(ncol=3)
    ax.set(
        xlabel="Trajectory (F9, F1, F10, 8 each)",
        ylabel="Position RMSE (m)",
        title="Pilot seed 2026121390",
    )
    fig.tight_layout()
    fig.savefig(out / "pilot.png")
    atomic(out / "pilot.json", rows)


def score(ep, ref):
    """ep is [family, trajectory, time]. Denominators always use all 64 tracks."""
    armse = np.sqrt(ep.mean(1)).mean(1)
    return math.exp(sum(math.log(float(a)) for a in armse / ref) / len(ref))


def select(top, ref, seed, specs):
    logs = 0.0
    for k, denom in enumerate(ref):
        flat = np.concatenate([ep[k] for row, ep in top], axis=1)
        boot = np.concatenate([bootstrap_block(flat, len(top), (seed, k), j) for j in range(40)])
        logs += np.log(boot / denom)
    boot = np.exp(logs / len(ref))
    choices = []
    for j, (row, _) in enumerate(top):
        lo, hi = np.percentile(boot[:, j] - boot[:, 0], [2.5, 97.5])
        choices.append(
            dict(**row, lo=float(lo), hi=float(hi), distance=distance(row["params"], specs))
        )
    chosen = min(
        (r for r in choices if r["lo"] <= 0 <= r["hi"]), key=lambda r: (r["distance"], r["trial"])
    )
    return chosen, choices


def group(method, candidates, families, n):
    ids = np.concatenate([k * 64 + np.arange(n) for k in families])
    chunks = np.array_split(ids, math.ceil(len(ids) / 128))
    tasks = [(method, p, chunk) for _, p in candidates for chunk in chunks]
    results = yield tasks
    rows = []
    for i, (tid, params) in enumerate(candidates):
        slab = results[i * len(chunks) : (i + 1) * len(chunks)]
        ep = np.concatenate([item[0] for item in slab]).reshape(len(families), n, STEPS)
        rows.append((tid, params, ep))
    return rows


def study_run(out, method, family, reference, joint=None):
    families = list(range(len(FAMS))) if family == "joint" else [FAMS.index(family)]
    ref = reference[families]
    specs = space(method)
    key = f"{method}-{family}"
    shift = (0 if joint is None else families[0] + 1) * 10 + list(ALL).index(method)
    sampler_seed = 2026130000 + shift
    boot_seed = 2026140000 + shift
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=sampler_seed))
    starts = warm_starts(specs)
    if joint is not None and joint not in starts:
        starts.append(joint)
    for p in starts:
        study.enqueue_trial(p)
    curve, top, records = [], [], []

    def record(tid, p, ep, phase):
        val = score(ep, ref)
        row = dict(
            trial=tid,
            params=p,
            phase=phase,
            n=ep.shape[1],
            value=val if math.isfinite(val) else "inf",
            invalid=int((~np.isfinite(ep).all(-1)).sum()),
        )
        records.append(row)
        if phase != "screen":
            curve.append(val)
            if math.isfinite(val) and (phase != "local" or val < before):
                top.append((row, ep))
                top.sort(key=lambda a: (a[0]["value"], a[0]["trial"]))
                del top[5:]
        return val

    budget = 580 if joint is None else 100
    for start in range(0, budget, 20):
        trials = [study.ask() for _ in range(20)]
        candidates = [(t.number, suggest(t, specs)) for t in trials]
        low = yield from group(method, candidates, families, 7)
        scores = {i: record(i, p, ep, "screen") for i, p, ep in low}
        promote = set(sorted(scores, key=lambda i: (scores[i], i))[:4])
        high = [(i, p) for i, p in candidates if i in promote or i < len(starts)]
        full = yield from group(method, high, families, 64)
        values = {i: record(i, p, ep, "full") for i, p, ep in full}
        for t in trials:
            t.report(scores[t.number], 1)
            if t.number in values:
                study.tell(t, values[t.number])
            else:
                study.tell(t, state=optuna.trial.TrialState.PRUNED)
        atomic(out / f"{key}.json", dict(complete=False, records=records))
        if start + 20 >= 200 and stopped(curve, 100, 0.005):
            break
    count = start + 20
    before = top[0][0]["value"]
    points = list(enumerate(local_points(top[0][0]["params"], specs), count))
    if points:
        local = yield from group(method, points, families, 64)
        for i, p, ep in local:
            record(i, p, ep, "local")
    chosen, selection = select(top, ref, boot_seed, specs)
    path = out / f"{key}.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, **{f"t{r['trial']}": a for r, a in top})
    path.with_suffix(".tmp").replace(path)
    obj = dict(
        method=method,
        family=family,
        sampler_seed=sampler_seed,
        bootstrap_seed=boot_seed,
        tpe=count,
        local=len(points),
        chosen=chosen,
        selection=selection,
        sha256=sha256_file(path),
        records=records,
        complete=True,
    )
    atomic(out / f"{key}.json", obj)
    return chosen["params"]


def schedule(out, pool, workers, reference, methods):
    """Independent Optuna studies share one process pool. Ordered tell within cohorts."""
    start = last = time.monotonic()
    pending, groups, choices = {}, {}, {}
    pids = set()
    done = attempts = rss = 0
    worker_time = 0.0
    total = len(methods) * (1 + len(FAMS))
    limit = len(methods) * (580 + len(FAMS) * 100)

    def advance(key, gen, data):
        nonlocal attempts
        try:
            tasks = gen.send(data)
        except StopIteration as end:
            choices[key] = end.value
            method, family = key
            if family == "joint":
                for f in FAMS:
                    advance((method, f), study_run(out, method, f, reference, end.value), None)
            return
        if len(tasks[0][-1]) in (7, 105):
            attempts += len(tasks)
        groups[key] = (gen, [None] * len(tasks))
        for j, task in enumerate(tasks):
            pending[pool.submit(work, *task)] = key, j

    for m in methods:
        advance((m, "joint"), study_run(out, m, "joint", reference), None)
    while pending:
        ready, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
        for future in ready:
            key, j = pending.pop(future)
            gen, items = groups[key]
            try:
                items[j] = future.result()
            except Exception as exc:
                atomic(out / "failed.json", dict(key=key, index=j, error=repr(exc)))
                raise
            _, pid, seconds, mem = items[j]
            pids.add(pid)
            worker_time += seconds
            rss = max(rss, mem)
            done += 1
            if all(item is not None for item in items):
                del groups[key]
                advance(key, gen, items)
        now = time.monotonic()
        if now - last >= 5 or not pending:
            elapsed = now - start
            state = dict(
                status="tuning" if pending else "complete",
                pid=os.getpid(),
                workers=workers,
                observed=len(pids),
                elapsed=round(elapsed, 2),
                jobs=done,
                jobs_s=round(done / elapsed, 2),
                busy=round(worker_time / elapsed, 1),
                peak_mib=round(rss / 1024),
                studies=len(choices),
                total=total,
                proposed=attempts,
                limit=limit,
                errors=0,
                eta_s=round(elapsed * (limit / attempts - 1)) if pending else 0,
                active={m: len([k for k in groups if k[0] == m]) for m in methods},
            )
            print(json.dumps(state), flush=True)
            atomic(out / "progress.json", state)
            last = now
    if len(choices) != total or len(pids) < 2:
        raise RuntimeError("incomplete")
    atomic(
        out / "frozen.json",
        {f"{m}-{f}": choices[m, f] for m in methods for f in ("joint", *FAMS)},
    )


def main():
    global DATA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "tune"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--wolf-only", action="store_true")
    args = parser.parse_args()
    methods = tuple(WOLF) if args.wolf_only else ("VB", "Huber", "CKF", "Sage-Husa", "Gate", "EKF")
    if not 2 <= args.workers <= min(40, len(os.sched_getaffinity(0))):
        raise ValueError("workers")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU only")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    preview = args.stage == "pilot"
    fams, n, seed = (("F9", "F1", "F10"), 8, 2026121390) if preview else (FAMS, 64, SEED)
    parts = [draw(f, n, seed) for f in fams]
    DATA = tuple(map(np.concatenate, zip(*parts, strict=True)))
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        if preview:
            return pilot(out, pool, ("EKF", *methods) if args.wolf_only else methods)
        ids = np.arange(len(DATA[0]))
        default = warm_starts(space("EKF"))[0]
        jobs = [pool.submit(work, "EKF", default, chunk) for chunk in np.split(ids, len(FAMS))]
        nominal = np.stack([job.result()[0] for job in jobs])
        reference = np.sqrt(nominal.mean(1)).mean(1)
        path = out / "tuning.npz"
        np.savez(path, z=DATA[0], x0=DATA[1], P0=DATA[2], truth=DATA[3], nominal=nominal)
        atomic(
            out / "manifest.json",
            dict(
                seed=SEED,
                families=FAMS,
                n=n,
                steps=STEPS,
                reference=reference.tolist(),
                spaces={m: space(m) for m in methods},
                sha256=sha256_file(path),
                workers=args.workers,
                code=sha256_file(Path(__file__)),
                optuna=optuna.__version__,
                numpy=np.__version__,
            ),
        )
        schedule(out, pool, args.workers, reference, methods)


if __name__ == "__main__":
    main()
