"""Separate 15-family tuning and test sets for the validation-selected L96 model."""

import argparse
import json
import multiprocessing as mp
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from policykf.datagen.noise import FAMILY_IDS
from policykf_bench.l96.compare import BOUNDS, TRIALS, pin
from policykf_bench.l96.families import CONTROLS, NAMES, fingerprint, single
from policykf_bench.l96.filters import DEFAULT
from policykf_bench.l96.fit import VAL_SEED
from policykf_bench.l96.lorenz import training
from policykf_bench.l96.model import CAP, SEED, D, T
from policykf_bench.l96.splits import SPLITS

SETS = {"tune": (2031100000, 16), "test": (2031200000, 64)}
KEYS = ("x0", "var0", "z", "x_true")
PRIOR = dict(train=SEED, validation=VAL_SEED, **{k: v[0] for k, v in SPLITS.items()})


def write(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save(path, **arrays):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)


def generate(args):
    seed, n, family = args
    _, d = training(seed, FAMILY_IDS[family], n, dim=D, cap=CAP, family=family)
    d["push_t"].fill(-1)
    assert d["valid"].all() and (d["push_t"] == -1).all()
    return {k: d[k] for k in KEYS}


def groups(data, n):
    # Same two batches of families as families40.datasets, including separate F10m.
    return [
        {k: torch.from_numpy(data[k][s]) for k in KEYS} for s in (slice(None, -n), slice(-n, None))
    ]


def grids(name, frozen):
    if name == "EKF":
        return [{}]
    values = [DEFAULT[name], frozen[name]]
    if name == "VB":
        lo, hi = BOUNDS["nu"]
        a, b = BOUNDS["tau"]
        values = [dict(p, max_iter=50) for p in values]
        values.extend(
            dict(nu=nu, tau=tau, max_iter=m)
            for nu, tau, m in product([lo, 5.0, 20.0, 100.0, hi], [a, 4.0, b], [3, 10, 50])
        )
    else:
        (key,) = DEFAULT[name]
        lo, hi = BOUNDS[key]
        if name == "Gate":
            # Resolve the upper tail and include both original endpoints exactly.
            grid = [lo, *(1 - np.geomspace(1 - lo, 1 - hi, TRIALS)[1:-1]), hi, 1 - 1e-10, 1 - 1e-15]
        else:
            grid = np.geomspace(lo, hi, TRIALS)
        values.extend({key: float(x)} for x in grid)
    return [p for i, p in enumerate(values) if p not in values[:i]]


def diverged(tail, flags):
    return (tail > 9) | (flags[:, 2] != 0)


def rank(row):
    failed = diverged(row["tail"], row["flags"])
    return float(np.median(np.where(failed, np.inf, row["rmse"]))), int(failed.sum())


def compute(job):
    method, p, i, z, x, v, truth = job
    try:
        mse, flags, seconds = single((method, p, z, x, v, truth))
    except Exception as exc:
        raise RuntimeError((method, p, i)) from exc
    return i, mse, flags, seconds, os.getpid(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def batch(pool, method, p, data):
    jobs = (
        (method, p, i, z, x, v.item(), truth)
        for i, (x, v, z, truth) in enumerate(zip(*(data[k] for k in KEYS), strict=True))
    )
    rows = list(map(compute, jobs) if pool is None else pool.map(compute, jobs))
    ids, mse, flags, seconds, pids, rss = zip(*rows, strict=True)
    assert list(ids) == list(range(len(data["z"])))
    mse, flags = np.stack(mse), np.stack(flags)
    assert mse.shape == (len(ids), T) and np.isfinite(mse).all()
    assert flags.shape == (len(ids), 3) and np.isin(flags[:, 2], [0, 1]).all()
    return dict(
        rmse=mse.mean(1) ** 0.5,
        tail=mse[:, -50:].mean(1),
        flags=flags,
        seconds=seconds,
        pids=pids,
        peak_kib=max(rss),
    )


def prepare(base, pool, frozen):
    assert len({s for s, _ in SETS.values()} | set(PRIOR.values())) == len(SETS) + len(PRIOR)
    manifest = dict(
        prior=PRIOR,
        dim=D,
        steps=T,
        cap=CAP,
        push=False,
        family_ids={k: FAMILY_IDS[k] for k in NAMES},
        splits={},
        rng="numpy.default_rng([seed, family_id]), within-family row 0..n-1",
        grid={k: grids(k, frozen) for k in ("EKF", *CONTROLS)},
    )
    for split, (seed, n) in SETS.items():
        parts = list(pool.map(generate, [(seed, n, f) for f in NAMES]))
        data = {k: np.concatenate([g[k] for g in parts]) for k in KEYS}
        sha = fingerprint(groups(data, n))
        assert data["z"].shape == (len(NAMES) * n, T, D)
        save(base / f"{split}.npz", **data)
        manifest["splits"][split] = dict(seed=seed, per_family=n, sha=sha)
        print(split, n, sha, flush=True)
    write(base / "manifest.json", manifest)


def dataset(base, split):
    manifest = json.loads((base / "manifest.json").read_text())
    seed, n = SETS[split]
    with np.load(base / f"{split}.npz") as source:
        data = {k: source[k] for k in KEYS}
    sha = fingerprint(groups(data, n))
    assert manifest["splits"][split] == dict(seed=seed, per_family=n, sha=sha)
    assert list(manifest["family_ids"]) == list(NAMES)
    return data, sha


def run(base, mode, workers):
    cores = sorted(os.sched_getaffinity(0))
    assert 2 <= workers <= min(len(cores), 28)
    torch.set_num_threads(1)
    q = mp.Queue()
    for core in cores:
        q.put(core)
    frozen = json.loads((base.parent / "l96-40c/frozen.json").read_text())
    with ProcessPoolExecutor(max_workers=workers, initializer=pin, initargs=(q,)) as pool:
        if mode == "pilot":
            tiny = generate((2031000000, 6, "F9"))
            p = {"nu": 5.0, "tau": 4.0, "max_iter": 3}
            par = batch(pool, "VB", p, tiny)
            assert len(set(par["pids"])) >= 2
            ref = batch(None, "VB", p, tiny)
            for k in ("rmse", "tail", "flags"):
                np.testing.assert_array_equal(par[k], ref[k])
            print("serial == parallel", par["pids"], par["peak_kib"], "KiB")
            return
        if mode == "prepare":
            assert not (base / "manifest.json").exists()
            prepare(base, pool, frozen)
            return
        grid = json.loads((base / "manifest.json").read_text())["grid"]
        assert grid == {k: grids(k, frozen) for k in ("EKF", *CONTROLS)}
        data, sha = dataset(base, mode)
        if mode == "test":
            best = json.loads((base / "frozen-15.json").read_text())
            grid = {k: [best[k], frozen[k]] for k in CONTROLS}
        folder = base / mode
        folder.mkdir(exist_ok=True)
        chosen = {}
        start = perf_counter()
        total = sum(map(len, grid.values()))
        completed = 0
        for name, candidates in grid.items():
            scores = []
            for i, p in enumerate(candidates):
                path = folder / f"{name}-{i}.npz"
                if path.exists():
                    with np.load(path) as old:
                        row = dict(old)
                    assert row["sha"] == sha and json.loads(str(row["params"])) == p
                    assert row["rmse"].shape == row["tail"].shape == (len(data["z"]),)
                    assert row["flags"].shape == (len(data["z"]), 3)
                    assert all(np.isfinite(row[k]).all() for k in ("rmse", "tail", "flags"))
                else:
                    row = batch(pool, name, p, data)
                    assert len(set(row["pids"])) >= 2
                    save(path, **row, sha=sha, params=json.dumps(p))
                scores.append(rank(row))
                completed += 1
                elapsed = perf_counter() - start
                print(
                    mode,
                    name,
                    i,
                    p,
                    scores[-1],
                    f"{completed}/{total}",
                    f"workers={len(set(row['pids']))}/{workers} elapsed={elapsed:.1f}s",
                    f"tracks/s={completed * len(data['z']) / elapsed:.2f}",
                    f"ETA={(total - completed) * elapsed / completed:.0f}s",
                    flush=True,
                )
            if mode == "tune":
                chosen[name] = candidates[min(range(len(scores)), key=scores.__getitem__)]
        if mode == "tune":
            write(base / "frozen-15.json", chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("mode", choices=["pilot", "prepare", "tune", "test"])
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    run(args.base.resolve(), args.mode, args.workers)
