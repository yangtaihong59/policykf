"""TPE and paired prediction on distinct streams. Author workers stay in the task venv."""

import argparse
import json
import multiprocessing
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from policykf_bench.l96.filters import DEFAULT, ENSEMBLE, track
from policykf_bench.l96.splits import SPLITS

TRIALS = 40
BOUNDS = {
    "c": (0.3, 200.0),
    "gamma": (0.3, 10.0),
    "quantile": (0.8, 0.9999999),
    "nu": (2.01, 500.0),
    "tau": (0.1, 500.0),
}
worker = None


def work(args):
    global worker
    base, method, params, split, i, dest = args
    path = base / split / f"{i}.npz"
    if method in ENSEMBLE:
        if worker is None:
            root = base.parents[1]
            cmd = [
                str(root / "venv/bin/python"),
                "-IBu",
                str(Path(__file__).with_name("ensemble40.py")),
                str(root),
            ]
            worker = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        payload = [method, str(path), i, SPLITS[split][0], params, str(dest) if dest else ""]
        print(json.dumps(payload), file=worker.stdin, flush=True)
        return float(worker.stdout.readline())
    with np.load(path) as d:
        x, z = d["x"], d["z"]
    start = time.perf_counter()
    pred, flags = track(z, method, params)
    seconds = time.perf_counter() - start
    if dest:
        np.savez(dest, pred=pred, flags=flags, seconds=seconds)
    return float(np.sqrt(np.mean((x - pred) ** 2)))


def tune(base, pool, name):
    if not DEFAULT[name]:
        return {}
    import optuna

    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(
            seed=2026121380 + list(DEFAULT).index(name), n_startup_trials=10
        )
    )
    study.enqueue_trial(DEFAULT[name])

    def objective(trial):
        params = {}
        for k in DEFAULT[name]:
            lo, hi = BOUNDS[k]
            if name in ENSEMBLE:
                lo, hi = 1.0, 150.0
            params[k] = trial.suggest_float(k, lo, hi, log=k != "quantile")
        values = list(
            pool.map(
                work, [(base, name, params, "tune", i, None) for i in range(SPLITS["tune"][1])]
            )
        )
        score = float(np.median(values))
        row = dict(method=name, trial=trial.number, params=params, values=values, median=score)
        (base / "trials" / f"{name}-{trial.number}.json").write_text(json.dumps(row) + "\n")
        print(name, trial.number, params, score, time.ctime(), flush=True)
        return score

    study.optimize(objective, n_trials=TRIALS)
    return study.best_params


def pin(queue):
    os.sched_setaffinity(0, {queue.get()})


def run(base, workers):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    (base / "trials").mkdir()
    dest = base / "controls"
    dest.mkdir()
    cores = sorted(os.sched_getaffinity(0))
    assert len(cores) >= workers
    queue = multiprocessing.Queue()
    for core in cores:
        queue.put(core)
    with ProcessPoolExecutor(max_workers=workers, initializer=pin, initargs=(queue,)) as pool:
        frozen = {name: tune(base, pool, name) for name in DEFAULT}
        (base / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
        for tier, params in (("default", DEFAULT), ("tuned", frozen)):
            for name, p in params.items():
                if tier == "tuned" and not p:
                    continue
                jobs = [
                    (base, name, p, "eval", i, dest / f"{tier}-{name}-{i}.npz")
                    for i in range(SPLITS["eval"][1])
                ]
                values = list(pool.map(work, jobs))
                print(tier, name, np.median(values), time.ctime(), flush=True)
        list(
            pool.map(
                work,
                [
                    (base, "EKF", {}, "clean", i, dest / f"clean-EKF-{i}.npz")
                    for i in range(SPLITS["clean"][1])
                ],
            )
        )
    (dest / "DONE").touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=20)
    args = p.parse_args()
    run(args.base.resolve(), args.workers)
