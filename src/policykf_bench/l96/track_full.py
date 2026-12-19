"""Paired 100-dimensional Lorenz-96 trajectories and full-covariance EKF controls."""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from policykf.core.features import evidence_threshold
from policykf_bench.baselines.huber import hkf_update
from policykf_bench.baselines.stkf import apivbkf_1_update
from policykf_bench.baselines.wolf import wolf_update
from policykf_bench.l96.lorenz import DT, SEED, D, evaluation, rk4


def track(z, name):
    I = np.eye(D)
    x = np.zeros((1, D))
    P = I[None]
    hist = []
    threshold = evidence_threshold(D)
    for y in z[:, None]:
        x, J = rk4(x, tangent=True)
        P = J @ P @ J.swapaxes(-1, -2) + DT**2 * I
        if name == "Huber":
            x, P, *_ = hkf_update(x, P, I, y, I, 1.345, 50)
        elif name == "VB":
            x, P, *_ = apivbkf_1_update(x, P, I, y, I, 50, 5.0, 5.0, 4.0)
        elif name == "WoLF-IMQ":
            x, P = wolf_update(x, P, y - x, I, I)
        elif name in ("EKF", "Gate"):
            S = P + I
            r = (y - x)[0]
            if name == "EKF" or r @ np.linalg.solve(S[0], r) <= threshold:
                K = np.linalg.solve(S, P).swapaxes(-1, -2)
                x = x + (K @ r)
                P = K  # R=H=I, so P+ = (I-K)P- = K
        else:
            raise ValueError(name)
        P = (P + P.swapaxes(-1, -2)) * 0.5
        hist.append(x[0])
    return np.stack(hist)


def work(task, dest, seed):
    i, name = task
    start = time.perf_counter()
    if name == "draw":
        data = evaluation(i, seed)
        np.savez(dest / f"{i}.npz", **data)
    else:
        with np.load(dest / f"{i}.npz") as d:
            z = d["z"]
        pred = track(z, name)
        np.savez(dest / f"{name}-{i}.npz", pred=pred, seconds=time.perf_counter() - start)
    return i, name, os.getpid(), time.perf_counter() - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    a.dest.mkdir(exist_ok=False, parents=True)
    n = 2 if a.pilot else 20
    seed = SEED + int(a.pilot)
    with ProcessPoolExecutor(a.workers) as pool:
        for methods in [("draw",), ("VB", "Huber", "EKF", "Gate", "WoLF-IMQ")]:
            tasks = [(i, m) for m in methods for i in range(n)]
            for k, r in enumerate(pool.map(partial(work, dest=a.dest, seed=seed), tasks)):
                print(k + 1, len(tasks), *r, flush=True)


if __name__ == "__main__":
    main()
