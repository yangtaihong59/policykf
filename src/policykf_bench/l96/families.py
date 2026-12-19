"""Paired comparisons on the original validation split, F10m and the clean set."""

import argparse
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from policykf.datagen.noise import FAMILY_IDS
from policykf_bench.l96.compare import pin, work
from policykf_bench.l96.diagnose import FAMILIES, Actions
from policykf_bench.l96.filters import track
from policykf_bench.l96.fit import VAL_SEED, validation
from policykf_bench.l96.lorenz import training
from policykf_bench.l96.model import CAP, D, T
from policykf_bench.l96.policy import load, predict

NAMES = (*FAMILIES, "F10m")
CONTROLS = ("Huber", "Gate", "VB", "IMQ")
N = len(NAMES) * 64


def datasets():
    _, extra = training(VAL_SEED, FAMILY_IDS["F10m"], 64, dim=D, cap=CAP, family="F10m")
    extra["push_t"].fill(-1)
    for group in (validation(), extra):
        assert group["valid"].all() and (group["push_t"] == -1).all()
        yield {k: torch.as_tensor(group[k]) for k in ("x0", "var0", "z", "x_true")}


def summarize(mse, flags):
    assert mse.shape == (N, T) and np.isfinite(mse).all()
    assert flags.shape == (N, 3) and np.isin(flags[:, 2], [0, 1]).all()
    return dict(rmse=mse.mean(1) ** 0.5, tail=mse[:, -50:].mean(1), flags=flags)


def fingerprint(groups):
    h = hashlib.sha256()
    for g in groups:
        for value in g.values():
            h.update(value.numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def paired_predictions(agent, groups):
    errors, flags = [], []
    for group in groups:  # preserve the 128-track final batch of the original 896
        for j in range(0, len(group["z"]), 256):
            d = {k: a[j : j + 256].cuda() for k, a in group.items()}
            x, counters = predict(agent, d["z"], init=d)
            assert not counters[:, 4].any()
            errors.append((x - d["x_true"]).square().mean(-1))
            flags.append(counters)
    counts = torch.cat(flags).cpu().numpy()
    mse = torch.cat(errors)
    return mse, counts


@torch.no_grad()
def policies(base):
    net = load(base, "cuda")
    assert net.leaky_bias
    groups = list(datasets())
    sha = fingerprint(groups)
    best = json.loads((base / "fit/DONE").read_text())["best"]["update"]
    for method, agent, reference in (
        ("EKF", Actions(None), base / "nominal.npz"),
        ("PolicyKF", net, base / f"fit/val-{best}.npz"),
    ):
        mse, counts = paired_predictions(agent, groups)
        with np.load(reference) as ref:
            n = len(ref["rmse"])
            np.testing.assert_array_equal(counts[:n, 0], ref["length"])
            np.testing.assert_allclose(
                mse[:n].mean(1).sqrt().cpu().numpy(), ref["rmse"], rtol=1e-12
            )
        result = summarize(mse.cpu().numpy(), counts[:, 1:4])
        np.savez(base / f"val15-{method}.npz", **result, sha=sha)
        print(method, sha, np.median(result["rmse"]), counts.sum(0), flush=True)


def single(args):
    method, params, z, x0, var0, truth = args
    start = perf_counter()
    pred, flags = track(z, method, params, x0=x0, var0=var0)
    return ((pred - truth) ** 2).mean(1), flags, perf_counter() - start


def controls(base, workers):
    params = json.loads((base / "frozen.json").read_text())
    groups = list(datasets())
    sha = fingerprint(groups)
    cores = sorted(os.sched_getaffinity(0))
    assert len(cores) >= workers
    q = multiprocessing.Queue()
    for core in cores:
        q.put(core)
    with ProcessPoolExecutor(max_workers=workers, initializer=pin, initargs=(q,)) as pool:
        for method in CONTROLS:
            dest = base / f"val15-{method}.npz"
            if dest.exists():
                with np.load(dest) as old:
                    assert old["sha"] == sha and old["rmse"].shape == (N,)
                continue
            jobs = (
                (method, params[method], z, x, v.item(), truth)
                for g in groups
                for z, x, v, truth in zip(*(g[k].numpy() for k in ("z", "x0", "var0", "x_true")))
            )
            rows = []
            for row in pool.map(single, jobs):
                rows.append(row)
                if len(rows) % 64 == 0:
                    print(method, len(rows), flush=True)
            mse, flags, times = zip(*rows)
            result = summarize(np.stack(mse), np.stack(flags))
            np.savez(dest, **result, seconds=times, sha=sha)
            print(method, sha, np.median(result["rmse"]), result["flags"].sum(0), flush=True)
        dest = base / "clean-controls"
        dest.mkdir(exist_ok=True)
        for method, p in params.items():
            if method == "EKF":
                continue
            jobs = [
                (base, method, p, "clean", i, dest / f"{method}-{i}.npz")
                for i in range(50)
                if not (dest / f"{method}-{i}.npz").exists()
            ]
            scores = list(pool.map(work, jobs))
            print("clean", method, len(scores), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("mode", choices=["cpu", "cuda"])
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    base = args.base.resolve()
    audit = json.loads((base / "audit.json").read_text())
    assert audit["best_sha256"] == hashlib.sha256((base / "fit/best.pt").read_bytes()).hexdigest()
    if args.mode == "cuda":
        policies(base)
    else:
        controls(base, args.workers)
