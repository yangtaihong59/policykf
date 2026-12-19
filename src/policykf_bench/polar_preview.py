"""Paired smoke evaluation on fresh range-bearing measurements, no pool reader."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from policykf.core import RunConfig, load_checkpoint, run
from policykf.core.checkpoint import sha256_file
from policykf.core.features import evidence_threshold
from policykf.datagen.data import fixed_set, train_mix
from policykf.datagen.measurement import Measurement
from policykf.datagen.model import trackset
from policykf_bench.baselines import apivbkf_1_run, hkf_run, kf_run
from policykf_bench.metrics import fixed_errors, nees, position_metrics

N = 64
STEPS = 400
MIX = "balanced_persistence_f10m_v1"
FAMILIES = tuple(train_mix(MIX)) + ("clean",)
BASELINES = {
    "EKF": kf_run,
    "Gate": partial(kf_run, gate=evidence_threshold(2)),
    "Huber": hkf_run,
    "RSTKF": apivbkf_1_run,
    "Sage-Husa": partial(kf_run, forgetting=0.99),
}


def score(truth, x, P):
    """Per-trajectory errors and per-step position NEES, retaining every lane."""
    error = (x - truth)[..., ::2]
    err2 = fixed_errors(np.square(error).sum(-1), np.isfinite(x).all((1, 2)))
    values = nees(error, P[..., ::2, ::2])
    stats = position_metrics(err2)
    stats.update(
        rmse_mean_m=np.sqrt(err2.mean(1)).mean(),
        position_nees=values.mean(),
        invalid_nees=int((~np.isfinite(values)).sum()),
    )
    return stats, err2, values


@torch.no_grad()
def evaluate_cell(family, *, checkpoint, out, seed, clean_seed):
    net, payload = load_checkpoint(checkpoint)
    net.eval()
    model = trackset(**payload["config"]["model"])
    if model.measurement is not Measurement.RANGE_BEARING:
        raise ValueError("expected a range-bearing checkpoint")
    cell_seed = clean_seed if family == "clean" else seed
    sensor_family = "F9" if family == "clean" else family
    d = fixed_set(model, (sensor_family,), N, STEPS, cell_seed, p0_profile="random_p0_v1")
    truth = d.x_true
    radii = np.linalg.norm(truth[..., ::2], axis=-1)
    if (
        truth.shape != (N, STEPS, 4)
        or not np.isfinite(radii).all()
        or radii.min() < 100
        or not np.isfinite(d.z).all()
        or not np.all(np.abs(d.z[..., 1]) <= np.pi)
    ):
        raise ValueError(f"bad geometry or observations in {family}")
    inputs = (model, d.z, d.x0_hat)
    arrays = dict(truth=truth, z=d.z, x0_hat=d.x0_hat, P0=d.P0_filter)
    rows = []

    def record(name, x, P):
        stats, err2, values = score(truth, x, P)
        rows.append(dict(family=family, seed=cell_seed, method=name, **stats))
        arrays[name + "_err2"] = err2
        arrays[name + "_nees"] = values
        arrays[name + "_x"] = x

    for name, method in BASELINES.items():
        result = method(*inputs, P0=d.P0_filter)
        record(name, result.x, result.P)
        if name == "EKF" and family == "clean":
            obs = model.measurement
            prior = np.concatenate([d.x0_hat[:, None], result.x[:, :-1]], axis=1) @ model.F.T
            tangent = (obs.jacobian(prior, model.H) @ (truth - prior)[..., None])[..., 0]
            arrays["remainder"] = obs.residual(
                obs.h(truth, model.H) - obs.h(prior, model.H) - tangent
            ) / np.sqrt(model.R0.diagonal())
            arrays["state_nees"] = nees(result.x - truth, result.P)
    policy = run(net, *inputs, RunConfig(influence_cap=100.0), P0=d.P0_filter)
    if policy.status.any():
        raise ArithmeticError(f"KF solve failed in {family}")
    x = policy.x.numpy()
    record("PolicyKF", x, policy.P_rep.numpy())
    arrays["recursive_nees"] = nees((x - truth)[..., ::2], policy.P.numpy()[..., ::2, ::2])
    arrays["guard"] = policy.guard_changed.numpy()
    path = out / f"{family}.npz"
    np.savez_compressed(path, **arrays)
    print(f"{family}: {len(rows)} methods, min range {radii.min():.1f} m", flush=True)
    return rows, sha256_file(path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m policykf_bench polar-preview", description=__doc__
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--clean-seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    _, payload = load_checkpoint(args.checkpoint)
    cfg = payload["config"]
    if len({args.seed, args.clean_seed, cfg["seed"], cfg["recipe"]["val"]["seed"]}) != 4:
        raise ValueError("training, validation, prior and clean seeds must be distinct")
    args.out.mkdir(parents=True, exist_ok=False)
    cell = partial(
        evaluate_cell,
        checkpoint=args.checkpoint,
        out=args.out,
        seed=args.seed,
        clean_seed=args.clean_seed,
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(cell, FAMILIES))
    rows = [row for cell_rows, _ in results for row in cell_rows]
    with (args.out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(
        checkpoint_sha256=sha256_file(args.checkpoint),
        seed=args.seed,
        clean_seed=args.clean_seed,
        n=N,
        steps=STEPS,
        files={f: result[1] for f, result in zip(FAMILIES, results, strict=True)},
    )
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
