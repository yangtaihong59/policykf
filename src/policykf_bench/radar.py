"""Paired CT7 evaluation on new draws only. One common geometry denominator per truth."""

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
from policykf.datagen.model import Measurement, trackset
from policykf.datagen.turn import visible
from policykf_bench.baselines import apivbkf_1_run, hkf_run, kf_run
from policykf_bench.baselines.ckf import ckf_run
from policykf_bench.baselines.wolf import wolf_run
from policykf_bench.metrics import fixed_errors, nees

FAMILIES = (*train_mix("balanced_persistence_f10m_v1"), "clean")
BASELINES = {
    "EKF": kf_run,
    "Gate": partial(kf_run, gate=evidence_threshold(3)),
    "Huber": hkf_run,
    "VB": apivbkf_1_run,
    "Sage-Husa": partial(kf_run, forgetting=0.99),
    "CKF": ckf_run,
}
WOLF = {"WoLF-IMQ": wolf_run, "WoLF-MD": partial(wolf_run, md=True)}
METHODS = (*BASELINES, *WOLF, "PolicyKF")
N, STEPS = 256, 105


def metrics(e2, variance, values):
    normalized = e2 / variance
    rmse, scaled = (np.sqrt(a.mean(1)) for a in (e2, normalized))
    return dict(
        n=len(rmse),
        median_m=np.median(rmse),
        mean_m=rmse.mean(),
        median_norm=np.median(scaled),
        mean_norm=scaled.mean(),
        divergent=int((normalized[:, -50:].mean(1) > 9).sum()),
        over100=int((e2[:, -50:].mean(1) > 10000).sum()),
        nees=values.mean(),
        invalid_nees=int((~np.isfinite(values)).sum()),
        nonfinite=int((~np.isfinite(rmse)).sum()),
    )


@torch.no_grad()
def evaluate_cell(family, *, checkpoint, out, seed, clean_seed, frozen=None):
    net, payload = load_checkpoint(checkpoint)
    net.eval()
    m = trackset(**payload["config"]["model"])
    if m.measurement is not Measurement.RADAR:
        raise ValueError("expected CT7 checkpoint")
    cell_seed = clean_seed if family == "clean" else seed
    d = fixed_set(
        m, ("F9" if family == "clean" else family,), N, STEPS, cell_seed, p0_profile="random_p0_v1"
    )
    if (
        d.x_true.shape != (N, STEPS, 7)
        or not visible(d.x_true).all()
        or not np.isfinite(d.z).all()
        or not np.isfinite(d.x_true).all()
        or not ((d.z[..., 1] > -np.pi) & (d.z[..., 1] <= np.pi)).all()
    ):
        raise ValueError("invalid batch")
    radius = np.linalg.norm(d.x_true[..., m.pos], axis=-1)
    r, az, el = m.R0.diagonal()
    variance = r + radius**2 * (az + el)
    args = m, d.z, d.x0_hat
    arrays = dict(
        truth=d.x_true,
        z=d.z,
        P0=d.P0_filter,
        x0=d.x0_hat,
        redraws=d.redraws,
        radius=radius,
        variance=variance,
    )
    rows = []

    def record(name, x, P):
        err = (x - d.x_true)[..., m.pos]
        e2 = fixed_errors(np.square(err).sum(-1), np.isfinite(x).all((1, 2)))
        cov = P[..., :6:2, :6:2]
        values = nees(err, cov)
        arrays.update(
            {name + "_x": x, name + "_err2": e2, name + "_nees": values, name + "_cov": cov}
        )
        rows.append(
            dict(family=family, method=name, seed=cell_seed, **metrics(e2, variance, values))
        )

    for name, method in {**BASELINES, **WOLF}.items():
        result = method(*args, P0=d.P0_filter)
        record(name, result.x, result.P)
    if frozen is not None:
        from dataclasses import replace

        for name, method in WOLF.items():
            for tier, key in (
                ("joint", "joint"),
                ("family", "F9" if family == "clean" else family),
            ):
                params = frozen[f"{name}-{key}"]
                scaled = replace(m, Q0=m.Q0 * params["q"], R0=m.R0 * params["r"])
                result = method(scaled, d.z, d.x0_hat, P0=d.P0_filter, c=params["c"])
                record(f"{tier}_{name}", result.x, result.P)
    policy = run(net, *args, RunConfig(influence_cap=100.0), P0=d.P0_filter)
    if policy.status.any():
        raise ArithmeticError("failed policy SPD solve")
    record("PolicyKF", policy.x.numpy(), policy.P_rep.numpy())
    arrays["recursive_nees"] = nees(
        (policy.x.numpy() - d.x_true)[..., m.pos], policy.P.numpy()[..., :6:2, :6:2]
    )
    for key, attr in (
        ("guard_changed", "guard_changed"),
        ("lam", "lam_act"),
        ("alpha", "alpha"),
        ("s", "s"),
        ("log_gamma", "log_gamma"),
        ("b", "b"),
    ):
        arrays[key] = getattr(policy, attr).numpy()
    path = out / f"{family}.npz"
    np.savez(path, **arrays)
    print(f"evaluated {family} {len(rows)} methods, {d.redraws.sum()} rejected", flush=True)
    return rows, sha256_file(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--clean-seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--wolf-frozen", type=Path)
    args = parser.parse_args()
    _, payload = load_checkpoint(args.checkpoint)
    cfg = payload["config"]
    if len({args.seed, args.clean_seed, cfg["seed"], cfg["recipe"]["val"]["seed"]}) != 4:
        raise ValueError("all four seeds must be distinct")
    args.out.mkdir(parents=True, exist_ok=False)
    cell = partial(
        evaluate_cell,
        checkpoint=args.checkpoint,
        out=args.out,
        seed=args.seed,
        clean_seed=args.clean_seed,
        frozen=json.loads(args.wolf_frozen.read_text()) if args.wolf_frozen else None,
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
        updates=payload["updates"],
        seed=args.seed,
        clean_seed=args.clean_seed,
        n=N,
        steps=STEPS,
        files={f: result[1] for f, result in zip(FAMILIES, results, strict=True)},
    )
    if args.wolf_frozen:
        meta["wolf_sha256"] = sha256_file(args.wolf_frozen)
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
