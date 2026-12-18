"""2026-11-01 criterion revision: shared-draw formula verification and independent-trajectory summary verification.

Original flattened KS receipts are preserved; this module writes new results to a fresh directory without
re-seeding to cherry-pick passing runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from policykf.datagen.data import Batch, with_initial_covariance
from policykf.datagen.gpu_gen import DeviceGenerator
from policykf.datagen.gpu_gen_validation import FAMILIES, compare, export_specs
from policykf.datagen.model import trackset
from policykf.datagen.noise import NoiseSpec, noisegen


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def shared_draws(p: dict[str, torch.Tensor], T: int, seed: int) -> dict[str, np.ndarray]:
    B = len(p["family_id"])
    rng = np.random.default_rng(seed)
    c = p["nu"].cpu().numpy()[:, None, None] / 2
    return dict(
        uniform_q=rng.random((B, T, 1)),
        uniform_r=rng.random((B, T, 2)),
        uniform_markov_q=rng.random((B, T)),
        uniform_markov_r=rng.random((B, T)),
        normal_w=rng.standard_normal((B, T, 4)),
        normal_v=rng.standard_normal((B, T, 2)),
        normal_skew=rng.standard_normal((B, T, 2)),
        gamma_unit=rng.standard_gamma(np.broadcast_to(c, (B, T, 2))),
    )


class ReplayRandom:
    """Strict draw-injection adapter for NumPy noisegen; verifies draw shapes and call counts."""

    def __init__(self, family: str, draws: dict[str, np.ndarray]):
        self.draws = draws
        self.trace = []
        self.family = family
        self.ir = 0
        self.inorm = 0
        self.random_keys = (
            ("uniform_markov_q", "uniform_markov_r")
            if family == "F13"
            else ()
            if family == "F14"
            else ("uniform_q", "uniform_r")
        )

    def random(self, size):
        key = self.random_keys[self.ir]
        self.ir += 1
        a = self.draws[key]
        if key == "uniform_r":
            a = a[..., : size[-1]]
        assert tuple(a.shape) == tuple(size), (key, a.shape, size)
        self.trace.append([key, list(a.shape)])
        return a.copy()

    def standard_normal(self, size):
        key = ("normal_w", "normal_v", "normal_skew")[self.inorm]
        self.inorm += 1
        a = self.draws[key]
        assert tuple(a.shape) == tuple(size)
        self.trace.append([key, list(a.shape)])
        return a.copy()

    def gamma(self, shape, scale, size):
        a = self.draws["gamma_unit"]
        assert tuple(a.shape) == tuple(size)
        self.trace.append(["gamma_unit", list(a.shape)])
        assert np.allclose(shape * scale, 1.0, rtol=1e-15, atol=0.0)
        return a / shape

    def assert_complete(self):
        assert self.ir == len(self.random_keys)
        assert self.inorm == (3 if self.family == "F8" else 2)


def element_comparison(name: str, a: np.ndarray, b: np.ndarray) -> dict:
    assert a.shape == b.shape, (name, a.shape, b.shape)
    if a.dtype.kind in "biu":
        exact = np.array_equal(a, b)
        return dict(
            quantity=name,
            passed=bool(exact),
            bitwise=bool(exact),
            mismatches=int(np.count_nonzero(a != b)),
        )
    delta = abs(a - b)
    scale = np.maximum(np.maximum(abs(a), abs(b)), np.finfo(np.float64).tiny)
    relative = delta / scale
    worst = np.unravel_index(np.argmax(relative), relative.shape)
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    return dict(
        quantity=name,
        passed=bool(finite and np.all(relative <= 1e-12)),
        max_absolute=float(delta.max()),
        max_element_relative=float(relative.max()),
        relative_l2=float(
            np.linalg.norm((a - b).ravel()) / max(np.linalg.norm(a.ravel()), np.finfo(float).tiny)
        ),
        worst_index=list(map(int, worst)),
        cpu_worst=float(a[worst]),
        device_worst=float(b[worst]),
        finite=finite,
    )


def formula_job(job: tuple) -> dict:
    family, B, T, device, dest = job
    torch.set_num_threads(1)
    start = time.monotonic()
    gen = DeviceGenerator(trackset(), device, 2026110145 + FAMILIES.index(family))
    p = gen.params(B, T, family=family)
    specs = [NoiseSpec(family, v) for v in export_specs(family, p)]
    draws = shared_draws(p, T, 2026110146 + FAMILIES.index(family))
    adapter = ReplayRandom(family, draws)
    cpu = noisegen(specs, gen.model, T, B, adapter, with_latents=True)
    adapter.assert_complete()
    td = {k: torch.as_tensor(v, device=gen.device) for k, v in draws.items()}
    gpu, _ = gen.realize(p, torch.arange(T, device=gen.device)[None].expand(B, -1), draws=td)
    names = [
        "w",
        "v",
        "meas_contam",
        "proc_contam",
        "q_scale",
        "r_scale",
        "bias_true",
        "family_id",
        "ar_coef",
        "r_corr",
    ]
    if family == "F8":
        names += ["skew_precision", "skew_shift"]
    rows = [element_comparison(k, getattr(cpu, k), gpu[k].cpu().numpy()) for k in names]
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "inputs.npz", **draws, **{"param." + k: v.cpu().numpy() for k, v in p.items()})
    np.savez(
        out / "outputs.npz",
        **{"cpu." + k: getattr(cpu, k) for k in names},
        **{"device." + k: gpu[k].cpu().numpy() for k in names},
    )
    write(
        out / "specs.json", dict(status="completed", family=family, specs=[s.params for s in specs])
    )
    r = dict(
        status="completed" if all(r["passed"] for r in rows) else "failed",
        family=family,
        B=B,
        T=T,
        device=device,
        pid=os.getpid(),
        seconds=time.monotonic() - start,
        draw_trace=adapter.trace,
        rows=rows,
    )
    write(out / "event.json", r)
    return r


def trajectory_summaries(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for name in ("w", "v"):
        a = data[name]
        magnitudes = [(f"{name}.abs.channel{c}", abs(a[..., c])) for c in range(a.shape[-1])]
        magnitudes.append((name + ".norm", np.linalg.norm(a, axis=-1)))
        for prefix, aabs in magnitudes:
            out[prefix + ".mean"] = aabs.mean(1)
            out[prefix + ".variance"] = aabs.var(1)
            for q in (0.5, 0.95, 0.99):
                out[prefix + f".P{int(q * 100)}"] = np.quantile(aabs, q, axis=1)
        # Autocorrelation on signed per-channel series after removing trajectory mean; zero-energy defined as 0.
        for c in range(a.shape[-1]):
            centered = a[..., c] - a[..., c].mean(1, keepdims=True)
            for lag in (1, 5, 20):
                left, right = centered[:, :-lag], centered[:, lag:]
                den = np.sqrt((left * left).sum(1) * (right * right).sum(1))
                out[f"{name}.channel{c}.autocorrelation{lag}"] = np.divide(
                    (left * right).sum(1), den, out=np.zeros_like(den), where=den > 0
                )
    for name in ("meas_contam", "proc_contam"):
        a = data[name]
        if a.ndim == 2:
            out[name + ".rate"] = a.mean(1)
        else:
            for c in range(a.shape[-1]):
                out[f"{name}.channel{c}.rate"] = a[..., c].mean(1)
            out[name + ".any_rate"] = a.any(-1).mean(1)
    for name in ("q_scale", "r_scale"):
        a = data[name]
        for c in range(a.shape[-1]):
            for k, fun in (("max", np.max), ("min", np.min), ("mean", np.mean)):
                out[f"{name}.channel{c}.{k}"] = fun(a[..., c], axis=1)
    return out


def trajectory_job(job: tuple) -> dict:
    family, original, dest = job
    start = time.monotonic()
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    p = Path(original) / family / "raw.npz"
    source_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    with np.load(p) as d:
        cpu = trajectory_summaries(
            {
                k: d["cpu." + k]
                for k in ("w", "v", "meas_contam", "proc_contam", "q_scale", "r_scale")
            }
        )
        gpu = trajectory_summaries(
            {
                k: d["device." + k]
                for k in ("w", "v", "meas_contam", "proc_contam", "q_scale", "r_scale")
            }
        )
    rows = [compare(k, cpu[k], gpu[k]) for k in sorted(cpu)]
    np.savez(
        out / "summaries.npz",
        **{"cpu." + k: v for k, v in cpu.items()},
        **{"device." + k: v for k, v in gpu.items()},
    )
    r = dict(
        status="completed" if all(r["passed"] for r in rows) else "failed",
        family=family,
        B=4096,
        T=400,
        source=str(p),
        source_sha256=source_sha,
        reused_original_samples=True,
        pid=os.getpid(),
        seconds=time.monotonic() - start,
        rows=rows,
        failures=[r["quantity"] for r in rows if not r["passed"]],
    )
    write(out / "event.json", r)
    return r


def initial_and_life(out: Path) -> dict:
    B = 4096
    model = trackset()
    gen = DeviceGenerator(model, "cpu", 2026110147)
    # Same uniform integer lifetime range as E6 lanes; samples lifetimes only without full 4000..20000 rollouts.
    rng = np.random.default_rng(2026110148)
    cpu_life = rng.integers(4000, 20001, size=B)
    gpu_life = gen.integer((B,), 4000, 20001).numpy()
    rows = [compare("lifetime", cpu_life, gpu_life)]
    raw = {"cpu.lifetime": cpu_life, "device.lifetime": gpu_life}
    # Public random_p0_v1 entry point, preserving the exact B//4 nominal anchor contract.
    dummy = Batch(
        x_true=np.zeros((B, 1, 4)),
        z=np.zeros((B, 1, 2)),
        x0_hat=np.zeros((B, 4)),
        meas_contam=np.zeros((B, 1, 2), bool),
        proc_contam=np.zeros((B, 1), bool),
        bias_true=np.zeros((B, 1, 2)),
        family_id=np.zeros(B, np.int64),
        q_scale=np.ones((B, 1, 4)),
        r_scale=np.ones((B, 1, 2)),
    )
    cb = with_initial_covariance(dummy, model, [2026110148, 0], "random_p0_v1")
    gb = gen.initials(B, "random_p0_v1")
    for c in range(4):
        a, b = cb.P0_filter[:, c, c], gb["P0_filter"][:, c, c].numpy()
        for label, aa, bb in (
            (f"P0.diag{c}", a, b),
            (f"P0.std{c}", np.sqrt(a), np.sqrt(b)),
            (
                f"x0_error{c}",
                cb.x0_hat[:, c] - model.x0[c],
                gb["x0_hat"][:, c].numpy() - model.x0[c],
            ),
            (
                f"x0_normalized_error{c}",
                (cb.x0_hat[:, c] - model.x0[c]) / np.sqrt(a),
                (gb["x0_hat"][:, c].numpy() - model.x0[c]) / np.sqrt(b),
            ),
        ):
            raw["cpu." + label], raw["device." + label] = aa, bb
            rows.append(compare(label, aa, bb))
    for group in range(4):
        a, b = (cb.p0_group == group).astype(float), (gb["p0_group"].numpy() == group).astype(float)
        label = f"p0_group{group}"
        raw["cpu." + label], raw["device." + label] = a, b
        rows.append(compare(label, a, b))
    # Persistent pool draws independent 25% anchors per new lifetime; matches E6 marginal over first of four candidates per lane.
    gb = gen.initials(B, "random_p0_v1", independent_anchor=True)
    rng = np.random.default_rng(2026110149)
    sig = np.exp(rng.uniform(np.log([3.0, 1.0]), np.log([300.0, 30.0]), (B, 2)))
    anchor = rng.random(B) < 0.25
    sig[anchor] = [100.0, 10.0]
    for c in range(2):
        a, b = sig[:, c], np.sqrt(gb["P0_filter"][:, 2 * c, 2 * c].numpy())
        label = f"stream_P0.std{2 * c}"
        raw["cpu." + label], raw["device." + label] = a, b
        rows.append(compare(label, a, b))
    a, b = anchor.astype(float), (gb["p0_group"].numpy() == 0).astype(float)
    rows.append(compare("stream_anchor", a, b))
    raw["cpu.stream_anchor"], raw["device.stream_anchor"] = a, b
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "raw.npz", **raw)
    r = dict(
        status="completed" if all(r["passed"] for r in rows) else "failed",
        B=B,
        rows=rows,
        failures=[r["quantity"] for r in rows if not r["passed"]],
        anchor_count_cpu=int((cb.p0_group == 0).sum()),
        anchor_count_device=int(raw["device.p0_group0"].sum()),
    )
    write(out / "event.json", r)
    return r


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("formula", "trajectory", "initials"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--original")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--T", type=int, default=400)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    if args.stage == "initials":
        initial_and_life(out)
        return
    if args.device != "cpu" and args.workers != 1:
        raise ValueError("CUDA requires a single owner (workers=1)")
    jobs = [
        (f, args.batch, args.T, args.device, str(out / f))
        if args.stage == "formula"
        else (f, args.original, str(out / f))
        for f in FAMILIES
    ]
    worker = formula_job if args.stage == "formula" else trajectory_job
    results = []
    if args.workers == 1:
        if args.device == "cpu":
            raise ValueError("Per-family CPU verification requires multiprocessing (workers >= 2)")
        results = [worker(j) for j in jobs]
    else:
        if not 2 <= args.workers <= 10:
            raise ValueError("CPU allows at most 10 workers (plus parent/tracker = 12 processes)")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            for fut in as_completed([pool.submit(worker, j) for j in jobs]):
                r = fut.result()
                results.append(r)
                h = dict(
                    status="pending_" + args.stage,
                    completed=len(results),
                    total=15,
                    pids=sorted({r["pid"] for r in results}),
                    utc=time.time(),
                )
                write(out / "heartbeat.json", h)
                print(json.dumps(h), flush=True)
    results.sort(key=lambda r: FAMILIES.index(r["family"]))
    r = dict(
        status="completed" if all(r["status"] == "completed" for r in results) else "failed",
        stage=args.stage,
        device=args.device,
        seconds=time.monotonic() - start,
        workers=args.workers,
        pids=sorted({r["pid"] for r in results}),
        families=results,
        utc=time.time(),
    )
    write(out / "event.json", r)
    print(json.dumps({k: v for k, v in r.items() if k != "families"}), flush=True)


if __name__ == "__main__":
    main()
