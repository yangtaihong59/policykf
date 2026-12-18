"""Standalone verification entry point for the device generator; fixed raw KS/4SE gate with no re-seeding or metric cherry-picking.

Use --device cpu for CPU staging; true CUDA verification requires --device cuda explicitly.
For data sharing latent parameters across a trajectory, moment SEs are estimated at the trajectory cluster
level; raw two-sample KS statistics are still reported in full.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from scipy.stats import ks_2samp

from policykf.datagen.gpu_gen import DeviceGenerator
from policykf.datagen.model import trackset
from policykf.datagen.noise import noisegen, noiseset

FAMILIES = tuple(f"F{i}" for i in range(1, 15)) + ("F10m",)


def export_specs(f: str, params: dict[str, torch.Tensor]) -> list[dict]:
    """Explicit device readback for verification/auditing only; never called on the generator hot path."""
    p = {k: v.cpu().numpy() for k, v in params.items()}
    out = []
    for i in range(len(p["family_id"])):

        def mix(j):
            return dict(p=float(p["p"][i, j]), kappa=float(p["kappa"][i, j]))

        def cos():
            return {k: float(p[k][i]) for k in ("cq0", "cq1", "cr0", "cr1")}

        def bias():
            n = int(p["bias_nsw"][i])
            r = int(p["ramp_len"][i])
            return dict(
                mode="step" if r == 1 else "ramp",
                ramp_len=r,
                switch=p["bias_starts"][i, :n].tolist(),
                levels=p["bias_levels"][i, : n + 1].tolist(),
            )

        if f in ("F1", "F6"):
            r = mix(1)
        elif f == "F2":
            r = mix(0)
        elif f == "F3":
            r = dict(p=p["p3"][i].tolist(), kappa=p["k3"][i].tolist())
        elif f == "F4":
            r = {}
            for side in ("proc", "meas"):
                n = int(p[side + "_nseg"][i])
                r[side] = dict(
                    starts=p[side + "_starts"][i, :n].tolist(),
                    p=p[side + "_p"][i, :n].tolist(),
                    kappa=p[side + "_k"][i, :n].tolist(),
                )
        elif f == "F5":
            r = bias()
        elif f in ("F7", "F12"):
            r = cos()
        elif f == "F8":
            r = dict(p=float(p["skew_p"][i]), delta=p["delta"][i].tolist(), nu=float(p["nu"][i]))
        elif f == "F9":
            r = {}
        elif f in ("F10", "F10m"):
            combo = "none" if p["iid"][i] else ("F5", "F6", "F7")[int(p["combo"][i])]
            r = dict(
                proc=mix(0),
                meas=mix(1),
                combo=combo,
                extra={}
                if combo == "none"
                else bias()
                if combo == "F5"
                else dict(a=float(p["ar"][i]))
                if combo == "F6"
                else cos(),
            )
        elif f == "F11":
            n = int(p["rate_nseg"][i])
            sides = [("meas", "proc", "both")[j] for j in p["rate_side"][i, :n]]
            r = dict(
                segments=[
                    [
                        int(p["rate_starts"][i, j]),
                        float(p["rate_p"][i, j]) if sides[j] != "proc" else 0.0,
                        float(p["rate_p"][i, j]) if sides[j] != "meas" else 0.0,
                        float(p["rate_k"][i, j]),
                    ]
                    for j in range(n)
                ],
                sides=sides,
            )
        elif f == "F13":
            r = dict(
                p=float(p["persist_p"][i]),
                length=float(p["length"][i]),
                kappa=float(p["persist_k"][i]),
                side=("meas", "proc", "both")[int(p["persist_side"][i])],
            )
        elif f == "F14":
            r = dict(
                mode=("q", "r", "async")[int(p["step_mode"][i])],
                q_cut=int(p["q_cut"][i]),
                r_cut=int(p["r_cut"][i]),
                q_levels=p["q_levels"][i].tolist(),
                r_levels=p["r_levels"][i].tolist(),
            )
        else:
            raise ValueError(f)
        if f == "F6":
            r["a"] = float(p["ar"][i])
        out.append(r)
    return out


CODES = dict(step=0, ramp=1, meas=0, proc=1, both=2, none=3, F5=0, F6=1, F7=2, q=0, r=1, async_=2)
CODES["async"] = 2


def latent_columns(specs: list[dict], T: int) -> dict[str, np.ndarray]:
    cols = {}

    def add(key, x):
        cols.setdefault(key, []).append(float(CODES[x] if isinstance(x, str) else x))

    def walk(key, x):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(key + "." + k if key else k, v)
        elif isinstance(x, (tuple, list)):
            add(key + ".count", len(x))
            for i, v in enumerate(x):
                walk(key + "." + str(i), v)
        else:
            add(key, x)

    for s in specs:
        walk("", s)
        for side in ("proc", "meas"):
            if isinstance(s.get(side), dict) and "starts" in s[side]:
                starts = list(s[side]["starts"])
                walk(side + ".segment_lengths", np.diff(starts + [T]).tolist())
        if "segments" in s:
            walk("segment_lengths", np.diff([v[0] for v in s["segments"]] + [T]).tolist())
        if "switch" in s:
            walk("bias_segment_lengths", np.diff([0] + list(s["switch"]) + [T]).tolist())
    return {k: np.array(v, dtype=np.float64) for k, v in cols.items()}


def compare(key: str, a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite " + key)
    aa, bb = a.reshape(-1), b.reshape(-1)
    stat = ks_2samp(aa, bb, method="asymp")
    ma, mb = float(aa.mean()), float(bb.mean())
    va, vb = float(aa.var()), float(bb.var())

    def influence_se(x, mean):
        # Independent unit is the trajectory; raw per-step arrays are kept for KS, while moments use trajectory-level influence functions.
        rows = x.reshape(x.shape[0], -1)
        m = rows.mean(1)
        v = ((rows - mean) ** 2).mean(1)
        return float(m.var(ddof=1) / len(m)), float(v.var(ddof=1) / len(v))

    sm1, sv1 = influence_se(a, ma)
    sm2, sv2 = influence_se(b, mb)
    sm, sv = np.sqrt(sm1 + sm2), np.sqrt(sv1 + sv2)
    zm = abs(ma - mb) / sm if sm else (0.0 if ma == mb else float("inf"))
    zv = abs(va - vb) / sv if sv else (0.0 if va == vb else float("inf"))
    return dict(
        quantity=key,
        n_cpu=len(aa),
        n_device=len(bb),
        ks_statistic=float(stat.statistic),
        ks_p=float(stat.pvalue),
        cpu_mean=ma,
        device_mean=mb,
        cpu_variance=va,
        device_variance=vb,
        mean_se=float(sm),
        variance_se=float(sv),
        mean_z=float(zm),
        variance_z=float(zv),
        passed=bool(stat.pvalue >= 1e-3 and zm <= 4 and zv <= 4),
    )


def family_job(job: tuple) -> dict:
    f, B, T, seed, device, dest = job
    torch.set_num_threads(1)
    started = time.monotonic()
    model = trackset()
    rng = np.random.default_rng([seed, FAMILIES.index(f), 0])
    specs = [noiseset(f, rng, model, T) for _ in range(B)]
    cn = noisegen(specs, model, T, B, rng, with_latents=True)
    gen = DeviceGenerator(model, device, seed + FAMILIES.index(f) * 1009)
    gp = gen.params(B, T, family=f)
    gn, _ = gen.realize(gp, torch.arange(T, device=gen.device)[None].expand(B, -1))
    cpu_specs = [s.params for s in specs]
    gpu_specs = export_specs(f, gp)
    ac, bc = latent_columns(cpu_specs, T), latent_columns(gpu_specs, T)
    if ac.keys() != bc.keys():
        raise ValueError(
            (f, "latent columns mismatch", ac.keys() - bc.keys(), bc.keys() - ac.keys())
        )
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "specs_cpu.json").write_text(json.dumps(cpu_specs) + "\n")
    (dest / "specs_device.json").write_text(json.dumps(gpu_specs) + "\n")
    rows = []
    for k in sorted(ac):
        rows.append(compare("latent." + k, ac[k], bc[k]))
    raw = {
        **{"cpu.latent." + k: v for k, v in ac.items()},
        **{"device.latent." + k: v for k, v in bc.items()},
    }
    for name in (
        "w",
        "v",
        "meas_contam",
        "proc_contam",
        "q_scale",
        "r_scale",
        "bias_true",
        "ar_coef",
    ):
        a = getattr(cn, name)
        b = gn[name].cpu().numpy()
        raw["cpu." + name], raw["device." + name] = a, b
        if name in ("w", "v"):
            for c in range(a.shape[-1]):
                rows.append(compare(name + f".abs.channel{c}", abs(a[..., c]), abs(b[..., c])))
            rows.append(
                compare(name + ".norm", np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1))
            )
        elif name in ("meas_contam", "proc_contam"):
            rows.append(compare(name + ".labels", a, b))
            rows.append(
                compare(
                    name + ".trajectory_rate", a.reshape(B, -1).mean(1), b.reshape(B, -1).mean(1)
                )
            )
        elif a.ndim == 3:
            for c in range(a.shape[-1]):
                rows.append(compare(name + f".channel{c}", a[..., c], b[..., c]))
        else:
            rows.append(compare(name, a, b))
    np.savez(dest / "raw.npz", **raw)
    result = dict(
        status="completed" if all(r["passed"] for r in rows) else "failed",
        family=f,
        device=device,
        B=B,
        T=T,
        seed=seed,
        pid=os.getpid(),
        affinity=sorted(os.sched_getaffinity(0)),
        nice=os.getpriority(os.PRIO_PROCESS, 0),
        rows=rows,
        failures=[r["quantity"] for r in rows if not r["passed"]],
        seconds=time.monotonic() - started,
    )
    (dest / "statistics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--T", type=int, default=400)
    p.add_argument("--seed", type=int, default=2026110101)
    p.add_argument("--families", nargs="+", default=list(FAMILIES))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not 2 <= a.workers <= 10 and a.device == "cpu":
        raise ValueError(
            "Formal CPU family verification requires 2..10 workers (at most 12 total processes)"
        )
    if a.device == "cuda" and a.workers != 1:
        raise ValueError("CUDA requires a single owner (workers=1)")
    jobs = [(f, a.batch, a.T, a.seed, a.device, str(out / f)) for f in a.families]
    started = time.monotonic()
    results = []
    if a.device == "cpu":
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(family_job, j) for j in jobs]
            for fut in as_completed(futures):
                r = fut.result()
                results.append(r)
                progress = dict(
                    status="pending_statistics",
                    completed=len(results),
                    total=len(jobs),
                    pids=sorted({r["pid"] for r in results}),
                    last_family=r["family"],
                    last_status=r["status"],
                    elapsed=time.monotonic() - started,
                    utc=time.time(),
                )
                (out / "heartbeat.json").write_text(json.dumps(progress) + "\n")
                print(json.dumps(progress), flush=True)
    else:
        results = [family_job(j) for j in jobs]
    results.sort(key=lambda r: FAMILIES.index(r["family"]))
    summary = dict(
        status="completed" if all(r["status"] == "completed" for r in results) else "failed",
        device=a.device,
        B=a.batch,
        T=a.T,
        workers=a.workers,
        seconds=time.monotonic() - started,
        pids=sorted({r["pid"] for r in results}),
        families=[
            {k: r[k] for k in ("family", "status", "failures", "seconds", "pid")} for r in results
        ],
        utc=time.time(),
    )
    (out / "event.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
