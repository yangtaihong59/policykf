"""Batched trajectory simulation for tracking models.

Time convention: model.x0 is the true state before the first measurement step (t=0 in paper MATLAB
code) and is not stored in x_true. At step k (k = 0..T-1, corresponding to t = k+1):

    x_true[:, k] = F * x_true[:, k-1] + w[:, k]      (x_true[:, -1] := model.x0)
    z[:, k]      = h(x_true[:, k])   + v[:, k]

x0_hat = x0 + chol(P0) * eps is an independent initial estimate of model.x0 per trajectory; filters
start from (x0_hat, P0) and perform time update then measurement update with z[:, k], matching core.step.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from policykf.datagen.model import Measurement, TrackModel
from policykf.datagen.noise import NoiseRealization, NoiseSpec, noisegen
from policykf.datagen.turn import simulate_turn, visible
from policykf.paths import resource_path

_MODEL_ARRAYS = ("F", "H", "Q0", "R0", "P0", "x0")
_NOISE_FIELDS = tuple(NoiseRealization.__dataclass_fields__)


@dataclass(frozen=True)
class TrajBatch:
    """Ground truth, measurements, initial estimates, and noise labels for B trajectories.

    Attributes:
        x_true: [B,T,nx] true state trajectories.
        z: [B,T,nz] measurements.
        x0_hat: [B,nx] initial state estimates for model.x0.
        noise: noise realization and per-step labels.
        spec: single shared NoiseSpec or length-B tuple of per-trajectory specs.
        model: tracking model used for simulation.
    """

    x_true: np.ndarray
    z: np.ndarray
    x0_hat: np.ndarray
    noise: NoiseRealization
    spec: NoiseSpec | tuple[NoiseSpec, ...]
    model: TrackModel
    redraws: np.ndarray | None = None

    def save(self, path: str | Path) -> None:
        """Write compressed NPZ; spec is stored as a JSON string in a 0-d array (readable with allow_pickle=False)."""
        arrays = {"x_true": self.x_true, "z": self.z, "x0_hat": self.x0_hat}
        if self.redraws is not None:
            arrays["redraws"] = self.redraws
        arrays.update(
            {
                f"noise_{k}": getattr(self.noise, k)
                for k in _NOISE_FIELDS
                if getattr(self.noise, k) is not None
            }
        )
        arrays.update({f"model_{k}": getattr(self.model, k) for k in _MODEL_ARRAYS})
        if self.model.measurement is not Measurement.LINEAR:
            arrays["measurement"] = np.asarray(self.model.measurement.value)
        arrays["model_scalars"] = np.asarray(
            [self.model.T, self.model.nx, self.model.nz], dtype=np.float64
        )
        arrays["spec_json"] = np.asarray(specdump(self.spec))
        np.savez_compressed(resource_path(path), **arrays)

    @staticmethod
    def load(path: str | Path) -> TrajBatch:
        """Load an NPZ archive written by save()."""
        with np.load(resource_path(path), allow_pickle=False) as d:
            noise = NoiseRealization(
                **{k: d[f"noise_{k}"] for k in _NOISE_FIELDS if f"noise_{k}" in d}
            )
            Tm, nx, nz = d["model_scalars"].tolist()
            model = TrackModel(
                measurement=Measurement(str(d["measurement"]))
                if "measurement" in d
                else Measurement.LINEAR,
                **{k: d[f"model_{k}"] for k in _MODEL_ARRAYS},
                T=float(Tm),
                nx=int(nx),
                nz=int(nz),
            )
            return TrajBatch(
                x_true=d["x_true"],
                z=d["z"],
                x0_hat=d["x0_hat"],
                noise=noise,
                spec=specload(str(d["spec_json"])),
                model=model,
                redraws=d["redraws"] if "redraws" in d else None,
            )


def _tuplify(obj: object) -> object:
    """Restore JSON lists to tuples after deserialization (spec.params stores tuples only)."""
    if isinstance(obj, list):
        return tuple(_tuplify(x) for x in obj)
    if isinstance(obj, dict):
        return {k: _tuplify(v) for k, v in obj.items()}
    return obj


def specdump(spec: NoiseSpec | tuple[NoiseSpec, ...]) -> str:
    """Serialize spec (or tuple of specs) to a JSON string."""
    if isinstance(spec, NoiseSpec):
        return json.dumps(asdict(spec), ensure_ascii=False, sort_keys=True)
    return json.dumps([asdict(s) for s in spec], ensure_ascii=False, sort_keys=True)


def specload(text: str) -> NoiseSpec | tuple[NoiseSpec, ...]:
    """Inverse of specdump."""
    obj = json.loads(text)
    if isinstance(obj, dict):
        return NoiseSpec(family=obj["family"], params=_tuplify(obj["params"]))
    return tuple(NoiseSpec(family=o["family"], params=_tuplify(o["params"])) for o in obj)


def trajsim(
    model: TrackModel,
    spec: NoiseSpec | list[NoiseSpec] | tuple[NoiseSpec, ...],
    T: int,
    B: int,
    rng: np.random.Generator,
    *,
    with_latents: bool = False,
) -> TrajBatch:
    """Simulate B length-T ground-truth trajectories and measurements.

    Args:
        model: tracking model.
        spec: single NoiseSpec or length-B sequence of specs.
        T: sequence length.
        B: number of trajectories.
        rng: random number generator; generates noise first, then draws x0_hat.

    Returns:
        TrajBatch.
    """
    noise = (
        noisegen(spec, model, T, B, rng, with_latents=True)
        if with_latents
        else noisegen(spec, model, T, B, rng)
    )
    x0_hat = model.x0[None, :] + rng.standard_normal((B, model.nx)) @ np.linalg.cholesky(model.P0).T

    x_true = _propagate(model, noise.w)
    obs = model.measurement
    redraws = None
    if obs is Measurement.RADAR:
        redraws = np.zeros(B, dtype=np.int64)
        # Batched rejection sampling: for each lane take its first visible candidate.
        bad = np.flatnonzero(~visible(x_true))
        for repeats in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
            if not len(bad):
                break
            ids = np.repeat(bad, repeats)
            subset = spec if isinstance(spec, NoiseSpec) else [spec[i] for i in ids]
            fresh = noisegen(subset, model, T, len(ids), rng, with_latents=with_latents)
            candidates = _propagate(model, fresh.w)
            valid = visible(candidates).reshape(-1, repeats)
            ok = valid.any(1)
            first = valid.argmax(1)
            redraws[bad] += np.where(ok, first + 1, repeats)
            src = (np.arange(len(bad)) * repeats + first)[ok]
            dst = bad[ok]
            for field in _NOISE_FIELDS:
                values = getattr(noise, field)
                if values is not None:
                    values[dst] = getattr(fresh, field)[src]
            x_true[dst] = candidates[src]
            bad = bad[~ok]
        if len(bad):
            raise RuntimeError("radar visibility rejection limit exceeded")
    if obs is Measurement.RANGE_BEARING:
        # Condition on a 100 m exclusion disk. Keep each drawn family's parameters,
        # replace the entire realization (labels included) before any filter runs.
        for _ in range(32):
            bad = np.flatnonzero((np.hypot(x_true[..., 0], x_true[..., 2]) < 100).any(1))
            if not len(bad):
                break
            subset = spec if isinstance(spec, NoiseSpec) else [spec[i] for i in bad]
            fresh = noisegen(subset, model, T, len(bad), rng, with_latents=with_latents)
            for field in _NOISE_FIELDS:
                values = getattr(noise, field)
                if values is not None:
                    values[bad] = getattr(fresh, field)
            x_true[bad] = _propagate(model, fresh.w)
        else:
            raise RuntimeError("cannot meet the station clearance")
    z = obs.residual(obs.h(x_true, model.H) + noise.v)
    spec_out = spec if isinstance(spec, NoiseSpec) else tuple(spec)
    return TrajBatch(
        x_true=x_true, z=z, x0_hat=x0_hat, noise=noise, redraws=redraws, spec=spec_out, model=model
    )


def _propagate(model, w):
    if model.measurement is Measurement.RADAR:
        return simulate_turn(model.x0, model.T, w)
    B, T, _ = w.shape
    x_true = np.empty((B, T, model.nx))
    x = np.broadcast_to(model.x0, (B, model.nx))
    for k in range(T):
        x = x @ model.F.T + w[:, k]
        x_true[:, k] = x
    return x_true
