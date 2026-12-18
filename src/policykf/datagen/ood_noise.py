"""Standalone unseen-noise OOD evaluation families for 2D linear tracking.

These families are for OOD evaluation only and are not registered in :mod:`policykf.datagen.noise`
training mixtures. Each case uses fixed independent random substreams, so under the same ``(T, B, seed)``
all cases share bitwise-identical initial state errors, and paired cases reuse underlying uniform and
standard normal draws whenever possible.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from policykf.datagen.model import trackset
from policykf.datagen.noise import NoiseRealization, NoiseSpec
from policykf.datagen.sim import TrajBatch


def _case(kind: str, **params: Any) -> dict[str, Any]:
    return {"kind": kind, **params}


# Values must stay JSON-serializable. Gaussian/iid entries are paired mechanism controls, not training-family aliases.
CASES: dict[str, dict[str, Any]] = {
    "O_CLEAN": _case("clean"),
    "O_GM_100": _case("gaussian_mixture", p=0.1, kappa=100.0),
    "O_GM_1000": _case("gaussian_mixture", p=0.1, kappa=1000.0),
    "O_LAPLACE_100": _case("laplace", p=0.1, kappa=100.0),
    "O_LAPLACE_1000": _case("laplace", p=0.1, kappa=1000.0),
    "O_MARKOV_5_100": _case("markov", p=0.1, mean_run=5.0, kappa=100.0),
    "O_MARKOV_5_1000": _case("markov", p=0.1, mean_run=5.0, kappa=1000.0),
    "O_MARKOV_20_100": _case("markov", p=0.1, mean_run=20.0, kappa=100.0),
    "O_MARKOV_20_1000": _case("markov", p=0.1, mean_run=20.0, kappa=1000.0),
    "O_PROC_AR_05": _case("proc_ar", rho=0.5),
    "O_PROC_AR_09": _case("proc_ar", rho=0.9),
    "O_ASYNC_STEP_4": _case("async_step", q_hi=4.0, r_hi=4.0),
    "O_ASYNC_STEP_16": _case("async_step", q_hi=16.0, r_hi=16.0),
    "O_MEAS_NEGCORR_05": _case("meas_corr", rho=-0.5),
    "O_MEAS_NEGCORR_09": _case("meas_corr", rho=-0.9),
}

for _name, _cfg in CASES.items():
    _cfg["control"] = (
        f"O_GM_{int(_cfg['kappa'])}" if _cfg["kind"] in {"laplace", "markov"} else "O_CLEAN"
    )
    _cfg["novel_mechanism"] = _cfg["kind"] not in {"clean", "gaussian_mixture"}

_STREAM_NORMAL = 0x4E4F524D
_STREAM_UNIFORM = 0x554E4946
_STREAM_X0 = 0x58304841
_OOD_FAMILY_ID = -1


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), stream]))


def _sqrt_psd(a: np.ndarray) -> np.ndarray:
    eigval, eigvec = np.linalg.eigh(a)
    return (eigvec * np.sqrt(np.maximum(eigval, 0.0))) @ eigvec.T


def _markov_mask(u: np.ndarray, p: float, mean_run: float) -> np.ndarray:
    """Stationary two-state Markov chain with expected outlier run length ``mean_run``."""
    B, T = u.shape
    p10 = 1.0 / mean_run
    p01 = p * p10 / (1.0 - p)
    mask = np.empty((B, T), dtype=bool)
    mask[:, 0] = u[:, 0] < p
    for k in range(1, T):
        mask[:, k] = np.where(mask[:, k - 1], u[:, k] >= p10, u[:, k] < p01)
    return mask


def generate_case(case: str, T: int, B: int, seed: int) -> TrajBatch:
    """Generate a fixed-parameter OOD evaluation case.

    The model is fixed to ``trackset()``. Laplace cases match the per-channel variance of their
    same-suffix Gaussian-mixture control; process AR drives with ``sqrt(1-rho**2)`` from stationary
    initialization; async_step raises Q at ``T//3`` and R at ``2*T//3``; negatively correlated
    measurements preserve per-channel marginal variance R0.
    """
    if case not in CASES:
        raise ValueError(f"Unknown OOD case {case!r}; expected one of {tuple(CASES)}")
    if T < 3 or B < 1:
        raise ValueError(f"Requires T >= 3 and B >= 1, got T={T}, B={B}")

    cfg = CASES[case]
    kind = cfg["kind"]
    model = trackset()
    normal = _rng(seed, _STREAM_NORMAL).standard_normal((B, T, model.nx + model.nz))
    uniform = _rng(seed, _STREAM_UNIFORM).random((B, T, model.nx + model.nz))
    nq, nv = normal[..., : model.nx], normal[..., model.nx :]
    uv = uniform[..., model.nx :]
    qroot, rroot = _sqrt_psd(model.Q0), _sqrt_psd(model.R0)

    q_scale = np.ones((B, T, model.nx), dtype=np.float64)
    r_scale = np.ones((B, T, model.nz), dtype=np.float64)
    proc_contam = np.zeros((B, T), dtype=bool)
    meas_contam = np.zeros((B, T, model.nz), dtype=bool)
    ar_coef = np.zeros(B, dtype=np.float64)
    r_corr = np.zeros(B, dtype=np.float64)
    w = nq @ qroot.T
    v = nv @ rroot.T

    if kind in {"gaussian_mixture", "laplace", "markov"}:
        p, kappa = float(cfg["p"]), float(cfg["kappa"])
        if kind == "markov":
            mask = _markov_mask(uv[..., 0], p, float(cfg["mean_run"]))
        else:
            mask = uv[..., 0] < p
        if kind == "laplace":
            # Contamination mask and outlier amplitude are independent; replace only outlier component, preserving p and conditional variance.
            lap_rng = _rng(seed, 0x4C41504C)
            centered = np.clip(lap_rng.random((B, T, model.nz)), 1e-15, 1 - 1e-15) - 0.5
            unit_laplace = -np.sign(centered) * np.log1p(-2.0 * np.abs(centered)) / math.sqrt(2.0)
            v = np.where(mask[..., None], math.sqrt(kappa) * (unit_laplace @ rroot.T), v)
            r_scale[:] = np.where(mask[..., None], kappa, 1.0)
            meas_contam[:] = mask[..., None]
        else:
            v *= np.sqrt(np.where(mask[..., None], kappa, 1.0))
            r_scale[:] = np.where(mask[..., None], kappa, 1.0)
            meas_contam[:] = mask[..., None]
    elif kind == "proc_ar":
        rho = float(cfg["rho"])
        # ar_coef refers specifically to measurement AR in legacy artifacts; process rho is stored only in spec.
        if rho:
            innovations = nq @ qroot.T
            w[:, 0] = innovations[:, 0]
            gain = math.sqrt(1.0 - rho * rho)
            for k in range(1, T):
                w[:, k] = rho * w[:, k - 1] + gain * innovations[:, k]
    elif kind == "async_step":
        q_hi, r_hi = float(cfg["q_hi"]), float(cfg["r_hi"])
        q_scale[:, T // 3 :] = q_hi
        r_scale[:, (2 * T) // 3 :] = r_hi
        w *= np.sqrt(q_scale)
        v *= np.sqrt(r_scale)
    elif kind == "meas_corr":
        rho = float(cfg["rho"])
        corr = np.array([[1.0, rho], [rho, 1.0]], dtype=np.float64)
        v = nv @ _sqrt_psd(_sqrt_psd(model.R0) @ corr @ _sqrt_psd(model.R0)).T
        r_corr.fill(rho)
    elif kind != "clean":
        raise AssertionError(f"Unimplemented kind={kind!r}")

    noise = NoiseRealization(
        w=w,
        v=v,
        meas_contam=meas_contam,
        proc_contam=proc_contam,
        q_scale=q_scale,
        r_scale=r_scale,
        bias_true=np.zeros((B, T, model.nz), dtype=np.float64),
        family_id=np.full(B, _OOD_FAMILY_ID, dtype=np.int64),
        ar_coef=ar_coef,
        r_corr=r_corr,
    )
    x0_rng = _rng(seed, _STREAM_X0)
    x0_hat = model.x0 + x0_rng.standard_normal((B, model.nx)) @ _sqrt_psd(model.P0).T
    x_true = np.empty((B, T, model.nx), dtype=np.float64)
    x = np.broadcast_to(model.x0, (B, model.nx)).copy()
    for k in range(T):
        x = x @ model.F.T + w[:, k]
        x_true[:, k] = x
    z = x_true @ model.H.T + v
    spec = NoiseSpec(family=case, params=dict(cfg))
    return TrajBatch(x_true=x_true, z=z, x0_hat=x0_hat, noise=noise, spec=spec, model=model)


__all__ = ["CASES", "generate_case"]
