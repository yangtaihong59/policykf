# ruff: noqa: E501  (preserve MATLAB reference paths in docstring)
"""Standard Kalman filter (nominal Q0/R0) and oracle Kalman filter (per-step true Q/R and bias).

Corresponds to: huang_yulong_papers_and_code/A_Novel_KullbackLeibler_Divergence_Minimization-Based_Adaptive_Students_t-Filter/kf.m
(kf.m is identical across the paper directories).
Original MATLAB code: Yulong Huang et al. demo code (no standalone copyright header in source).
Python port of standard KF.

Oracle covariances follow policykf.datagen.noise conventions:
    Q_true[k] = Dq^{1/2} Q0 Dq^{1/2}, Dq = diag(q_scale[:, k])
    R_true[k] = Dr^{1/2} Rb Dr^{1/2}, Dr = diag(r_scale[:, k]), Rb = R0^{1/2} C(rho) R0^{1/2}
with bias_true subtracted before the measurement update. For colored families (ar_coef != 0),
r_scale describes the driving noise e_k; the oracle does not pre-whiten, so it is a "true-covariance"
bound rather than the optimal filter under colored noise.
"""

from __future__ import annotations

import numpy as np

from policykf.datagen.model import Measurement, TrackModel
from policykf_bench.baselines._common import (
    BaselineResult,
    bcast,
    keep,
    mrdivide,
    mT,
    mv,
    outer,
    predict,
    solve,
)


def kf(xkk, Pkk, F, H, z, Q, R):
    """Single-step standard KF (kf.m) with batched row vectors.

    Args:
        xkk: [B, nx] previous posterior mean.
        Pkk: [B, nx, nx] previous posterior covariance.
        F, H: shared model matrices.
        z: [B, nz] current measurement.
        Q, R: [nx, nx]/[nz, nz] or batched.

    Returns:
        (xkk, Pkk) current posterior.
    """
    return _step(xkk, Pkk, F, H, z, Q, R, Measurement.LINEAR)[:2]


def _step(xkk, Pkk, F, H, z, Q, R, measurement, gate=None, weight=None):
    xk1k, Pk1k = predict(xkk, Pkk, F, Q, measurement)

    nu = measurement.residual(z - measurement.h(xk1k, H))
    H = measurement.jacobian(xk1k, H)
    projected = H @ Pk1k @ mT(H)
    S = projected + R
    Kk = mrdivide(Pk1k @ mT(H), S)
    xkk = xk1k + mv(Kk, nu)
    Pkk = Pk1k - Kk @ H @ Pk1k
    if gate is not None:
        nis = (nu * solve(S, nu[..., None])[..., 0]).sum(-1)
        xkk = keep(nis <= gate, xkk, xk1k)
        Pkk = keep(nis <= gate, Pkk, Pk1k)
    if weight is not None:
        # Sage–Husa, known Q and zero noise means. Update R for the next step.
        candidate = (1 - weight) * R + weight * (outer(nu, nu) - projected)
        candidate = (candidate + mT(candidate)) * 0.5
        valid = np.linalg.eigvalsh(candidate)[..., 0] > 0
        R = keep(valid, candidate, R)
    return xkk, Pkk, R


def kf_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
    *,
    gate: float | None = None,
    forgetting: float | None = None,
) -> BaselineResult:
    """Full-sequence standard KF.

    Args:
        model: tracking model.
        z: [B, T, nz] measurements.
        x0_hat: [B, nx] initial state estimate.
        Q, R: default nominal Q0/R0; may be shared matrices (e.g., KFTNCM equivalent D_Q/D_R)
            or per-step [B, T, n, n].
        P0: default model.P0.
        gate: NIS upper threshold for rejecting the whole measurement.
        forgetting: if provided, adapts R via Sage-Husa, retaining the prior value if non-PD.

    Returns:
        BaselineResult with empty diag.
    """
    B, T, _ = z.shape
    Q = model.Q0 if Q is None else np.asarray(Q, dtype=np.float64)
    R = model.R0 if R is None else np.asarray(R, dtype=np.float64)
    Qk = (lambda k: Q[:, k]) if Q.ndim == 4 else (lambda k: Q)
    Rk = (lambda k: R[:, k]) if R.ndim == 4 else (lambda k: R)

    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)
    xs = np.empty((B, T, model.nx))
    Ps = np.empty((B, T, model.nx, model.nx))
    if forgetting is not None and (not 0 < forgetting < 1 or R.ndim == 4):
        raise ValueError("adaptive R requires a fixed initial R and forgetting in (0,1)")
    adaptive = bcast(R, B) if forgetting is not None else None
    for k in range(T):
        weight = None if forgetting is None else (1 - forgetting) / (1 - forgetting ** (k + 1))
        xkk, Pkk, adaptive = _step(
            xkk,
            Pkk,
            model.F,
            model.H,
            z[:, k],
            Qk(k),
            Rk(k) if weight is None else adaptive,
            model.measurement,
            gate,
            weight,
        )
        xs[:, k], Ps[:, k] = xkk, Pkk
    return BaselineResult(x=xs, P=Ps)


def oracle_QR(
    model: TrackModel,
    q_scale: np.ndarray,
    r_scale: np.ndarray,
    r_corr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-step true covariances (policykf.datagen.noise convention).

    Args:
        q_scale: [B, T, nx].
        r_scale: [B, T, nz].
        r_corr: [B] measurement channel correlation rho (None treated as 0).

    Returns:
        (Q_true [B, T, nx, nx], R_true [B, T, nz, nz]).
    """
    B = q_scale.shape[0]
    nz = model.nz
    sq = np.sqrt(q_scale)
    Q_true = sq[..., :, None] * model.Q0 * sq[..., None, :]
    rho = np.zeros(B) if r_corr is None else np.asarray(r_corr, dtype=np.float64)
    sr = np.sqrt(np.diag(model.R0))
    C = (1.0 - rho)[:, None, None] * np.eye(nz) + rho[:, None, None]  # [B, nz, nz]
    Rb = sr[:, None] * C * sr[None, :]
    sR = np.sqrt(r_scale)
    R_true = sR[..., :, None] * Rb[:, None] * sR[..., None, :]
    return Q_true, R_true


def kf_oracle_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    q_scale: np.ndarray,
    r_scale: np.ndarray,
    bias_true: np.ndarray,
    r_corr: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Oracle KF: per-step true Q_true/R_true with true bias subtracted from measurements.

    Returns:
        BaselineResult with diag containing ``Q_true`` and ``R_true``.
    """
    Q_true, R_true = oracle_QR(model, q_scale, r_scale, r_corr)
    res = kf_run(model, z - bias_true, x0_hat, Q=Q_true, R=R_true, P0=P0)
    res.diag.update(Q_true=Q_true, R_true=R_true)
    return res


__all__ = ["kf", "kf_oracle_run", "kf_run", "oracle_QR"]
