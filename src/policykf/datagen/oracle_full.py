"""Full-latent conditional mean oracle in NumPy FP64; defaults to true initial state with zero initial covariance.

State ordering is [px, py, vx, vy]; colored measurement cases augment the state to [x, v_AR], where
driving noise scale describes e_k and augmented initial state is v_AR,-1 = 0. For F8, the skew shift
enters as a conditional mean and the Gamma precision latent is already folded into r_scale.
Corresponds to: generation formulas in this repo's noise.py/sim.py (no separate MATLAB reference).
"""

from __future__ import annotations

import numpy as np

from policykf.baselines._common import BaselineResult
from policykf.baselines.kf import kf_run, oracle_QR
from policykf.datagen.model import TrackModel
from policykf.datagen.sim import TrajBatch


def oracle_full_arrays(
    model: TrackModel, z: np.ndarray, q_scale: np.ndarray, r_scale: np.ndarray,
    bias_true: np.ndarray, *, ar_coef: np.ndarray | None = None,
    r_corr: np.ndarray | None = None, skew_shift: np.ndarray | None = None,
    initial_mean: np.ndarray | None = None, initial_P: np.ndarray | None = None,
) -> BaselineResult:
    """Causal Kalman filter conditioned on all mechanism latents; explicit initial args are only for (a1) legacy checks.

    Args:
        model: nominal model and known true initial state.
        z: [B,T,nz]; never reads true state trajectory or realized Gaussian noise w/v.
        q_scale, r_scale: conditional process/measurement driving covariance scales.
        bias_true: [B,T,nz] deterministic bias outside AR.
        ar_coef: [B], v_k = a * v_{k-1} + e_k.
        r_corr: [B], measurement Gaussian driving channel correlation.
        skew_shift: realized F8 skew mean delta * u (0 on non-outlier steps).
        initial_mean, initial_P: default true x0 and P=0; pass both explicitly to match legacy initialization.

    Returns:
        4-state conditional mean and posterior covariance; diag includes initialization and augmentation flags.
    """
    z = np.asarray(z, dtype=np.float64)
    B, T, nz = z.shape
    nx = model.nx
    if (initial_mean is None) != (initial_P is None):
        raise ValueError("initial_mean and initial_P must be provided together")
    x0 = np.broadcast_to(model.x0, (B, nx)).copy() if initial_mean is None else np.asarray(initial_mean, dtype=np.float64)
    P0 = np.zeros((nx, nx)) if initial_P is None else np.asarray(initial_P, dtype=np.float64)
    a = np.zeros(B) if ar_coef is None else np.asarray(ar_coef, dtype=np.float64)
    Q, R = oracle_QR(model, q_scale, r_scale, r_corr)
    zeff = z - bias_true
    if skew_shift is not None:
        zeff = zeff - skew_shift
    if not np.any(a != 0):
        # Shares exact arithmetic with legacy KF; do not reorder subtraction, covariance updates, or solves.
        return kf_run(model, zeff, x0, Q=Q, R=R, P0=P0)
    na = nx + nz
    F = np.zeros((B, na, na), dtype=np.float64)
    F[:, :nx, :nx] = model.F
    F[:, nx:, nx:] = a[:, None, None] * np.eye(nz)
    H = np.concatenate((model.H, np.eye(nz)), axis=1)
    x = np.concatenate((x0, np.zeros((B, nz))), axis=1)
    P = np.zeros((B, na, na), dtype=np.float64)
    P[:, :nx, :nx] = P0
    xs, Ps = np.empty((B, T, nx)), np.empty((B, T, nx, nx))
    for k in range(T):
        W = np.zeros_like(P)
        W[:, :nx, :nx], W[:, nx:, nx:] = Q[:, k], R[:, k]
        x = (F @ x[..., None])[..., 0]
        P = F @ P @ F.swapaxes(-1, -2) + W
        HP = H @ P
        S = HP @ H.T
        K = np.linalg.solve(S, HP).swapaxes(-1, -2)
        x = x + (K @ (zeff[:, k] - x @ H.T)[..., None])[..., 0]
        P = P - K @ HP
        P = 0.5 * (P + P.swapaxes(-1, -2))
        xs[:, k], Ps[:, k] = x[:, :nx], P[:, :nx, :nx]
    return BaselineResult(xs, Ps, {"augmented": np.asarray(True)})


def oracle_full_run(batch: TrajBatch, *, legacy_initialization: bool = False) -> BaselineResult:
    """Build the oracle teacher from generator latents; never conditions on realized w/v or true states."""
    n = batch.noise
    if np.any(n.family_id == 8) and n.skew_shift is None:
        raise ValueError("Exact F8 oracle requires with_latents=True to retain skew_shift and precision latents")
    return oracle_full_arrays(
        batch.model, batch.z, n.q_scale, n.r_scale, n.bias_true,
        ar_coef=n.ar_coef, r_corr=n.r_corr, skew_shift=n.skew_shift,
        **({"initial_mean": batch.x0_hat, "initial_P": batch.model.P0} if legacy_initialization else {}),
    )
