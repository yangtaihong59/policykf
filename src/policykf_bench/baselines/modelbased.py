"""Vectorized Python implementations of model-based outlier-robust Kalman filters.

Implements three model-based baselines:
- ``nuv_am_run`` / ``nuv_am``: NUV-OIKF Alternating Minimization (Truzman et al.), modeling
  measurement outliers with an additive diagonal variance ``gamma >= 0`` updated by
  alternating minimization over ``I`` iterations per step.
- ``nuv_em_run`` / ``nuv_em``: NUV-OIKF Expectation-Maximization (Truzman et al.), adding the
  posterior measurement-space variance ``diag(H P H^T)`` to the ``gamma`` update and
  initializing ``gamma`` from the prior prediction before the first update.
- ``mckf_run`` / ``mckf``: Maximum Correntropy Kalman Filter (Chen et al., Automatica 2017,
  centered weighted normal equations), using Cholesky whitening of ``P^-`` and ``R`` with
  Gaussian kernel bandwidth ``sigma`` and fixed-point convergence criterion
  ``||x^{l+1} - x^l||_2 <= tol * ||x^l||_2``.

All routines operate on batched FP64 arrays following ``policykf_bench.baselines._common`` conventions
and propagate per-trajectory failures (non-PD covariance, singular solve, non-convergence, or
non-finite state/covariance) as ``NaN`` from the failing step onward.
"""

from __future__ import annotations

import numpy as np

from policykf.datagen.model import TrackModel
from policykf_bench.baselines._common import BaselineResult, bcast, keep, mrdivide, mT, mv, norm


def _validate_iterations(n_iter: int | float, name: str) -> int:
    if isinstance(n_iter, bool) or not np.isfinite(n_iter) or n_iter < 1 or int(n_iter) != n_iter:
        raise ValueError(f"{name} must be a positive integer, got {n_iter!r}")
    return int(n_iter)


def _cholesky_lower_inv(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute lower-triangular Cholesky factor L (L L^T = A), L^{-1}, and validity mask."""
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[-1]
    eye = np.eye(n, dtype=np.float64)
    finite = np.isfinite(A).all(axis=(-1, -2))
    A_safe = np.where(finite[..., None, None], A, eye)
    try:
        L = np.linalg.cholesky(A_safe)
        Li = np.linalg.solve(L, np.broadcast_to(eye, L.shape))
        ok = finite & np.isfinite(L).all(axis=(-1, -2)) & np.isfinite(Li).all(axis=(-1, -2))
        return L, Li, ok
    except np.linalg.LinAlgError:
        L = np.zeros_like(A)
        Li = np.zeros_like(A)
        ok = np.zeros(A.shape[:-2], dtype=bool)
        for idx in np.ndindex(A.shape[:-2]):
            if not finite[idx]:
                continue
            try:
                L_i = np.linalg.cholesky(A[idx])
                Li_i = np.linalg.solve(L_i, eye)
            except np.linalg.LinAlgError:
                continue
            if np.isfinite(L_i).all() and np.isfinite(Li_i).all():
                L[idx] = L_i
                Li[idx] = Li_i
                ok[idx] = True
        return L, Li, ok


def _solve_checked(
    A: np.ndarray, B: np.ndarray, active: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Solve A X = B for active batch entries, flagging singular or non-finite solves."""
    n = A.shape[-1]
    eye = np.eye(n, dtype=np.float64)
    a_fin = np.isfinite(A).all(axis=(-1, -2))
    b_fin = np.isfinite(B).all(axis=(-1, -2))
    run = active & a_fin & b_fin
    A_safe = np.where(run[:, None, None], A, eye)
    B_safe = np.where(run[:, None, None], B, 0.0)
    try:
        X = np.linalg.solve(A_safe, B_safe)
        ok = ~active | (run & np.isfinite(X).all(axis=(-1, -2)))
        return X, ok
    except np.linalg.LinAlgError:
        X = np.zeros_like(B)
        ok = ~active
        for i in np.flatnonzero(run):
            try:
                x_i = np.linalg.solve(A[i], B[i])
            except np.linalg.LinAlgError:
                continue
            if np.isfinite(x_i).all():
                X[i] = x_i
                ok[i] = True
        return X, ok


def _kf_meas_update(
    xp: np.ndarray, Pp: np.ndarray, H: np.ndarray, R_eff: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    zk1k = xp @ H.T
    Pzz = H @ Pp @ H.T + R_eff
    Pxz = Pp @ H.T
    K = mrdivide(Pxz, Pzz)
    x = xp + mv(K, z - zk1k)
    P = Pp - K @ H @ Pp
    return x, P


def nuv_am(
    xkk: np.ndarray,
    Pkk: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    I: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-step NUV-OIKF Alternating Minimization (AM).

    Returns:
        ``(xk1k1 [B, nx], Pk1k1 [B, nx, nx], gamma [B, nz])``.
    """
    n_iter = _validate_iterations(I, "I")
    B, nz = z.shape
    eye_nz = np.eye(nz, dtype=np.float64)
    R_diag = np.diagonal(R, axis1=-2, axis2=-1)

    xp = xkk @ F.T
    Pp = F @ Pkk @ F.T + Q
    gamma = np.zeros((B, nz), dtype=np.float64)

    x, P = xp, Pp
    for _ in range(n_iter):
        R_eff = R + gamma[:, :, None] * eye_nz
        x, P = _kf_meas_update(xp, Pp, H, R_eff, z)
        d = z - x @ H.T
        gamma = np.maximum(d * d - R_diag, 0.0)
    return x, P, gamma


def nuv_em(
    xkk: np.ndarray,
    Pkk: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    I: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-step NUV-OIKF Expectation-Maximization (EM).

    Returns:
        ``(xk1k1 [B, nx], Pk1k1 [B, nx, nx], gamma [B, nz])``.
    """
    n_iter = _validate_iterations(I, "I")
    nz = z.shape[-1]
    eye_nz = np.eye(nz, dtype=np.float64)
    R_diag = np.diagonal(R, axis1=-2, axis2=-1)

    xp = xkk @ F.T
    Pp = F @ Pkk @ F.T + Q
    d0 = z - xp @ H.T
    s0 = np.diagonal(H @ Pp @ H.T, axis1=-2, axis2=-1)
    gamma = np.maximum(d0 * d0 + s0 - R_diag, 0.0)

    x, P = xp, Pp
    for _ in range(n_iter):
        R_eff = R + gamma[:, :, None] * eye_nz
        x, P = _kf_meas_update(xp, Pp, H, R_eff, z)
        d = z - x @ H.T
        s = np.diagonal(H @ P @ H.T, axis1=-2, axis2=-1)
        gamma = np.maximum(d * d + s - R_diag, 0.0)
    return x, P, gamma


def mckf(
    xkk: np.ndarray,
    Pkk: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    sigma: float = 2.0,
    tol: float = 1e-6,
    cap: int = 1000,
    *,
    Bri: np.ndarray | None = None,
    Hw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-step Maximum Correntropy Kalman Filter (centered weighted normal equations).

    Returns:
        ``(xk1k1 [B, nx], Pk1k1 [B, nx, nx], iters [B], failed [B])``.
    """
    if isinstance(sigma, bool) or np.isnan(sigma) or sigma <= 0.0:
        raise ValueError(f"MCKF kernel bandwidth sigma must be positive, got {sigma!r}")
    if isinstance(tol, bool) or not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"MCKF tolerance tol must be finite and nonnegative, got {tol!r}")
    n_cap = _validate_iterations(cap, "cap")

    B, nx = xkk.shape
    nz = z.shape[-1]
    eye_nx = np.eye(nx, dtype=np.float64)

    if Bri is None:
        _, Bri, ok_r = _cholesky_lower_inv(R)
        if not bool(np.all(ok_r)):
            raise ValueError("MCKF requires positive definite measurement covariance R")
    if Hw is None:
        Hw = Bri @ H

    xp = xkk @ F.T
    Pp = F @ Pkk @ F.T + Q
    _, Bpi, ok_p = _cholesky_lower_inv(Pp)

    bad = ~ok_p
    active = ~bad
    dy = z - xp @ H.T
    x = xp.copy()
    K = np.zeros((B, nx, nz), dtype=np.float64)
    iters = np.zeros(B, dtype=np.int32)

    inf_sigma = bool(np.isinf(sigma))
    denom_2s2 = 2.0 * float(sigma) * float(sigma) if not inf_sigma else np.inf
    HwT = Hw.T

    for it in range(n_cap):
        if not bool(active.any()):
            break
        x_old = x
        if inf_sigma:
            cp = np.ones((B, nx), dtype=np.float64)
            cr = np.ones((B, nz), dtype=np.float64)
        else:
            ep = mv(Bpi, xp - x)
            er = (z - x @ H.T) @ Bri.T
            cp = np.exp(-(ep * ep) / denom_2s2)
            cr = np.exp(-(er * er) / denom_2s2)

        A = mT(Bpi) @ (cp[:, :, None] * Bpi) + (HwT * cr[:, None, :]) @ Hw
        G = (HwT * cr[:, None, :]) @ Bri

        K_new, ok_solve = _solve_checked(A, G, active)
        bad_solve = active & ~ok_solve
        if bool(bad_solve.any()):
            bad |= bad_solve
            active &= ~bad_solve

        x_new = xp + mv(K_new, dy)
        K = keep(active, K_new, K)
        x = keep(active, x_new, x)

        delta = norm(x_new - x_old)
        denom = norm(x_old)
        conv = active & (delta <= tol * denom)
        iters = np.where(conv, it + 1, iters)
        active = active & ~conv

        if it == n_cap - 1 and bool(active.any()):
            iters = np.where(active, n_cap, iters)
            bad |= active
            active[:] = False

    J = eye_nx - K @ H
    P = J @ Pp @ mT(J) + K @ R @ mT(K)

    bad |= ~np.isfinite(x).all(axis=-1) | ~np.isfinite(P).all(axis=(-1, -2))
    if bool(bad.any()):
        x = np.where(bad[:, None], np.nan, x)
        P = np.where(bad[:, None, None], np.nan, P)
    return x, P, iters, bad


def _nuv_run(
    step_fn,
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    I: int = 9,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    n_iter = _validate_iterations(I, "I")
    B, T, nz = z.shape
    nx = model.nx
    F = np.asarray(model.F, dtype=np.float64)
    H = np.asarray(model.H, dtype=np.float64)
    Q_m = np.asarray(model.Q0 if Q is None else Q, dtype=np.float64)
    R_m = np.asarray(model.R0 if R is None else R, dtype=np.float64)
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)

    xs = np.full((B, T, nx), np.nan, dtype=np.float64)
    Ps = np.full((B, T, nx, nx), np.nan, dtype=np.float64)
    gammas = np.full((B, T, nz), np.nan, dtype=np.float64)
    failed = np.zeros(B, dtype=bool)

    for k in range(T):
        alive = ~failed
        if not bool(alive.any()):
            break
        if bool(alive.all()):
            xkk, Pkk, gamma = step_fn(xkk, Pkk, F, H, z[:, k], Q_m, R_m, I=n_iter)
            bad = ~np.isfinite(xkk).all(axis=-1) | ~np.isfinite(Pkk).all(axis=(-1, -2))
            if bool(bad.any()):
                failed |= bad
                xkk = np.where(bad[:, None], np.nan, xkk)
                Pkk = np.where(bad[:, None, None], np.nan, Pkk)
                gamma = np.where(bad[:, None], np.nan, gamma)
            xs[:, k], Ps[:, k], gammas[:, k] = xkk, Pkk, gamma
        else:
            idx = np.flatnonzero(alive)
            x_a, P_a, g_a = step_fn(xkk[idx], Pkk[idx], F, H, z[idx, k], Q_m, R_m, I=n_iter)
            bad_a = ~np.isfinite(x_a).all(axis=-1) | ~np.isfinite(P_a).all(axis=(-1, -2))
            if bool(bad_a.any()):
                failed[idx[bad_a]] = True
                x_a = np.where(bad_a[:, None], np.nan, x_a)
                P_a = np.where(bad_a[:, None, None], np.nan, P_a)
                g_a = np.where(bad_a[:, None], np.nan, g_a)
            xkk[idx], Pkk[idx] = x_a, P_a
            xs[idx, k], Ps[idx, k], gammas[idx, k] = x_a, P_a, g_a

    return BaselineResult(x=xs, P=Ps, diag={"gamma": gammas})


def nuv_am_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    I: int = 9,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence NUV-OIKF Alternating Minimization (default ``I = 9``)."""
    return _nuv_run(nuv_am, model, z, x0_hat, I=I, Q=Q, R=R, P0=P0)


def nuv_em_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    I: int = 9,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence NUV-OIKF Expectation-Maximization (default ``I = 9``)."""
    return _nuv_run(nuv_em, model, z, x0_hat, I=I, Q=Q, R=R, P0=P0)


def mckf_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    sigma: float = 2.0,
    tol: float = 1e-6,
    cap: int = 1000,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence Maximum Correntropy Kalman Filter (default ``sigma = 2.0``)."""
    if isinstance(sigma, bool) or np.isnan(sigma) or sigma <= 0.0:
        raise ValueError(f"MCKF kernel bandwidth sigma must be positive, got {sigma!r}")
    if isinstance(tol, bool) or not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"MCKF tolerance tol must be finite and nonnegative, got {tol!r}")
    n_cap = _validate_iterations(cap, "cap")

    B, T, _ = z.shape
    nx = model.nx
    F = np.asarray(model.F, dtype=np.float64)
    H = np.asarray(model.H, dtype=np.float64)
    Q_m = np.asarray(model.Q0 if Q is None else Q, dtype=np.float64)
    R_m = np.asarray(model.R0 if R is None else R, dtype=np.float64)

    _, Bri, ok_r = _cholesky_lower_inv(R_m)
    if not bool(np.all(ok_r)):
        raise ValueError("MCKF requires positive definite measurement covariance R")
    Hw = Bri @ H

    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)

    xs = np.full((B, T, nx), np.nan, dtype=np.float64)
    Ps = np.full((B, T, nx, nx), np.nan, dtype=np.float64)
    iters = np.zeros((B, T), dtype=np.int32)
    failed_step = np.zeros((B, T), dtype=bool)
    failed = np.zeros(B, dtype=bool)

    for k in range(T):
        alive = ~failed
        if not bool(alive.any()):
            break
        if bool(alive.all()):
            xkk, Pkk, it_k, bad_k = mckf(
                xkk,
                Pkk,
                F,
                H,
                z[:, k],
                Q_m,
                R_m,
                sigma=sigma,
                tol=tol,
                cap=n_cap,
                Bri=Bri,
                Hw=Hw,
            )
            failed |= bad_k
            xs[:, k], Ps[:, k] = xkk, Pkk
            iters[:, k], failed_step[:, k] = it_k, bad_k
        else:
            idx = np.flatnonzero(alive)
            x_a, P_a, it_a, bad_a = mckf(
                xkk[idx],
                Pkk[idx],
                F,
                H,
                z[idx, k],
                Q_m,
                R_m,
                sigma=sigma,
                tol=tol,
                cap=n_cap,
                Bri=Bri,
                Hw=Hw,
            )
            failed[idx] |= bad_a
            xkk[idx], Pkk[idx] = x_a, P_a
            xs[idx, k], Ps[idx, k] = x_a, P_a
            iters[idx, k], failed_step[idx, k] = it_a, bad_a

    return BaselineResult(x=xs, P=Ps, diag={"iters": iters, "failed": failed_step})
