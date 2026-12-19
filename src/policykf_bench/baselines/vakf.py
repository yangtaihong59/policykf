"""Vectorized variational Bayesian adaptive Kalman filters (VBAKF family).

Implements:
- ``vbakf_pr`` / ``vbakf_pr_update`` / ``vbakf_pr_run``: inverse-Wishart variational adaptive
  Kalman filter for jointly inaccurate predicted error covariance ``P^-`` and measurement noise
  covariance ``R`` (Huang et al., IEEE TAC 2018). The predicted covariance ``P^-`` receives a
  fresh inverse-Wishart prior ``IW(nx + 1 + tao_P, tao_P * P^-)`` at each step, while the
  inverse-Wishart posterior of ``R`` is propagated across steps with forgetting factor ``rou``.
- ``swvakf`` / ``swvakf_run``: sliding-window variational adaptive Kalman filter (SWVAKF,
  Huang et al., IEEE T-SP 2020) that couples a forward Kalman update with a backward RTS
  smoothing pass over the trailing window of length ``min(t - 1, L)`` to recursively adapt
  both process noise covariance ``Q`` and measurement noise covariance ``R`` via discounted
  inverse-Wishart sufficient statistics.

All routines operate on batched FP64 arrays following ``policykf_bench.baselines._common`` conventions.
"""

from __future__ import annotations

import numpy as np

from policykf.datagen.model import Measurement, TrackModel
from policykf_bench.baselines._common import (
    BaselineResult,
    bcast,
    cat,
    inv,
    mrdivide,
    mT,
    mv,
    outer,
    predict,
    project,
)


def _validate_positive_int(val: int | float, name: str) -> int:
    if isinstance(val, bool) or not np.isfinite(val) or val < 1 or int(val) != val:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def _validate_positive_float(val: float, name: str) -> float:
    if isinstance(val, bool) or not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a finite positive scalar, got {val!r}")
    return float(val)


def _validate_forgetting(rou: float) -> float:
    if isinstance(rou, bool) or not np.isfinite(rou) or not (0.0 < rou <= 1.0):
        raise ValueError(f"rou must lie in (0, 1], got {rou!r}")
    return float(rou)


def vbakf_pr(
    xkk: np.ndarray,
    Pkk: np.ndarray,
    ukk: np.ndarray,
    Ukk: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    Q: np.ndarray,
    N: int = 10,
    tao_P: float = 3.0,
    rou: float = 1.0 - np.exp(-4.0),
    *,
    measurement: Measurement = Measurement.LINEAR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-step VBAKF-PR (joint inverse-Wishart adaptation of ``P^-`` and ``R``).

    Args:
        ukk: ``[B]`` prior inverse-Wishart degrees of freedom for ``R``.
        Ukk: ``[B, nz, nz]`` prior inverse-Wishart scale matrix for ``R``.

    Returns:
        ``(xk1k1 [B, nx], Pk1k1 [B, nx, nx], uk1k1 [B], Uk1k1 [B, nz, nz], D_Pk1k, D_R)``.
    """
    rou_f = _validate_forgetting(rou)
    nz = z.shape[-1]

    xk1k, Pk1k = predict(xkk, Pkk, F, Q, measurement)
    H_lin, z_lin = measurement.linearize(xk1k, H, z)
    uk1k = rou_f * (ukk - nz - 1.0) + nz + 1.0
    Uk1k = rou_f * Ukk
    return vbakf_pr_update(
        xk1k, Pk1k, uk1k, Uk1k, H_lin, z_lin, N=N, tao_P=tao_P, measurement=measurement
    )


def vbakf_pr_update(
    xk1k: np.ndarray,
    Pk1k: np.ndarray,
    uk1k: np.ndarray,
    Uk1k: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    N: int = 10,
    tao_P: float = 3.0,
    *,
    measurement: Measurement = Measurement.LINEAR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Measurement update for VBAKF-PR given predicted state and IW parameters of ``R``."""
    n_iter = _validate_positive_int(N, "N")
    tao_p = _validate_positive_float(tao_P, "tao_P")

    _, nx = xk1k.shape
    nz = z.shape[-1]

    tk1k = nx + 1.0 + tao_p
    Tk1k = tao_p * Pk1k
    HT = mT(H)
    zk1k = project(H, xk1k)
    innov_prior = z - zk1k

    xkk = xk1k
    Pkk = Pk1k
    ukk = uk1k
    Ukk = Uk1k
    D_Pk1k = Pk1k
    D_R = Uk1k

    for _ in range(n_iter):
        dx = xkk - xk1k
        Ak = outer(dx, dx) + Pkk
        tkk = tk1k + 1.0
        Tkk = Tk1k + Ak
        E_i_Pk1k = (tkk - nx - 1.0) * inv(Tkk)

        r = measurement.residual(z - project(H, xkk))
        Bk = outer(r, r) + H @ Pkk @ HT
        ukk = uk1k + 1.0
        Ukk = Uk1k + Bk
        E_i_Rk = (ukk - nz - 1.0)[:, None, None] * inv(Ukk)

        D_Pk1k = inv(E_i_Pk1k)
        D_R = inv(E_i_Rk)
        Pzzk1k = H @ D_Pk1k @ HT + D_R
        Pxzk1k = D_Pk1k @ HT
        Kk = mrdivide(Pxzk1k, Pzzk1k)
        xkk = xk1k + mv(Kk, innov_prior)
        Pkk = D_Pk1k - Kk @ H @ D_Pk1k

    return xkk, Pkk, ukk, Ukk, D_Pk1k, D_R


def vbakf_pr_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 10,
    tao_P: float = 3.0,
    tao_R: float = 3.0,
    rou: float = 1.0 - np.exp(-4.0),
    ukk: float | np.ndarray | None = None,
    Ukk: np.ndarray | None = None,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence VBAKF-PR (defaults: ``N=10, tao_P=3, tao_R=3, rou=1-exp(-4)``).

    Args:
        ukk: initial IW degrees of freedom for ``R``, default ``nz + 1 + tao_R``.
        Ukk: initial IW scale matrix for ``R``, default ``tao_R * R0``.

    Returns:
        ``BaselineResult`` with ``diag`` containing ``P_hat`` (``[B, T, nx, nx]``),
        ``R_hat`` (``[B, T, nz, nz]``), ``u`` (``[B, T]``), and ``U`` (``[B, T, nz, nz]``).
    """
    n_iter = _validate_positive_int(N, "N")
    tao_p = _validate_positive_float(tao_P, "tao_P")
    tao_r = _validate_positive_float(tao_R, "tao_R")
    rou_f = _validate_forgetting(rou)

    B, T, nz = z.shape
    nx = model.nx
    Q_m = model.Q0 if Q is None else Q
    R_m = model.R0 if R is None else R
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)

    if ukk is None:
        uk = np.full(B, float(nz + 1.0 + tao_r), dtype=np.float64)
    else:
        uk = np.array(np.broadcast_to(ukk, (B,)), dtype=np.float64)
    Uk = bcast(tao_r * R_m if Ukk is None else Ukk, B)

    xs = np.empty((B, T, nx), dtype=np.float64)
    Ps = np.empty((B, T, nx, nx), dtype=np.float64)
    P_hats = np.empty((B, T, nx, nx), dtype=np.float64)
    R_hats = np.empty((B, T, nz, nz), dtype=np.float64)
    us = np.empty((B, T), dtype=np.float64)
    Us = np.empty((B, T, nz, nz), dtype=np.float64)

    for k in range(T):
        xkk, Pkk, uk, Uk, D_Pk1k, D_R = vbakf_pr(
            xkk,
            Pkk,
            uk,
            Uk,
            model.F,
            model.H,
            z[:, k],
            Q_m,
            N=n_iter,
            tao_P=tao_p,
            rou=rou_f,
            measurement=model.measurement,
        )
        xs[:, k], Ps[:, k] = xkk, Pkk
        P_hats[:, k], R_hats[:, k] = D_Pk1k, D_R
        us[:, k], Us[:, k] = uk, Uk

    return BaselineResult(
        x=xs,
        P=Ps,
        diag={"P_hat": P_hats, "R_hat": R_hats, "u": us, "U": Us},
    )


def _init_iw_dof(val: float | np.ndarray, B: int, name: str) -> np.ndarray:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite non-negative scalar or array, got {val!r}")
    arr = np.asarray(val, dtype=np.float64)
    if not np.isfinite(arr).all() or np.any(arr < 0.0):
        raise ValueError(f"{name} must be finite and non-negative, got {val!r}")
    return np.array(np.broadcast_to(arr, (B,)), dtype=np.float64)


def swvakf(
    xkk: np.ndarray,
    Pkk: np.ndarray,
    xkk_A: np.ndarray,
    Pkk_A: np.ndarray,
    ykk: np.ndarray,
    Ykk: np.ndarray,
    ukk: np.ndarray,
    Ukk: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    zA: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    rou: float = 1.0 - np.exp(-4.0),
    L: int = 5,
    t: int = 1,
    *,
    measurement: Measurement = Measurement.LINEAR,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Single-step sliding-window variational adaptive Kalman filter (SWVAKF).

    Args:
        xkk: ``[B, nx]`` previous posterior state estimate.
        Pkk: ``[B, nx, nx]`` previous posterior covariance.
        xkk_A: ``[B, C, nx]`` stored filtered state posteriors for the preceding window
            (``C = min(t - 1, L + 1)``).
        Pkk_A: ``[B, C, nx, nx]`` stored filtered covariances for the preceding window.
        ykk, ukk: ``[B]`` inverse-Wishart degrees of freedom for ``Q`` and ``R``.
        Ykk, Ukk: ``[B, nx, nx]`` and ``[B, nz, nz]`` inverse-Wishart scale matrices.
        zA: ``[B, W, nz]`` sliding window of measurements ending at current step ``t``
            (``W = min(t, L + 1)``).
        Q, R: ``[B, nx, nx]`` and ``[B, nz, nz]`` current noise covariance estimates.
        rou: forgetting factor in ``(0, 1]``.
        L: sliding-window lag length (positive integer).
        t: 1-based time step index (``t >= 1``).

    Returns:
        ``(xkk, Pkk, xkk_A, Pkk_A, ykk, Ykk, ukk, Ukk, Q, R, Pk1k)``.
    """
    rou_f = _validate_forgetting(rou)
    win_l = _validate_positive_int(L, "L")
    step_t = _validate_positive_int(t, "t")

    B, nx = xkk.shape

    # Forward Kalman filter step using current (Q, R)
    xk1k, Pk1k = predict(xkk, Pkk, F, Q, measurement)
    z_cur = zA[:, -1]
    H_lin, z_lin = measurement.linearize(xk1k, H, z_cur)
    HT_lin = mT(H_lin)
    zk1k = project(H_lin, xk1k)
    Pzzk1k = H_lin @ Pk1k @ HT_lin + R
    Pxzk1k = Pk1k @ HT_lin
    Kk = mrdivide(Pxzk1k, Pzzk1k)
    xkk = xk1k + mv(Kk, z_lin - zk1k)
    Pkk = Pk1k - Kk @ H_lin @ Pk1k

    # Append filtered posterior to sliding window (capped at L + 1 entries)
    if step_t <= win_l + 1:
        xkk_A = cat([xkk_A, xkk[:, None]], axis=1)
        Pkk_A = cat([Pkk_A, Pkk[:, None]], axis=1)
    else:
        xkk_A = cat([xkk_A[:, 1:], xkk[:, None]], axis=1)
        Pkk_A = cat([Pkk_A[:, 1:], Pkk[:, None]], axis=1)

    # Backward RTS smoothing over the trailing M = min(t - 1, L) transitions
    if step_t >= 2:
        yk1k = rou_f * ykk
        Yk1k = rou_f * Ykk
        uk1k = rou_f * ukk
        Uk1k = rou_f * Ukk

        xkN = xkk
        PkN = Pkk
        HT = mT(H)

        Ak = np.zeros((B, nx, nx), dtype=np.float64)
        r_end = measurement.residual(z_cur - project(H, xkN))
        Bk = outer(r_end, r_end) + H @ PkN @ HT

        M = (step_t - 1) if step_t <= win_l + 1 else win_l
        for j in range(M - 1, -1, -1):
            xk_1 = xkk_A[:, j]
            Pk_1 = Pkk_A[:, j]

            xkk_1 = xk_1 @ F.T
            Pkk_1 = F @ Pk_1 @ F.T + Q
            Gk_1 = mrdivide(Pk_1 @ F.T, Pkk_1)
            xk_1N = xk_1 + mv(Gk_1, xkN - xkk_1)
            Pk_1N = Pk_1 - Gk_1 @ (Pkk_1 - PkN) @ mT(Gk_1)

            Pk_1kN = Gk_1 @ PkN
            FP = F @ Pk_1kN
            e_q = xkN - xk_1N @ F.T
            F_Q = PkN - mT(FP) - FP + F @ Pk_1N @ F.T + outer(e_q, e_q)
            Ak = Ak + F_Q

            r_j = measurement.residual(zA[:, j] - project(H, xk_1N))
            F_R = outer(r_j, r_j) + H @ Pk_1N @ HT
            Bk = Bk + F_R

            xkN = xk_1N
            PkN = Pk_1N

        ykk = yk1k + M
        Ykk = Yk1k + Ak
        Q = Ykk / ykk[:, None, None]

        ukk = uk1k + (M + 1)
        Ukk = Uk1k + Bk
        R = Ukk / ukk[:, None, None]

    return xkk, Pkk, xkk_A, Pkk_A, ykk, Ykk, ukk, Ukk, Q, R, Pk1k


def swvakf_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    L: int = 5,
    rou: float = 1.0 - np.exp(-4.0),
    y0: float | np.ndarray = 0.0,
    Y0: np.ndarray | None = None,
    u0: float | np.ndarray = 0.0,
    U0: np.ndarray | None = None,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence SWVAKF (defaults: ``L=5, rou=1-exp(-4)``, uninformative initial ``y0=u0=0``).

    Args:
        L: sliding-window lag length (number of backward RTS steps once ``t > L``).
        rou: forgetting factor in ``(0, 1]`` for inverse-Wishart sufficient statistics.
        y0, u0: initial inverse-Wishart degrees of freedom for ``Q`` and ``R`` (default ``0.0``).
        Y0, U0: initial inverse-Wishart scale matrices (defaults ``y0 * Q0`` and ``u0 * R0``).

    Returns:
        ``BaselineResult`` with ``diag`` containing ``Q`` (``[B, T, nx, nx]``),
        ``R`` (``[B, T, nz, nz]``), ``y`` (``[B, T]``), ``Y`` (``[B, T, nx, nx]``),
        ``u`` (``[B, T]``), and ``U`` (``[B, T, nz, nz]``).
    """
    win_l = _validate_positive_int(L, "L")
    rou_f = _validate_forgetting(rou)

    B, T, nz = z.shape
    nx = model.nx
    Q_m = model.Q0 if Q is None else Q
    R_m = model.R0 if R is None else R
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)
    Qk = bcast(Q_m, B)
    Rk = bcast(R_m, B)

    yk = _init_iw_dof(y0, B, "y0")
    uk = _init_iw_dof(u0, B, "u0")
    Yk = yk[:, None, None] * Qk if Y0 is None else bcast(Y0, B)
    Uk = uk[:, None, None] * Rk if U0 is None else bcast(U0, B)

    xkk_A = np.zeros((B, 0, nx), dtype=np.float64)
    Pkk_A = np.zeros((B, 0, nx, nx), dtype=np.float64)
    zA = np.zeros((B, 0, nz), dtype=np.float64)

    xs = np.empty((B, T, nx), dtype=np.float64)
    Ps = np.empty((B, T, nx, nx), dtype=np.float64)
    Qs = np.empty((B, T, nx, nx), dtype=np.float64)
    Rs = np.empty((B, T, nz, nz), dtype=np.float64)
    ys = np.empty((B, T), dtype=np.float64)
    Ys = np.empty((B, T, nx, nx), dtype=np.float64)
    us = np.empty((B, T), dtype=np.float64)
    Us = np.empty((B, T, nz, nz), dtype=np.float64)

    for k in range(T):
        t = k + 1
        if t <= win_l + 1:
            zA = np.concatenate([zA, z[:, k, None]], axis=1)
        else:
            zA = np.concatenate([zA[:, 1:], z[:, k, None]], axis=1)

        xkk, Pkk, xkk_A, Pkk_A, yk, Yk, uk, Uk, Qk, Rk, _ = swvakf(
            xkk,
            Pkk,
            xkk_A,
            Pkk_A,
            yk,
            Yk,
            uk,
            Uk,
            model.F,
            model.H,
            zA,
            Qk,
            Rk,
            rou=rou_f,
            L=win_l,
            t=t,
            measurement=model.measurement,
        )
        xs[:, k], Ps[:, k] = xkk, Pkk
        Qs[:, k], Rs[:, k] = Qk, Rk
        ys[:, k], Ys[:, k] = yk, Yk
        us[:, k], Us[:, k] = uk, Uk

    return BaselineResult(
        x=xs,
        P=Ps,
        diag={"Q": Qs, "R": Rs, "y": ys, "Y": Ys, "u": us, "U": Us},
    )
