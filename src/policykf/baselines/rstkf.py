"""Vectorized Student-t variational Bayesian Kalman filters (RSTKF family).

Implements two Student-t VB filter variants from Huang et al. (IEEE TAES 2017 / TSP 2019):
- ``apivbkf`` / ``apivbkf_update`` / ``apivbkf_run``: adaptive-prior RSTKF that updates the
  Student-t auxiliary scales (xi, lambda) and the inverse-Wishart posterior of ``P^-`` before
  updating the state posterior, running a fixed number ``N`` of variational iterations per step.
  This kernel backs both ``RSTKF@YH07`` and ``RSTKF_adaptive@YH09`` (distinct from
  ``stkf.apivbkf_1_run``, which updates the state first and includes an early-stopping check).
- ``rstkf_fixed`` / ``rstkf_fixed_update`` / ``rstkf_fixed_run``: fixed-prior Student-t VB
  filter (``RSTKF_fixed@YH09``) that keeps the nominal predicted covariance ``P^-`` and
  measurement covariance ``R`` fixed as Student-t scale matrices while iterating the scalar
  weights ``lambda1, lambda2`` and state posterior for ``N`` iterations.

All routines operate on batched FP64 arrays following ``policykf.baselines._common`` conventions.
"""

from __future__ import annotations

import numpy as np

from policykf.baselines._common import (
    BaselineResult,
    bcast,
    inv,
    mrdivide,
    mT,
    mv,
    outer,
    predict,
    project,
    trace,
)
from policykf.datagen.model import Measurement, TrackModel


def _validate_positive_int(val: int | float, name: str) -> int:
    if isinstance(val, bool) or not np.isfinite(val) or val < 1 or int(val) != val:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def _validate_positive_float(val: float, name: str) -> float:
    if isinstance(val, bool) or not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a finite positive scalar, got {val!r}")
    return float(val)


def apivbkf(
    xkk: np.ndarray,
    Pkk: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    N: int = 10,
    v1: float = 5.0,
    v2: float = 5.0,
    tao: float = 5.0,
    *,
    measurement: Measurement = Measurement.LINEAR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-step weight-first adaptive RSTKF (fixed ``N`` VB iterations).

    Returns:
        ``(xk1k1 [B, nx], Pk1k1 [B, nx, nx], E_kasai [B], E_lamda [B])``.
    """
    xk1k, Pk1k = predict(xkk, Pkk, F, Q, measurement)
    H_lin, z_lin = measurement.linearize(xk1k, H, z)
    return apivbkf_update(
        xk1k, Pk1k, H_lin, z_lin, R, N, v1, v2, tao, measurement=measurement
    )


def apivbkf_update(
    xk1k: np.ndarray,
    Pk1k: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    R: np.ndarray,
    N: int = 10,
    v1: float = 5.0,
    v2: float = 5.0,
    tao: float = 5.0,
    *,
    measurement: Measurement = Measurement.LINEAR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Measurement update for weight-first adaptive RSTKF."""
    n_iter = _validate_positive_int(N, "N")
    v1_f = _validate_positive_float(v1, "v1")
    v2_f = _validate_positive_float(v2, "v2")
    tao_f = _validate_positive_float(tao, "tao")

    B, nx = xk1k.shape
    nz = z.shape[-1]

    xkk = xk1k
    Pkk = Pk1k
    t0 = nx + 1.0 + tao_f
    T0 = tao_f * Pk1k
    E_i_Pk1k = (t0 - nx - 1.0) * inv(T0)
    R_b = bcast(R, B)
    inv_R = inv(R_b)
    HT = mT(H)
    zk1k = project(H, xk1k)
    innov_prior = z - zk1k

    E_kasai = np.ones(B, dtype=np.float64)
    E_lamda = np.ones(B, dtype=np.float64)

    for _ in range(n_iter):
        dx = xkk - xk1k
        r = measurement.residual(z - project(H, xkk))
        Dk1 = outer(dx, dx) + Pkk
        Dk2 = outer(r, r) + H @ Pkk @ HT

        gama1 = trace(Dk1 @ E_i_Pk1k)
        gama2 = trace(Dk2 @ inv_R)
        E_kasai = (v1_f + nx) / (v1_f + gama1)
        E_lamda = (v2_f + nz) / (v2_f + gama2)

        tk1k = t0 + 1.0
        Tk1k = T0 + E_kasai[:, None, None] * Dk1
        E_i_Pk1k = (tk1k - nx - 1.0) * inv(Tk1k)

        D_Pk1k = inv(E_i_Pk1k) / E_kasai[:, None, None]
        D_R = R_b / E_lamda[:, None, None]
        Pzzk1k = H @ D_Pk1k @ HT + D_R
        Pxzk1k = D_Pk1k @ HT
        Kk = mrdivide(Pxzk1k, Pzzk1k)
        xkk = xk1k + mv(Kk, innov_prior)
        Pkk = D_Pk1k - Kk @ H @ D_Pk1k

    return xkk, Pkk, E_kasai, E_lamda


def rstkf_fixed(
    xkk: np.ndarray,
    Pkk: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    N: int = 10,
    v1: float = 5.0,
    v2: float = 5.0,
    *,
    measurement: Measurement = Measurement.LINEAR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-step fixed-prior Student-t VB Kalman filter (fixed ``N`` iterations).

    Returns:
        ``(xk1k1 [B, nx], Pk1k1 [B, nx, nx], lamda1 [B], lamda2 [B])``.
    """
    xk1k, Pk1k = predict(xkk, Pkk, F, Q, measurement)
    H_lin, z_lin = measurement.linearize(xk1k, H, z)
    return rstkf_fixed_update(
        xk1k, Pk1k, H_lin, z_lin, R, N, v1, v2, measurement=measurement
    )


def rstkf_fixed_update(
    xk1k: np.ndarray,
    Pk1k: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    R: np.ndarray,
    N: int = 10,
    v1: float = 5.0,
    v2: float = 5.0,
    *,
    measurement: Measurement = Measurement.LINEAR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Measurement update for fixed-prior Student-t VB Kalman filter."""
    n_iter = _validate_positive_int(N, "N")
    v1_f = _validate_positive_float(v1, "v1")
    v2_f = _validate_positive_float(v2, "v2")

    B, nx = xk1k.shape
    nz = z.shape[-1]

    xkk = xk1k
    Pkk = Pk1k
    inv_Pk1k = inv(Pk1k)
    R_b = bcast(R, B)
    inv_R = inv(R_b)
    HT = mT(H)
    zk1k = project(H, xk1k)
    innov_prior = z - zk1k

    lamda1 = np.ones(B, dtype=np.float64)
    lamda2 = np.ones(B, dtype=np.float64)

    for _ in range(n_iter):
        dx = xkk - xk1k
        r = measurement.residual(z - project(H, xkk))
        Dk1 = outer(dx, dx) + Pkk
        Dk2 = outer(r, r) + H @ Pkk @ HT

        gama1 = trace(Dk1 @ inv_Pk1k)
        gama2 = trace(Dk2 @ inv_R)
        lamda1 = (v1_f + nx) / (v1_f + gama1)
        lamda2 = (v2_f + nz) / (v2_f + gama2)

        D_Pk1k = Pk1k / lamda1[:, None, None]
        D_R = R_b / lamda2[:, None, None]
        Pzzk1k = H @ D_Pk1k @ HT + D_R
        Pxzk1k = D_Pk1k @ HT
        Kk = mrdivide(Pxzk1k, Pzzk1k)
        xkk = xk1k + mv(Kk, innov_prior)
        Pkk = D_Pk1k - Kk @ H @ D_Pk1k

    return xkk, Pkk, lamda1, lamda2


def apivbkf_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 10,
    v1: float = 5.0,
    v2: float = 5.0,
    tao: float = 5.0,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence weight-first adaptive RSTKF (``RSTKF@YH07`` / ``RSTKF_adaptive@YH09``).

    Returns:
        ``BaselineResult`` with ``diag`` containing ``E_kasai`` and ``E_lamda`` (shape ``[B, T]``).
    """
    n_iter = _validate_positive_int(N, "N")
    v1_f = _validate_positive_float(v1, "v1")
    v2_f = _validate_positive_float(v2, "v2")
    tao_f = _validate_positive_float(tao, "tao")

    B, T, _ = z.shape
    nx = model.nx
    Q_m = model.Q0 if Q is None else Q
    R_m = model.R0 if R is None else R
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)

    xs = np.empty((B, T, nx), dtype=np.float64)
    Ps = np.empty((B, T, nx, nx), dtype=np.float64)
    ks = np.empty((B, T), dtype=np.float64)
    ls = np.empty((B, T), dtype=np.float64)

    for k in range(T):
        xkk, Pkk, E_kasai, E_lamda = apivbkf(
            xkk,
            Pkk,
            model.F,
            model.H,
            z[:, k],
            Q_m,
            R_m,
            N=n_iter,
            v1=v1_f,
            v2=v2_f,
            tao=tao_f,
            measurement=model.measurement,
        )
        xs[:, k], Ps[:, k], ks[:, k], ls[:, k] = xkk, Pkk, E_kasai, E_lamda

    return BaselineResult(x=xs, P=Ps, diag={"E_kasai": ks, "E_lamda": ls})


def rstkf_fixed_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 10,
    v1: float = 5.0,
    v2: float = 5.0,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence fixed-prior Student-t VB filter (``RSTKF_fixed@YH09``).

    Returns:
        ``BaselineResult`` with ``diag`` containing ``lamda1`` and ``lamda2`` (shape ``[B, T]``).
    """
    n_iter = _validate_positive_int(N, "N")
    v1_f = _validate_positive_float(v1, "v1")
    v2_f = _validate_positive_float(v2, "v2")

    B, T, _ = z.shape
    nx = model.nx
    Q_m = model.Q0 if Q is None else Q
    R_m = model.R0 if R is None else R
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)

    xs = np.empty((B, T, nx), dtype=np.float64)
    Ps = np.empty((B, T, nx, nx), dtype=np.float64)
    l1s = np.empty((B, T), dtype=np.float64)
    l2s = np.empty((B, T), dtype=np.float64)

    for k in range(T):
        xkk, Pkk, lamda1, lamda2 = rstkf_fixed(
            xkk,
            Pkk,
            model.F,
            model.H,
            z[:, k],
            Q_m,
            R_m,
            N=n_iter,
            v1=v1_f,
            v2=v2_f,
            measurement=model.measurement,
        )
        xs[:, k], Ps[:, k], l1s[:, k], l2s[:, k] = xkk, Pkk, lamda1, lamda2

    return BaselineResult(x=xs, P=Ps, diag={"lamda1": l1s, "lamda2": l2s})
