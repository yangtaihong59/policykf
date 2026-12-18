# ruff: noqa: E501  (preserve MATLAB reference paths in docstring)
"""Robust Kalman filter with adaptive estimate of time-varying measurement bias (IVBKF).

Corresponds to: huang_yulong_papers_and_code/MatlabcodeforthepaperANewRobustKalmanFilterwithAdaptiveEstimateofTime-VaryingMeasurementBias/ivbkf.m
Original MATLAB code: Y. Huang et al., "A New Robust Kalman Filter with Adaptive Estimate of
Time-Varying Measurement Bias" (no standalone copyright header in source).
Python translation: policykf A1, 2026-09-25.

Measurement model z = Hx + eta + v with random-walk bias eta ~ N(u, U) (forgetting factor rho),
R^{-1} ~ Wishart(t, T^{-1}), and heavy-tail scale lambda ~ Gamma. Single-step VB iteration:

    A = (z - Hx - E[eta])(.)^T + HPH^T + P_eta, t^+ = t^- + 1, T^+ = T^- + E[lambda]*A, E[R^{-1}] = t^+ T^{+-1}
    R_tilde = E[R^{-1}]^{-1}/E[lambda], standard KF update x = x^- + K(z - Hx^- - E[eta])
    Bias: W = U^-(U^- + E[R])^{-1}, u^+ = u^- + W(z - Hx - u^-), U^+ = U^- - W U^-
    E[lambda] = 0.5*(nu + nz) / 0.5*(nu + tr(HPH^T E[R]^{-1}) + tr((z - Hx - u^-)(.)^T (U^- + E[R])^{-1}))
    Prediction: u^- = u, U^- = U/rho, t^- = rho*t, T^- = rho*T

Defaults from main.m: N = Nm = 50, v = 5, rho = rou = 1 - exp(-4); initial ukk = 0, Ukk = 100
(paper scalar model has R0 = 100, here 100*I), tkk = 5, Tkk = tkk*R0.
Consistent with MATLAB: if convergence triggers on iteration i, returned u, U come from iteration
i-1 while t, T come from iteration i; if convergence triggers on iteration 1, MATLAB raises an
unassigned-variable error for uk1k1, and the NumPy reference path likewise raises rather than
silently returning the prior.
"""

from __future__ import annotations

import numpy as np

from policykf.baselines._common import (
    BaselineResult,
    any_,
    bcast,
    inv,
    keep,
    mrdivide,
    mv,
    norm,
    ones,
    outer,
    trace,
)
from policykf.datagen.model import TrackModel


def ivbkf(xkk, Pkk, F, H, z, Q, ukk, Ukk, tkk, Tkk, N, v, rou):
    """Single-step IVBKF (ivbkf.m).

    Args:
        ukk: [B, nz] bias mean; Ukk: [B, nz, nz] bias covariance.
        tkk: [B] Wishart degrees of freedom; Tkk: [B, nz, nz] inverse scale.

    Returns:
        (xk1k1, Pk1k1, uk1k1, Uk1k1, tk1k1, Tk1k1, E_lamda [B]).
    """
    # Time update
    xk1k = xkk @ F.T
    Pk1k = F @ Pkk @ F.T + Q

    # Bias and Wishart parameter prediction (forgetting factor rho)
    uk1k = ukk
    Uk1k = Ukk / rou
    tk1k = rou * tkk
    Tk1k = rou * Tkk
    return ivbkf_update(xk1k, Pk1k, H, z, uk1k, Uk1k, tk1k, Tk1k, N, v)


def ivbkf_update(xk1k, Pk1k, H, z, uk1k, Uk1k, tk1k, Tk1k, N, v):
    """IVBKF measurement update step (dimension- and backend-agnostic; shared with Phase B 15-state).

    uk1k/Uk1k/tk1k/Tk1k are the already-predicted bias mean/covariance and Wishart parameters.

    Returns:
        (xk1k1, Pk1k1, uk1k1, Uk1k1, tk1k1, Tk1k1, E_lamda [B]).
    """
    B, _ = xk1k.shape
    nz = z.shape[-1]

    # Measurement update
    xk1k1 = xk1k
    Pk1k1 = Pk1k

    # Initialization
    E_eta = uk1k
    P_eta = Uk1k
    E_lamda = ones(xk1k, (B,))
    uk1k1, Uk1k1 = uk1k, Uk1k
    tk1k1, Tk1k1 = tk1k, Tk1k

    active = ones(xk1k, (B,)) > 0
    for iteration in range(N):
        # Measurement noise covariance posterior
        r = z - xk1k1 @ H.T - E_eta
        Ak = outer(r, r) + H @ Pk1k1 @ H.T + P_eta
        tk1k1 = keep(active, tk1k + 1, tk1k1)
        Tk1k1 = keep(active, Tk1k + E_lamda[:, None, None] * Ak, Tk1k1)
        E_inv_R = tk1k1[:, None, None] * inv(Tk1k1)

        xk1k1_i = xk1k1

        # State posterior
        D_R = inv(E_inv_R) / E_lamda[:, None, None]
        zk1k = xk1k @ H.T
        Pzzk1k = H @ Pk1k @ H.T + D_R
        Pxzk1k = Pk1k @ H.T
        Kk = mrdivide(Pxzk1k, Pzzk1k)
        xk1k1 = keep(active, xk1k + mv(Kk, z - zk1k - E_eta), xk1k1)
        Pk1k1 = keep(active, Pk1k - Kk @ H @ Pk1k, Pk1k1)

        # Convergence check
        td = norm(xk1k1 - xk1k1_i) / norm(xk1k1)
        if iteration == 0 and isinstance(xk1k, np.ndarray) and np.any(active & (td <= 1e-16)):
            raise FloatingPointError("ivbkf.m: uk1k1/Uk1k1 unassigned after first-iteration convergence")
        active = active & ~(td <= 1e-16)
        if not any_(active):
            break

        # Bias eta and scale lambda
        E_R = inv(E_inv_R)
        zk1 = z - xk1k1 @ H.T
        Wk1 = mrdivide(Uk1k, Uk1k + E_R)
        u_new = uk1k + mv(Wk1, zk1 - uk1k)
        U_new = Uk1k - Wk1 @ Uk1k
        alpha = 0.5 * (v + nz)
        e = zk1 - uk1k
        beta = 0.5 * (v + trace(mrdivide(H @ Pk1k1 @ H.T, E_R))
                      + trace(mrdivide(outer(e, e), Uk1k + E_R)))

        # Expectations
        uk1k1 = keep(active, u_new, uk1k1)
        Uk1k1 = keep(active, U_new, Uk1k1)
        E_eta = keep(active, u_new, E_eta)
        P_eta = keep(active, U_new / E_lamda[:, None, None], P_eta)
        E_lamda = keep(active, alpha / beta, E_lamda)

    return xk1k1, Pk1k1, uk1k1, Uk1k1, tk1k1, Tk1k1, E_lamda


def ivbkf_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 50,
    v: float = 5.0,
    rou: float = 1.0 - np.exp(-4.0),
    ukk: np.ndarray | None = None,
    Ukk: np.ndarray | None = None,
    tkk: float = 5.0,
    Tkk: np.ndarray | None = None,
    Q: np.ndarray | None = None,
    P0: np.ndarray | None = None,
    Ukk_diag: float | None = None,
) -> BaselineResult:
    """Full-sequence IVBKF (main.m defaults).

    Args:
        ukk: initial bias mean, default 0.
        Ukk: initial bias covariance, default 100*I (or ``Ukk_diag * I`` when ``Ukk_diag`` is given).
        tkk: initial Wishart degrees of freedom, default 5.
        Tkk: default tkk*R0.
        Ukk_diag: scalar diagonal shortcut for isotropic initial bias covariance ``Ukk_diag * I``.

    Returns:
        BaselineResult with diag containing ``bias`` [B,T,nz] (bias estimate u), ``U`` [B,T,nz,nz],
        ``R_hat`` [B,T,nz,nz] (= T/t, inverse-Wishart point estimate), and ``E_lamda`` [B,T].
    """
    if Ukk is not None and Ukk_diag is not None:
        raise ValueError("Specify at most one of Ukk and Ukk_diag")
    B, T, nz = z.shape
    nx = model.nx
    Q = model.Q0 if Q is None else Q
    uk = np.zeros((B, nz)) if ukk is None else np.array(np.broadcast_to(ukk, (B, nz)), float)
    if Ukk is None:
        u_scale = 100.0 if Ukk_diag is None else float(Ukk_diag)
        Uk = bcast(u_scale * np.eye(nz), B)
    else:
        Uk = bcast(Ukk, B)
    tk = np.full(B, float(tkk))
    Tk = bcast(tkk * model.R0 if Tkk is None else Tkk, B)
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)
    xs = np.empty((B, T, nx))
    Ps = np.empty((B, T, nx, nx))
    us = np.empty((B, T, nz))
    Us = np.empty((B, T, nz, nz))
    Rh = np.empty((B, T, nz, nz))
    ls = np.empty((B, T))
    for k in range(T):
        xkk, Pkk, uk, Uk, tk, Tk, E_lamda = ivbkf(xkk, Pkk, model.F, model.H, z[:, k], Q,
                                                  uk, Uk, tk, Tk, N, v, rou)
        xs[:, k], Ps[:, k], us[:, k], Us[:, k] = xkk, Pkk, uk, Uk
        Rh[:, k], ls[:, k] = Tk / tk[:, None, None], E_lamda
    return BaselineResult(x=xs, P=Ps, diag={"bias": us, "U": Us, "R_hat": Rh, "E_lamda": ls})
