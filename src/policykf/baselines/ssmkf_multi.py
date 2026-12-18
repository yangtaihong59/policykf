# ruff: noqa: E501  (preserve MATLAB reference paths in docstring)
"""Multiple-outlier-robust KF with per-dimension statistical similarity weights (ssmkf_2).

Corresponds to:
    huang_yulong_papers_and_code/AdemocodeforthepaperAnovelmultiple-outlier-robustKalmanfilter/Demo code for the paper ''A novel multiple-outlier-robust Kalman filter''/ssmkf_2.m
    huang_yulong_papers_and_code/AdemocodeforthepaperAnovelmultiple-outlier-robustKalmanfilter/Demo code for the paper ''A novel multiple-outlier-robust Kalman filter''/fun_pu_i.m
Original MATLAB code: Y. Huang's group, "A novel multiple-outlier-robust Kalman filter"
(no standalone copyright header in source). Python translation: policykf A1, 2026-09-25.

Unlike scalar lambda in ssmkf_1, each whitened dimension receives an independent weight:

    S = utchol(P^-), S_R = utchol(R)
    P_tilde^- = S Pi_x^{-1} S^T, R_tilde = S_R Pi_z^{-1} S_R^T, standard KF update yields x, P
    e_x = diag(S^{-1} D_1 S^{-T}), e_z = diag(S_R^{-1} D_2 S_R^{-T}) (D_1, D_2 as in ssmkf_1)
    Pi = diag(fun_pu_i(e)): flag=1 exp(0.5*(1-e)/sigma^2), flag=2 (nu+1)/(nu+e), flag=3 sqrt((nu+1)/(nu+e))

Defaults from main.m: sigma = 15, v = 5, N = 50, flag = 3.
"""

from __future__ import annotations

import numpy as np

from policykf.baselines._common import (
    BaselineResult,
    any_,
    bcast,
    diagonal,
    exp,
    inv,
    keep,
    mrdivide,
    mT,
    mv,
    norm,
    ones,
    outer,
    sqrt,
    utchol,
    where,
)
from policykf.datagen.model import TrackModel


def fun_pu_i(c: np.ndarray, sigma: float, v: float, flag: int) -> np.ndarray:
    """fun_pu_i.m: per-dimension weight diagonal [..., n]."""
    if flag == 1:
        pu = exp(0.5 / sigma**2 * (1 - c))
    elif flag == 2:
        pu = (v + 1) / (v + c)
    elif flag == 3:
        pu = sqrt((v + 1) / (v + c))
    else:
        raise ValueError(f"flag must be 1, 2, or 3, got {flag}")
    return where(pu < 1e-8, pu + 1e-8, pu)


def ssmkf_2(xkk, Pkk, F, H, z, Q, R, sigma, v, N, flag):
    """Single-step multiple-outlier SSMKF (ssmkf_2.m).

    Returns:
        (xkk, Pkk, Pu_x [B, nx], Pu_z [B, nz]), where Pu are the weight diagonals upon exit.
    """
    # Time update
    xk1k = xkk @ F.T
    Pk1k = F @ Pkk @ F.T + Q
    return ssmkf_2_update(xk1k, Pk1k, H, z, R, sigma, v, N, flag)


def ssmkf_2_update(xk1k, Pk1k, H, z, R, sigma, v, N, flag):
    """Multiple-outlier SSMKF measurement update step (dimension- and backend-agnostic; shared with Phase B 15-state)."""
    B, nx = xk1k.shape
    nz = z.shape[-1]

    # Measurement update
    xkk = xk1k
    Pkk = Pk1k
    Sk1k = utchol(Pk1k)
    SR = bcast(utchol(R), B)
    I_Sk1k = inv(Sk1k)
    I_SR = inv(SR)
    Pu_x = ones(xk1k, (B, nx))
    Pu_z = ones(xk1k, (B, nz))

    active = ones(xk1k, (B,)) > 0
    for _ in range(N):
        xkk_i = xkk

        # Per-dimension weighted effective covariances
        D_Pk1k = Sk1k @ (mT(Sk1k) / Pu_x[:, :, None])
        D_R = SR @ (mT(SR) / Pu_z[:, :, None])
        zk1k = xk1k @ H.T
        Pzzk1k = H @ D_Pk1k @ H.T + D_R
        Pxzk1k = D_Pk1k @ H.T
        Kk = mrdivide(Pxzk1k, Pzzk1k)
        xkk = keep(active, xk1k + mv(Kk, z - zk1k), xkk)
        Pkk = keep(active, D_Pk1k - Kk @ H @ D_Pk1k, Pkk)

        # Convergence check
        td = norm(xkk - xkk_i) / norm(xkk)
        active = active & ~(td <= 1e-16)
        if not any_(active):
            break

        # Diagonals of whitened second moments -> per-dimension weights
        dx = xkk - xk1k
        r = z - xkk @ H.T
        Dk1 = outer(dx, dx) + Pkk
        Dk2 = outer(r, r) + H @ Pkk @ H.T
        ex = diagonal(I_Sk1k @ Dk1 @ mT(I_Sk1k))
        ez = diagonal(I_SR @ Dk2 @ mT(I_SR))
        Pu_x = keep(active, fun_pu_i(ex, sigma, v, flag), Pu_x)
        Pu_z = keep(active, fun_pu_i(ez, sigma, v, flag), Pu_z)

    return xkk, Pkk, Pu_x, Pu_z


def ssmkf_2_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    sigma: float = 15.0,
    v: float = 5.0,
    N: int = 50,
    flag: int = 3,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence multiple-outlier SSMKF (main.m defaults). diag: ``Pu_x`` [B,T,nx], ``Pu_z`` [B,T,nz]."""
    B, T, nz = z.shape
    nx = model.nx
    Q = model.Q0 if Q is None else Q
    R = model.R0 if R is None else R
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)
    xs = np.empty((B, T, nx))
    Ps = np.empty((B, T, nx, nx))
    Pxs = np.empty((B, T, nx))
    Pzs = np.empty((B, T, nz))
    for k in range(T):
        xkk, Pkk, Pu_x, Pu_z = ssmkf_2(xkk, Pkk, model.F, model.H, z[:, k], Q, R, sigma, v, N,
                                       flag)
        xs[:, k], Ps[:, k], Pxs[:, k], Pzs[:, k] = xkk, Pkk, Pu_x, Pu_z
    return BaselineResult(x=xs, P=Ps, diag={"Pu_x": Pxs, "Pu_z": Pzs})
