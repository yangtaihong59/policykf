# ruff: noqa: E501  (preserve MATLAB reference paths in docstring)
"""Statistical Similarity Measure-based Adaptive Outlier-Robust KF (AORKF / AORSE).

Corresponds to:
    huang_yulong_papers_and_code/CodeonStatisticalSimilarityMeasureSSM-basedAdaptiveRobustKF/Code on Statistical Similarity MeasureSSM-based Adaptive Robust KF/aorkf.m
    (same directory fun_ap.m; reference ssmkf.m matches ssmkf_1.m except convergence threshold epsilon)
Original MATLAB code: M. Bai, Y. Huang, Y. Zhang and J. Chambers, "Statistical Similarity
Measure-based Adaptive Outlier-Robust State Estimator With Applications", IEEE TAC.
Demo code written by Mingming Bai (contact in the original MATLAB header; see PROVENANCE.md).
Python translation: policykf A1, 2026-09-25.

Single-step measurement update (inverse-Wishart priors t = tau_P, T = tau_P * P^-; u = tau_R, U = tau_R * R):

    P_tilde^- = E[P^-]/lambda_1, R_tilde = E[R]/lambda_2, standard KF update yields x, P
    D_1 = (x - x^-)(x - x^-)^T + P, D_2 = (z - Hx)(z - Hx)^T + HPH^T
    E[P^-] = (T + 0.5*lambda_1*D_1)/(t + 0.5), E[R] = (U + 0.5*lambda_2*D_2)/(u + 0.5)
    gamma_1 = tr(D_1 E[P^-]^{-1}), gamma_2 = tr(D_2 E[R]^{-1}), lambda = fun_ap(gamma)

Defaults from main.m: sigma = 5, v_sq = 5, tau_P = tau_R = 2, N = 50, epsilon = 1e-8, flag = 3.
"""

from __future__ import annotations

import numpy as np

from policykf.baselines._common import (
    BaselineResult,
    any_,
    bcast,
    exp,
    keep,
    mrdivide,
    mv,
    norm,
    ones,
    outer,
    solve,
    sqrt,
    trace,
    where,
)
from policykf.datagen.model import TrackModel


def fun_ap(gama1, gama2, sigma, v, flag, nx, nz):
    """fun_ap.m: compute lambda_1, lambda_2 from gamma_1, gamma_2 (three similarity functions with singularity floor)."""
    if flag == 1:
        lamda1 = exp(0.5 * (nx - gama1) / sigma**2)
        lamda2 = exp(0.5 * (nz - gama2) / sigma**2)
    elif flag == 2:
        lamda1 = (v + nx) / (v + gama1)
        lamda2 = (v + nz) / (v + gama2)
    elif flag == 3:
        lamda1 = sqrt((v + nx) / (v + gama1))
        lamda2 = sqrt((v + nz) / (v + gama2))
    else:
        raise ValueError(f"flag must be 1, 2, or 3, got {flag}")
    lamda1 = where(lamda1 < 1e-8, lamda1 + 1e-8, lamda1)
    lamda2 = where(lamda2 < 1e-8, lamda2 + 1e-8, lamda2)
    return lamda1, lamda2


def aorkf(xkk, Pkk, F, H, z, Q, R, sigma, v, tao_P, tao_R, N, epsilon, flag):
    """Single-step AORKF (aorkf.m).

    Returns:
        (xkk, Pkk, lamda1 [B], lamda2 [B], E_Pk1k [B,nx,nx], E_R [B,nz,nz]) upon loop exit.
    """
    # Time update
    xk1k = xkk @ F.T
    Pk1k = F @ Pkk @ F.T + Q
    return aorkf_update(xk1k, Pk1k, H, z, R, sigma, v, tao_P, tao_R, N, epsilon, flag)


def aorkf_update(xk1k, Pk1k, H, z, R, sigma, v, tao_P, tao_R, N, epsilon, flag):
    """AORKF measurement update step (dimension- and backend-agnostic; shared with Phase B 15-state)."""
    B, nx = xk1k.shape
    nz = z.shape[-1]

    # Measurement update
    xkk = xk1k
    Pkk = Pk1k
    lamda1 = ones(xk1k, (B,))
    lamda2 = ones(xk1k, (B,))

    uk1k = tao_R
    Uk1k = tao_R * bcast(R, B)
    tk1k = tao_P
    Tk1k = tao_P * Pk1k
    E_Pk1k = Pk1k
    E_R = bcast(R, B)

    active = ones(xk1k, (B,)) > 0
    for _ in range(N):
        xkk_i = xkk

        # State estimate
        D_Pk1k = E_Pk1k / lamda1[:, None, None]
        D_R = E_R / lamda2[:, None, None]
        zk1k = xk1k @ H.T
        Pzzk1k = H @ D_Pk1k @ H.T + D_R
        Pxzk1k = D_Pk1k @ H.T
        Kk = mrdivide(Pxzk1k, Pzzk1k)
        xkk = keep(active, xk1k + mv(Kk, z - zk1k), xkk)
        Pkk = keep(active, D_Pk1k - Kk @ H @ D_Pk1k, Pkk)

        # Convergence check
        td = norm(xkk - xkk_i) / norm(xkk)
        active = active & ~(td <= epsilon)
        if not any_(active):
            break

        # Auxiliary matrices
        Dk1 = outer(xkk - xk1k, xkk - xk1k) + Pkk
        r = z - xkk @ H.T
        Dk2 = outer(r, r) + H @ Pkk @ H.T

        # Inverse-Wishart posterior means: E[P^-] and E[R]
        tkk = tk1k + 0.5
        Tkk = Tk1k + 0.5 * lamda1[:, None, None] * Dk1
        ukk = uk1k + 0.5
        Ukk = Uk1k + 0.5 * lamda2[:, None, None] * Dk2
        E_Pk1k_new = Tkk / tkk
        E_R_new = Ukk / ukk

        # Similarity weighting factors
        gama1 = trace(solve(E_Pk1k_new, Dk1))
        gama2 = trace(solve(E_R_new, Dk2))
        l1, l2 = fun_ap(gama1, gama2, sigma, v, flag, nx, nz)

        E_Pk1k = keep(active, E_Pk1k_new, E_Pk1k)
        E_R = keep(active, E_R_new, E_R)
        lamda1 = keep(active, l1, lamda1)
        lamda2 = keep(active, l2, lamda2)

    return xkk, Pkk, lamda1, lamda2, E_Pk1k, E_R


def aorkf_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    sigma: float = 5.0,
    v: float = 5.0,
    tao_P: float = 2.0,
    tao_R: float = 2.0,
    N: int = 50,
    epsilon: float = 1e-8,
    flag: int = 3,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence AORKF (main.m defaults; v corresponds to v_sq in main.m).

    Returns:
        BaselineResult with diag containing ``lamda1``, ``lamda2`` [B,T], ``E_R`` [B,T,nz,nz],
        and ``E_Pk1k`` [B,T,nx,nx].
    """
    B, T, nz = z.shape
    nx = model.nx
    Q = model.Q0 if Q is None else Q
    R = model.R0 if R is None else R
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)
    xs = np.empty((B, T, nx))
    Ps = np.empty((B, T, nx, nx))
    l1 = np.empty((B, T))
    l2 = np.empty((B, T))
    ERs = np.empty((B, T, nz, nz))
    EPs = np.empty((B, T, nx, nx))
    for k in range(T):
        xkk, Pkk, lamda1, lamda2, E_Pk1k, E_R = aorkf(
            xkk, Pkk, model.F, model.H, z[:, k], Q, R, sigma, v, tao_P, tao_R, N, epsilon, flag
        )
        xs[:, k], Ps[:, k], l1[:, k], l2[:, k] = xkk, Pkk, lamda1, lamda2
        ERs[:, k], EPs[:, k] = E_R, E_Pk1k
    return BaselineResult(
        x=xs, P=Ps, diag={"lamda1": l1, "lamda2": l2, "E_R": ERs, "E_Pk1k": EPs}
    )
