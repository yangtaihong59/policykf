# ruff: noqa: E501  (preserve MATLAB reference paths in docstring)
"""Statistical Similarity Measure (SSM) robust KF: joint iteration ssmkf_1 and separated iteration new_ssmkf_1.

Corresponds to:
    huang_yulong_papers_and_code/MatlabcodesforthepaperANovelOutlier-RobustKalmanFilteringFrameworkbasedonStatisticalSimilarityMeasure/ssmkf_1.m
    huang_yulong_papers_and_code/MatlabcodesforthepaperANovelOutlier-RobustKalmanFilteringFrameworkbasedonStatisticalSimilarityMeasure/new_ssmkf_1.m
Original MATLAB code: Y. Huang, Y. Zhang, Y. Zhao, J. Chambers, "A Novel Outlier-Robust
Kalman Filtering Framework based on Statistical Similarity Measure" (no standalone copyright header).
Python translation: policykf A1, 2026-09-25.

Single-step measurement update (flag selects the similarity function):

    P_tilde^- = P^-/lambda_1, R_tilde = R/lambda_2, standard KF update yields x, P
    D_1 = (x - x^-)(x - x^-)^T + P, D_2 = (z - Hx)(z - Hx)^T + HPH^T
    gamma_1 = tr(D_1 P^{--1}), gamma_2 = tr(D_2 R^{-1})
    flag=1 exp : lambda = exp(0.5*(n - gamma)/sigma^2)
    flag=2 log : lambda = (nu + n)/(nu + gamma)          (= RSTKF)
    flag=3 sqrt: lambda = sqrt((nu + n)/(nu + gamma))
    If lambda < 1e-8, lambda += 1e-8.

Defaults from main_1.m: N = 50, sigma = 11; nu depends on flag: v=5 (exp, unused), v_st=10 (log),
v_sr=5 (sqrt). Design §8.2 uses flag=3, so defaults are flag=3, v=5.
"""

from __future__ import annotations

import numpy as np

from policykf.baselines._common import (
    BaselineResult,
    absv,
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

V_DEFAULT = {1: 5.0, 2: 10.0, 3: 5.0}  # main_1.m: v, v_st, v_sr


def fun_lamda(gama: np.ndarray, n: int, sigma: float, v: float, flag: int) -> np.ndarray:
    """Similarity-derived weighting factor (inline 3-way formula from ssmkf_1.m with singularity floor)."""
    if flag == 1:
        lamda = exp(0.5 * (n - gama) / sigma**2)
    elif flag == 2:
        lamda = (v + n) / (v + gama)
    elif flag == 3:
        lamda = sqrt((v + n) / (v + gama))
    else:
        raise ValueError(f"flag must be 1, 2, or 3, got {flag}")
    return where(lamda < 1e-8, lamda + 1e-8, lamda)


def _update(xk1k, Pk1k, H, z, R, lamda1, lamda2):
    """Standard KF measurement update with scaled covariances."""
    D_Pk1k = Pk1k / lamda1[:, None, None]
    D_R = R / lamda2[:, None, None]
    zk1k = xk1k @ H.T
    Pzzk1k = H @ D_Pk1k @ H.T + D_R
    Pxzk1k = D_Pk1k @ H.T
    Kk = mrdivide(Pxzk1k, Pzzk1k)
    xkk = xk1k + mv(Kk, z - zk1k)
    Pkk = D_Pk1k - Kk @ H @ D_Pk1k
    return xkk, Pkk


def ssmkf_1(xkk, Pkk, F, H, z, Q, R, sigma, v, N, flag):
    """Single-step SSMKF (joint fixed-point iteration, ssmkf_1.m).

    Returns:
        (xkk, Pkk, lamda1 [B], lamda2 [B]) upon exit (matching the 3rd/4th outputs of ssmkf_1.m
        in the multi-outlier demo).
    """
    # Time update
    xk1k = xkk @ F.T
    Pk1k = F @ Pkk @ F.T + Q
    return ssmkf_1_update(xk1k, Pk1k, H, z, R, sigma, v, N, flag)


def ssmkf_1_update(xk1k, Pk1k, H, z, R, sigma, v, N, flag):
    """Joint-iteration SSMKF measurement update step (dimension- and backend-agnostic; shared with Phase B 15-state)."""
    B, nx = xk1k.shape
    nz = z.shape[-1]

    # Measurement update: fixed-point iteration
    xkk = xk1k
    Pkk = Pk1k
    lamda1 = ones(xk1k, (B,))
    lamda2 = ones(xk1k, (B,))
    R = bcast(R, B)
    active = ones(xk1k, (B,)) > 0
    for _ in range(N):
        xkk_i = xkk

        x_new, P_new = _update(xk1k, Pk1k, H, z, R, lamda1, lamda2)
        xkk = keep(active, x_new, xkk)
        Pkk = keep(active, P_new, Pkk)

        td = norm(xkk - xkk_i) / norm(xkk)
        active = active & ~(td <= 1e-16)
        if not any_(active):
            break

        Dk1 = outer(xkk - xk1k, xkk - xk1k) + Pkk
        r = z - xkk @ H.T
        Dk2 = outer(r, r) + H @ Pkk @ H.T
        gama1 = trace(solve(Pk1k, Dk1))
        gama2 = trace(solve(R, Dk2))
        lamda1 = keep(active, fun_lamda(gama1, nx, sigma, v, flag), lamda1)
        lamda2 = keep(active, fun_lamda(gama2, nz, sigma, v, flag), lamda2)

    return xkk, Pkk, lamda1, lamda2


def new_ssmkf_1(xkk, Pkk, F, H, z, Q, R, sigma, v, N, flag):
    """Single-step SSMKF (separated iteration, new_ssmkf_1.m): iterate lambda_2 with lambda_1=1, then iterate lambda_1 with fixed lambda_2.

    Returns:
        (xkk, Pkk, lamda1 [B], lamda2 [B]).
    """
    # Time update
    xk1k = xkk @ F.T
    Pk1k = F @ Pkk @ F.T + Q
    return new_ssmkf_1_update(xk1k, Pk1k, H, z, R, sigma, v, N, flag)


def new_ssmkf_1_update(xk1k, Pk1k, H, z, R, sigma, v, N, flag):
    """Separated-iteration SSMKF measurement update step (dimension- and backend-agnostic; shared with Phase B 15-state)."""
    B, nx = xk1k.shape
    nz = z.shape[-1]

    xkk = xk1k
    Pkk = Pk1k
    lamda1 = ones(xk1k, (B,))
    lamda2 = ones(xk1k, (B,))
    R = bcast(R, B)

    # Stage 1: hold lambda_1 = 1 and iterate measurement weight lambda_2
    active = ones(xk1k, (B,)) > 0
    for _ in range(N):
        lamda2i = lamda2

        x_new, P_new = _update(xk1k, Pk1k, H, z, R, lamda1, lamda2)
        xkk = keep(active, x_new, xkk)
        Pkk = keep(active, P_new, Pkk)

        r = z - xkk @ H.T
        Dk2 = outer(r, r) + H @ Pkk @ H.T
        gama2 = trace(solve(R, Dk2))
        lamda2 = keep(active, fun_lamda(gama2, nz, sigma, v, flag), lamda2)

        td = absv(lamda2 - lamda2i) / absv(lamda2)
        active = active & ~(td <= 1e-16)
        if not any_(active):
            break

    # Stage 2: fix lambda_2 at its converged value and iterate process weight lambda_1
    active = ones(xk1k, (B,)) > 0
    for _ in range(N):
        lamda1i = lamda1

        x_new, P_new = _update(xk1k, Pk1k, H, z, R, lamda1, lamda2)
        xkk = keep(active, x_new, xkk)
        Pkk = keep(active, P_new, Pkk)

        Dk1 = outer(xkk - xk1k, xkk - xk1k) + Pkk
        gama1 = trace(solve(Pk1k, Dk1))
        lamda1 = keep(active, fun_lamda(gama1, nx, sigma, v, flag), lamda1)

        td = absv(lamda1 - lamda1i) / absv(lamda1)
        active = active & ~(td <= 1e-16)
        if not any_(active):
            break

    return xkk, Pkk, lamda1, lamda2


def _run(step, model, z, x0_hat, sigma, v, N, flag, Q, R, P0) -> BaselineResult:
    B, T, _ = z.shape
    nx = model.nx
    v = V_DEFAULT[flag] if v is None else v
    Q = model.Q0 if Q is None else Q
    R = model.R0 if R is None else R
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)
    xs = np.empty((B, T, nx))
    Ps = np.empty((B, T, nx, nx))
    l1 = np.empty((B, T))
    l2 = np.empty((B, T))
    for k in range(T):
        xkk, Pkk, lamda1, lamda2 = step(xkk, Pkk, model.F, model.H, z[:, k], Q, R,
                                        sigma, v, N, flag)
        xs[:, k], Ps[:, k], l1[:, k], l2[:, k] = xkk, Pkk, lamda1, lamda2
    return BaselineResult(x=xs, P=Ps, diag={"lamda1": l1, "lamda2": l2})


def ssmkf_1_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    sigma: float = 11.0,
    v: float | None = None,
    N: int = 50,
    flag: int = 3,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence joint-iteration SSMKF (main_1.m defaults). diag: ``lamda1``, ``lamda2`` [B,T]."""
    return _run(ssmkf_1, model, z, x0_hat, sigma, v, N, flag, Q, R, P0)


def new_ssmkf_1_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    sigma: float = 11.0,
    v: float | None = None,
    N: int = 50,
    flag: int = 3,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence separated-iteration SSMKF (main_1.m defaults). diag: ``lamda1``, ``lamda2`` [B,T]."""
    return _run(new_ssmkf_1, model, z, x0_hat, sigma, v, N, flag, Q, R, P0)
