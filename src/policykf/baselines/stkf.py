# ruff: noqa: E501  (preserve MATLAB reference paths in docstring)
"""KL-divergence-minimization adaptive Student-t filter (new_stkf) and companion baseline apivbkf_1 (RSTKF).

Corresponds to:
    huang_yulong_papers_and_code/A_Novel_KullbackLeibler_Divergence_Minimization-Based_Adaptive_Students_t-Filter/new_stkf.m
    huang_yulong_papers_and_code/A_Novel_KullbackLeibler_Divergence_Minimization-Based_Adaptive_Students_t-Filter/match_1.m
    huang_yulong_papers_and_code/A_Novel_KullbackLeibler_Divergence_Minimization-Based_Adaptive_Students_t-Filter/apivbkf_1.m
Original MATLAB code: Y. Huang, Y. Zhang, Y. Zhao, J. Chambers et al., "A Novel Kullback-Leibler
Divergence Minimization-Based Adaptive Student's t-Filter" (no standalone copyright header in source).
Python translation: policykf A1, 2026-09-25.

Single step of new_stkf (nu is Student-t dof, P is covariance, scale matrix = (nu-2)/nu * P):

    x^- = F x, P^-_0 = F ((nu-2)/nu * P) F^T + Q0
    Iterate: A = nu_tilde/(nu_tilde-2)*P + (x - x^-)(x - x^-)^T, B = (z - Hx)(z - Hx)^T + nu_tilde/(nu_tilde-2)*HPH^T
             P^- = (1-tau)*P^-_0 + tau*(nu_tilde-2)/nu_tilde * A, R = (1-lambda)*R0 + lambda*(nu_tilde-2)/nu_tilde * B
             Student-t posterior: W = P^- H^T S^{-1}, x = x^- + W(z - Hx^-), Delta^2 = nu_res^T S^{-1} nu_res,
             P = (nu + Delta^2)/(nu + nz) * (P^- - W S W^T), nu_tilde = nu + nz
    Final KL moment-matching back to dof nu: P = nu/(nu-2) * match_1(x, P, nu_tilde, nu, 100)

Defaults from main.m: v = 5, N = 50, tau = lambda = 0.15 (new_stkf); apivbkf_1 uses N = 50,
v1 = v2 = 5, tao = tao_P = 4.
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
    mT,
    mv,
    norm,
    ones,
    outer,
    predict,
    project,
    solve,
    trace,
)
from policykf.datagen.model import Measurement, TrackModel


def match_1(u1, Sigma1, v1, v2, Nm):
    """match_1.m: KL-match a dof-v1 Student-t scale matrix back to dof v2.

    MATLAB breaks early when norm(Sigma2 - Sigma20) < 1e-98; that condition holds only at an
    exact fixed point where subsequent iterations are no-ops, so running Nm fixed iterations is
    bitwise equivalent.
    """
    n = u1.shape[-1]
    Sigma2 = ((v2 - 2) * v1) / ((v1 - 2) * v2) * Sigma1
    sigma1 = v1 / (v1 - 2) * Sigma1
    for _ in range(Nm):
        tr = trace(mrdivide(sigma1, Sigma2))
        ci = ((v1 + tr) / (v1 + n)) * ((v1 - 2) / v1)
        Sigma2 = (ci * (v2 + n) / (v2 + tr))[:, None, None] * sigma1
    return Sigma2


def new_stkf(xkk, Pkk, F, H, z, Q0, R0, v, N, tau, lambda_):
    """Single-step new_stkf (new_stkf.m), with parameter lambda renamed to lambda_.

    Returns:
        (xkk, Pkk, R [B,nz,nz], Pkk1 [B,nx,nx]), where R and Pkk1 are the final adaptive estimates.
    """
    # Time update
    xkk1 = xkk @ F.T
    Pkk1 = F @ ((v - 2) / v * Pkk) @ F.T + Q0
    return new_stkf_update(xkk1, Pkk1, H, z, R0, v, N, tau, lambda_)


def new_stkf_update(xkk1, Pkk1, H, z, R0, v, N, tau, lambda_):
    """new_stkf measurement update step (dimension- and backend-agnostic; shared with Phase B 15-state).

    Pkk1 is the Student-t prior scale matrix P^-_0 (caller handles the (nu-2)/nu scaling before time update).
    """
    B, nx = xkk1.shape
    nz = z.shape[-1]
    Pkk1_0 = Pkk1

    # Measurement update
    xkk = xkk1
    Pkk = Pkk1
    R = bcast(R0, B)
    vvv = v
    active = ones(xkk1, (B,)) > 0
    for _ in range(N):
        xkk_i = xkk

        # Estimate Pkk1 and R
        dx = xkk - xkk1
        r = z - xkk @ H.T
        Ak = (vvv / (vvv - 2)) * Pkk + outer(dx, dx)
        Bk = outer(r, r) + (vvv / (vvv - 2)) * (H @ Pkk @ H.T)
        Pkk1_new = (1 - tau) * Pkk1_0 + tau * ((vvv - 2) / vvv) * Ak
        R_new = (1 - lambda_) * R0 + lambda_ * ((vvv - 2) / vvv) * Bk

        # Student-t posterior
        zkk1 = xkk1 @ H.T
        Pzzkk1 = H @ Pkk1_new @ H.T + R_new
        Pxzkk1 = Pkk1_new @ H.T
        Wk = mrdivide(Pxzkk1, Pzzkk1)
        nu = z - zkk1
        x_new = xkk1 + mv(Wk, nu)
        deta2 = ((nu[:, None, :] @ inv(Pzzkk1))[:, 0] * nu).sum(-1)  # nu^T inv(S) nu
        P_new = ((v + deta2) / (v + nz))[:, None, None] * (
            Pkk1_new - Wk @ Pzzkk1 @ mT(Wk)
        )

        Pkk1 = keep(active, Pkk1_new, Pkk1)
        R = keep(active, R_new, R)
        xkk = keep(active, x_new, xkk)
        Pkk = keep(active, P_new, Pkk)
        vvv = v + nz

        # Convergence check
        td = norm(xkk - xkk_i) / norm(xkk)
        active = active & ~(td <= 1e-16)
        if not any_(active):
            break

    # KL-match back to dof v
    Pkk = (v / (v - 2)) * match_1(xkk, Pkk, vvv, v, 100)
    return xkk, Pkk, R, Pkk1


def apivbkf_1(xkk, Pkk, F, H, z, Q, R, N, v1, v2, tao, *, measurement=Measurement.LINEAR):
    """Single-step RSTKF (apivbkf_1.m): VB iteration with inverse-Wishart prior P^- and Student-t scales xi, lambda.

    Returns:
        (xkk, Pkk, E_kasai [B], E_lamda [B]).
    """
    # Time update
    xk1k, Pk1k = predict(xkk, Pkk, F, Q, measurement)
    H, z = measurement.linearize(xk1k, H, z)
    return apivbkf_1_update(xk1k, Pk1k, H, z, R, N, v1, v2, tao, measurement=measurement)


def apivbkf_1_update(xk1k, Pk1k, H, z, R, N, v1, v2, tao, *, measurement=Measurement.LINEAR):
    """RSTKF (apivbkf_1) measurement update step (dimension- and backend-agnostic; shared with Phase B 15-state)."""
    B, nx = xk1k.shape
    nz = z.shape[-1]

    # Measurement update
    xkk = xk1k
    Pkk = Pk1k
    t0 = nx + 1 + tao
    T0 = tao * Pk1k
    E_i_Pk1k = (t0 - nx - 1) * inv(T0)
    E_kasai = ones(xk1k, (B,))
    E_lamda = ones(xk1k, (B,))
    R = bcast(R, B)

    active = ones(xk1k, (B,)) > 0
    for _ in range(N):
        xkk_i = xkk

        # Update state estimate
        D_Pk1k = inv(E_i_Pk1k) / E_kasai[:, None, None]
        D_R = R / E_lamda[:, None, None]
        zk1k = project(H, xk1k)
        Pzzk1k = H @ D_Pk1k @ mT(H) + D_R
        Pxzk1k = D_Pk1k @ mT(H)
        Kk = mrdivide(Pxzk1k, Pzzk1k)
        xkk = keep(active, xk1k + mv(Kk, z - zk1k), xkk)
        Pkk = keep(active, D_Pk1k - Kk @ H @ D_Pk1k, Pkk)

        # Convergence check
        td = norm(xkk - xkk_i) / norm(xkk)
        active = active & ~(td <= 1e-16)
        if not any_(active):
            break

        # Update xi and lambda
        dx = xkk - xk1k
        r = measurement.residual(z - project(H, xkk))
        Dk1 = outer(dx, dx) + Pkk
        Dk2 = outer(r, r) + H @ Pkk @ mT(H)
        gama1 = trace(Dk1 @ E_i_Pk1k)
        gama2 = trace(solve(R, Dk2))
        kasai_new = (v1 + nx) / (v1 + gama1)
        lamda_new = (v2 + nz) / (v2 + gama2)

        # Update inverse-Wishart posterior of P^-
        tk1k = t0 + 1
        Tk1k = T0 + kasai_new[:, None, None] * Dk1
        E_i_new = (tk1k - nx - 1) * inv(Tk1k)

        E_kasai = keep(active, kasai_new, E_kasai)
        E_lamda = keep(active, lamda_new, E_lamda)
        E_i_Pk1k = keep(active, E_i_new, E_i_Pk1k)

    return xkk, Pkk, E_kasai, E_lamda


def new_stkf_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    v: float = 5.0,
    N: int = 50,
    tau: float = 0.15,
    lambda_: float = 0.15,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence new_stkf (KL main.m defaults). diag: ``R`` [B,T,nz,nz], ``Pkk1`` [B,T,nx,nx]."""
    B, T, nz = z.shape
    nx = model.nx
    Q = model.Q0 if Q is None else Q
    R = model.R0 if R is None else R
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)
    xs = np.empty((B, T, nx))
    Ps = np.empty((B, T, nx, nx))
    Rs = np.empty((B, T, nz, nz))
    P1s = np.empty((B, T, nx, nx))
    for k in range(T):
        xkk, Pkk, Rk, Pkk1 = new_stkf(xkk, Pkk, model.F, model.H, z[:, k], Q, R, v, N, tau,
                                      lambda_)
        xs[:, k], Ps[:, k], Rs[:, k], P1s[:, k] = xkk, Pkk, Rk, Pkk1
    return BaselineResult(x=xs, P=Ps, diag={"R": Rs, "Pkk1": P1s})


def apivbkf_1_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 50,
    v1: float = 5.0,
    v2: float = 5.0,
    tao: float = 4.0,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence RSTKF (apivbkf_1, KL main.m defaults). diag: ``E_kasai``, ``E_lamda`` [B,T]."""
    B, T, _ = z.shape
    nx = model.nx
    Q = model.Q0 if Q is None else Q
    R = model.R0 if R is None else R
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)
    xs = np.empty((B, T, nx))
    Ps = np.empty((B, T, nx, nx))
    ks = np.empty((B, T))
    ls = np.empty((B, T))
    for k in range(T):
        xkk, Pkk, E_kasai, E_lamda = apivbkf_1(xkk, Pkk, model.F, model.H, z[:, k], Q, R, N,
                                               v1, v2, tao, measurement=model.measurement)
        xs[:, k], Ps[:, k], ks[:, k], ls[:, k] = xkk, Pkk, E_kasai, E_lamda
    return BaselineResult(x=xs, P=Ps, diag={"E_kasai": ks, "E_lamda": ls})


# Companion stkf.m (STF) is not ported: its covariance recursion (nu + Delta^2)/(nu + nz) lacks
# contraction, amplifying 1e-17 rounding diffs to >1e-6 relative error within 100 steps vs Octave
# (failing rtol=1e-6), and it is not in the design §8.2 baseline table.
