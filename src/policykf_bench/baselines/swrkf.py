# ruff: noqa: E501  (preserve MATLAB reference paths in docstring)
"""Sliding-window variational outlier-robust Kalman filter based on Student-t noise modeling (SWRKF).

Corresponds to: huang_yulong_papers_and_code/MatlabcodeofASlidingWindowVariationalOutlier-RobustKalmanFilterbasedonStudentstNoiseModelling/Matlab code of A Sliding Window Variational Outlier-Robust Kalman Filter based on Student's t Noise Modelling/swrkf.m
Original MATLAB code: Y. Huang's group, "A Sliding Window Variational
Outlier-Robust Kalman Filter based on Student's t Noise Modelling" (no standalone copyright header).
Python port of SWRKF.

At each step k, iterates over a window [k-M+1, k] of length M = min(k, L):

    Forward: starting from window-start estimate x_{k-M}, run M KF steps with Q_j = Q/xi_j, R_j = R/lambda_j
    Backward: RTS smoother gives x_{j|k} and accumulates
              F_Q,j = E[(x_j - F x_{j-1})(.)^T], F_R,j = E[(z_j - H x_j)(.)^T]
              A = sum xi_j F_Q,j, B = sum lambda_j F_R,j
    Student-t scales: xi_j = (omega+nx)/(omega+tr(F_Q,j Q^{-1})), lambda_j = (nu+nz)/(nu+tr(F_R,j R^{-1}))
    Inverse-Wishart: y = rho^M y_0 + M, Y = rho^M Y_0 + A, Q = Y/y; similarly for R

MATLAB parity details: F_R,j uses x_{j|k} from the previous backward step (the not-yet-overwritten xkN);
convergence check requires i >= 2; output is the terminal estimate of the last forward pass (not smoothed).
Defaults from main.m: N = 2, L = 10, rho = rou = 1 - exp(-4), omega = 5, nu = 5,
tau_Q = tao_Q = 5, tau_R = tao_R = 5, epsilon = 1e-8.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from policykf.datagen.model import TrackModel
from policykf_bench.baselines._common import (
    BaselineResult,
    any_,
    bcast,
    cat,
    keep,
    maximum,
    mrdivide,
    mT,
    mv,
    norm,
    ones,
    outer,
    stack,
    trace,
    where,
    zeros,
)


@dataclass
class SWWindow:
    """Time-varying generalization of the SWRKF window (pass None for time-invariant linear models).

    Window step j (j = 0..M-1) starts from the j-th stored estimate x_j:

        x^-_{j+1} = Phi_j (x_j - u_j), P^-_{j+1} = Phi_j P_j Phi_j^T + q_of(Q_hat, j)/xi_j

    u_j is the feedback applied by the live filter at epoch x_j (known input). Q_hat is the
    estimated "normalized process noise" matrix (dim nq <= nx); ``q_of`` maps it back to the step-j
    nx x nx process noise, and ``q_norm`` maps the backward-smoothed F_Q,j into the same nq space
    (so tr(F_Q Q_j^{-1}) = tr(q_norm(F_Q) Q_hat^{-1})). Steps with meas[j] == False skip the
    measurement update, are excluded from R's inverse-Wishart statistics, and leave lambda_j unchanged;
    n_meas is the count of measured steps in the window [B]. post(P) is applied after each measured
    forward update (diagonal clamping).
    """

    Phi: list
    u: list
    meas: list
    n_meas: object
    q_of: Callable
    q_norm: Callable
    post: Callable | None = None


def swrkf(
    xkk_A,
    Pkk_A,
    ykk_A,
    Ykk_A,
    ukk_A,
    Ukk_A,
    Q,
    R,
    F,
    H,
    zA,
    ksi,
    lambda_,
    omega,
    nu,
    rou,
    L,
    t,
    N,
    epsilon,
):
    """Single-step SWRKF (swrkf.m); t is 1-based step index and parameter lambda is renamed lambda_.

    Args:
        xkk_A: [B, C, nx] filter estimates for steps k-M..k-1 (C <= L); Pkk_A: [B, C, nx, nx].
        ykk_A, ukk_A: [B, C]; Ykk_A: [B, C, nx, nx]; Ukk_A: [B, C, nz, nz].
        Q, R: [B, nx, nx], [B, nz, nz] current noise covariance estimates.
        zA: [B, M, nz] measurements for steps k-M+1..k.
        ksi, lambda_: [B, M-1 or L] window scales carried from the previous step.

    Returns:
        (xkk, Pkk, xkk_A, Pkk_A, ykk_A, Ykk_A, ukk_A, Ukk_A, Q, R, ksi, lambda_).
    """
    B = xkk_A.shape[0]
    M, ksi, lambda_ = swrkf_shift(ksi, lambda_, t, L)

    yk1k = rou**M * ykk_A[:, 0]
    Yk1k = rou**M * Ykk_A[:, 0]
    uk1k = rou**M * ukk_A[:, 0]
    Uk1k = rou**M * Ukk_A[:, 0]
    xL = xkk_A[:, 0]
    PL = Pkk_A[:, 0]

    xkk, Pkk, ykk, Ykk, ukk, Ukk, Q, R, ksi, lambda_ = swrkf_iterate(
        xL, PL, yk1k, Yk1k, uk1k, Uk1k, Q, R, F, H, zA, ksi, lambda_, omega, nu, M, N, epsilon
    )
    del B

    # Window buffers
    def push(A, new):
        A = A if t < L else A[:, 1:]
        return cat([A, new[:, None]], axis=1)

    xkk_A, Pkk_A = push(xkk_A, xkk), push(Pkk_A, Pkk)
    ykk_A, Ykk_A = push(ykk_A, ykk), push(Ykk_A, Ykk)
    ukk_A, Ukk_A = push(ukk_A, ukk), push(Ukk_A, Ukk)
    return xkk, Pkk, xkk_A, Pkk_A, ykk_A, Ykk_A, ukk_A, Ukk_A, Q, R, ksi, lambda_


def swrkf_shift(ksi, lambda_, t, L):
    """Slide window scale buffers: append 1 when t <= L, else drop oldest and append 1. Returns (M, ksi, lambda_)."""
    one = ones(ksi, (ksi.shape[0], 1))
    if t <= L:
        M = t
        ksi = cat([ksi, one], axis=1)  # Steps k-M+1:k
        lambda_ = cat([lambda_, one], axis=1)
    else:
        M = L
        ksi = cat([ksi[:, 1:], one], axis=1)
        lambda_ = cat([lambda_[:, 1:], one], axis=1)
    return M, ksi, lambda_


def swrkf_iterate(
    xL,
    PL,
    yk1k,
    Yk1k,
    uk1k,
    Uk1k,
    Q,
    R,
    F,
    H,
    zA,
    ksi,
    lambda_,
    omega,
    nu,
    M,
    N,
    epsilon,
    win: SWWindow | None = None,
):
    """SWRKF inner window loop (forward KF + backward RTS + Student-t scales + inverse-Wishart), dimension/backend-agnostic.

    When win is None, executes verbatim swrkf.m (shared F, Q is nx x nx covariance); time-varying
    models may pass ``SWWindow`` (per-step Phi_j, feedback inputs, measurement masks, normalized process noise).

    Returns:
        (xkk, Pkk, ykk, Ykk, ukk, Ukk, Q, R, ksi, lambda_).
    """
    B, nx = xL.shape
    nz = zA.shape[-1]
    nq = Q.shape[-1]

    xkk = zeros(xL, (B, nx))
    Pkk = PL
    ykk, Ykk, ukk, Ukk = yk1k, Yk1k, uk1k, Uk1k
    active = ones(xL, (B,)) > 0
    for i in range(1, N + 1):
        xkk_i = xkk

        # Forward: M KF steps over the window
        xf, Pf = xL, PL
        xkA, PkA, Qm, Rm = [xL], [PL], [], []
        for k in range(M):
            if win is None:
                xk1k = xf @ F.T
                Qm.append(Q / ksi[:, k, None, None])
                Pk1k = F @ Pf @ F.T + Qm[k]
            else:
                Fk = win.Phi[k]
                xk1k = mv(Fk, xf - win.u[k])
                Qm.append(win.q_of(Q, k) / ksi[:, k, None, None])
                Pk1k = Fk @ Pf @ mT(Fk) + Qm[k]
            z = zA[:, k]
            zk1k = xk1k @ H.T
            Rm.append(R / lambda_[:, k, None, None])
            Pzzk1k = H @ Pk1k @ H.T + Rm[k]
            Pxzk1k = Pk1k @ H.T
            Kk = mrdivide(Pxzk1k, Pzzk1k)
            x_u = xk1k + mv(Kk, z - zk1k)
            P_u = Pk1k - Kk @ H @ Pk1k
            P_u = (P_u + mT(P_u)) / 2
            if win is None:
                xf, Pf = x_u, P_u
            else:
                if win.post is not None:
                    P_u = win.post(P_u)
                xf = keep(win.meas[k], x_u, xk1k)
                Pf = keep(win.meas[k], P_u, Pk1k)
            xkA.append(xf)
            PkA.append(Pf)
        xkk = keep(active, xf, xkk)
        Pkk = keep(active, Pf, Pkk)

        # Backward: RTS smoothing and noise second-moment accumulation
        xkN, PkN = xf, Pf
        FQA = [None] * M
        FRA = [None] * M
        Ak = zeros(xL, (B, nq, nq))
        Bk = zeros(xL, (B, nz, nz))
        for j in range(M - 1, -1, -1):
            xk_1, Pk_1 = xkA[j], PkA[j]
            Fj = F if win is None else win.Phi[j]
            xs_1 = xk_1 if win is None else xk_1 - win.u[j]
            if win is None:
                xkk_1 = xk_1 @ F.T
                Pkk_1 = F @ Pk_1 @ F.T + Qm[j]
                Gk_1 = mrdivide(Pk_1 @ F.T, Pkk_1)
            else:
                xkk_1 = mv(Fj, xs_1)
                Pkk_1 = Fj @ Pk_1 @ mT(Fj) + Qm[j]
                Gk_1 = mrdivide(Pk_1 @ mT(Fj), Pkk_1)
            xk_1N = xk_1 + mv(Gk_1, xkN - xkk_1)
            Pk_1N = Pk_1 + Gk_1 @ (PkN - Pkk_1) @ mT(Gk_1)

            Pk_1kN = Gk_1 @ PkN
            if win is None:
                e = xkN - xk_1N @ F.T
                F_Q = PkN - mT(F @ Pk_1kN) - F @ Pk_1kN + F @ Pk_1N @ F.T + outer(e, e)
                FQA[j] = F_Q
            else:
                e = xkN - mv(Fj, xk_1N - win.u[j])
                F_Q = PkN - mT(Fj @ Pk_1kN) - Fj @ Pk_1kN + Fj @ Pk_1N @ mT(Fj) + outer(e, e)
                FQA[j] = win.q_norm(F_Q, j)
            Ak = Ak + FQA[j] * ksi[:, j, None, None]

            r = zA[:, j] - xkN @ H.T
            F_R = outer(r, r) + H @ PkN @ H.T
            FRA[j] = F_R
            if win is None:
                Bk = Bk + F_R * lambda_[:, j, None, None]
            else:
                Bk = Bk + keep(win.meas[j], F_R * lambda_[:, j, None, None], zeros(xL, (B, nz, nz)))

            xkN, PkN = xk_1N, Pk_1N

        td = norm(xkk - xkk_i) / norm(xkk)
        if i >= 2:
            active = active & ~(td <= epsilon)
        if not any_(active):
            break

        # Student-t scales xi, lambda
        alpha = 0.5 * (omega + nq)
        a = 0.5 * (nu + nz)
        beta = stack([0.5 * (omega + trace(mrdivide(FQA[j], Q))) for j in range(M)], axis=1)
        b = stack([0.5 * (nu + trace(mrdivide(FRA[j], R))) for j in range(M)], axis=1)
        ksi_new = maximum(alpha / beta, 1e-16)
        lambda_new = maximum(a / b, 1e-16)
        if win is not None:
            lambda_new = where(stack(win.meas, axis=1), lambda_new, lambda_)

        # Inverse-Wishart update of Q, R
        y_new = yk1k + M
        Y_new = Yk1k + Ak
        u_new = uk1k + (M if win is None else win.n_meas)
        U_new = Uk1k + Bk
        Q_new = Y_new / y_new[:, None, None]
        R_new = U_new / u_new[:, None, None]
        Q_new = (Q_new + mT(Q_new)) / 2
        R_new = (R_new + mT(R_new)) / 2

        ksi = keep(active, ksi_new, ksi)
        lambda_ = keep(active, lambda_new, lambda_)
        ykk, Ykk = keep(active, y_new, ykk), keep(active, Y_new, Ykk)
        ukk, Ukk = keep(active, u_new, ukk), keep(active, U_new, Ukk)
        Q, R = keep(active, Q_new, Q), keep(active, R_new, R)

    return xkk, Pkk, ykk, Ykk, ukk, Ukk, Q, R, ksi, lambda_


def swrkf_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 2,
    L: int = 10,
    rou: float = 1.0 - np.exp(-4.0),
    omega: float = 5.0,
    nu: float = 5.0,
    tao_Q: float = 5.0,
    tao_R: float = 5.0,
    epsilon: float = 1e-8,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence SWRKF (main.m defaults).

    Returns:
        BaselineResult with diag containing ``Q``, ``R`` (per-step estimates) and current-step scales ``ksi``, ``lambda`` [B,T].
    """
    B, T, nz = z.shape
    nx = model.nx
    Q0 = model.Q0 if Q is None else Q
    R0 = model.R0 if R is None else R
    xkk_A = np.array(x0_hat, dtype=np.float64)[:, None, :]
    Pkk_A = bcast(model.P0 if P0 is None else P0, B)[:, None]
    ykk_A = np.full((B, 1), tao_Q)
    Ykk_A = bcast(tao_Q * Q0, B)[:, None]
    ukk_A = np.full((B, 1), tao_R)
    Ukk_A = bcast(tao_R * R0, B)[:, None]
    Qk, Rk = bcast(Q0, B), bcast(R0, B)
    ksi = np.zeros((B, 0))
    lambda_ = np.zeros((B, 0))
    zA = np.zeros((B, 0, nz))

    xs = np.empty((B, T, nx))
    Ps = np.empty((B, T, nx, nx))
    Qs = np.empty((B, T, nx, nx))
    Rs = np.empty((B, T, nz, nz))
    ks = np.empty((B, T))
    ls = np.empty((B, T))
    for k in range(T):
        t = k + 1
        zA = np.concatenate([zA if t <= L else zA[:, 1:], z[:, k, None]], axis=1)
        (xkk, Pkk, xkk_A, Pkk_A, ykk_A, Ykk_A, ukk_A, Ukk_A, Qk, Rk, ksi, lambda_) = swrkf(
            xkk_A,
            Pkk_A,
            ykk_A,
            Ykk_A,
            ukk_A,
            Ukk_A,
            Qk,
            Rk,
            model.F,
            model.H,
            zA,
            ksi,
            lambda_,
            omega,
            nu,
            rou,
            L,
            t,
            N,
            epsilon,
        )
        xs[:, k], Ps[:, k], Qs[:, k], Rs[:, k] = xkk, Pkk, Qk, Rk
        ks[:, k], ls[:, k] = ksi[:, -1], lambda_[:, -1]
    return BaselineResult(x=xs, P=Ps, diag={"Q": Qs, "R": Rs, "ksi": ks, "lambda": ls})
