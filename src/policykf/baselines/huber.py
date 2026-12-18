# ruff: noqa: E501  (preserve MATLAB reference paths in docstring)
"""Huber Kalman filter (HKF), gamma = 1.345.

Corresponds to: huang_yulong_papers_and_code/CodeonStatisticalSimilarityMeasureSSM-basedAdaptiveRobustKF/Code on Statistical Similarity MeasureSSM-based Adaptive Robust KF/fun_pu.m
Original MATLAB code: M. Bai, Y. Huang, Y. Zhang, J. Chambers (AORKF demo directory, demo code
written by Mingming Bai). Python translation: policykf A1, 2026-09-25.

Rationale: the archive does not include a standalone HKF driver, only the Huber weight fun_pu.m
(psi(c)/c = min(1, gamma/|c|)), while SSM framework main_1.m and multi-outlier main.m both declare
``gama=1.345 %% Tune parameter for HKF``. We follow the standard regression-form Huber-KF
(Karlgaard 2007), whitening prior and measurement residuals:

    [S^{-1} x^- ; S_R^{-1} z] = [S^{-1} ; S_R^{-1} H] x + e,  S = utchol(P^-), S_R = utchol(R)

Componentwise Huber weights are computed on whitened residuals c_x = S^{-1}(x - x^-) and
c_z = S_R^{-1}(z - Hx), followed by a standard KF update with P_tilde^- = S Psi_x^{-1} S^T and
R_tilde = S_R Psi_z^{-1} S_R^T (closed-form WLS), iterated until convergence or N steps.
The iteration skeleton, convergence test, and square-root convention match ssmkf_2.m by the same
authors; as gamma -> inf weights stay 1 and it reduces to standard KF. Weights act directly on
whitened residuals (not squared), matching fun_pu.m.
"""

from __future__ import annotations

import numpy as np

from policykf.baselines._common import (
    BaselineResult,
    absv,
    any_,
    bcast,
    inv,
    keep,
    mrdivide,
    mT,
    mv,
    norm,
    ones,
    predict,
    project,
    utchol,
    where,
)
from policykf.datagen.model import Measurement, TrackModel


def fun_pu(c: np.ndarray, r: float) -> np.ndarray:
    """Huber weight (fun_pu.m): 1 if |c| < r, else r/|c|. Returns diagonal entries [..., n]."""
    a = absv(c)
    with np.errstate(divide="ignore"):
        return where(a < r, 1.0, r / a)


def hkf(xkk, Pkk, F, H, z, Q, R, gama, N, *, measurement=Measurement.LINEAR):
    """Single-step Huber KF (whitened-residual IRLS).

    Returns:
        (xkk, Pkk, Pu_x [B, nx], Pu_z [B, nz]), where Pu are the final Huber weight diagonals.
    """
    # Time update
    xk1k, Pk1k = predict(xkk, Pkk, F, Q, measurement)
    H, z = measurement.linearize(xk1k, H, z)
    return hkf_update(xk1k, Pk1k, H, z, R, gama, N, measurement=measurement)


def hkf_update(xk1k, Pk1k, H, z, R, gama, N, *, measurement=Measurement.LINEAR):
    """Huber KF measurement update step (dimension- and backend-agnostic; shared with Phase B 15-state).

    Args:
        xk1k: [B, nx] prior mean; Pk1k: [B, nx, nx]; H: [nz, nx] or [B, nz, nx]; z: [B, nz];
        R: [nz, nz] or [B, nz, nz]. Supports NumPy or Torch.
    """
    B, nx = xk1k.shape
    nz = z.shape[-1]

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

        # Weighted effective prior and measurement covariances
        D_Pk1k = Sk1k @ (mT(Sk1k) / Pu_x[:, :, None])
        D_R = SR @ (mT(SR) / Pu_z[:, :, None])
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

        # Whitened residuals -> Huber weights
        cx = mv(I_Sk1k, xkk - xk1k)
        cz = mv(I_SR, measurement.residual(z - project(H, xkk)))
        Pu_x = keep(active, fun_pu(cx, gama), Pu_x)
        Pu_z = keep(active, fun_pu(cz, gama), Pu_z)

    return xkk, Pkk, Pu_x, Pu_z


def hkf_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    gama: float = 1.345,
    N: int = 50,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence Huber KF (nominal Q0/R0, gamma = 1.345, N = 50).

    Returns:
        BaselineResult with diag containing ``Pu_x`` [B,T,nx] and ``Pu_z`` [B,T,nz].
    """
    B, T, nz = z.shape
    nx = model.nx
    Q = model.Q0 if Q is None else Q
    R = model.R0 if R is None else R
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)
    xs = np.empty((B, T, nx))
    Ps = np.empty((B, T, nx, nx))
    Pu_xA = np.empty((B, T, nx))
    Pu_zA = np.empty((B, T, nz))
    for k in range(T):
        xkk, Pkk, Pu_x, Pu_z = hkf(xkk, Pkk, model.F, model.H, z[:, k], Q, R, gama, N,
                                    measurement=model.measurement)
        xs[:, k], Ps[:, k], Pu_xA[:, k], Pu_zA[:, k] = xkk, Pkk, Pu_x, Pu_z
    return BaselineResult(x=xs, P=Ps, diag={"Pu_x": Pu_xA, "Pu_z": Pu_zA})
