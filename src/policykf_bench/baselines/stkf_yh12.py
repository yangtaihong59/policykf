"""Vectorized YH12 Student-t variational Kalman filters (STKF@YH12 and mixture_STKF@YH12).

Implements two heavy-tailed variational Bayesian Kalman filters from the YH12 benchmark
family:

1. ``STKF@YH12`` (``aprwvivbkf`` / ``stkf_yh12_run``): adaptive Student-t VB filter with
   Gamma-distributed degrees of freedom for both process and measurement noise
   (Huang et al., IEEE/ASME Trans. Mechatronics, 2017; companion baseline in Bai et al.,
   IEEE Trans. Industrial Informatics, 2021). At each step, ``N`` fixed-point iterations
   update ``(x_{k|k}, P_{k|k})``, auxiliary scale expectations ``E[xi]`` and ``E[lambda]``,
   the Inverse-Wishart posterior of ``P_k^-`` with nominal measurement precision
   ``E[R^{-1}] = tao_R * (tao_R * R)^{-1}``, and Gamma posteriors for ``w, v`` via
   ``digamma``.
2. ``mixture_STKF@YH12`` (``apivbstf`` / ``mixture_stkf_run``): heavy-tailed mixture
   Student-t VB filter (Bai, Huang, Zhang & Chen, IEEE Trans. Industrial Informatics,
   vol. 17, no. 5, pp. 3671-3681, May 2021). Models predicted state uncertainty using an
   ``M``-component process-noise scale mixture (default ``M=12`` scales ``[1, 5, 10, ...,
   55] * Q0``) with Dirichlet component probabilities ``tau``, Inverse-Wishart posteriors
   for ``P_{k|k-1}`` and ``R_k`` propagated with forgetting factor ``rou``, and Student-t
   auxiliary scales ``(gamma, eta)`` with degrees of freedom ``(v1, v2)``, terminating per
   trajectory when relative state change falls below ``1e-17``.

All routines operate on batched FP64 arrays following ``policykf_bench.baselines._common`` conventions.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.special import digamma

from policykf.datagen.model import Measurement, TrackModel
from policykf_bench.baselines._common import (
    BaselineResult,
    any_,
    bcast,
    inv,
    keep,
    mrdivide,
    mT,
    mv,
    norm,
    outer,
    predict,
    project,
    trace,
)

DEFAULT_MIXTURE_Q_SCALES: tuple[float, ...] = (1.0, *(5.0 * j for j in range(1, 12)))
DEFAULT_MIXTURE_ROU: float = 1.0 - float(np.exp(-5.0))
_MIXTURE_STOP_TOL: float = 1e-17


def _validate_positive_int(val: int | float, name: str) -> int:
    if isinstance(val, bool) or not np.isfinite(val) or val < 1 or int(val) != val:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def _validate_positive_float(val: float, name: str) -> float:
    if isinstance(val, bool) or not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a finite positive scalar, got {val!r}")
    return float(val)


def _validate_forgetting_factor(val: float, name: str) -> float:
    if isinstance(val, bool) or not np.isfinite(val) or val <= 0.0 or val > 1.0:
        raise ValueError(f"{name} must be a finite scalar in (0, 1], got {val!r}")
    return float(val)


def _resolve_mixture_q(
    Q: np.ndarray,
    q_scales: Sequence[float] | np.ndarray,
    nx: int,
) -> np.ndarray:
    """Resolve nominal ``[nx, nx]`` or explicit ``[M, nx, nx]`` process-noise components."""
    q_arr = np.asarray(Q, dtype=np.float64)
    if q_arr.ndim == 3:
        if q_arr.shape[0] < 1 or q_arr.shape[1:] != (nx, nx):
            raise ValueError(
                f"Q component stack must have shape [M>=1, {nx}, {nx}], got {q_arr.shape}"
            )
        return q_arr
    if q_arr.ndim != 2 or q_arr.shape != (nx, nx):
        raise ValueError(f"Q must have shape [{nx}, {nx}] or [M, {nx}, {nx}], got {q_arr.shape}")
    scales = np.asarray(q_scales, dtype=np.float64)
    if (
        scales.ndim != 1
        or scales.size < 1
        or not np.isfinite(scales).all()
        or (scales <= 0.0).any()
    ):
        raise ValueError(
            f"q_scales must be a non-empty 1D sequence of positive finite scalars, got {q_scales!r}"
        )
    return scales[:, None, None] * q_arr[None, :, :]


def aprwvivbkf(
    xkk: np.ndarray,
    Pkk: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    tao_P: float = 5.0,
    tao_R: float = 5.0,
    a: float = 5.0,
    b: float = 1.0,
    c: float = 5.0,
    d: float = 1.0,
    N: int = 20,
    *,
    measurement: Measurement = Measurement.LINEAR,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Single-step Gamma-dof adaptive Student-t VB filter (STKF@YH12).

    Returns:
        ``(xk1k1 [B, nx], Pk1k1 [B, nx, nx], D_Pk1k [B, nx, nx], D_R [B, nz, nz],``
        ``E_kasai [B], E_lamda [B], E_w [B], E_v [B])``.
    """
    xk1k, Pk1k = predict(xkk, Pkk, F, Q, measurement)
    H_lin, z_lin = measurement.linearize(xk1k, H, z)
    return aprwvivbkf_update(
        xk1k,
        Pk1k,
        H_lin,
        z_lin,
        R,
        tao_P=tao_P,
        tao_R=tao_R,
        a=a,
        b=b,
        c=c,
        d=d,
        N=N,
        measurement=measurement,
    )


def aprwvivbkf_update(
    xk1k: np.ndarray,
    Pk1k: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    R: np.ndarray,
    tao_P: float = 5.0,
    tao_R: float = 5.0,
    a: float = 5.0,
    b: float = 1.0,
    c: float = 5.0,
    d: float = 1.0,
    N: int = 20,
    *,
    measurement: Measurement = Measurement.LINEAR,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Measurement update for STKF@YH12 given predicted state ``(xk1k, Pk1k)``."""
    n_iter = _validate_positive_int(N, "N")
    tao_p = _validate_positive_float(tao_P, "tao_P")
    tao_r = _validate_positive_float(tao_R, "tao_R")
    a_f = _validate_positive_float(a, "a")
    b_f = _validate_positive_float(b, "b")
    c_f = _validate_positive_float(c, "c")
    d_f = _validate_positive_float(d, "d")

    B, nx = xk1k.shape
    nz = z.shape[-1]

    u0 = nx + 1.0 + tao_p
    U0 = tao_p * Pk1k
    t0 = nz + 1.0 + tao_r
    T0 = tao_r * R

    E_i_Pk1k = (u0 - nx - 1.0) * inv(U0)
    E_i_R = bcast((t0 - nz - 1.0) * inv(T0), B)
    inv_E_i_R = inv(E_i_R)

    E_kasai = np.ones(B, dtype=np.float64)
    E_lamda = np.ones(B, dtype=np.float64)
    E_w = np.full(B, a_f / b_f, dtype=np.float64)
    E_v = np.full(B, c_f / d_f, dtype=np.float64)

    HT = mT(H)
    zk1k = project(H, xk1k)
    innov_prior = z - zk1k

    xkk = xk1k
    Pkk = Pk1k
    D_Pk1k = Pk1k
    D_R = inv_E_i_R
    ukk = u0 + 1.0
    akk = a_f + 0.5
    ckk = c_f + 0.5

    for _ in range(n_iter):
        D_Pk1k = inv(E_i_Pk1k) / E_kasai[:, None, None]
        D_Pk1k = 0.5 * (D_Pk1k + mT(D_Pk1k))
        D_R = inv_E_i_R / E_lamda[:, None, None]

        Pzzk1k = H @ D_Pk1k @ HT + D_R
        Pxzk1k = D_Pk1k @ HT
        Kk = mrdivide(Pxzk1k, Pzzk1k)
        xkk = xk1k + mv(Kk, innov_prior)
        Pkk = D_Pk1k - Kk @ H @ D_Pk1k

        dx = xkk - xk1k
        Ak = outer(dx, dx) + Pkk
        gama1 = trace(Ak @ E_i_Pk1k)
        eta_kk = 0.5 * (E_w + nx)
        theta_kk = 0.5 * (E_w + gama1)
        E_kasai = eta_kk / theta_kk

        r = measurement.residual(z - project(H, xkk))
        Bk = outer(r, r) + H @ Pkk @ HT
        gama2 = trace(Bk @ E_i_R)
        alfa_kk = 0.5 * (E_v + nz)
        beta_kk = 0.5 * (E_v + gama2)
        E_lamda = alfa_kk / beta_kk

        Ukk = U0 + E_kasai[:, None, None] * Ak
        E_i_Pk1k = (ukk - nx - 1.0) * inv(Ukk)

        bkk = b_f + 0.5 * E_kasai + 0.5 - 0.5 * (digamma(eta_kk) - np.log(theta_kk))
        E_w = akk / bkk

        dkk = d_f + 0.5 * E_lamda + 0.5 - 0.5 * (digamma(alfa_kk) - np.log(beta_kk))
        E_v = ckk / dkk

    return xkk, Pkk, D_Pk1k, D_R, E_kasai, E_lamda, E_w, E_v


def stkf_yh12_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 20,
    tao_P: float = 5.0,
    tao_R: float = 5.0,
    a: float = 5.0,
    b: float = 1.0,
    c: float = 5.0,
    d: float = 1.0,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence Gamma-dof adaptive Student-t VB filter (``STKF@YH12``).

    Defaults match the published demo configuration:
    ``N=20, tao_P=5, tao_R=5, a=5, b=1, c=5, d=1``.

    Returns:
        ``BaselineResult`` with ``diag`` containing ``P_hat`` (``[B, T, nx, nx]``),
        ``R_hat`` (``[B, T, nz, nz]``), ``kasai`` (``[B, T]``), ``lamda`` (``[B, T]``),
        ``w`` (``[B, T]``), and ``v`` (``[B, T]``).
    """
    n_iter = _validate_positive_int(N, "N")
    tao_p = _validate_positive_float(tao_P, "tao_P")
    tao_r = _validate_positive_float(tao_R, "tao_R")
    a_f = _validate_positive_float(a, "a")
    b_f = _validate_positive_float(b, "b")
    c_f = _validate_positive_float(c, "c")
    d_f = _validate_positive_float(d, "d")

    B, T, nz = z.shape
    nx = model.nx
    Q_m = model.Q0 if Q is None else Q
    R_m = model.R0 if R is None else R
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)

    xs = np.empty((B, T, nx), dtype=np.float64)
    Ps = np.empty((B, T, nx, nx), dtype=np.float64)
    P_hats = np.empty((B, T, nx, nx), dtype=np.float64)
    R_hats = np.empty((B, T, nz, nz), dtype=np.float64)
    ks = np.empty((B, T), dtype=np.float64)
    ls = np.empty((B, T), dtype=np.float64)
    ws = np.empty((B, T), dtype=np.float64)
    vs = np.empty((B, T), dtype=np.float64)

    for k in range(T):
        xkk, Pkk, D_Pk1k, D_R, E_kasai, E_lamda, E_w, E_v = aprwvivbkf(
            xkk,
            Pkk,
            model.F,
            model.H,
            z[:, k],
            Q_m,
            R_m,
            tao_P=tao_p,
            tao_R=tao_r,
            a=a_f,
            b=b_f,
            c=c_f,
            d=d_f,
            N=n_iter,
            measurement=model.measurement,
        )
        xs[:, k], Ps[:, k] = xkk, Pkk
        P_hats[:, k], R_hats[:, k] = D_Pk1k, D_R
        ks[:, k], ls[:, k] = E_kasai, E_lamda
        ws[:, k], vs[:, k] = E_w, E_v

    return BaselineResult(
        x=xs,
        P=Ps,
        diag={
            "P_hat": P_hats,
            "R_hat": R_hats,
            "kasai": ks,
            "lamda": ls,
            "w": ws,
            "v": vs,
        },
    )


def apivbstf(
    xkk: np.ndarray,
    Pkk: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    Q_comp: np.ndarray,
    alphakk: np.ndarray,
    ukk: np.ndarray,
    Ukk: np.ndarray,
    pik: float = 5.0,
    rou: float = DEFAULT_MIXTURE_ROU,
    N: int = 20,
    v1: float = 5.0,
    v2: float = 5.0,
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
]:
    """Single-step heavy-tailed mixture Student-t VB filter (``mixture_STKF@YH12``).

    Args:
        xkk: Previous state estimate ``[B, nx]``.
        Pkk: Previous state covariance ``[B, nx, nx]``.
        F: State transition matrix ``[nx, nx]``.
        H: Measurement matrix ``[nz, nx]``.
        z: Current measurement ``[B, nz]``.
        Q_comp: Mixture process-noise covariance stack ``[M, nx, nx]`` (or ``[B, M, nx, nx]``).
        alphakk: Previous Dirichlet parameters ``[B, M]``.
        ukk: Previous Inverse-Wishart measurement dof ``[B]``.
        Ukk: Previous Inverse-Wishart measurement scale matrix ``[B, nz, nz]``.
        pik: Prior Inverse-Wishart precision strength for predicted covariance.
        rou: Exponential forgetting factor in ``(0, 1]`` for ``(alpha, u, U)``.
        N: Maximum fixed-point variational iterations per step.
        v1: Student-t degrees of freedom for state prediction error.
        v2: Student-t degrees of freedom for measurement noise.
        measurement: Linear or nonlinear measurement model.

    Returns:
        ``(xkk [B, nx], Pkk [B, nx, nx], alphakk [B, M], ukk [B], Ukk [B, nz, nz],``
        ``Etao [B, M], D_Pk1k [B, nx, nx], D_R [B, nz, nz])``.
    """
    nx = xkk.shape[-1]
    q_arr = np.asarray(Q_comp, dtype=np.float64)
    if q_arr.ndim == 3:
        q_stack = q_arr[None, :, :, :]
    elif q_arr.ndim == 4:
        q_stack = q_arr
    else:
        raise ValueError(f"Q_comp must have shape [M, nx, nx] or [B, M, nx, nx], got {q_arr.shape}")
    if q_stack.shape[-2:] != (nx, nx) or q_stack.shape[-3] < 1:
        raise ValueError(f"Q_comp incompatible with nx={nx}: got {q_arr.shape}")

    zero_q = np.zeros((nx, nx), dtype=np.float64)
    xk1k, fpft = predict(xkk, Pkk, F, zero_q, measurement)
    Pk1k = fpft[:, None, :, :] + q_stack
    H_lin, z_lin = measurement.linearize(xk1k, H, z)
    return apivbstf_update(
        xk1k,
        Pk1k,
        H_lin,
        z_lin,
        alphakk,
        ukk,
        Ukk,
        pik=pik,
        rou=rou,
        N=N,
        v1=v1,
        v2=v2,
        measurement=measurement,
    )


def apivbstf_update(
    xk1k: np.ndarray,
    Pk1k: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    alphakk: np.ndarray,
    ukk: np.ndarray,
    Ukk: np.ndarray,
    pik: float = 5.0,
    rou: float = DEFAULT_MIXTURE_ROU,
    N: int = 20,
    v1: float = 5.0,
    v2: float = 5.0,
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
]:
    """Measurement update for ``mixture_STKF@YH12`` given predicted mixture ``(xk1k, Pk1k)``."""
    n_iter = _validate_positive_int(N, "N")
    pik_f = _validate_positive_float(pik, "pik")
    rou_f = _validate_forgetting_factor(rou, "rou")
    v1_f = _validate_positive_float(v1, "v1")
    v2_f = _validate_positive_float(v2, "v2")

    B, nx = xk1k.shape
    nz = z.shape[-1]
    M = Pk1k.shape[1]
    if alphakk.shape != (B, M):
        raise ValueError(f"alphakk must have shape ({B}, {M}), got {alphakk.shape}")

    alphaklk = rou_f * np.asarray(alphakk, dtype=np.float64)
    uklk = rou_f * np.asarray(ukk, dtype=np.float64)
    Uklk = rou_f * np.asarray(Ukk, dtype=np.float64)

    Tk1k = pik_f * Pk1k
    sign_t, logabsdet_t = np.linalg.slogdet(Tk1k)
    logdet_Tk1k = np.where(sign_t > 0.0, logabsdet_t, np.nan)

    sum_alpha0 = np.sum(alphaklk, axis=-1, keepdims=True)
    ElogTao = digamma(alphaklk) - digamma(sum_alpha0)
    Elamada = alphaklk / sum_alpha0
    E_Pk1k = np.einsum("bm,bmij->bij", Elamada, Pk1k)

    Egamma = np.ones(B, dtype=np.float64)
    Eeta = np.ones(B, dtype=np.float64)

    HT = mT(H)
    zk1k = project(H, xk1k)
    innov_prior = z - zk1k

    x_cur = xk1k
    P_cur = E_Pk1k
    xk_last = xk1k
    alpha_cur = alphaklk
    Etao_cur = Elamada
    u_new = uklk + 1.0
    U_cur = Uklk
    D_Pk1k_cur = E_Pk1k
    D_R_cur = Uklk

    tkk = pik_f + 1.0
    akk = 0.5 * (nx + v1_f)
    ckk = 0.5 * (nz + v2_f)
    active = np.ones(B, dtype=bool)

    for _ in range(n_iter):
        dx = x_cur - xk1k
        Ak = outer(dx, dx) + P_cur
        r = measurement.residual(z - project(H, x_cur))
        Bk = outer(r, r) + H @ P_cur @ HT

        WTklk = np.einsum("bm,bmij->bij", Elamada, Tk1k)
        Tkk = WTklk + Ak * Egamma[:, None, None]
        E_i_Pk1k = tkk * inv(Tkk)

        U_new = Bk * Eeta[:, None, None] + Uklk
        E_i_Rk = u_new[:, None, None] * inv(U_new)

        D_Pk1k_new = inv(E_i_Pk1k) / Egamma[:, None, None]
        D_R_new = inv(E_i_Rk) / Eeta[:, None, None]

        Pzzk1k = H @ D_Pk1k_new @ HT + D_R_new
        Pxzk1k = D_Pk1k_new @ HT
        Kk = mrdivide(Pxzk1k, Pzzk1k)
        x_new = xk1k + mv(Kk, innov_prior)
        P_new = D_Pk1k_new - Kk @ H @ D_Pk1k_new

        bkk = 0.5 * (trace(Ak @ E_i_Pk1k) + v1_f)
        Egamma_new = akk / bkk
        dkk = 0.5 * (trace(Bk @ E_i_Rk) + v2_f)
        Eeta_new = ckk / dkk

        tr_Tk = np.einsum("bmij,bji->bm", Tk1k, E_i_Pk1k)
        log_beta = 0.5 * pik_f * logdet_Tk1k - 0.5 * tr_Tk + ElogTao
        log_shift = log_beta - np.max(log_beta, axis=-1, keepdims=True)
        beta = np.exp(log_shift)
        Elamada_new = beta / np.sum(beta, axis=-1, keepdims=True)

        alpha_new = Elamada_new + alphaklk
        sum_alpha_new = np.sum(alpha_new, axis=-1, keepdims=True)
        Etao_new = alpha_new / sum_alpha_new
        ElogTao_new = digamma(alpha_new) - digamma(sum_alpha_new)

        x_cur = keep(active, x_new, x_cur)
        P_cur = keep(active, P_new, P_cur)
        U_cur = keep(active, U_new, U_cur)
        D_Pk1k_cur = keep(active, D_Pk1k_new, D_Pk1k_cur)
        D_R_cur = keep(active, D_R_new, D_R_cur)
        Egamma = keep(active, Egamma_new, Egamma)
        Eeta = keep(active, Eeta_new, Eeta)
        Elamada = keep(active, Elamada_new, Elamada)
        alpha_cur = keep(active, alpha_new, alpha_cur)
        Etao_cur = keep(active, Etao_new, Etao_cur)
        ElogTao = keep(active, ElogTao_new, ElogTao)

        with np.errstate(divide="ignore", invalid="ignore"):
            dist = norm(x_cur - xk_last) / norm(x_cur)
        xk_last = x_cur
        active = active & ~(dist < _MIXTURE_STOP_TOL)
        if not any_(active):
            break

    return x_cur, P_cur, alpha_cur, u_new, U_cur, Etao_cur, D_Pk1k_cur, D_R_cur


def mixture_stkf_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 20,
    v1: float = 5.0,
    v2: float = 5.0,
    pik: float = 5.0,
    rou: float = DEFAULT_MIXTURE_ROU,
    u0: float = 7.0,
    alpha0: float = 1.0,
    q_scales: Sequence[float] | np.ndarray = DEFAULT_MIXTURE_Q_SCALES,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence heavy-tailed mixture Student-t VB filter (``mixture_STKF@YH12``).

    Defaults match the published YH12 demo configuration:
    ``N=20, v1=5, v2=5, pik=5, rou=1-exp(-5), u0=7, alpha0=1`` with 12 process-noise
    components ``[1, 5, 10, ..., 55] * Q0``.

    Returns:
        ``BaselineResult`` with ``diag`` containing ``alpha`` (``[B, T, M]``),
        ``weights`` (``[B, T, M]``), ``u`` (``[B, T]``), ``U`` (``[B, T, nz, nz]``),
        ``P_hat`` (``[B, T, nx, nx]``), and ``R_hat`` (``[B, T, nz, nz]``).
    """
    n_iter = _validate_positive_int(N, "N")
    v1_f = _validate_positive_float(v1, "v1")
    v2_f = _validate_positive_float(v2, "v2")
    pik_f = _validate_positive_float(pik, "pik")
    rou_f = _validate_forgetting_factor(rou, "rou")
    u0_f = _validate_positive_float(u0, "u0")
    alpha0_f = _validate_positive_float(alpha0, "alpha0")

    B, T, nz = z.shape
    nx = model.nx
    Q_comp = _resolve_mixture_q(model.Q0 if Q is None else Q, q_scales, nx)
    M = Q_comp.shape[0]
    R_m = np.asarray(model.R0 if R is None else R, dtype=np.float64)

    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)
    alphakk = np.full((B, M), alpha0_f, dtype=np.float64)
    ukk = np.full(B, u0_f, dtype=np.float64)
    Ukk = bcast(u0_f * R_m, B)

    xs = np.empty((B, T, nx), dtype=np.float64)
    Ps = np.empty((B, T, nx, nx), dtype=np.float64)
    alphas = np.empty((B, T, M), dtype=np.float64)
    weights = np.empty((B, T, M), dtype=np.float64)
    us = np.empty((B, T), dtype=np.float64)
    Us = np.empty((B, T, nz, nz), dtype=np.float64)
    P_hats = np.empty((B, T, nx, nx), dtype=np.float64)
    R_hats = np.empty((B, T, nz, nz), dtype=np.float64)

    for k in range(T):
        xkk, Pkk, alphakk, ukk, Ukk, Etao, D_Pk1k, D_R = apivbstf(
            xkk,
            Pkk,
            model.F,
            model.H,
            z[:, k],
            Q_comp,
            alphakk,
            ukk,
            Ukk,
            pik=pik_f,
            rou=rou_f,
            N=n_iter,
            v1=v1_f,
            v2=v2_f,
            measurement=model.measurement,
        )
        xs[:, k], Ps[:, k] = xkk, Pkk
        alphas[:, k], weights[:, k] = alphakk, Etao
        us[:, k], Us[:, k] = ukk, Ukk
        P_hats[:, k], R_hats[:, k] = D_Pk1k, D_R

    return BaselineResult(
        x=xs,
        P=Ps,
        diag={
            "alpha": alphas,
            "weights": weights,
            "u": us,
            "U": Us,
            "P_hat": P_hats,
            "R_hat": R_hats,
        },
    )
