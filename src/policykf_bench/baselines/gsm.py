"""Vectorized Gaussian scale-mixture (GSM) variational Bayesian Kalman filters.

Implements the six unified GSM filters from Huang et al. (IEEE TSMC: Systems, 2021),
combining three symmetric heavy-tailed process-noise scale-mixture priors:
- ``sl``: Slash (default ``w = 1.0``)
- ``st``: Student's t (default ``w = 5.0``)
- ``vg``: Variance-Gamma (default ``w = 0.5``)

with two generalized hyperbolic skewed heavy-tailed measurement-noise priors:
- ``ghsst``: Generalized Hyperbolic Skew Student's t (default ``v = 5.0``)
- ``ghvg``: Generalized Hyperbolic Variance-Gamma (default ``v = 5.0``)

All six filters share a single variational fixed-point iteration over the state posterior,
auxiliary scale weights ``(kasai, lamda)``, skewness vectors ``(beta1, beta2)``, and
inverse-Wishart covariance posteriors ``(Sigma, R)``; only the scalar updates of ``kasai``
and ``lamda`` differ across the six variants.

All routines operate on batched FP64 arrays following ``policykf_bench.baselines._common`` conventions.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from policykf.datagen.model import Measurement, TrackModel
from policykf_bench.baselines._common import (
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

ProcessKind = Literal["sl", "st", "vg"]
MeasKind = Literal["ghsst", "ghvg"]

_PROCESS_DEFAULT_W: dict[ProcessKind, float] = {
    "sl": 1.0,
    "st": 5.0,
    "vg": 0.5,
}
_VALID_PROCESS = frozenset(_PROCESS_DEFAULT_W)
_VALID_MEAS = frozenset(("ghsst", "ghvg"))


def _validate_positive_int(val: int | float, name: str) -> int:
    if isinstance(val, bool) or not np.isfinite(val) or val < 1 or int(val) != val:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def _validate_positive_float(val: float, name: str) -> float:
    if isinstance(val, bool) or not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a finite positive scalar, got {val!r}")
    return float(val)


def _validate_nonneg_float(val: float, name: str) -> float:
    if isinstance(val, bool) or not np.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a finite non-negative scalar, got {val!r}")
    return float(val)


def _validate_kinds(process: str, meas: str) -> tuple[ProcessKind, MeasKind]:
    if process not in _VALID_PROCESS:
        raise ValueError(f"process must be one of {sorted(_VALID_PROCESS)}, got {process!r}")
    if meas not in _VALID_MEAS:
        raise ValueError(f"meas must be one of {sorted(_VALID_MEAS)}, got {meas!r}")
    return process, meas  # type: ignore[return-value]


def _bcast_vec(val: float | np.ndarray, B: int, n: int, name: str) -> np.ndarray:
    """Broadcast a scalar, [n] vector, or [B, n] array into a contiguous [B, n] FP64 array."""
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite numeric scalar or vector, got {val!r}")
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        if not np.isfinite(arr):
            raise ValueError(f"{name} must be finite, got {val!r}")
        return np.full((B, n), float(arr), dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (n,):
            raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} must be finite")
        return np.broadcast_to(arr[None, :], (B, n)).copy()
    if arr.ndim == 2:
        if arr.shape != (B, n):
            raise ValueError(f"{name} must have shape ({B}, {n}), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} must be finite")
        return arr.copy()
    raise ValueError(f"{name} must be scalar, 1-D, or 2-D, got {arr.ndim}-D")


def _update_kasai(
    process: ProcessKind,
    E_kasai: np.ndarray,
    eta_1_w: np.ndarray,
    nx: int,
    w: float,
) -> np.ndarray:
    """Update the process-noise auxiliary scale weight kasai."""
    if process == "sl":
        num = nx + 2.0 * w - 2.0
        return np.where(num < eta_1_w, num / eta_1_w, E_kasai)
    if process == "st":
        return (nx + w - 2.0) / (eta_1_w + w)
    # process == "vg"
    c = nx - w - 2.0
    disc = np.sqrt(c * c + 4.0 * w * eta_1_w)
    if c >= 0.0:
        return (c + disc) / (2.0 * eta_1_w)
    return (2.0 * w) / (disc - c)


def _update_lamda(
    meas: MeasKind,
    eta_1_v: np.ndarray,
    eta_3_v: np.ndarray,
    nz: int,
    v: float,
) -> np.ndarray:
    """Update the measurement-noise auxiliary scale weight lamda."""
    if meas == "ghsst":
        b = nz + v + 2.0
        disc = np.sqrt(b * b + 4.0 * eta_3_v * (eta_1_v + v))
        return (2.0 * (eta_1_v + v)) / (b + disc)
    # meas == "ghvg"
    b = nz - v + 2.0
    disc = np.sqrt(b * b + 4.0 * eta_1_v * (eta_3_v + v))
    if b <= 0.0:
        return (-b + disc) / (2.0 * (eta_3_v + v))
    return (2.0 * eta_1_v) / (b + disc)


def gsm_step(
    xk1k1: np.ndarray,
    Pk1k1: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    Q0: np.ndarray,
    R0: np.ndarray,
    process: ProcessKind,
    meas: MeasKind,
    N: int = 10,
    w: float | None = None,
    v: float = 5.0,
    tao1: float = 5.0,
    tao2: float = 5.0,
    beta2: float | np.ndarray = 2.0,
    sigma2: float = 0.01,
    beta1: float | np.ndarray = 0.0,
    sigma1: float = 0.0,
    *,
    measurement: Measurement = Measurement.LINEAR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-step unified GSM variational Bayesian Kalman filter.

    Returns:
        ``(xkk [B, nx], Pkk [B, nx, nx], kasai [B], lamda [B], beta2_post [B, nz])``.
    """
    x_nom, N_Pkk1 = predict(xk1k1, Pk1k1, F, Q0, measurement)
    H_lin, z_lin = measurement.linearize(x_nom, H, z)
    return gsm_update(
        x_nom,
        N_Pkk1,
        H_lin,
        z_lin,
        R0,
        process=process,
        meas=meas,
        N=N,
        w=w,
        v=v,
        tao1=tao1,
        tao2=tao2,
        beta2=beta2,
        sigma2=sigma2,
        beta1=beta1,
        sigma1=sigma1,
        measurement=measurement,
    )


def gsm_update(
    x_nom: np.ndarray,
    N_Pkk1: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    R0: np.ndarray,
    process: ProcessKind,
    meas: MeasKind,
    N: int = 10,
    w: float | None = None,
    v: float = 5.0,
    tao1: float = 5.0,
    tao2: float = 5.0,
    beta2: float | np.ndarray = 2.0,
    sigma2: float = 0.01,
    beta1: float | np.ndarray = 0.0,
    sigma1: float = 0.0,
    *,
    measurement: Measurement = Measurement.LINEAR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Measurement update for the unified GSM variational Bayesian Kalman filter."""
    proc_k, meas_k = _validate_kinds(process, meas)
    n_iter = _validate_positive_int(N, "N")
    w_f = _validate_positive_float(_PROCESS_DEFAULT_W[proc_k] if w is None else w, "w")
    v_f = _validate_positive_float(v, "v")
    tao1_f = _validate_positive_float(tao1, "tao1")
    tao2_f = _validate_positive_float(tao2, "tao2")
    sigma1_f = _validate_nonneg_float(sigma1, "sigma1")
    sigma2_f = _validate_nonneg_float(sigma2, "sigma2")

    B, nx = x_nom.shape
    nz = z.shape[-1]

    beta1_0 = _bcast_vec(beta1, B, nx, "beta1")
    beta2_0 = _bcast_vec(beta2, B, nz, "beta2")
    R_b = bcast(R0, B)
    HT = mT(H)
    I_nx = np.eye(nx, dtype=np.float64)
    I_nz = np.eye(nz, dtype=np.float64)

    tk = tao1_f + nx + 1.0
    Tk = tao1_f * N_Pkk1
    uk = tao2_f + nz + 1.0
    Uk = tao2_f * R_b

    E_kasai = np.ones(B, dtype=np.float64)
    E_lamda = np.ones(B, dtype=np.float64)
    E_ka1_kasai = np.ones(B, dtype=np.float64)
    E_ka2_lamda = np.ones(B, dtype=np.float64)
    E_beta1 = beta1_0
    E_beta2 = beta2_0
    E_beta2beta2 = sigma2_f * I_nz + outer(beta2_0, beta2_0)
    E_inv_Sigma = (tk - nx - 1.0) * inv(Tk)
    E_inv_R = (uk - nz - 1.0) * inv(Uk)

    xkk = x_nom
    Pkk = N_Pkk1

    for _ in range(n_iter):
        qk1 = E_kasai[:, None] * E_beta1
        rk = E_lamda[:, None] * E_beta2
        inv_E_inv_Sigma = inv(E_inv_Sigma)
        inv_E_inv_R = inv(E_inv_R)
        Pkk1 = inv_E_inv_Sigma / E_ka1_kasai[:, None, None]
        Rk = inv_E_inv_R / E_ka2_lamda[:, None, None]

        xkk1 = x_nom + qk1
        zkk1 = project(H, xkk1) + rk
        Pxzkk1 = Pkk1 @ HT
        Pzzkk1 = H @ Pkk1 @ HT + Rk
        Kk = mrdivide(Pxzkk1, Pzzkk1)
        innov = measurement.residual(z - zkk1)
        xkk = xkk1 + mv(Kk, innov)
        Pkk = Pkk1 - Kk @ H @ Pkk1

        ak = xkk - x_nom
        Ak = Pkk + outer(ak, ak)
        HPHT = H @ Pkk @ HT
        bk = measurement.residual(z - project(H, xkk))
        Bk = HPHT + outer(bk, bk)

        eta_1_w = trace(Ak @ E_inv_Sigma)
        eta_1_v = trace(Bk @ E_inv_R)
        eta_3_v = trace(E_beta2beta2 @ E_inv_R)

        kasai = _update_kasai(proc_k, E_kasai, eta_1_w, nx, w_f)
        lamda = _update_lamda(meas_k, eta_1_v, eta_3_v, nz, v_f)

        E_kasai = kasai
        E_lamda = lamda
        E_ka1_kasai = kasai
        E_ka2_lamda = 1.0 / lamda

        bar_Pkk1 = inv_E_inv_Sigma / E_ka1_kasai[:, None, None]
        bar_Rk = inv_E_inv_R / E_ka2_lamda[:, None, None]

        Wk1 = (sigma1_f * E_kasai)[:, None, None] * inv(
            (sigma1_f * E_kasai * E_kasai)[:, None, None] * I_nx + bar_Pkk1
        )
        beta1_post = beta1_0 + mv(Wk1, ak - E_kasai[:, None] * beta1_0)
        P_beta1 = sigma1_f * I_nx - (sigma1_f * E_kasai)[:, None, None] * Wk1

        Wk2 = (sigma2_f * E_lamda)[:, None, None] * inv(
            (sigma2_f * E_lamda * E_lamda)[:, None, None] * I_nz + bar_Rk
        )
        beta2_post = beta2_0 + mv(Wk2, bk - E_lamda[:, None] * beta2_0)
        P_beta2 = sigma2_f * I_nz - (sigma2_f * E_lamda)[:, None, None] * Wk2

        E_beta1 = beta1_post
        E_beta2 = beta2_post
        E_beta2beta2 = P_beta2 + outer(beta2_post, beta2_post)

        r1 = ak - kasai[:, None] * beta1_post
        r2 = bk - lamda[:, None] * beta2_post
        Ck = E_ka1_kasai[:, None, None] * (
            Pkk + outer(r1, r1) + (kasai * kasai)[:, None, None] * P_beta1
        )
        Dk = E_ka2_lamda[:, None, None] * (
            HPHT + outer(r2, r2) + (lamda * lamda)[:, None, None] * P_beta2
        )

        tkk = tk + 1.0
        ukk = uk + 1.0
        Tkk = Tk + Ck
        Ukk = Uk + Dk

        E_inv_Sigma = (tkk - nx - 1.0) * inv(Tkk)
        E_inv_R = (ukk - nz - 1.0) * inv(Ukk)

    return xkk, Pkk, E_kasai, E_lamda, E_beta2


def gsm_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    process: ProcessKind,
    meas: MeasKind,
    N: int = 10,
    w: float | None = None,
    v: float = 5.0,
    tao1: float = 5.0,
    tao2: float = 5.0,
    beta2: float | np.ndarray = 2.0,
    sigma2: float = 0.01,
    beta1: float | np.ndarray = 0.0,
    sigma1: float = 0.0,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Full-sequence runner for any of the six YH07 GSM filters.

    Returns:
        ``BaselineResult`` with ``diag`` containing ``kasai`` (``[B, T]``),
        ``lamda`` (``[B, T]``), and ``beta2`` (``[B, T, nz]``).
    """
    proc_k, meas_k = _validate_kinds(process, meas)
    n_iter = _validate_positive_int(N, "N")
    w_f = _validate_positive_float(_PROCESS_DEFAULT_W[proc_k] if w is None else w, "w")
    v_f = _validate_positive_float(v, "v")
    tao1_f = _validate_positive_float(tao1, "tao1")
    tao2_f = _validate_positive_float(tao2, "tao2")
    sigma1_f = _validate_nonneg_float(sigma1, "sigma1")
    sigma2_f = _validate_nonneg_float(sigma2, "sigma2")

    B, T, nz = z.shape
    nx = model.nx
    beta1_0 = _bcast_vec(beta1, B, nx, "beta1")
    beta2_0 = _bcast_vec(beta2, B, nz, "beta2")

    Q_m = model.Q0 if Q is None else Q
    R_m = model.R0 if R is None else R
    xkk = np.array(x0_hat, dtype=np.float64)
    Pkk = bcast(model.P0 if P0 is None else P0, B)

    xs = np.empty((B, T, nx), dtype=np.float64)
    Ps = np.empty((B, T, nx, nx), dtype=np.float64)
    ks = np.empty((B, T), dtype=np.float64)
    ls = np.empty((B, T), dtype=np.float64)
    b2s = np.empty((B, T, nz), dtype=np.float64)

    for k in range(T):
        xkk, Pkk, kasai, lamda, beta2_post = gsm_step(
            xkk,
            Pkk,
            model.F,
            model.H,
            z[:, k],
            Q_m,
            R_m,
            process=proc_k,
            meas=meas_k,
            N=n_iter,
            w=w_f,
            v=v_f,
            tao1=tao1_f,
            tao2=tao2_f,
            beta2=beta2_0,
            sigma2=sigma2_f,
            beta1=beta1_0,
            sigma1=sigma1_f,
            measurement=model.measurement,
        )
        xs[:, k], Ps[:, k] = xkk, Pkk
        ks[:, k], ls[:, k], b2s[:, k] = kasai, lamda, beta2_post

    return BaselineResult(x=xs, P=Ps, diag={"kasai": ks, "lamda": ls, "beta2": b2s})


def sl_ghsst_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 10,
    w: float = 1.0,
    v: float = 5.0,
    tao1: float = 5.0,
    tao2: float = 5.0,
    beta2: float | np.ndarray = 2.0,
    sigma2: float = 0.01,
    beta1: float | np.ndarray = 0.0,
    sigma1: float = 0.0,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Slash process + GH skew Student-t measurement GSM filter (``sl_ghsst@YH07``)."""
    return gsm_run(
        model,
        z,
        x0_hat,
        process="sl",
        meas="ghsst",
        N=N,
        w=w,
        v=v,
        tao1=tao1,
        tao2=tao2,
        beta2=beta2,
        sigma2=sigma2,
        beta1=beta1,
        sigma1=sigma1,
        Q=Q,
        R=R,
        P0=P0,
    )


def sl_ghvg_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 10,
    w: float = 1.0,
    v: float = 5.0,
    tao1: float = 5.0,
    tao2: float = 5.0,
    beta2: float | np.ndarray = 2.0,
    sigma2: float = 0.01,
    beta1: float | np.ndarray = 0.0,
    sigma1: float = 0.0,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Slash process + GH Variance-Gamma measurement GSM filter (``sl_ghvg@YH07``)."""
    return gsm_run(
        model,
        z,
        x0_hat,
        process="sl",
        meas="ghvg",
        N=N,
        w=w,
        v=v,
        tao1=tao1,
        tao2=tao2,
        beta2=beta2,
        sigma2=sigma2,
        beta1=beta1,
        sigma1=sigma1,
        Q=Q,
        R=R,
        P0=P0,
    )


def st_ghsst_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 10,
    w: float = 5.0,
    v: float = 5.0,
    tao1: float = 5.0,
    tao2: float = 5.0,
    beta2: float | np.ndarray = 2.0,
    sigma2: float = 0.01,
    beta1: float | np.ndarray = 0.0,
    sigma1: float = 0.0,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Student-t process + GH skew Student-t measurement GSM filter (``st_ghsst@YH07``)."""
    return gsm_run(
        model,
        z,
        x0_hat,
        process="st",
        meas="ghsst",
        N=N,
        w=w,
        v=v,
        tao1=tao1,
        tao2=tao2,
        beta2=beta2,
        sigma2=sigma2,
        beta1=beta1,
        sigma1=sigma1,
        Q=Q,
        R=R,
        P0=P0,
    )


def st_ghvg_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 10,
    w: float = 5.0,
    v: float = 5.0,
    tao1: float = 5.0,
    tao2: float = 5.0,
    beta2: float | np.ndarray = 2.0,
    sigma2: float = 0.01,
    beta1: float | np.ndarray = 0.0,
    sigma1: float = 0.0,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Student-t process + GH Variance-Gamma measurement GSM filter (``st_ghvg@YH07``)."""
    return gsm_run(
        model,
        z,
        x0_hat,
        process="st",
        meas="ghvg",
        N=N,
        w=w,
        v=v,
        tao1=tao1,
        tao2=tao2,
        beta2=beta2,
        sigma2=sigma2,
        beta1=beta1,
        sigma1=sigma1,
        Q=Q,
        R=R,
        P0=P0,
    )


def vg_ghsst_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 10,
    w: float = 0.5,
    v: float = 5.0,
    tao1: float = 5.0,
    tao2: float = 5.0,
    beta2: float | np.ndarray = 2.0,
    sigma2: float = 0.01,
    beta1: float | np.ndarray = 0.0,
    sigma1: float = 0.0,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Variance-Gamma process + GH skew Student-t measurement GSM filter (``vg_ghsst@YH07``)."""
    return gsm_run(
        model,
        z,
        x0_hat,
        process="vg",
        meas="ghsst",
        N=N,
        w=w,
        v=v,
        tao1=tao1,
        tao2=tao2,
        beta2=beta2,
        sigma2=sigma2,
        beta1=beta1,
        sigma1=sigma1,
        Q=Q,
        R=R,
        P0=P0,
    )


def vg_ghvg_run(
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    N: int = 10,
    w: float = 0.5,
    v: float = 5.0,
    tao1: float = 5.0,
    tao2: float = 5.0,
    beta2: float | np.ndarray = 2.0,
    sigma2: float = 0.01,
    beta1: float | np.ndarray = 0.0,
    sigma1: float = 0.0,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> BaselineResult:
    """Variance-Gamma process + GH Variance-Gamma measurement GSM filter (``vg_ghvg@YH07``)."""
    return gsm_run(
        model,
        z,
        x0_hat,
        process="vg",
        meas="ghvg",
        N=N,
        w=w,
        v=v,
        tao1=tao1,
        tao2=tao2,
        beta2=beta2,
        sigma2=sigma2,
        beta1=beta1,
        sigma1=sigma1,
        Q=Q,
        R=R,
        P0=P0,
    )
