"""Canonical implementation of fixed-denominator position metrics, E8 recovery, and consistency metrics.

err2_pos is [n, T] squared 2D position error in m^2.
ARMSE = mean_t(sqrt(mean_i(err2_pos))), NOT the mean of per-trajectory RMSEs.
Non-finite trajectories are retained as +inf for the entire trajectory; tail-50-step RMSE strictly > 100 m is divergent.
Position RMSE median uses NumPy median; P95 uses order-statistic rank ceil(0.95 * n).
NEES is dimensionless; non-finite or non-SPD covariances record +inf, preserving the n * T denominator.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2


def fixed_errors(err2_pos: np.ndarray, finite: np.ndarray | None = None) -> np.ndarray:
    """Set any trajectory with a non-finite step or finite=False to +inf across all steps."""
    ep = np.asarray(err2_pos)
    if ep.ndim != 2 or not all(ep.shape):
        raise ValueError("err2_pos must be a non-empty 2D array [n, T]")
    if np.any(ep < 0):
        raise ValueError("Squared position error cannot be negative")
    valid = np.isfinite(ep).all(1)
    if finite is not None:
        finite = np.asarray(finite, dtype=bool)
        if finite.shape != (len(ep),):
            raise ValueError("finite must have shape [n]")
        valid &= finite
    return np.where(valid[:, None], ep, np.inf)


def position_metrics(
    err2_pos: np.ndarray, finite: np.ndarray | None = None
) -> dict[str, int | float]:
    """Compute ARMSE, MSE, trajectory RMSE median/P95, and failure counts under fixed denominator n."""
    ep = fixed_errors(err2_pos, finite)
    n, steps = ep.shape
    valid = np.isfinite(ep).all(1)
    rmse = np.sqrt(ep.mean(1))
    tail = np.sqrt(ep[:, -50:].mean(1))
    return dict(
        n=n,
        T=steps,
        armse_m=float(np.sqrt(ep.mean(0)).mean()),
        mse_m2=float(ep.mean()),
        rmse_median_m=float(np.median(rmse)),
        rmse_p95_m=float(np.sort(rmse)[math.ceil(0.95 * n) - 1]),
        n_nonfinite=int((~valid).sum()),
        n_divergent=int((~valid | ~np.isfinite(tail) | (tail > 100)).sum()),
    )


def recovery_step(extra_err2: np.ndarray) -> int:
    """Return first post-peak step where 3 consecutive steps stay <= 10% of peak in the window, or 101 if unrecovered."""
    curve = np.asarray(extra_err2)
    if curve.ndim != 1 or not 1 <= len(curve) <= 101:
        raise ValueError("Recovery window must be 1D with length 1..101")
    if not np.isfinite(curve).all():
        return 101
    peak = int(np.argmax(curve))
    for k in range(peak + 1, len(curve) - 2):
        if np.all(curve[k : k + 3] <= 0.1 * curve[peak]):
            return k
    return 101


def recovery_steps(err2_pos: np.ndarray, baseline_err2: np.ndarray) -> np.ndarray:
    """Compute per-trajectory E8 recovery steps from the 101-step extra squared error starting at step 100 (index 99)."""
    ep, base = np.asarray(err2_pos), np.asarray(baseline_err2)
    if ep.shape != base.shape or ep.ndim != 2 or ep.shape[1] != 200:
        raise ValueError("Both E8 arrays must have identical shape [n, 200]")
    with np.errstate(invalid="ignore"):
        extra = (ep - base)[:, 99:200]
    return np.asarray([recovery_step(curve) for curve in extra], dtype=np.int16)


def recovery_metrics(steps: np.ndarray) -> dict[str, int | float | str]:
    """Summarize unrecovered count, mean/median steps (retaining 101 for unrecovered), and unrecovered trajectory IDs."""
    values = np.asarray(steps)
    if values.ndim != 1 or not len(values) or np.any((values < 0) | (values > 101)):
        raise ValueError("Recovery steps must be non-empty [n] in range 0..101")
    return dict(
        unrecovered=int((values == 101).sum()),
        recovery_median_steps=float(np.median(values)),
        recovery_mean_steps=float(values.mean()),
        unrecovered_ids=";".join(map(str, np.flatnonzero(values == 101))),
    )


def _solve_nees(cov: np.ndarray, err: np.ndarray, ids: np.ndarray, out: np.ndarray) -> int:
    """Solve a finite SPD sub-batch; a single singular point marks only that point invalid."""
    try:
        solved = np.linalg.solve(cov, err[..., None])[..., 0]
    except np.linalg.LinAlgError:
        if len(ids) == 1:
            return 1
        mid = len(ids) // 2
        return _solve_nees(cov[:mid], err[:mid], ids[:mid], out) + _solve_nees(
            cov[mid:], err[mid:], ids[mid:], out
        )
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.einsum("bi,bi->b", err, solved)
    out.ravel()[ids] = np.where(np.isfinite(values), values, np.inf)
    return 0


def nees(
    error: np.ndarray, covariance: np.ndarray, diagnostics: dict[str, int] | None = None
) -> np.ndarray:
    """Compute pointwise NEES = e^T P^(-1) e, recording +inf for non-finite or non-SPD points."""
    e, cov = np.asarray(error), np.asarray(covariance)
    if cov.shape != (*e.shape, e.shape[-1]):
        raise ValueError("Shape mismatch between error [..., d] and covariance [..., d, d]")
    out = np.full(e.shape[:-1], np.inf)
    finite = np.isfinite(e).all(-1) & np.isfinite(cov).all((-1, -2))
    ids = np.flatnonzero(finite.ravel())
    rejected = 0
    if len(ids):
        mat = cov.reshape(-1, cov.shape[-1], cov.shape[-1])[ids]
        vec = e.reshape(-1, e.shape[-1])[ids]
        good = np.linalg.eigvalsh((mat + np.swapaxes(mat, -1, -2)) * 0.5).min(-1) > 0
        if good.any():
            rejected = _solve_nees(mat[good], vec[good], ids[good], out)
    if diagnostics is not None:
        counts = dict(
            total_points=out.size,
            nonfinite_input_points=int((~finite).sum()),
            singular_solve_points=rejected,
            invalid_nees_points=int((~np.isfinite(out)).sum()),
        )
        for key, value in counts.items():
            diagnostics[key] = diagnostics.get(key, 0) + value
    return out


def consistency_arrays(
    x: np.ndarray, p_plus: np.ndarray, p_rep: np.ndarray, truth: np.ndarray
) -> np.ndarray:
    """Return [..., 4] NEES channels in order: P_plus position/full, P_rep position/full."""
    error = np.asarray(x) - np.asarray(truth)
    return np.stack(
        [
            nees(err, cov)
            for err, cov in (
                (error[..., :2], p_plus[..., :2, :2]),
                (error, p_plus),
                (error[..., :2], p_rep[..., :2, :2]),
                (error, p_rep),
            )
        ],
        -1,
    )


def consistency_metrics(values: np.ndarray, dof: int) -> dict[str, int | float]:
    """Summarize ANEES, chi-square coverage, order-statistic median/P95, and invalid count over fixed n*T."""
    v = np.asarray(values)
    if v.ndim != 2 or not all(v.shape) or dof < 1:
        raise ValueError("NEES must be non-empty [n, T] with dof >= 1")
    v = np.where(np.isfinite(v), v, np.inf)
    flat = np.sort(v.ravel())
    lo, hi = chi2.ppf([0.025, 0.975], dof)
    return dict(
        dof=dof,
        n=len(v),
        T=v.shape[1],
        denominator=v.size,
        anees=float(v.mean()),
        anees_over_dof=float(v.mean() / dof),
        coverage95_upper=float((v <= chi2.ppf(0.95, dof)).mean()),
        coverage95_central=float(((v >= lo) & (v <= hi)).mean()),
        nees_median=float(flat[math.ceil(0.5 * len(flat)) - 1]),
        nees_p95=float(flat[math.ceil(0.95 * len(flat)) - 1]),
        invalid_points=int((~np.isfinite(v)).sum()),
    )
