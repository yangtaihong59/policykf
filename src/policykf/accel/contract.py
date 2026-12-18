"""Numerical tolerance contract between compiled paths (``--compile fused-kf`` / ``fused``) and eager (design-v1.md §5.3).

Compiled paths do not promise bit-identity: Inductor-generated kernels alter FP64 rounding order (KF, features),
and ``fused`` also alters FP32 network rounding which GRU feedback amplifies. Eager-vs-eager and ``graph``-vs-eager
remain bit-identical.

| Quantity | Tolerance |
|---|---|
| Position x+ (px, py), max deviation at final step | atol 1e-3 m |
| P+, P_rep | rtol 1e-4 (elementwise, relative to eager) |
| lam, alpha, s, gamma | rtol 1e-4 (elementwise; gamma = exp(log gamma) since relative diff near log gamma ~= 0 is meaningless) |
| b | rtol 1e-4 plus atol = 1e-4 * max|b_eager| (relative diff near zero crossings is meaningless) |
| Training gradients | per parameter tensor ||g - g_eager|| / ||g_eager|| <= 1e-4 |
| Per-family median RMSE_pos / ANEES (eval-level) | rtol 1e-4 / atol 1e-3 |
"""

from __future__ import annotations

import numpy as np
import torch

X_ATOL = 1e-3          # m, position, final step of rollout
COV_RTOL = 1e-4        # P+, P_rep
OUT_RTOL = 1e-4        # lam, alpha, b, s, gamma
GRAD_RTOL = 1e-4       # per-tensor norm
RMSE_RTOL = 1e-4       # eval-level: per-family median RMSE_pos
ANEES_ATOL = 1e-3      # eval-level: per-family ANEES

def _t(a) -> torch.Tensor:
    return a.double() if isinstance(a, torch.Tensor) else torch.as_tensor(np.asarray(a),
                                                                         dtype=torch.float64)

def run_deviation(ref: dict, new: dict) -> dict[str, float]:
    """Measured contract deviations between two runs (field -> tensor/array); missing fields are skipped."""
    out: dict[str, float] = {}
    x0, x1 = _t(ref["x"]), _t(new["x"])
    out["x_pos_final"] = float((x0[:, -1, :2] - x1[:, -1, :2]).abs().max())
    out["x_pos_all"] = float((x0[..., :2] - x1[..., :2]).abs().max())
    for k in ("P", "P_rep", "lam", "alpha", "s"):
        if k in ref:
            a, b = _t(ref[k]), _t(new[k])
            out[f"{k}_rel"] = float(((a - b).abs() / a.abs().clamp_min(1e-300)).max())
    if "log_gamma" in ref:
        g0, g1 = _t(ref["log_gamma"]).exp(), _t(new["log_gamma"]).exp()
        out["gamma_rel"] = float(((g0 - g1).abs() / g0).max())
    if "b" in ref:
        b0, b1 = _t(ref["b"]), _t(new["b"])
        scale = b0.abs().max()
        out["b_rel"] = float(((b0 - b1).abs() / (b0.abs() + scale).clamp_min(1e-300)).max())
    return out

def assert_run_within_contract(ref: dict, new: dict) -> dict[str, float]:
    """Assert contract tolerances (using final-step position for x) and return measured deviations."""
    d = run_deviation(ref, new)
    assert d["x_pos_final"] <= X_ATOL, d
    for k in ("P_rel", "P_rep_rel"):
        if k in d:
            assert d[k] <= COV_RTOL, (k, d)
    for k in ("lam_rel", "alpha_rel", "s_rel", "gamma_rel", "b_rel"):
        if k in d:
            assert d[k] <= OUT_RTOL, (k, d)
    return d

def run_fields(run) -> dict[str, torch.Tensor]:
    """Extract comparison fields dict from a PolicyKF run output."""
    return {k: getattr(run, k) for k in ("x", "P", "P_rep", "lam", "alpha", "b", "s",
                                         "log_gamma")}

def grad_deviation(ref: list, new: list) -> float:
    """Max per-parameter tensor ||dg|| / ||g|| (None positions must match; zero gradients must be bit-identical zero)."""
    worst = 0.0
    for a, b in zip(ref, new, strict=True):
        assert (a is None) == (b is None)
        if a is None:
            continue
        na = float(a.double().norm())
        diff = float((a.double() - b.double()).norm())
        if na == 0.0:
            assert diff == 0.0
            continue
        worst = max(worst, diff / na)
    return worst
