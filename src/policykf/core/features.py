"""Active 23-dim features (FP64): asinh nu_tilde (2), log(1+d) (1), log diag S/R0 (2),
log diag P-/P_ref (4), previous action (8), dz/sigma_R (2),
evidence [log1p m50, log1p m200, rate, log1p c / log1p 400] (4).

nu_tilde = chol(S)^-1 nu, d = nu_tilde^T nu_tilde. Evidence: m50/m200 are EMAs of d (tau 50/200),
rate is EMA of 1[d > chi2_{nz,0.99}] (tau 100), c is steps since last exceedance;
nominal initial value [nz, nz, 0.01, 0].
"""

from __future__ import annotations

import math
from functools import cache

import torch
from scipy.stats import chi2


@cache
def evidence_threshold(nz: int) -> float:
    return float(chi2.ppf(0.99, nz))


def whiten(m, nu: torch.Tensor, S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (nu_tilde [B,nz], d [B,1])."""
    if m.defer_errors:
        L, info = torch.linalg.cholesky_ex(m.symmetrize(S), check_errors=False)
        m.record_error("cholesky", info)
    else:
        L = torch.linalg.cholesky(m.symmetrize(S))
    nu_w = torch.linalg.solve_triangular(L, nu[..., None], upper=False)[..., 0]
    return nu_w, (nu_w * nu_w).sum(-1, keepdim=True)


def evidence_init(batch: int, nz: int, device) -> torch.Tensor:
    ev = torch.tensor([float(nz), float(nz), 0.01, 0.0], dtype=torch.float64, device=device)
    return ev.expand(batch, 4).clone()


def evidence_update(ev: torch.Tensor, d: torch.Tensor, threshold: float) -> torch.Tensor:
    m50, m200, rate, c = ev.unbind(-1)
    d = d[..., 0]
    exceed = d > threshold
    m50 = m50 + (d - m50) / 50.0
    m200 = m200 + (d - m200) / 200.0
    rate = rate + (exceed.to(ev.dtype) - rate) / 100.0
    c = torch.where(exceed, torch.zeros_like(c), c + 1.0)
    return torch.stack((m50, m200, rate, c), dim=-1)


def features(
    m, nu_w, d, S, P_minus, prev_out, dz, evidence, *, S_ref, P_ref, dz_scale
) -> torch.Tensor:
    # Feature ordering matches published checkpoints: 6 innovation/state/action segments followed by evidence
    parts = (
        torch.asinh(nu_w),
        torch.log1p(d),
        torch.log(m.diagonal(S) / S_ref),
        torch.log(m.diagonal(P_minus) / P_ref),
        prev_out,
        dz / dz_scale,
    )
    return m.cat((*parts, evidence_features(evidence)), axis=-1)


def evidence_features(ev: torch.Tensor) -> torch.Tensor:
    """Four-dimensional feature representation of evidence state; shared by tracking and navigation controllers."""
    m50, m200, rate, c = ev.unbind(-1)
    return torch.stack(
        (torch.log1p(m50), torch.log1p(m200), rate, torch.log1p(c) / math.log1p(400)), dim=-1
    )
