"""Training loss (summed per trajectory and step, then averaged across the batch).

    L = L_nll + w_mse*L_mse + w_label*L_label + w_reg*L_reg + w_scale*L_scale + w_cal*L_cal

    L_nll   = (delta+nx)/2 * log(1 + m/delta) + 1/2 log det P+, m = e^T (P+)^(-1) e, e = x_true - x_hat+, delta = 5 (robust)
    L_mse   = ||e||^2 / mse_reference
    L_label = sum_i BCE(1 - lam_i, meas_contam_i) + BCE(1 - 1/max(alpha), proc_contam)
    L_reg   = 1[clean step] * (||log lam||^2 + ||log alpha||^2)
    L_scale = sum_k 1[meas clean] * sum_i (log s_{R,k} - log r_scale_{k,i})^2
            + sum_{k<T-1} 1[~proc_contam_{k+1}] * (log s_{Q,k} - mean_j log q_scale_{k+1,j})^2
    L_cal   = 1/2 e^T P_rep^(-1) e + 1/2 log det P_rep, P_rep = Gamma^(1/2) sg(P+) Gamma^(1/2), e detached (trains gamma only)

The push-recovery window weight label_weight [B,T] multiplies only L_label, L_reg, and L_scale;
cal_mask [B] selects trajectories included in L_cal (excluding calibration-excluded families).
BCE probabilities are clamped to [0,1] then affinely mapped to [eps, 1-eps] with eps = 1e-3.
lam, s, and alpha are the actual values fed into the KF.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F_

from policykf.core.state import Out
from policykf.core.step import report_cov

BCE_EPS = 1e-3
NLL_DELTA = 5.0


@dataclass(frozen=True)
class LossWeights:
    mse: float = 1.0
    label: float = 0.5
    reg: float = 0.1
    scale: float = 0.5
    cal: float = 1.0


def _prob(p: torch.Tensor) -> torch.Tensor:
    return BCE_EPS + (1.0 - 2.0 * BCE_EPS) * torch.clamp(p, 0.0, 1.0)


def nll_terms(x_true: torch.Tensor, x: torch.Tensor, P: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return (squared Mahalanobis distance e^T P^(-1) e [B,T], log det P [B,T]) via Cholesky without explicit inversion."""
    e = (x_true - x)[..., None]
    L = torch.linalg.cholesky(P)
    y = torch.linalg.solve_triangular(L, e, upper=False)[..., 0]
    maha = (y * y).sum(-1)
    logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
    return maha, logdet


def nll_value(maha: torch.Tensor, logdet: torch.Tensor, nx: int, mode: str) -> torch.Tensor:
    """Per-step NLL: gaussian = 0.5*(m + log det); robust = 0.5*(delta+nx)*log1p(m/delta) + 0.5*log det."""
    if mode == "gaussian":
        return 0.5 * (maha + logdet)
    if mode == "robust":
        return 0.5 * (NLL_DELTA + nx) * torch.log1p(maha / NLL_DELTA) + 0.5 * logdet
    raise ValueError(f"Unknown nll mode {mode!r}")


def masked_mean(v: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Mean of per-trajectory values [B]; if mask is provided, average only over True entries (0 if all False)."""
    if mask is None:
        return v.mean()
    w = mask.to(v.dtype)
    return (v * w).sum() / torch.clamp(w.sum(), min=1.0)


def cal_loss(x_true: torch.Tensor, run: Out, blocks=None) -> torch.Tensor:
    """Per-trajectory L_cal [B]: Gaussian NLL on P_rep with e and P+ detached (gradients flow only to gamma)."""
    nx = int(run.x.shape[-1])
    if blocks is None:
        blocks = [0] * (nx // 2) + [1] * (nx - nx // 2)
    block = torch.as_tensor(blocks, device=run.x.device)
    P_rep = report_cov(run.P.detach(), run.log_gamma, block)
    maha, logdet = nll_terms(x_true, run.x.detach(), P_rep)
    return nll_value(maha, logdet, nx, "gaussian").sum(-1)


def scale_loss(
    s: torch.Tensor,
    meas_contam: torch.Tensor,
    proc_contam: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    label_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Per-trajectory L_scale [B]; s [B,T,2] = [s_Q, s_R] (step k matches s_R to r_scale[k] and s_Q to q_scale[k+1])."""
    log_s = torch.log(s)
    dt = log_s.dtype
    clean_r = (~meas_contam.any(-1)).to(dt)  # [B,T]
    clean_q = (~proc_contam[:, 1:]).to(dt)  # [B,T-1]
    if label_weight is not None:
        clean_r = clean_r * label_weight
        clean_q = clean_q * label_weight[:, :-1]
    err_r = ((log_s[..., 1, None] - torch.log(r_scale.to(dt))) ** 2).sum(-1)  # [B,T]
    tgt_q = torch.log(q_scale[:, 1:].to(dt)).mean(-1)  # [B,T-1]
    err_q = (log_s[:, :-1, 0] - tgt_q) ** 2
    return (clean_r * err_r).sum(-1) + (clean_q * err_q).sum(-1)


def policykf_loss(
    run: Out,
    d: dict[str, torch.Tensor],
    weights: LossWeights,
    *,
    nll: str,
    mse_reference: float,
    cal_mask: torch.Tensor | None,
    label_weight: torch.Tensor | None,
    blocks=None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Total loss and scalar components (Python float); d is the training batch (x_true, meas_contam, proc_contam, q/r_scale)."""
    x_true = d["x_true"]
    maha, logdet = nll_terms(x_true, run.x, run.P)
    l_nll = nll_value(maha, logdet, int(run.x.shape[-1]), nll).sum(-1).mean()

    e = x_true - run.x
    l_mse = ((e * e).sum(-1) / mse_reference).sum(-1).mean()

    if "meas_contam" in d and "proc_contam" in d:
        meas, proc = d["meas_contam"], d["proc_contam"]
        dt = run.lam_act.dtype
        bce_meas = F_.binary_cross_entropy(
            _prob(1.0 - run.lam_act), meas.to(dt), reduction="none"
        ).sum(-1)
        p_proc = _prob(1.0 - torch.exp(-torch.amax(run.log_alpha, dim=-1)))
        bce_proc = F_.binary_cross_entropy(p_proc, proc.to(dt), reduction="none")
        lab = bce_meas + bce_proc
        l_label = (lab if label_weight is None else label_weight * lab).sum(-1).mean()

        clean = (~meas.any(-1) & ~proc).to(dt)
        reg = (run.log_lam**2).sum(-1) + (run.log_alpha**2).sum(-1)
        l_reg = (
            (clean * reg if label_weight is None else label_weight * (clean * reg)).sum(-1).mean()
        )

    else:
        if weights.label or weights.reg:
            raise ValueError("label/reg weights must be 0 when contamination labels are absent")
        l_label = l_reg = l_nll.new_zeros(())
    if all(k in d for k in ("meas_contam", "proc_contam", "q_scale", "r_scale")):
        l_scale = scale_loss(
            run.s, d["meas_contam"], d["proc_contam"], d["q_scale"], d["r_scale"], label_weight
        ).mean()
    else:
        if weights.scale:
            raise ValueError("scale weight must be 0 when contamination or scale labels are absent")
        l_scale = l_nll.new_zeros(())
    l_cal = masked_mean(cal_loss(x_true, run, blocks), cal_mask)

    total = (
        l_nll
        + weights.mse * l_mse
        + weights.label * l_label
        + weights.reg * l_reg
        + weights.scale * l_scale
        + weights.cal * l_cal
    )
    parts = {
        "total": total,
        "nll": l_nll,
        "mse": l_mse,
        "label": l_label,
        "reg": l_reg,
        "scale": l_scale,
        "cal": l_cal,
    }
    return total, {k: float(v.detach()) for k, v in parts.items()}
