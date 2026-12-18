"""Explicit PolicyKF data structures: recurrent state, run constants, run config, and outputs (KF quantities in FP64, network hidden state in FP32)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from policykf.core.kf_primitives import KFState, MatrixOps
from policykf.datagen.measurement import Measurement


@dataclass(frozen=True)
class State:
    """Recurrent state at the end of step k (carried into step k+1)."""

    x: torch.Tensor                  # [B,nx] posterior x_hat+
    P: torch.Tensor                  # [B,nx,nx] posterior P+ (carried recursively; P_rep is not)
    h: torch.Tensor                  # [B,L*H] concatenated GRU hidden states across layers, FP32
    log_s: torch.Tensor              # [B,2] EMA-filtered [log s_Q, log s_R]
    b: torch.Tensor                  # [B,nz] measurement bias estimate (in raw channel units)
    evidence: torch.Tensor           # [B,4] evidence statistics [m50, m200, rate, c]
    prev_out: torch.Tensor           # [B,8] feedback [log lam_act, log alpha, b/sigma_R, log s]
    z_prev: torch.Tensor | None      # [B,nz] previous measurement; None before step 0

@dataclass(frozen=True)
class Consts:
    """Run constants for a fixed batch; matrices have no batch axis."""

    ops: MatrixOps                   # Torch matrix facade, batch_shape=(B,)
    kf0: KFState                     # KF template (only Pmin/Pmax used)
    F: torch.Tensor
    H: torch.Tensor
    Q0: torch.Tensor
    R0: torch.Tensor
    S_ref: torch.Tensor              # [nz] diag R0
    P_ref: torch.Tensor              # [nx] P_ref_eff or legacy definition (run.make_consts)
    sigma_r: torch.Tensor            # [nz] sqrt(diag R0)
    alpha_block: torch.Tensor        # [nx] state -> alpha block (position 0, velocity 1)
    ev_threshold: float              # chi2_{nz,0.99}
    measurement: Measurement = Measurement.LINEAR

@dataclass(frozen=True)
class RunConfig:
    """influence_cap: inference guardrail c (active 100, eval only); pref_r0_scale: True uses P_ref_eff,
    False uses legacy definition (for training); truncate: TBPTT length (100 in training)."""

    influence_cap: float | None = None
    pref_r0_scale: bool = True
    truncate: int | None = None

@dataclass(frozen=True)
class Out:
    """Outputs (FP64; feat is FP32 network input). step returns single-step [B,...], run stacks to [B,T,...].
    lam/log_lam are effective lam_act (after guardrail); log_lam_net is raw network output."""

    x: torch.Tensor
    P: torch.Tensor
    P_rep: torch.Tensor
    lam: torch.Tensor
    alpha: torch.Tensor
    b: torch.Tensor
    s: torch.Tensor
    log_lam: torch.Tensor
    log_lam_net: torch.Tensor
    log_alpha: torch.Tensor
    log_gamma: torch.Tensor
    status: torch.Tensor
    feat: torch.Tensor
    feedback: torch.Tensor           # [B,8] effective action feedback (preserves raw log s)
    guard_changed: torch.Tensor | None
