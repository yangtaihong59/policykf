"""PolicyKF network (FP32): L-layer GRU (pre-LN residuals between layers + output LN when L >= 2),
four action heads (lam / alpha / db_tilde / s_tilde), and calibration head gamma.

    y^(1) = GRU_1(phi_k, h_1^-); for l >= 2: y^(l) = y^(l-1) + GRU_l(LN_l(y^(l-1)), h_l^-)
    y = LN_out(y^(L)) (y = y^(1) if L = 1); a_. = W_. y + bias_. (four heads zero-initialized)
    log lam = log(1e-3) * u(a_lam), log alpha = log(alpha_max) * u(a_alpha),
    db_tilde = tanh(a_b), log s_tilde = 3 tanh(a_s)
    log gamma = 3 tanh(W_c2 SiLU(W_c1 [sg y, sg phi_k]))  # detached input; trained solely by L_cal
    u(a) = (1 - exp(-a)) * sigm(a - 5), sigm = sigmoid:
        u(0) = 0 exactly and u'(0) != 0 => bit-identical to nominal KF at zero init with nonzero gradient

Parameter names and module creation order match published checkpoints so state_dicts load strictly
and random initialization is bit-identical under the same seed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

NZ, N_ALPHA, D_FEAT = 2, 2, 23
LAM_MIN, ALPHA_MAX, SHIFT_C = 1e-3, 1e3, 5.0


def shifted_unit(a: torch.Tensor, c: float = SHIFT_C) -> torch.Tensor:
    """u(a) = (1 - exp(-a)) * sigm(a - c), where sigm = torch.sigmoid."""
    a = torch.clamp(a, -30.0, 30.0)
    return -torch.expm1(-a) * torch.sigmoid(a - c)


@dataclass(frozen=True)
class NetOut:
    log_lam: torch.Tensor  # [B,nz]
    log_alpha: torch.Tensor  # [B,2] position block, velocity block
    db_tilde: torch.Tensor  # [B,nz] normalized bias increment db / sigma_R (paper: Delta b_tilde)
    log_s: torch.Tensor  # [B,2] unsmoothed [log s_tilde_Q, log s_tilde_R] (EMA_20 in step.py)
    log_gamma: torch.Tensor  # [B,2] reported covariance calibration


class PolicyKFNet(nn.Module):
    """PolicyKF GRU controller network.

    Args: hidden H, layers L, cal_hidden; bias_clip (|b| <= bias_clip * sigma_R);
    feature_p_ref_diag (feature P reference); loss_mse_reference (L_mse denominator for training);
    actuator_mask (single-knob retraining: lam_only / s_only, off by default; gamma stays trainable).
    """

    def __init__(
        self,
        hidden: int,
        layers: int = 2,
        cal_hidden: int = 32,
        bias_clip: float = 50.0,
        feature_p_ref_diag: tuple[float, ...] = (1e4, 1e4, 100.0, 100.0),
        loss_mse_reference: float = 100.0,
        actuator_mask: str | None = None,
        radar: bool = False,
        lorenz: bool = False,
        lorenz_dim: int = 100,
        alpha_max: float = ALPHA_MAX,
        leaky_bias: bool = False,
    ) -> None:
        super().__init__()
        self.leaky_bias = bool(leaky_bias)
        self.alpha_max = float(alpha_max)
        self.hidden, self.layers, self.cal_hidden = int(hidden), int(layers), int(cal_hidden)
        self.bias_clip, self.loss_mse_reference = float(bias_clip), float(loss_mse_reference)
        self.feature_p_ref_diag = tuple(float(v) for v in feature_p_ref_diag)
        if actuator_mask not in (None, "lam_only", "s_only"):
            raise ValueError("actuator_mask must be one of None, 'lam_only', or 's_only'")
        self.actuator_mask = actuator_mask
        self.r_train: float | None = None  # nominal training R from checkpoint (for P_ref_eff)
        H = self.hidden
        self.radar = radar
        nz, blocks, width = (3, 3, 32) if radar else (NZ, N_ALPHA, D_FEAT)
        self.lorenz = lorenz
        if lorenz:
            if radar:
                raise ValueError("Lorenz requires full-state observations")
            if lorenz_dim not in (40, 100):
                raise ValueError("unsupported Lorenz dimension")
            nz, blocks, width = lorenz_dim, 1, 6 * lorenz_dim + 8
        self.gru = nn.GRUCell(width, H)
        if self.layers > 1:
            self.gru_stack = nn.ModuleList([nn.GRUCell(H, H) for _ in range(self.layers - 1)])
            self.gru_stack_ln = nn.ModuleList([nn.LayerNorm(H) for _ in range(self.layers - 1)])
            self.gru_out_ln = nn.LayerNorm(H)
        self.head_lam, self.head_alpha = nn.Linear(H, nz), nn.Linear(H, blocks)
        self.head_db, self.head_s = nn.Linear(H, nz), nn.Linear(H, 2)
        self.cal_mlp = nn.Sequential(nn.Linear(H + width, self.cal_hidden), nn.SiLU())
        self.head_cal = nn.Linear(self.cal_hidden, blocks)
        with (
            torch.no_grad()
        ):  # zero last layer of all 5 heads => lam = alpha = s = gamma = 1, db = 0
            for head in (self.head_lam, self.head_alpha, self.head_db, self.head_s, self.head_cal):
                head.weight.zero_()
                head.bias.zero_()

    def init_hidden(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(batch, self.layers * self.hidden, dtype=torch.float32, device=device)

    def forward(self, feat: torch.Tensor, h: torch.Tensor) -> tuple[NetOut, torch.Tensor]:
        h_old = h.split(self.hidden, dim=-1)
        hs = [self.gru(feat, h_old[0])]
        y = hs[0]
        if self.layers > 1:
            for i, cell in enumerate(self.gru_stack):
                hs.append(cell(self.gru_stack_ln[i](y), h_old[i + 1]))
                y = y + hs[-1]
            y = self.gru_out_ln(y)
        # 4 head pre-activations -> calibration head -> output transforms
        # (fixed order ensures deterministic backward gradient accumulation on y).
        a_lam, a_alpha, a_db, a_s = (
            self.head_lam(y),
            self.head_alpha(y),
            self.head_db(y),
            self.head_s(y),
        )
        a_cal = self.head_cal(self.cal_mlp(torch.cat((y.detach(), feat.detach()), dim=-1)))
        log_gamma = 3.0 * torch.tanh(a_cal)
        out = NetOut(
            log_lam=math.log(LAM_MIN) * shifted_unit(a_lam),
            log_alpha=math.log(self.alpha_max) * shifted_unit(a_alpha),
            db_tilde=torch.tanh(a_db),
            log_s=3.0 * torch.tanh(a_s),
            log_gamma=log_gamma,
        )
        return out, (hs[0] if self.layers == 1 else torch.cat(hs, dim=-1))

    def config(self) -> dict:
        """Return net_config dict for checkpoint serialization."""
        cfg = {
            **_FIXED,
            "hidden": self.hidden,
            "cal_hidden": self.cal_hidden,
            "alpha_max": self.alpha_max,
            "feature_p_ref_diag": list(self.feature_p_ref_diag),
            "loss_mse_reference": self.loss_mse_reference,
            "bias_clip": self.bias_clip,
        }
        if self.lorenz:
            cfg.update(
                lorenz=True, nz=self.head_lam.out_features, n_alpha=1, d_feat=self.gru.input_size
            )
            if self.leaky_bias:
                cfg["leaky_bias"] = True
        if self.radar:
            cfg.update(radar=True, nz=3, n_alpha=3, d_feat=32)
        if self.layers != 1:
            cfg.update(gru_layers=self.layers, gru_residual_ln=True)
        if self.actuator_mask is not None:
            cfg["actuator_mask"] = self.actuator_mask
        return cfg


# Fixed fields of the checkpoint net_config schema.
_FIXED = {
    "d_feat": D_FEAT,
    "nz": NZ,
    "n_alpha": N_ALPHA,
    "lam_min": LAM_MIN,
    "shift_c": SHIFT_C,
    "heads": ["lam", "alpha", "db", "s", "cal"],
    "evidence": True,
    "alpha_floor_one": True,
    "dz_mode": "compensated",
}


def net_from_config(net_config: dict) -> PolicyKFNet:
    """Convert net_config to PolicyKFNet; raise if fixed fields mismatch or unknown keys exist."""
    cfg = dict(net_config)
    fixed = dict(_FIXED, nz=3, n_alpha=3, d_feat=32) if cfg.get("radar") else _FIXED
    if cfg.get("lorenz"):
        nz = cfg["lorenz_dim"] = cfg.get("nz")
        fixed = dict(_FIXED, nz=nz, n_alpha=1, d_feat=6 * nz + 8)
    for key, value in fixed.items():
        if cfg.pop(key, None) != value:
            raise ValueError(f"net_config.{key} does not match expected value {value!r}")
    layers = int(cfg.pop("gru_layers", 1))
    if bool(cfg.pop("gru_residual_ln", False)) != (layers > 1):
        raise ValueError("PolicyKFNet requires gru_residual_ln=True when L >= 2")
    return PolicyKFNet(layers=layers, **cfg)  # unknown keys raise TypeError in constructor
