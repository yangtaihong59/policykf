"""Batched Adaptive KalmanNet (Ni et al., 2024) for 4-state/2-measurement tracking, for B2 matched-budget comparisons.

Matches the v2 open-source baseline adapter (adapters.AdaptiveWrapper wrapping upstream
mnets/KNet_mnet_allCM.py and hnets/hnet.py, conditioned via adapters2.Conditioned) item for item:
- Nominal coordinate conditioning and four L2-normalized difference features match kalmannet.py
  (in_mult=1, out_mult=1); per upstream allCM, FC5 reads forward evolution diff and FC6 reads
  forward update diff (opposite of KalmanNet).
- Three hand-written LSTMs (Q, Sigma, S) with state (output y, cell c), where Sigma's cell is
  overwritten by FC4; initialized to y_Q = vec(Q_tilde_0), y_Sigma = standardized per-trajectory
  P_tilde_0, y_S = vec(I_2), zero cells.
- Two phases: base trains the main network (unmodulated); hyper freezes the main network while
  the hypernetwork (FC 2->3, GRU 3, FC 3->364) predicts per-layer gain/shift context modulation (CM)
  from noise condition SoW; hypernetwork GRU hidden state resets each step, with positional encoding
  0->shift, 1->gain.
- Causal SoW = q^2/r^2 estimator: prefix-accumulated KF_NE moment formulas on a nominal KF in
  conditioned coordinates (no future data or labels), clamped to [0.01, 10].
Only difference from the legacy adapter: reference trajectory and unconditioning use FP64 (network
and KF_NE remain FP32), matching rkn.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import init

from policykf_bench.baselines.learned.kalmannet import (  # noqa: F401
    NX,
    NZ,
    KCond,
    conditioning,
    features,
    p_feature,
    run_filter,
)

M, N = NX, NZ
HQ = HS_ = M * M  # Q, Sigma hidden dim
HSn = N * N  # S hidden dim
# (name, shape); matches upstream fc_shape / lstm_shape order
FC_SHAPE = {
    "fc1_w": (N * N, M * M),
    "fc1_b": (N * N,),
    "fc2_w1": (N * N + M * M, N * N + M * M),
    "fc2_b1": (N * N + M * M,),
    "fc2_w2": (N * M, N * N + M * M),
    "fc2_b2": (N * M,),
    "fc3_w": (M * M, N * N + N * M),
    "fc3_b": (M * M,),
    "fc4_w": (M * M, 2 * M * M),
    "fc4_b": (M * M,),
    "fc5_w": (M, M),
    "fc5_b": (M,),
    "fc6_w": (M, M),
    "fc6_b": (M,),
    "fc7_w": (2 * N, 2 * N),
    "fc7_b": (2 * N,),
}
LSTM_SHAPE = {
    "lstm_q_w_ih": (4 * HQ, M),
    "lstm_q_b_ih": (4 * HQ,),
    "lstm_q_w_hh": (4 * HQ, HQ),
    "lstm_q_b_hh": (4 * HQ,),
    "lstm_sigma_w_ih": (4 * HQ, HQ + M),
    "lstm_sigma_b_ih": (4 * HQ,),
    "lstm_sigma_w_hh": (4 * HQ, HQ),
    "lstm_sigma_b_hh": (4 * HQ,),
    "lstm_s_w_ih": (4 * HSn, N * N + 2 * N),
    "lstm_s_b_ih": (4 * HSn,),
    "lstm_s_w_hh": (4 * HSn, HSn),
    "lstm_s_b_hh": (4 * HSn,),
}
# Concatenation order and lengths of gain (or shift) vector in upstream cm_shape
CM_ORDER = (
    ("fc1", N * N),
    ("fc2_1", N * N + M * M),
    ("fc2_2", N * M),
    ("fc3", M * M),
    ("fc4", M * M),
    ("fc5", M),
    ("fc6", M),
    ("fc7", 2 * N),
    ("lstm_q_ih", 4 * HQ),
    ("lstm_q_hh", 4 * HQ),
    ("lstm_sigma_ih", 4 * HQ),
    ("lstm_sigma_hh", 4 * HQ),
    ("lstm_s_ih", 4 * HSn),
    ("lstm_s_hh", 4 * HSn),
)
CM_SIZE = sum(n for _, n in CM_ORDER)  # 364 = upstream n_params_cm // 2
HNET_DISCOUNT = 100


class HyperNetwork(nn.Module):
    """Upstream hnets/hnet.py (SoW_len=1, output CM_SIZE, hidden dim int(CM_SIZE/100))."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden_size = int(CM_SIZE / HNET_DISCOUNT)
        self.fc1 = nn.Linear(2, self.hidden_size)
        self.gru = nn.GRU(self.hidden_size, self.hidden_size)
        self.fc2 = nn.Linear(self.hidden_size, CM_SIZE)

    def forward(self, sow: torch.Tensor) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """sow [B] -> {layer: (gain [B,n], shift [B,n])}. Hidden state resets every step (matching batched legacy adapter)."""
        h = sow.new_zeros((1, len(sow), self.hidden_size))
        outs = []
        for pe in (0.0, 1.0):  # Positional encoding: 0 -> shift, 1 -> gain
            x = torch.relu(self.fc1(torch.stack((torch.full_like(sow, pe), sow.log10()), -1)))
            y, h = self.gru(x[None], h)
            outs.append(self.fc2(y[0]))
        shift, gain = outs
        cm, i = {}, 0
        for name, n in CM_ORDER:
            cm[name] = (gain[:, i : i + n], shift[:, i : i + n])
            i += n
        return cm


class AdaptiveNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for k, shp in {**FC_SHAPE, **LSTM_SHAPE}.items():
            self.register_parameter(k, nn.Parameter(torch.empty(shp)))
        # Upstream init: Xavier for LSTM weights, 0 biases; He (relu) for FC weights, 0 biases
        for k in LSTM_SHAPE:
            (init.xavier_uniform_ if "_w_" in k else init.zeros_)(getattr(self, k).data)
        for k in FC_SHAPE:
            p = getattr(self, k).data
            init.kaiming_uniform_(p, nonlinearity="relu") if p.ndim == 2 else p.zero_()
        self.hyper = HyperNetwork()
        self.phase = "base"

    def config(self) -> dict:
        return {"method": "adaptive_kalmannet", "in_mult": 1, "out_mult": 1, "phase": self.phase}

    def base_names(self) -> list[str]:
        return [*FC_SHAPE, *LSTM_SHAPE]

    def enable_hyper(self) -> None:
        """Freeze main network so only the hypernetwork trains (upstream knet_trainable=False, use_context_mod=True)."""
        self.phase = "hyper"
        for k in self.base_names():
            getattr(self, k).requires_grad_(False)

    def trainable(self) -> list[nn.Parameter]:
        if self.phase == "hyper":
            return list(self.hyper.parameters())
        return [getattr(self, k) for k in self.base_names()]

    def _fc(self, x, name, cm, act=True):
        w, b = getattr(self, name + "_w"), getattr(self, name + "_b")
        y = F.linear(x, w, b)
        if cm is not None:
            g, s = cm[name]
            y = y * g + s
        return torch.relu(y) if act else y

    def _lstm(self, x, y, c, name, cm):
        gi = x @ getattr(self, f"lstm_{name}_w_ih").T + getattr(self, f"lstm_{name}_b_ih")
        gh = y @ getattr(self, f"lstm_{name}_w_hh").T + getattr(self, f"lstm_{name}_b_hh")
        if cm is not None:
            gi = gi * cm[f"lstm_{name}_ih"][0] + cm[f"lstm_{name}_ih"][1]
            gh = gh * cm[f"lstm_{name}_hh"][0] + cm[f"lstm_{name}_hh"][1]
        i, f, g, o = (gi + gh).chunk(4, -1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c

    def gain(self, obs_diff, innov, evol, upd, st, cm):
        """Upstream KGain_step (allCM); st = (yQ, cQ, ySig, cSig, yS, cS), returns K [B,4,2] and updated st."""
        yQ, cQ, ySig, cSig, yS, cS = st
        yQ, cQ = self._lstm(self._fc(evol, "fc5", cm), yQ, cQ, "q", cm)
        in_sig = torch.cat((yQ, self._fc(upd, "fc6", cm)), -1)
        ySig, cSig = self._lstm(in_sig, ySig, cSig, "sigma", cm)
        out7 = self._fc(torch.cat((obs_diff, innov), -1), "fc7", cm)
        yS, cS = self._lstm(torch.cat((self._fc(ySig, "fc1", cm), out7), -1), yS, cS, "s", cm)
        h2 = F.linear(torch.cat((ySig, yS), -1), self.fc2_w1, self.fc2_b1)
        if cm is not None:
            h2 = h2 * cm["fc2_1"][0] + cm["fc2_1"][1]
        out2 = F.linear(torch.relu(h2), self.fc2_w2, self.fc2_b2)
        if cm is not None:
            out2 = out2 * cm["fc2_2"][0] + cm["fc2_2"][1]
        out3 = self._fc(torch.cat((yS, out2), -1), "fc3", cm)
        cSig = self._fc(torch.cat((ySig, out3), -1), "fc4", cm)
        return out2.view(-1, M, N), (yQ, cQ, ySig, cSig, yS, cS)


@dataclass
class State:
    post: torch.Tensor
    post_prev: torch.Tensor
    prior_prev: torch.Tensor
    y_prev: torch.Tensor
    yQ: torch.Tensor
    cQ: torch.Tensor
    ySig: torch.Tensor
    cSig: torch.Tensor
    yS: torch.Tensor
    cS: torch.Tensor
    kx: torch.Tensor  # KF_NE nominal KF posterior (conditioned coordinates, FP32, no grad)
    kP: torch.Tensor
    qsum: torch.Tensor
    rsum: torch.Tensor
    ref: torch.Tensor


def init_state(net: AdaptiveNet, c: KCond, x0: torch.Tensor, P0: torch.Tensor) -> State:
    B, dev = x0.shape[0], x0.device
    zero = torch.zeros(B, M, device=dev)
    pf = p_feature(c, P0)
    p = (P0.to(torch.float64) / c.d[None, :, None] / c.d[None, None, :]).float()
    return State(
        post=zero,
        post_prev=zero,
        prior_prev=zero,
        y_prev=torch.zeros(B, N, device=dev),
        yQ=c.Qc.reshape(1, -1).expand(B, -1).contiguous(),
        cQ=torch.zeros(B, HQ, device=dev),
        ySig=pf,
        cSig=torch.zeros(B, HQ, device=dev),
        yS=torch.eye(N, device=dev).reshape(1, -1).expand(B, -1).contiguous(),
        cS=torch.zeros(B, HSn, device=dev),
        kx=zero,
        kP=p,
        qsum=torch.zeros(B, device=dev),
        rsum=torch.zeros(B, device=dev),
        ref=x0.to(torch.float64).clone(),
    )


@torch.no_grad()
def condition(c: KCond, s: State, zn: torch.Tensor):
    """Causal prefix of upstream KF_NE moment formulas: R_hat = mean(rr' + H P^- H'), Q_hat = mean(K nu nu' K'),
    projected in Frobenius norm onto q^2 and r^2."""
    Fc, Hc, Q0, R0 = c.Fc, c.Hc, c.Qc, c.Rc
    xp = s.kx @ Fc.T
    P = Fc @ s.kP @ Fc.T + Q0
    v = zn - xp @ Hc.T
    S = Hc @ P @ Hc.T + R0
    K = torch.linalg.solve(S, (P @ Hc.T).transpose(-1, -2)).transpose(-1, -2)
    corr = (K @ v[..., None])[..., 0]
    kx = xp + corr
    A = torch.eye(M, device=zn.device) - K @ Hc
    kP = A @ P @ A.transpose(-1, -2) + K @ R0 @ K.transpose(-1, -2)
    res = zn - kx @ Hc.T
    R = res[..., None] * res[..., None, :] + Hc @ P @ Hc.T
    Q = corr[..., None] * corr[..., None, :]
    qbase = Q0 / Q0[3, 3]
    qsum = s.qsum + (Q * qbase).sum((-1, -2)) / qbase.square().sum()
    rsum = s.rsum + R.diagonal(dim1=-2, dim2=-1).sum(-1) / 2
    sow = (qsum / rsum.clamp_min(1e-12)).clamp(0.01, 10.0)
    return sow, kx, kP, qsum, rsum


def step(
    net: AdaptiveNet, c: KCond, s: State, z: torch.Tensor, with_cov: bool = True
) -> tuple[State, torch.Tensor]:
    ref = s.ref @ c.F.T
    zn = ((z.to(torch.float64) - ref @ c.H.T) @ c.W.T).float()
    kx, kP, qsum, rsum, cm = s.kx, s.kP, s.qsum, s.rsum, None
    if net.phase == "hyper":
        sow, kx, kP, qsum, rsum = condition(c, s, zn)
        cm = net.hyper(sow)
    x_prior = s.post @ c.Fc.T
    m1y = x_prior @ c.Hc.T
    f = features(zn, s.y_prev, m1y, s.post, s.post_prev, s.prior_prev)
    K, (yQ, cQ, ySig, cSig, yS, cS) = net.gain(*f, (s.yQ, s.cQ, s.ySig, s.cSig, s.yS, s.cS), cm)
    post = x_prior + (K @ (zn - m1y)[..., None])[..., 0]
    new = State(
        post=post,
        post_prev=s.post,
        prior_prev=x_prior,
        y_prev=zn,
        yQ=yQ,
        cQ=cQ,
        ySig=ySig,
        cSig=cSig,
        yS=yS,
        cS=cS,
        kx=kx,
        kP=kP,
        qsum=qsum,
        rsum=rsum,
        ref=ref,
    )
    return new, post.to(torch.float64) * c.d + ref


def detach(s: State) -> State:
    return State(**{k: v.detach() for k, v in vars(s).items()})


def load_checkpoint(path: Path) -> AdaptiveNet:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    net = AdaptiveNet()
    if "kn_config" in payload:  # This repo's trainer
        if payload["kn_config"]["phase"] == "hyper":
            net.enable_hyper()
        net.load_state_dict(payload["state_dict"])
    else:  # Published v2 baseline checkpoint format
        if payload.get("method") != "adaptive":
            raise ValueError("Not an Adaptive KalmanNet checkpoint")
        sd = {
            k.removeprefix("inner.net."): v
            for k, v in payload["state_dict"].items()
            if k.startswith("inner.net.")
        }
        sd.update(
            {
                k.removeprefix("inner."): v
                for k, v in payload["state_dict"].items()
                if k.startswith("inner.hyper.")
            }
        )
        sd.update(payload.get("frozen_base", {}))
        if payload["phase"] == "hyper":
            net.enable_hyper()
        missing = net.load_state_dict(sd, strict=False)
        if missing.unexpected_keys or (payload["phase"] == "hyper" and missing.missing_keys):
            raise ValueError(f"Legacy checkpoint key mismatch: {missing}")
    return net.eval()


@torch.no_grad()
def run(model: AdaptiveNet, batch: dict) -> dict[str, np.ndarray]:
    from policykf_bench.baselines.learned import adaptive_kalmannet

    return run_filter(adaptive_kalmannet, model, batch)
