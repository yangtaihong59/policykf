"""Batched KalmanNet (Revach et al., 2022) for 4-state/2-measurement tracking, for B2 matched-budget comparisons.

Matches the v2 open-source baseline adapter (adapters2.Conditioned wrapping upstream
KNet/KalmanNet_nn.py with in_mult=5, out_mult=40) item for item:
- Nominal coordinate conditioning matches rkn.conditioning: x_tilde = D^{-1}(x - x_ref),
  z_tilde = W(z - H x_ref), where x_ref extrapolates x0_hat under F.
- Author input features: observation diff z_tilde_k - z_tilde_{k-1}, innovation
  z_tilde_k - H_tilde F_tilde x_tilde_{k-1}, forward evolution diff x_tilde_{k-1} - x_tilde_{k-2},
  and forward update diff x_tilde_{k-1} - x_tilde^-_{k-1}, each per-sample L2-normalized (eps=1e-12).
- Three GRUs (Q, Sigma, S) and FC1-FC7 (upstream parameter names), with GRU_Sigma hidden state
  overwritten by FC4.
- Hidden-state initialization: h_Q = vec(Q_tilde_0), h_S = vec(I_2), h_Sigma = per-trajectory P_tilde_0
  standardized by nominal P_tilde_0 diagonal stds (v2 adapter).
- Network outputs gain K, x_tilde^+ = F_tilde x_tilde + K(z_tilde - H_tilde F_tilde x_tilde); no covariance propagation.
Only difference from the legacy adapter: reference trajectory and unconditioning use FP64 (network
remains FP32), matching rkn.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from policykf.baselines.learned import rkn

NX, NZ = 4, 2
IN_MULT, OUT_MULT = 5, 40


@dataclass
class KCond(rkn.Cond):
    """rkn.Cond extended with conditioned nominal Q_tilde_0, R_tilde_0, P_tilde_0 (FP32) for hidden init and Adaptive KF_NE."""
    Qc: torch.Tensor = None
    Rc: torch.Tensor = None
    P0c: torch.Tensor = None


def conditioning(model, device) -> KCond:
    c = rkn.conditioning(model, device)
    Di, W = torch.diag(1.0 / c.d), c.W
    t64 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=device)  # noqa: E731
    return KCond(**vars(c), Qc=(Di @ t64(model.Q0) @ Di).float(),
                 Rc=(W @ t64(model.R0) @ W.T).float(),
                 P0c=(Di @ t64(model.P0) @ Di).float())


def p_feature(c: KCond, P0: torch.Tensor) -> torch.Tensor:
    """Map per-trajectory P0 to conditioned coords, standardize by nominal P_tilde_0 diagonal stds, flatten to [B, 16]."""
    p = (P0.to(torch.float64) / c.d[None, :, None] / c.d[None, None, :]).float()
    ps = c.P0c.diagonal().sqrt()
    return (p / ps[None, :, None] / ps[None, None, :]).reshape(len(P0), NX * NX)


def features(zn, y_prev, m1y, post, post_prev, prior_prev):
    """Four difference features from upstream step_KGain_est, L2-normalized per sample."""
    n = lambda v: F.normalize(v, p=2, dim=1, eps=1e-12)  # noqa: E731
    return n(zn - y_prev), n(zn - m1y), n(post - post_prev), n(post - prior_prev)


class KNetNet(nn.Module):
    """Upstream KalmanNetNN.InitKGainNet (m=4, n=2, in_mult=5, out_mult=40); identical module names and order."""

    def __init__(self) -> None:
        super().__init__()
        m, n = NX, NZ
        self.GRU_Q = nn.GRU(m * IN_MULT, m * m)
        self.GRU_Sigma = nn.GRU(m * m + m * IN_MULT, m * m)
        self.GRU_S = nn.GRU(n * n + 2 * n * IN_MULT, n * n)
        self.FC1 = nn.Sequential(nn.Linear(m * m, n * n), nn.ReLU())
        d2 = n * n + m * m
        self.FC2 = nn.Sequential(nn.Linear(d2, d2 * OUT_MULT), nn.ReLU(),
                                 nn.Linear(d2 * OUT_MULT, n * m))
        self.FC3 = nn.Sequential(nn.Linear(n * n + n * m, m * m), nn.ReLU())
        self.FC4 = nn.Sequential(nn.Linear(2 * m * m, m * m), nn.ReLU())
        self.FC5 = nn.Sequential(nn.Linear(m, m * IN_MULT), nn.ReLU())
        self.FC6 = nn.Sequential(nn.Linear(m, m * IN_MULT), nn.ReLU())
        self.FC7 = nn.Sequential(nn.Linear(2 * n, 2 * n * IN_MULT), nn.ReLU())

    def config(self) -> dict:
        return {"method": "kalmannet", "in_mult": IN_MULT, "out_mult": OUT_MULT}

    def gain(self, obs_diff, innov, evol, upd, hQ, hSigma, hS):
        """Upstream KGain_step; returns K [B,4,2] and updated hidden states."""
        out_Q, hQ = self.GRU_Q(self.FC5(upd)[None], hQ)
        out_Sigma, _ = self.GRU_Sigma(torch.cat((out_Q, self.FC6(evol)[None]), 2), hSigma)
        out_FC7 = self.FC7(torch.cat((obs_diff, innov), 1))[None]
        out_S, hS = self.GRU_S(torch.cat((self.FC1(out_Sigma), out_FC7), 2), hS)
        out_FC2 = self.FC2(torch.cat((out_Sigma, out_S), 2))
        out_FC3 = self.FC3(torch.cat((out_S, out_FC2), 2))
        hSigma = self.FC4(torch.cat((out_Sigma, out_FC3), 2))
        return out_FC2[0].view(-1, NX, NZ), hQ, hSigma, hS


@dataclass
class State:
    post: torch.Tensor        # [B,4] posterior in conditioned coordinates (FP32)
    post_prev: torch.Tensor
    prior_prev: torch.Tensor
    y_prev: torch.Tensor      # [B,2] previous conditioned measurement
    hQ: torch.Tensor
    hSigma: torch.Tensor
    hS: torch.Tensor
    ref: torch.Tensor         # [B,4] physical reference trajectory (FP64)


def init_state(net: KNetNet, c: KCond, x0: torch.Tensor, P0: torch.Tensor) -> State:
    B, dev = x0.shape[0], x0.device
    zero = torch.zeros(B, NX, device=dev)
    return State(post=zero, post_prev=zero, prior_prev=zero, y_prev=torch.zeros(B, NZ, device=dev),
                 hQ=c.Qc.reshape(1, 1, -1).expand(1, B, -1).contiguous(),
                 hSigma=p_feature(c, P0)[None],
                 hS=torch.eye(NZ, device=dev).reshape(1, 1, -1).expand(1, B, -1).contiguous(),
                 ref=x0.to(torch.float64).clone())


def step(net: KNetNet, c: KCond, s: State, z: torch.Tensor, with_cov: bool = True
         ) -> tuple[State, torch.Tensor]:
    """Single step: returns updated state and physical-coordinate posterior x_hat^+ [B,4] (FP64). with_cov matches rkn.step signature."""
    ref = s.ref @ c.F.T
    zn = ((z.to(torch.float64) - ref @ c.H.T) @ c.W.T).float()
    x_prior = s.post @ c.Fc.T
    innov_raw = zn - x_prior @ c.Hc.T
    f = features(zn, s.y_prev, x_prior @ c.Hc.T, s.post, s.post_prev, s.prior_prev)
    K, hQ, hSigma, hS = net.gain(*f, s.hQ, s.hSigma, s.hS)
    post = x_prior + (K @ innov_raw[..., None])[..., 0]
    new = State(post=post, post_prev=s.post, prior_prev=x_prior, y_prev=zn, hQ=hQ, hSigma=hSigma,
                hS=hS, ref=ref)
    return new, post.to(torch.float64) * c.d + ref


def detach(s):
    return type(s)(**{k: v.detach() for k, v in vars(s).items()})


def load_checkpoint(path: Path) -> KNetNet:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    net = KNetNet()
    if "kn_config" in payload:                       # This repo's trainer
        net.load_state_dict(payload["state_dict"])
    else:                                            # Legacy v2 open-source comparison checkpoint
        if payload.get("method") != "kalmannet":
            raise ValueError("Not a KalmanNet checkpoint")
        sd = payload["state_dict"]
        net.load_state_dict({k.removeprefix("inner.net."): v for k, v in sd.items()})
    return net.eval()


def run_filter(module, model, batch: dict) -> dict[str, np.ndarray]:
    """Bench interface (shared by KalmanNet and Adaptive): optional P0_filter and shift (position push at index 99).

    Neither method produces a physical covariance: P is filled with identity placeholders (only to
    satisfy shard schema and finiteness checks; not used for NEES). Push covariance scaling is not
    expressible, so only the state shift is applied (matching the legacy protocol).
    """
    c = conditioning(batch["model"], "cpu")
    z = torch.as_tensor(np.asarray(batch["z"]), dtype=torch.float64)
    x0 = torch.as_tensor(np.asarray(batch["x0"]), dtype=torch.float64)
    if x0.ndim == 1:
        x0 = x0.expand(z.shape[0], -1).clone()
    P0 = batch.get("P0_filter")
    P0 = torch.as_tensor(np.asarray(batch["model"].P0 if P0 is None else P0), dtype=torch.float64)
    if P0.ndim == 2:
        P0 = P0.expand(z.shape[0], -1, -1)
    shift = batch.get("shift")
    s = module.init_state(model, c, x0, P0)
    xs = []
    for k in range(z.shape[1]):
        s, x = module.step(model, c, s, z[:, k])
        if shift is not None and k == 99:
            dpos = torch.as_tensor(np.asarray(shift), dtype=torch.float64)
            dx = torch.cat((dpos, torch.zeros_like(dpos)), -1) / c.d
            s.post = (s.post.to(torch.float64) + dx).float()
            x = s.post.to(torch.float64) * c.d + s.ref
        xs.append(x)
    x = torch.stack(xs, 1).numpy()
    return {"x": x, "P": np.broadcast_to(np.eye(NX), (*x.shape[:2], NX, NX))}


@torch.no_grad()
def run(model: KNetNet, batch: dict) -> dict[str, np.ndarray]:
    from policykf.baselines.learned import kalmannet
    return run_filter(kalmannet, model, batch)
