"""Batched Recursive KalmanNet (Mortada et al., 2025) for 4-state/2-measurement tracking, for B2 matched-budget comparisons.

Matches the v2 open-source baseline adapter item for item:
- Nominal coordinate conditioning: derives state scales d = sqrt(diag P^+_inf) and innovation
  whitening W from the scenario's nominal DARE (F/H/Q0/R0); filters in x_tilde = D^{-1}(x - x_ref),
  z_tilde = W(z - H x_ref), where x_ref extrapolates x0_hat under F.
- Two upstream GRUNetworks (FC1 x10 -> GRU(hidden = 10*out) -> FC2 x20 -> linear output) with linear
  weights scaled by 0.1.
- Gain K = rnn_K(f), x_tilde^+ = F_tilde x_tilde + K(z_tilde - H_tilde F_tilde x_tilde); covariance
  P = (I - K H_tilde) F_tilde P F_tilde^T (I - K H_tilde)^T + L L^T where L comes from rnn_cov.
- Features f = [innovation, obs diff, vec(H_tilde), previous correction]; upstream uses elementwise
  square (feature="square"). B2 variant feature="asinh" applies asinh to the same four groups
  (sign-preserving logarithmic compression, same family as PolicyKF's whitened innovation transform).

Only difference from the legacy adapter: reference trajectory and unconditioning use FP64 (network
remains FP32), avoiding FP32 extrapolation drift on long horizons. The covariance branch receives
no state-MSE supervision (matching legacy protocol) and is evaluated under no_grad during training.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_discrete_are
from torch import nn

FEATURES = ("square", "asinh")
NX, NZ = 4, 2
N_FEAT = 2 * NZ + NX * NZ + NX


class GRUNetwork(nn.Module):
    """Upstream Algo/RecursiveKalmanNet.py::GRUNetwork (default single-layer FC1/GRU/FC2); identical parameter names."""

    def __init__(self, out: int, weight_factor: float = 0.1) -> None:
        super().__init__()
        self.hidden_size = out * 10
        self.fc1 = nn.Sequential(nn.Linear(N_FEAT, N_FEAT * 10), nn.ReLU())
        self.gru = nn.GRU(N_FEAT * 10, self.hidden_size, 1)
        self.fc2 = nn.Sequential(nn.Linear(self.hidden_size, self.hidden_size * 20), nn.ReLU())
        self.output_layer = nn.Linear(self.hidden_size * 20, out)
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    m.weight.mul_(weight_factor)
                    m.bias.mul_(weight_factor)

    def forward(self, f: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y, h = self.gru(self.fc1(f)[None], h)
        return self.output_layer(self.fc2(y[0])), h


class RKNNet(nn.Module):
    def __init__(self, feature: str = "square") -> None:
        super().__init__()
        if feature not in FEATURES:
            raise ValueError(f"feature must be one of {FEATURES}")
        self.feature = feature
        self.rnn_K = GRUNetwork(NX * NZ)
        self.rnn_cov = GRUNetwork(NX * (NX + 1) // 2)

    def config(self) -> dict:
        return {"method": "recursive_kalmannet", "feature": self.feature}


@dataclass
class Cond:
    """Nominal coordinate conditioning (both FP64 and FP32 copies)."""
    F: torch.Tensor        # Physical F (FP64)
    H: torch.Tensor
    d: torch.Tensor        # [4] state scales (FP64)
    W: torch.Tensor        # [2,2] innovation whitening (FP64)
    Fc: torch.Tensor       # Conditioned F_tilde (FP32)
    Hc: torch.Tensor


def conditioning(model, device) -> Cond:
    F, H, Q0, R0 = (np.asarray(getattr(model, k), dtype=np.float64) for k in ("F", "H", "Q0", "R0"))
    pp = solve_discrete_are(F.T, H.T, Q0, R0)
    S = H @ pp @ H.T + R0
    K = np.linalg.solve(S, H @ pp).T
    po = (np.eye(F.shape[0]) - K @ H) @ pp
    d = np.sqrt(np.diag(po))
    W = np.linalg.solve(np.linalg.cholesky(S), np.eye(H.shape[0]))
    D, Di = np.diag(d), np.diag(1.0 / d)
    t64 = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)  # noqa: E731
    return Cond(F=t64(F), H=t64(H), d=t64(d), W=t64(W),
                Fc=t64(Di @ F @ D).float(), Hc=t64(W @ H @ D).float())


@dataclass
class State:
    x: torch.Tensor        # [B,4] posterior in conditioned coordinates (FP32)
    P: torch.Tensor        # [B,4,4]
    x_prior_prev: torch.Tensor
    z_prev: torch.Tensor
    hK: torch.Tensor
    hC: torch.Tensor
    ref: torch.Tensor      # [B,4] physical reference trajectory (FP64)


def init_state(net: RKNNet, c: Cond, x0: torch.Tensor, P0: torch.Tensor | None) -> State:
    B, dev = x0.shape[0], x0.device
    if P0 is None:
        raise ValueError("RKN requires initial covariance P0")
    P = (P0.to(torch.float64) / c.d[None, :, None] / c.d[None, None, :]).float()
    zero = torch.zeros(B, NX, dtype=torch.float32, device=dev)
    return State(x=zero, P=P, x_prior_prev=zero, z_prev=torch.zeros(B, NZ, device=dev),
                 hK=torch.zeros(1, B, net.rnn_K.hidden_size, device=dev),
                 hC=torch.zeros(1, B, net.rnn_cov.hidden_size, device=dev),
                 ref=x0.to(torch.float64).clone())


def step(net: RKNNet, c: Cond, s: State, z: torch.Tensor, with_cov: bool = True
         ) -> tuple[State, torch.Tensor]:
    """Single step: returns updated state and physical-coordinate posterior x_hat^+ [B,4] (FP64)."""
    ref = s.ref @ c.F.T
    zn = ((z.to(torch.float64) - ref @ c.H.T) @ c.W.T).float()
    x_prior = s.x @ c.Fc.T
    y = zn - x_prior @ c.Hc.T
    raw = torch.cat((y, zn - s.z_prev, c.Hc.reshape(1, -1).expand(len(z), -1),
                     s.x - s.x_prior_prev), dim=-1)
    f = raw.square() if net.feature == "square" else torch.asinh(raw)
    k, hK = net.rnn_K(f, s.hK)
    K = k.view(-1, NX, NZ)
    x = x_prior + (K @ y[..., None])[..., 0]
    P, hC = s.P, s.hC
    if with_cov:
        cvec, hC = net.rnn_cov(f, s.hC)
        IKH = torch.eye(NX, device=z.device) - K @ c.Hc
        A = IKH @ c.Fc @ s.P @ c.Fc.T @ IKH.transpose(1, 2)
        tri = torch.tril_indices(NX, NX, device=z.device)
        L = torch.zeros(len(z), NX, NX, device=z.device, dtype=cvec.dtype)
        L[:, tri[0], tri[1]] = cvec
        P = A + L @ L.transpose(1, 2)
    new = State(x=x, P=P, x_prior_prev=x_prior, z_prev=zn, hK=hK, hC=hC, ref=ref)
    return new, x.to(torch.float64) * c.d + ref


def detach(s: State) -> State:
    return State(**{k: v.detach() for k, v in vars(s).items()})


def physical_cov(c: Cond, P: torch.Tensor) -> torch.Tensor:
    return P.to(torch.float64) * c.d[:, None] * c.d[None, :]


def load_checkpoint(path: Path) -> RKNNet:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if "rkn_config" in payload:                      # This repo's trainer
        net = RKNNet(payload["rkn_config"]["feature"])
        net.load_state_dict(payload["state_dict"])
    else:                                            # Legacy v2 open-source comparison checkpoint
        if payload.get("method") != "recursive":
            raise ValueError("Not a Recursive KalmanNet checkpoint")
        net = RKNNet("square")
        sd = payload["state_dict"]
        net.load_state_dict({k.removeprefix("inner.net."): v for k, v in sd.items()})
    return net.eval()


@torch.no_grad()
def run(model: RKNNet, batch: dict) -> dict[str, np.ndarray]:
    """Bench interface: batch has model/z/x0 and optional P0_filter, shift (position push at index 99), and p_scale."""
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
    s = init_state(model, c, x0, P0)
    xs, Ps = [], []
    for k in range(z.shape[1]):
        s, x = step(model, c, s, z[:, k])
        if shift is not None and k == 99:
            dpos = torch.as_tensor(np.asarray(shift), dtype=torch.float64)
            dx = torch.cat((dpos, torch.zeros_like(dpos)), -1) / c.d
            s.x = (s.x.to(torch.float64) + dx).float()
            s.P = s.P * float(batch.get("p_scale", 1.0))
            x = s.x.to(torch.float64) * c.d + s.ref
        xs.append(x)
        Ps.append(physical_cov(c, s.P))
    return {"x": torch.stack(xs, 1).numpy(), "P": torch.stack(Ps, 1).numpy()}
