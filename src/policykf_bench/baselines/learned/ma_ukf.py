"""MA-UKF: recurrent context-driven separate mean and covariance sigma-point weights.

Corresponds to Majewski et al., arXiv:2603.04360v1, Eqs. (25)-(34) and Algorithm 1.
Native Python implementation (no MATLAB source). Filtering runs in FP64; network defaults to FP32.
Strictly preserves the paper's single set of propagated sigma points: Q is added only to P_pred
without redrawing measurement sigma points. Positive normalized weights do not satisfy standard UT
moment matching, so linear-model behavior of the learned knobs cannot be dismissed a priori.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from policykf.datagen.model import TrackModel
from policykf_bench.baselines._common import BaselineResult


class MAUKFNet(nn.Module):
    """Paper defaults dh=32, dp=16; GRU applies reset gate before matmul per Eqs. (27)-(30).

    Args:
        nx: state dimension.
        nz: measurement dimension.
        hidden: recurrent context dimension.
        context: policy projection dimension.
    """

    def __init__(
        self,
        nx: int = 5,
        nz: int = 2,
        hidden: int = 32,
        context: int = 16,
    ) -> None:
        super().__init__()
        self.nx, self.nz, self.hidden, self.context = nx, nz, hidden, context
        self.encoder = nn.Sequential(nn.Linear(nz, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.input_gates = nn.Linear(hidden, 3 * hidden)
        self.recurrent_gates = nn.Linear(hidden, 2 * hidden, bias=False)
        self.recurrent_candidate = nn.Linear(hidden, hidden, bias=False)
        self.projection = nn.Sequential(
            nn.Linear(hidden, context), nn.LayerNorm(context), nn.ReLU()
        )
        self.mean_head = nn.Linear(context, 2 * nx + 1)
        self.cov_head = nn.Linear(context, 2 * nx + 1)
        # Paper does not specify decoder architecture; use a minimal linear map (declared in training config).
        self.decoder = nn.Linear(context, nz)

    def config(self) -> dict[str, int]:
        """Return full dimension config needed to reconstruct the network."""
        return dict(nx=self.nx, nz=self.nz, hidden=self.hidden, context=self.context)

    def forward(self, proxy: Tensor, h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Take [B,nz] proxy and [B,hidden] state; return wm, wc, h, and reconstructed proxy."""
        e = self.encoder(proxy.to(self.encoder[0].weight.dtype))
        iu, ir, ih = self.input_gates(e).chunk(3, dim=-1)
        hu, hr = self.recurrent_gates(h).chunk(2, dim=-1)
        u, r = torch.sigmoid(iu + hu), torch.sigmoid(ir + hr)
        candidate = torch.tanh(ih + self.recurrent_candidate(r * h))
        h = (1 - u) * h + u * candidate
        c = self.projection(h)
        # Compute softmax in filtering precision to reduce normalization rounding error.
        wm = self.mean_head(c).to(proxy.dtype).softmax(-1)
        wc = self.cov_head(c).to(proxy.dtype).softmax(-1)
        return wm, wc, h, self.decoder(c).to(proxy.dtype)


@dataclass
class MAUKFState:
    """Previous posterior x/P, mean weights wm, and recurrent state h (batch dimension first)."""

    x: Tensor
    P: Tensor
    wm: Tensor
    h: Tensor


class NominalUTPolicy(MAUKFNet):
    """Fixed standard UT control: alpha=1, beta=2, gamma=3, reusing the paper's single sigma-point set.

    Bypasses softmax and is not a learned policy; has documented differences from standard KF/EKF when Q != 0.
    """

    def forward(self, proxy: Tensor, h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return signed standard UT weights without using proxy or learned network parameters."""
        wm = proxy.new_full((len(proxy), 2 * self.nx + 1), 1 / 6)
        wm[:, 0] = 1 - self.nx / 3
        wc = wm.clone()
        wc[:, 0] += 2
        return wm, wc, h, torch.zeros_like(proxy)


def ma_ukf_init(net: MAUKFNet, x: Tensor, P: Tensor) -> MAUKFState:
    """Initialize state; paper omits W_prev/h0, so uniform weights and zero hidden state are chosen explicitly."""
    batch, nx = x.shape
    return MAUKFState(
        x=x,
        P=P.expand(batch, nx, nx).clone(),
        wm=x.new_full((batch, 2 * nx + 1), 1 / (2 * nx + 1)),
        h=torch.zeros(batch, net.hidden, device=x.device, dtype=next(net.parameters()).dtype),
    )


def sigma_points(x: Tensor, P: Tensor, gamma: float = 3.0) -> Tensor:
    """Eqs. (4)-(6): [B, 2*nx+1, nx] using columns of lower-triangular Cholesky."""
    spread = torch.linalg.cholesky(gamma * P).transpose(-1, -2)
    return torch.cat((x[:, None], x[:, None] + spread, x[:, None] - spread), dim=1)


def ukf_update(
    X: Tensor,
    Z: Tensor,
    z: Tensor,
    wm: Tensor,
    wc: Tensor,
    Q: Tensor,
    R: Tensor,
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Algorithm 1 lines 8-15: differentiable update from the shared propagated points X/Z.

    Args:
        X: [B, 2*nx+1, nx] propagated state sigma points.
        Z: [B, 2*nx+1, nz] propagated measurement sigma points.
        z: [B, nz] current measurement.
        wm, wc: [B, 2*nx+1] separate mean and covariance weights.
        Q, R: shared or batched nominal noise covariances.

    Returns:
        Posterior x, P and diagnostics dict with x_pred/P_pred/z_pred/S/K.
    """
    x_pred = (wm[..., None] * X).sum(1)
    z_pred = (wm[..., None] * Z).sum(1)
    dx, dz = X - x_pred[:, None], Z - z_pred[:, None]
    P_pred = dx.transpose(-1, -2) @ (wc[..., None] * dx) + Q
    S = dz.transpose(-1, -2) @ (wc[..., None] * dz) + R
    Pxz = dx.transpose(-1, -2) @ (wc[..., None] * dz)
    K = torch.linalg.solve(S, Pxz.transpose(-1, -2)).transpose(-1, -2)
    x = x_pred + (K @ (z - z_pred)[..., None]).squeeze(-1)
    P = P_pred - K @ S @ K.transpose(-1, -2)
    P = (
        P + P.transpose(-1, -2)
    ) / 2  # Symmetrize floating-point skew only; no eigenvalue clamping.
    return x, P, dict(x_pred=x_pred, P_pred=P_pred, z_pred=z_pred, S=S, K=K)


def ma_ukf_step(
    state: MAUKFState,
    z: Tensor,
    net: MAUKFNet,
    f: Callable[[Tensor], Tensor],
    h: Callable[[Tensor], Tensor],
    Q: Tensor,
    R: Tensor,
    gamma: float = 3.0,
) -> tuple[MAUKFState, dict[str, Tensor]]:
    """One full recursion step matching Algorithm 1; no clamping, jitter, or fallback."""
    X = f(sigma_points(state.x, state.P, gamma))
    Z = h(X)
    proxy = z - (state.wm[..., None] * Z).sum(1)
    wm, wc, hidden, reconstruction = net(proxy, state.h)
    x, P, diag = ukf_update(X, Z, z, wm, wc, Q, R)
    diag.update(wm=wm, wc=wc, proxy=proxy, reconstruction=reconstruction)
    return MAUKFState(x, P, wm, hidden), diag


def ct_transition(x: Tensor, dt: float = 0.1) -> Tensor:
    """Standard CT model with state [px, vx, py, vy, omega]; uses sinc continuous limit at zero turn rate."""
    px, vx, py, vy, omega = x.unbind(-1)
    angle = omega * dt
    a = dt * torch.sinc(angle / torch.pi)
    b = dt * (angle / 2) * torch.sinc(angle / (2 * torch.pi)).square()
    return torch.stack(
        (
            px + a * vx - b * vy,
            angle.cos() * vx - angle.sin() * vy,
            py + b * vx + a * vy,
            angle.sin() * vx + angle.cos() * vy,
            omega,
        ),
        dim=-1,
    )


def radar_observation(x: Tensor) -> Tensor:
    """Strictly follows Eq. (35) using atan(py/px) without substituting atan2 or wrapping angle residuals."""
    px, py = x[..., 0], x[..., 2]
    return torch.stack((torch.sqrt(px.square() + py.square()), torch.atan(py / px)), -1)


@torch.no_grad()
def ma_ukf_run(
    net: MAUKFNet,
    model: TrackModel,
    z: np.ndarray,
    x0_hat: np.ndarray,
    *,
    P0_filter: np.ndarray | None = None,
    shift: np.ndarray | None = None,
    p_scale: float = 1.0,
    retain_weights: bool = True,
) -> BaselineResult:
    """Linear CV benchmark runner: predict then update without PolicyKF guardrails; returns BaselineResult.

    Args:
        net: loaded nx=4/nz=2 network (runs on its parameter device).
        model: TrackModel with untouched nominal Q/R/P0.
        z: [B,T,nz] measurements.
        x0_hat: [B,nx] initial state estimates.
        P0_filter: optional [B,nx,nx] per-trajectory initial covariance.
        shift: optional [B,2] E8 position offset applied after update at index 99 before recording.
        p_scale: E8 covariance scale applied at the same step.
        retain_weights: whether to store per-step wm/wc in diag (disabled by bench to bound memory).

    Returns:
        BaselineResult (with per-step wm/wc in diag when retain_weights=True).
    """
    if (net.nx, net.nz) != (model.nx, model.nz):
        raise ValueError("MA-UKF network/model dimensions differ")
    device = next(net.parameters()).device
    F, H, Q, R, P0 = (
        torch.as_tensor(a, dtype=torch.float64, device=device)
        for a in (
            model.F,
            model.H,
            model.Q0,
            model.R0,
            model.P0 if P0_filter is None else P0_filter,
        )
    )
    obs = torch.as_tensor(z, dtype=torch.float64, device=device)
    state = ma_ukf_init(net, torch.as_tensor(x0_hat, dtype=torch.float64, device=device), P0)
    xs = np.empty((*obs.shape[:2], model.nx), dtype=np.float64)
    Ps = np.empty((*obs.shape[:2], model.nx, model.nx), dtype=np.float64)
    means, covs = [], []
    for k in range(obs.shape[1]):
        state, diag = ma_ukf_step(state, obs[:, k], net, lambda a: a @ F.T, lambda a: a @ H.T, Q, R)
        if k == 99 and shift is not None:
            state.x = state.x.clone()
            state.x[:, :2] += torch.as_tensor(shift, dtype=obs.dtype, device=device)
            state.P = state.P * p_scale
        xs[:, k] = state.x.cpu().numpy()
        Ps[:, k] = state.P.cpu().numpy()
        if retain_weights:
            means.append(diag["wm"].cpu().numpy())
            covs.append(diag["wc"].cpu().numpy())
    diag = dict(wm=np.stack(means, 1), wc=np.stack(covs, 1)) if retain_weights else {}
    return BaselineResult(xs, Ps, diag)


def load_checkpoint(path: Path) -> MAUKFNet:
    """Load a bench-registered SHA-verified checkpoint and return an eval-mode network on CPU."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("method") != "ma_ukf":
        raise ValueError("checkpoint method must be ma_ukf")
    # Stability controls may save an explicit FP64 network; legacy checkpoints default to FP32.
    dtype_name = payload.get("network_dtype", "float32")
    if dtype_name not in ("float32", "float64"):
        raise ValueError("network_dtype must be float32 or float64")
    policy = payload.get("policy", "learned")
    if policy not in ("learned", "nominal_ut"):
        raise ValueError("policy must be learned or nominal_ut")
    cls = NominalUTPolicy if policy == "nominal_ut" else MAUKFNet
    net = cls(**payload["net_config"]).to(dtype=getattr(torch, dtype_name))
    net.load_state_dict(payload["model_state"], strict=True)
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("nonfinite MA-UKF checkpoint")
    return net.eval()


def run(model: MAUKFNet, batch: dict) -> dict[str, np.ndarray]:
    """Bench interface for MA-UKF; reads only model/z/x0 and optional perturbation fields, never truth."""
    result = ma_ukf_run(
        model,
        batch["model"],
        batch["z"],
        batch["x0"],
        P0_filter=batch.get("P0_filter"),
        shift=batch.get("shift"),
        p_scale=batch.get("p_scale", 1.0),
        retain_weights=False,
    )
    return dict(x=result.x, P=result.P)
