"""Full PolicyKF rollout: constants and initialization -> per-step core.step -> stacked Out [B,T,...].

- TBPTT: when cfg.truncate = 100, detach all recurrent state tensors before steps k > 0 with k % 100 == 0.
- Perturbation push: add offset to x_hat+ position and scale P+, leaving other state untouched.
  TrainPush (training) is applied AFTER recording step k via P+ * (1 + mask * (scale - 1));
  EvalPush (perturbation recovery) is applied BEFORE recording step k via P+ * p_scale.
  Both match historical behavior bit-for-bit.
- P_ref: cfg.pref_r0_scale=True uses P_ref_eff = P_ref * r_scen / r_train; False uses legacy P_ref.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np
import torch

from policykf.core.features import evidence_init, evidence_threshold
from policykf.core.kf_primitives import kfcreate, matrix_ops
from policykf.core.state import Consts, Out, RunConfig, State
from policykf.core.step import report_cov, step
from policykf.datagen.measurement import Measurement


@dataclass(frozen=True)
class TrainPush:
    mask: torch.Tensor     # [B,T] 1 at push step
    offset: torch.Tensor   # [B,nx] position components only
    scale: torch.Tensor    # [B]

@dataclass(frozen=True)
class EvalPush:
    k: int
    shift: torch.Tensor    # [B,2] position shift
    p_scale: float = 1.0

def train_push(push_t, push_offset, push_scale, T: int, nx: int, *, pos=None) -> TrainPush:
    """Convert training batch (push_t [B], -1 = none; push_offset [B,nz]; push_scale [B]) to TrainPush."""
    mask = (torch.arange(T, device=push_t.device)[None, :] == push_t[:, None]).to(torch.float64)
    off = push_offset.to(torch.float64)
    offset = torch.cat((off, off.new_zeros(off.shape[0], nx - off.shape[1])), dim=-1)
    if pos is not None:
        offset = torch.zeros_like(offset)
        offset[:, pos] = off
    return TrainPush(mask=mask, offset=offset, scale=push_scale.to(torch.float64))

def make_consts(model, net, x0: torch.Tensor, P0, pref_r0_scale: bool) -> Consts:
    """Build Consts from nominal model, network references, and initial state.

    P0 defaults to model.P0; when provided it must be symmetric positive definite of shape [nx,nx] or [B,nx,nx].
    """
    dev, B = x0.device, int(x0.shape[0])
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=dev)  # noqa: E731
    P = t(model.P0) if P0 is None else torch.as_tensor(P0, dtype=torch.float64, device=dev)
    if P0 is not None:
        if P.shape not in ((model.nx, model.nx), (B, model.nx, model.nx)) or not torch.isfinite(
                P).all() or not torch.allclose(P, P.transpose(-1, -2), rtol=1e-12, atol=1e-12):
            raise ValueError("P0 must be a finite symmetric matrix of shape [nx, nx] or [B, nx, nx]")
        torch.linalg.cholesky(P)                 # raises immediately if not SPD
    P_ref = torch.as_tensor(net.feature_p_ref_diag, dtype=torch.float64, device=dev)
    if model.measurement is Measurement.RADAR:
        P_ref = t([100., model.T**-2] * 3 + [model.P0[6,6]])
    elif model.measurement is Measurement.RANGE_BEARING:
        # Multiply by per-step Cartesian variance in step().
        P_ref = t([100., model.T**-2] * 2)
    elif pref_r0_scale:
        R0, r_scen = np.asarray(model.R0, dtype=np.float64), float(model.R0[0, 0])
        if not (r_scen > 0 and np.array_equal(R0, np.eye(model.nz) * r_scen)
                and (net.r_train or 0) > 0):
            raise ValueError("P_ref_eff requires positive isotropic R0 and net.r_train")
        P_ref = P_ref * (r_scen / net.r_train)
    m = matrix_ops("torch", (B,), device=dev, compile_steps=False)
    return Consts(ops=m, kf0=kfcreate(m, x0, P), F=t(model.F), H=t(model.H), Q0=t(model.Q0),
                  R0=t(model.R0), S_ref=t(np.diag(model.R0).copy()), P_ref=P_ref,
                  sigma_r=t(np.sqrt(np.diag(model.R0))),
                  alpha_block=torch.as_tensor(model.blocks, device=dev), measurement=model.measurement,
                  ev_threshold=evidence_threshold(model.nz))

def check_guard(cap: float, net, c: Consts) -> None:
    """Guardrail contract: eval only; H = [I2 0], diagonal positive R0, and x/y-decoupled F, Q0, and initial P."""
    if not (np.isfinite(cap * cap) and cap * cap > 0 and cap > 0) or net.training:
        raise ValueError("influence_cap must be a positive finite number and used only in net.eval() mode")
    eye = torch.eye(2, 4, dtype=c.H.dtype, device=c.H.device)
    d = c.R0.diagonal()
    if c.measurement is not Measurement.LINEAR:
        if not torch.equal(c.R0, torch.diag(d)) or not bool((d > 0).all() & torch.isfinite(d).all()):
            raise ValueError("range-bearing guard requires diagonal positive R")
        return
    cross = (torch.arange(4)[:, None] % 2 != torch.arange(4)[None, :] % 2).to(c.H.device)
    if (c.H.shape != (2, 4) or not torch.equal(c.H, eye) or not torch.equal(c.R0, torch.diag(d))
            or not bool((d > 0).all() & torch.isfinite(d).all())
            or any(bool((a[..., cross] != 0).any()) for a in (c.F, c.Q0, c.kf0.Pxk))):
        raise ValueError("influence_cap requires H=[I2 0], diagonal positive R0, and x/y-decoupled model and prior")

def run(net, model, z, x0_hat, cfg: RunConfig | None = None, *, P0=None,
        push: TrainPush | EvalPush | tuple[EvalPush, ...] | None = None,
        compiled: str | bool = False) -> Out:
    """Run filter over z [B,T,nz] on the device of net parameters."""
    cfg = RunConfig() if cfg is None else cfg
    dev = next(net.parameters()).device
    zt = torch.as_tensor(z, dtype=torch.float64, device=dev)
    x0 = torch.as_tensor(x0_hat, dtype=torch.float64, device=dev)
    B, nz = int(zt.shape[0]), int(zt.shape[2])
    c = make_consts(model, net, x0, P0, cfg.pref_r0_scale)
    if cfg.influence_cap is not None:
        cfg = replace(cfg, influence_cap=float(cfg.influence_cap))
        check_guard(cfg.influence_cap, net, c)
    zeros = lambda n: torch.zeros(B, n, dtype=torch.float64, device=dev)  # noqa: E731
    state = State(x=c.kf0.xk, P=c.kf0.Pxk,
                  h=net.init_hidden(B, dev).to(next(net.parameters()).dtype), log_s=zeros(2),
                  b=zeros(nz), evidence=evidence_init(B, nz, dev), prev_out=zeros(2 * nz + max(model.blocks) + 3),
                  z_prev=None)
    if compiled and compiled != "eager":
        if c.measurement is not Measurement.LINEAR and not (c.measurement is Measurement.RADAR and compiled == "graph"):
            raise ValueError("nonlinear measurements require eager execution")
        from policykf.accel.graphed import run as accelerated
        return accelerated(net, c, cfg, zt, state, push, compiled)
    return loop(zt, state, net, c, cfg, push)

def loop(zt, state, net, c, cfg, push=None, step_fn=None) -> Out:
    """Shared time loop; accel only swaps the single-step executor so push and TBPTT ordering live here alone."""
    advance = step if step_fn is None else step_fn
    eval_pushes = (push,) if isinstance(push, EvalPush) else push if isinstance(push, tuple) else ()
    rec = []
    for k in range(int(zt.shape[1])):
        if cfg.truncate and k > 0 and k % cfg.truncate == 0:
            state = State(**{f.name: None if getattr(state, f.name) is None
                             else getattr(state, f.name).detach() for f in fields(State)})
        state, out = advance(state, zt[:, k], net, c, cfg)
        for event in eval_pushes:
            if k == event.k and (event.p_scale != 1.0 or bool(event.shift.any())):
                dx = torch.zeros_like(state.x)
                dx[:, c.alpha_block == 0] = event.shift
                state = replace(state, x=state.x + dx, P=state.P * event.p_scale)
                out = replace(out, x=state.x, P=state.P,
                              P_rep=report_cov(state.P, out.log_gamma, c.alpha_block))
        rec.append(out)
        if isinstance(push, TrainPush):
            mk = push.mask[:, k]
            state = replace(state, x=state.x + mk[:, None] * push.offset,
                            P=state.P * (1.0 + mk * (push.scale - 1.0))[:, None, None])
    return Out(**{f.name: None if getattr(rec[0], f.name) is None
                  else torch.stack([getattr(o, f.name) for o in rec], dim=1) for f in fields(Out)})
