"""Python reference for C parity tests: core.checkpoint + core.run/core.step.

There is only a single filter implementation (core.step). run_official uses an FP32 network,
while run_replica can cast the network to FP64 to isolate C rounding from network precision;
KF computations are always FP64. Legacy L4-plain is kept only as a C test network fixture without
expanding core's active model contract. See the P6 report for field-by-field bitwise migration checks.
"""

from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parents[3] / "src"
sys.path.insert(0, str(PYTHON_ROOT))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from policykf.core.checkpoint import load_checkpoint, load_payload  # noqa: E402
from policykf.core.net import NetOut, PolicyKFNet, shifted_unit  # noqa: E402
from policykf.core.run import EvalPush, RunConfig, run  # noqa: E402
from policykf.datagen.model import TrackModel  # noqa: E402

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
_NETS: dict = {}


class PlainStack(PolicyKFNet):
    """Legacy C test fixture for L4-plain: plain GRU stack with active action heads; does not duplicate KF math."""

    def __init__(self, cfg):
        from policykf.core.net import net_from_config

        cfg = dict(cfg)
        layers = cfg.pop("gru_layers")
        # Single-layer loader validates remaining config keys and rejects unknown fields; does not alter active contract.
        base = net_from_config(cfg)
        super().__init__(
            hidden=base.hidden,
            layers=1,
            cal_hidden=base.cal_hidden,
            bias_clip=base.bias_clip,
            feature_p_ref_diag=base.feature_p_ref_diag,
            loss_mse_reference=base.loss_mse_reference,
        )
        self.layers = layers
        self.gru_stack = nn.ModuleList(
            nn.GRUCell(self.hidden, self.hidden) for _ in range(layers - 1)
        )

    def forward(self, feat, h):
        old = h.split(self.hidden, dim=-1)
        hs = [self.gru(feat, old[0])]
        for i, cell in enumerate(self.gru_stack):
            hs.append(cell(hs[-1], old[i + 1]))
        r = hs[-1]
        a_lam, a_alpha, a_db, a_s = (
            self.head_lam(r),
            self.head_alpha(r),
            self.head_db(r),
            self.head_s(r),
        )
        gamma = 3.0 * torch.tanh(
            self.head_cal(self.cal_mlp(torch.cat((r.detach(), feat.detach()), dim=-1)))
        )
        return NetOut(
            math.log(1e-3) * shifted_unit(a_lam),
            math.log(1e3) * shifted_unit(a_alpha),
            torch.tanh(a_db),
            3.0 * torch.tanh(a_s),
            gamma,
        ), torch.cat(hs, dim=-1)


def load_net(path: str, dtype=torch.float32):
    key = (path, dtype)
    if key not in _NETS:
        if (path, torch.float32) not in _NETS:
            payload = load_payload(path)
            cfg = payload["net_config"]
            if cfg.get("gru_layers", 1) > 1 and not cfg.get("gru_residual_ln", False):
                net = PlainStack(cfg)
                net.load_state_dict(payload["state_dict"], strict=True)
                net.r_train = payload["config"]["model"]["r"]
            else:
                net, _ = load_checkpoint(path)
            _NETS[(path, torch.float32)] = net.eval()
        if dtype != torch.float32:
            _NETS[key] = copy.deepcopy(_NETS[(path, torch.float32)]).to(dtype)
    return _NETS[key]


def track_model(it) -> TrackModel:
    return TrackModel(
        F=it.F, H=it.H, Q0=it.Q0, R0=it.R0, P0=it.P0, x0=np.zeros(4), T=1.0, nx=4, nz=2
    )


def _run(it, net, influence_cap=None):
    hidden = []
    # Hook records hidden states needed for C parity without altering network, outputs, or recurrence.
    handle = net.register_forward_hook(
        lambda module, args, result: hidden.append(result[1].detach().double().cpu().numpy())
    )
    push = (
        None
        if it.push_k < 0
        else EvalPush(
            it.push_k,
            torch.as_tensor(np.asarray(it.push_dx)[None], dtype=torch.float64),
            it.push_scale,
        )
    )
    run_net = net
    if os.environ.get("POLICYKF_C_LEGACY_P_REF") == "1":
        run_net = copy.copy(net)
        run_net.r_train = float(it.R0[0, 0])
    try:
        with torch.inference_mode():
            out = run(
                run_net,
                track_model(it),
                it.z[None],
                it.x0_hat[None],
                RunConfig(influence_cap=influence_cap),
                push=push,
            )
    finally:
        handle.remove()
    record = {
        k: getattr(out, attr)[0].double().numpy()
        for k, attr in (
            ("x", "x"),
            ("P", "P"),
            ("P_rep", "P_rep"),
            ("b", "b"),
            ("lam", "lam_act"),
            ("alpha", "alpha"),
            ("s", "s"),
            ("log_gamma", "log_gamma"),
            ("feat", "feat"),
        )
    }
    record["log_s"] = out.feedback[
        0, :, -2:
    ].numpy()  # Raw EMA value; do not compute log(exp(log_s))
    record["h"] = np.concatenate(hidden)
    return record


def run_official(it, ckpt: str, influence_cap=None):
    """Core eager inference with FP32 network and FP64 KF."""
    return _run(it, load_net(ckpt), influence_cap)


def run_replica(it, ckpt: str, dtype=torch.float64, influence_cap=None):
    """Same core.step with network cast to dtype; no separate filter implementation."""
    return _run(it, load_net(ckpt, dtype), influence_cap)


def net_eval(ckpt: str, feats: np.ndarray, h_in: np.ndarray, dtype=torch.float32):
    """Teacher forcing: evaluate the network step-by-step on given features and hidden states, bypassing filter feedback."""
    net = load_net(ckpt, dtype)
    outs, h_out = np.empty((len(feats), 10)), np.empty_like(h_in)
    with torch.inference_mode():
        for t in range(len(feats)):
            out, h = net(
                torch.as_tensor(feats[t : t + 1], dtype=dtype),
                torch.as_tensor(h_in[t : t + 1], dtype=dtype),
            )
            outs[t] = (
                torch.cat(
                    [
                        out.log_lam[0],
                        out.log_alpha[0],
                        out.db_tilde[0],
                        out.log_s[0],
                        out.log_gamma[0],
                    ]
                )
                .double()
                .numpy()
            )
            h_out[t] = h[0].double().numpy()
    return outs, h_out


def check_replica(it, ckpt: str, influence_cap=None) -> bool:
    a = run_official(it, ckpt, influence_cap)
    b = run_replica(it, ckpt, torch.float32, influence_cap)
    return all(a[k].tobytes() == b[k].tobytes() for k in a)
