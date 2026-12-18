"""Compile only core.step: KF and features go through Inductor while the network stays eager (fused-kf)."""

from __future__ import annotations

from dataclasses import fields, replace

import torch

from policykf.core.kf_primitives import matrix_ops
from policykf.core.state import Out, State
from policykf.core.step import step

from .decompositions import _backend

STATE_NAMES = tuple(f.name for f in fields(State))
OUT_NAMES = tuple(f.name for f in fields(Out))

def flags(m, device):
    pending = m.pending_errors()
    return pending.get("cholesky", torch.zeros((), dtype=torch.bool, device=device))

class EagerNet:
    def __init__(self, net):
        self.net = net

    def __getattr__(self, name):
        # Actuator parameters are read by core.step from the original network; executor does not enumerate variant flags.
        return getattr(self.net, name)

    @torch.compiler.disable
    def __call__(self, feat, h):
        return self.net(feat, h)

class FusedStep:
    def __init__(self, net, c):
        import torch._dynamo.config as dc

        dc.recompile_limit = max(dc.recompile_limit, 256)
        dc.accumulated_recompile_limit = max(dc.accumulated_recompile_limit, 1024)
        self.net = EagerNet(net)
        self.c = replace(c, ops=matrix_ops(
                "torch",
                c.ops.batch_shape, device=c.F.device, compile_steps=False, defer_errors=True,),)
        self.functions = {}

    def __call__(self, state, z, net, c, cfg):
        first = state.z_prev is None
        if first not in self.functions:
            inner, call_net = self.c, self.net

            def flat(z, *leaves):
                inner.ops.clear_errors()
                st = State(*leaves, None) if first else State(*leaves)
                new, out = step(st, z, call_net, inner, cfg)
                bad = flags(inner.ops, z.device)
                inner.ops.clear_errors()
                return tuple(getattr(new, k) for k in STATE_NAMES), out, bad

            self.functions[first] = torch.compile(flat, backend=_backend(), dynamic=False)
        leaves = tuple(getattr(state, k) for k in STATE_NAMES if not (first and k == "z_prev"))
        new, out, bad = self.functions[first](z, *leaves)
        c.ops.record_error("cholesky", bad)
        return State(*new), out
