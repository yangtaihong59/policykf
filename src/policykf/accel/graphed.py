"""Full-rollout CUDA graph for core.run.loop, capturing forward and backward in training without duplicating filter math."""

from __future__ import annotations

import copy
import gc
import hashlib
import time
from collections import OrderedDict
from dataclasses import replace

import torch

from policykf.core.kf_primitives import TorchOps
from policykf.core.run import TrainPush, loop
from policykf.core.state import Out, State

from .fused import OUT_NAMES, FusedStep, flags


class GradCopy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *ts):
        return tuple(t.view_as(t) for t in ts)

    @staticmethod
    def backward(ctx, *gs):
        return tuple(None if g is None else g.clone() for g in gs)


class Segment:
    def __init__(self, net, c, cfg, mode, with_push):
        self.net, self.c, self.cfg, self.with_push = net, c, cfg, with_push
        self.step = FusedStep(net, c) if mode == "fused-kf" else None

    def __call__(self, z, *leaves):
        st = State(*leaves[:7], None)
        push = TrainPush(*leaves[7:10]) if self.with_push else None
        self.c.ops.clear_errors()
        out = loop(z, st, self.net, self.c, self.cfg, push, self.step)
        # Optional outputs that are None do not enter the graph; names records the actual output order.
        self.names = tuple(
            k for k in OUT_NAMES if k != "guard_changed" and getattr(out, k) is not None
        )
        bad = flags(self.c.ops, z.device)
        if self.net.radar:
            bad = bad | out.status.ne(0).any()
        return (
            *(getattr(out, k) for k in self.names),
            bad,
        )


class Entry:
    def __init__(self, net, c, cfg, z, state, push, mode, grad):
        # Graph parameters share storage with real parameters; shadow leaves isolate default-stream AccumulateGrad.
        saved = net.__dict__.pop("_accel_graphs", None)
        try:
            shadow = copy.deepcopy(net)
        finally:
            if saved is not None:
                net.__dict__["_accel_graphs"] = saved
        self.params = list(net.parameters())
        self.shadow_params = list(shadow.parameters())
        for sp, p in zip(self.shadow_params, self.params, strict=True):
            sp.data = p.data
        for sb, b in zip(shadow.buffers(), net.buffers(), strict=True):
            sb.data = b.data
        ops = TorchOps(c.ops.batch_shape, device=z.device, defer_errors=True)
        # Keep segment alive so captured GPU buffers (consts, ops, compiled artifacts) remain valid,
        # while shadow breaks any net -> _accel_graphs -> Entry -> segment -> net reference cycle.
        segment = Segment(shadow, replace(c, ops=ops), cfg, mode, push is not None)
        self.segment = segment
        leaves = [
            getattr(state, k).clone() for k in ("x", "P", "h", "log_s", "b", "evidence", "prev_out")
        ]
        if push is not None:
            leaves += [push.mask, push.offset, push.scale]
        n_inputs = 1 + len(leaves)
        self.n_inputs, self.grad = n_inputs, grad
        sample = (z.clone(), *leaves)
        t0 = time.perf_counter()
        # Compilation/library init must happen outside capture; full-rollout warmup covers first step, steady steps, and TBPTT requires_grad combinations.
        side = torch.cuda.Stream(device=z.device)
        side.wait_stream(torch.cuda.current_stream(z.device))
        with torch.cuda.stream(side), torch.set_grad_enabled(grad):
            warm = segment(*sample)
            if grad:
                torch.autograd.grad(
                    [t for t in warm if t.requires_grad],
                    self.shadow_params,
                    [torch.ones_like(t) for t in warm if t.requires_grad],
                    allow_unused=True,
                )
            del warm
        torch.cuda.current_stream(z.device).wait_stream(side)
        torch.cuda.synchronize(z.device)
        # Reclaim any unreachable CUDAGraph instances before capture and keep cyclic GC from firing mid-capture.
        gc.collect()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            if grad:

                def fn(*args):
                    return segment(*args[:n_inputs])

                self.graph = torch.cuda.make_graphed_callables(
                    fn, (*sample, *self.shadow_params), num_warmup_iters=1, allow_unused_input=True
                )
            else:
                self.sample = sample
                self.graph = torch.cuda.CUDAGraph()
                with torch.no_grad(), torch.cuda.graph(self.graph):
                    self.output = segment(*sample)
        finally:
            if gc_was_enabled:
                gc.enable()
        self.names = segment.names
        torch.cuda.synchronize(z.device)
        self.capture_s = time.perf_counter() - t0
        print(
            f"[policykf.accel] {mode} grad={grad} B={z.shape[0]} T={z.shape[1]} "
            f"capture={self.capture_s:.2f}s",
            flush=True,
        )

    def __call__(self, z, state, push):
        leaves = [getattr(state, k) for k in ("x", "P", "h", "log_s", "b", "evidence", "prev_out")]
        if push is not None:
            leaves += [push.mask, push.offset, push.scale]
        if self.grad:
            if any(
                p.data_ptr() != sp.data_ptr()
                for p, sp in zip(self.params, self.shadow_params, strict=True)
            ):
                raise RuntimeError("CUDA graph parameter storage has been replaced")
            routed = iter(GradCopy.apply(*(p for p in self.params if p.requires_grad)))
            params = [next(routed) if p.requires_grad else p for p in self.params]
            out = self.graph(z, *leaves, *params)
        else:
            for dst, src in zip(self.sample, (z, *leaves), strict=True):
                dst.copy_(src)
            self.graph.replay()
            out = self.output
        if bool(out[-1]):
            raise torch.linalg.LinAlgError("accel: innovation covariance is not positive definite")
        return Out(
            **dict(
                zip(
                    self.names,
                    (v.clone() for v in out[:-1]),
                    strict=True,
                )
            ),
            guard_changed=None,
        )


def run(net, c, cfg, z, state, push, mode):
    if z.device.type != "cuda" or mode not in ("graph", "fused-kf"):
        raise ValueError("accel only supports CUDA graph / fused-kf without fallback")
    if cfg.influence_cap is not None or (push is not None and not isinstance(push, TrainPush)):
        raise ValueError(
            "accel only captures full rollouts without guardrail and with optional TrainPush"
        )
    if z.requires_grad:
        raise ValueError("accel does not support differentiating with respect to measurements")
    digest = hashlib.sha256()
    for a in (c.F, c.H, c.Q0, c.R0, c.P_ref_eff):
        digest.update(a.detach().cpu().numpy().tobytes())
    grad = torch.is_grad_enabled() and any(p.requires_grad for p in net.parameters())
    if mode == "graph" and grad and not net.radar:
        raise ValueError(
            "Bare graph mode supports forward only; use fused-kf for full training capture"
        )
    key = (
        mode,
        tuple(z.shape),
        str(z.device),
        cfg,
        digest.digest(),
        push is not None,
        grad,
        tuple((p.data_ptr(), p.requires_grad) for p in net.parameters()),
    )
    cache = net.__dict__.setdefault("_accel_graphs", OrderedDict())
    # Warmup, capture, and replay must execute on z's device; otherwise capture falls on the default device (cuda:0)
    # and tensors on non-zero GPUs cannot be captured.
    with torch.cuda.device(z.device):
        if key not in cache:
            cache[key] = Entry(net, c, cfg, z, state, push, mode, grad)
            while len(cache) > 4:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return cache[key](z, state, push)
