"""Consistency and behavior tests for actuator variant symgate (hard forward bounds lambda in [1e-3, 1], alpha in [1, 1e3], straight-through backward).

When disabled by default, active checkpoint net_config is unchanged (verified here: the flag itself does not
enter the default config, and zero initialization remains nominal KF); when enabled, forward out-of-range
values are clamped while gradients pass straight through to unclamped values.
"""

from __future__ import annotations

import math

import pytest
import torch

from policykf.accel.contract import (
    GRAD_RTOL,
    assert_run_within_contract,
    grad_deviation,
    run_fields,
)
from policykf.accel.fused import FusedStep
from policykf.core import PolicyKFNet, RunConfig, load_checkpoint, net_from_config, run
from policykf.core.features import evidence_init
from policykf.core.run import loop, make_consts
from policykf.core.state import State
from tests import _assets as P


def _net(symgate: bool, bias: float) -> PolicyKFNet:
    torch.manual_seed(7)
    net = PolicyKFNet(hidden=16, layers=2, symgate=symgate)
    with torch.no_grad():                      # Bias lambda head toward lambda > 1 (a < 0) and alpha head toward alpha < 1 (a < 0)
        net.head_lam.bias.fill_(bias)
        net.head_alpha.bias.fill_(bias)
    net.r_train = 100.0
    return net


def test_default_off_keeps_checkpoint_config():
    net, payload = load_checkpoint(P.checkpoint("W16-L2-resln-push03-2026311101"))
    assert net.symgate is False and "symgate" not in net.config()
    assert net.config() == payload["net_config"]
    on = net_from_config({**payload["net_config"], "symgate": True})
    assert on.symgate and on.config()["symgate"] is True


@pytest.mark.parametrize("symgate", [False, True])
def test_zero_init_still_nominal(symgate):
    data = P.native("B3", 8)
    net = PolicyKFNet(hidden=16, layers=2, symgate=symgate).eval()
    net.r_train = 100.0
    with torch.no_grad():
        out = run(net, P._model(data), data["z"], data["x0_hat"], RunConfig())
    assert torch.equal(out.lam, torch.ones_like(out.lam))
    assert torch.equal(out.alpha, torch.ones_like(out.alpha))


def test_forward_bounds_and_straight_through_gradient():
    data = P.native("B3", 8)
    model = P._model(data)
    z = torch.as_tensor(data["z"][:, :20])
    off, on = _net(False, -3.0), _net(True, -3.0)
    out_off = run(off, model, z, data["x0_hat"], RunConfig(pref_r0_scale=False))
    out_on = run(on, model, z, data["x0_hat"], RunConfig(pref_r0_scale=False))
    assert (out_off.lam > 1).any()                                 # Indeed exceeds bound when disabled
    assert (out_on.lam <= 1).all() and (out_on.lam >= 1e-3).all()
    assert (out_on.alpha >= 1).all() and (out_on.alpha <= 1e3).all()
    assert torch.equal(out_on.log_lam, out_on.log_lam.clamp(max=0.0))
    # Straight-through: when lambda/alpha are clamped, gradients of log lambda / log alpha wrt head bias remain nonzero; when disabled, alpha lower clamp zeroes the gradient
    out_on.log_lam.sum().backward()
    assert on.head_lam.bias.grad.abs().sum() > 0
    grads = {}
    for symgate in (True, False):
        net = _net(symgate, -3.0)
        out = run(net, model, z, data["x0_hat"], RunConfig(pref_r0_scale=False))
        out.log_alpha.sum().backward()
        grads[symgate] = float(net.head_alpha.bias.grad.abs().sum())
    assert grads[True] > 0 and grads[False] == 0
    assert math.isfinite(float(out_on.x.sum()))


@pytest.mark.parametrize("symgate", [False, True])
def test_fused_cpu_variant_forward_and_gradients(symgate):
    data = P.native("B3", 4)
    net = _net(symgate, -0.3)
    cfg = RunConfig(pref_r0_scale=False)
    z, x0 = torch.as_tensor(data["z"][:, :4]), torch.as_tensor(data["x0_hat"])
    c = make_consts(P._model(data), net, x0, None, cfg.pref_r0_scale)
    zeros = lambda n: torch.zeros(4, n, dtype=torch.float64)  # noqa: E731
    state = State(x=c.kf0.xk, P=c.kf0.Pxk, h=net.init_hidden(4, "cpu"),
                  log_s=zeros(2), b=zeros(2), evidence=evidence_init(4, 2, "cpu"),
                  prev_out=zeros(8), z_prev=None)
    results, grads = [], []
    for advance in (None, FusedStep(net, c)):
        net.zero_grad(set_to_none=True)
        out = loop(z, state, net, c, cfg, step_fn=advance)
        loss = sum(v.square().mean() for v in run_fields(out).values())
        (loss + out.log_lam.sum() + out.log_alpha.sum()).backward()
        results.append({k: v.detach() for k, v in run_fields(out).items()})
        grads.append([None if p.grad is None else p.grad.detach().clone()
                      for p in net.parameters()])
    assert_run_within_contract(*results)
    assert grad_deviation(*grads) <= GRAD_RTOL
    if symgate:
        assert (out.lam <= 1).all() and (out.alpha >= 1).all()
    else:
        assert (out.lam > 1).any()
