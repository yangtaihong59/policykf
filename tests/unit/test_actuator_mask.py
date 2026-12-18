"""Single-knob retraining: config compatibility, identity actions/feedback, active-head gradients, and fusion contract."""

from __future__ import annotations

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
from policykf.train.recipe import load_recipe
from tests import _assets as P


def test_default_off_keeps_checkpoint_and_initialization():
    old, payload = load_checkpoint(P.checkpoint("W32-L2-resln-push03-2026311101"))
    assert old.actuator_mask is None and "actuator_mask" not in old.config()
    assert old.config() == payload["net_config"]
    for mask in (None, "lam_only", "s_only"):
        torch.manual_seed(81)
        net = PolicyKFNet(hidden=32, actuator_mask=mask)
        torch.manual_seed(81)
        ref = PolicyKFNet(hidden=32)
        assert all(torch.equal(v, ref.state_dict()[k]) for k, v in net.state_dict().items())
        assert net_from_config(net.config()).actuator_mask == mask
    with pytest.raises(ValueError, match="actuator_mask"):
        PolicyKFNet(hidden=32, actuator_mask="typo")


@pytest.mark.parametrize("mask", ["lam_only", "s_only"])
def test_recipe_only_changes_width_name_and_mask(mask):
    base = load_recipe(P.HERE.parent / "configs/recipes/push03.yaml")
    path = P.HERE.parent / f"configs/recipes/push03-{mask.replace('_', '-')}.yaml"
    recipe = load_recipe(path)
    assert recipe["net"]["hidden"] == 32 and recipe["net"]["actuator_mask"] == mask
    recipe["name"] = base["name"]
    recipe["net"]["hidden"] = base["net"]["hidden"]
    recipe["net"]["actuator_mask"] = None
    assert recipe == base


@pytest.mark.parametrize("mask", ["lam_only", "s_only"])
def test_zero_init_nominal(mask):
    d = P.native("B3", 2)
    outputs = []
    for variant in (None, mask):
        net = PolicyKFNet(hidden=32, actuator_mask=variant)
        net.r_train = 100.0
        with torch.no_grad():
            outputs.append(run(net, P._model(d), d["z"][:, :8], d["x0_hat"], RunConfig()))
    for key in run_fields(outputs[0]):
        assert torch.equal(run_fields(outputs[0])[key], run_fields(outputs[1])[key]), key


@pytest.mark.parametrize("mask", ["lam_only", "s_only"])
def test_actions_feedback_and_fused_cpu_gradients(mask):
    d = P.native("B3", 2)
    torch.manual_seed(81)
    net = PolicyKFNet(hidden=32, actuator_mask=mask)
    net.r_train = 100.0
    with torch.no_grad():
        for head in (net.head_lam, net.head_alpha, net.head_db, net.head_s):
            head.bias.fill_(0.3)
    cfg = RunConfig()
    z, x0 = torch.as_tensor(d["z"][:, :4]), torch.as_tensor(d["x0_hat"])
    c = make_consts(P._model(d), net, x0, None)
    zeros = lambda n: torch.zeros(2, n, dtype=torch.float64)  # noqa: E731
    state = State(
        x=c.kf0.xk,
        P=c.kf0.Pxk,
        h=net.init_hidden(2, "cpu"),
        log_s=zeros(2),
        b=zeros(2),
        evidence=evidence_init(2, 2, "cpu"),
        prev_out=zeros(8),
        z_prev=None,
    )
    results, grads = [], []
    for advance in (None, FusedStep(net, c)):
        net.zero_grad(set_to_none=True)
        out = loop(z, state, net, c, cfg, step_fn=advance)
        assert torch.equal(out.alpha, torch.ones_like(out.alpha))
        assert torch.equal(out.b, torch.zeros_like(out.b))
        assert torch.equal(out.feedback[..., 2:6], torch.zeros_like(out.feedback[..., 2:6]))
        if mask == "lam_only":
            assert torch.equal(out.s, torch.ones_like(out.s)) and (out.lam_act != 1).any()
            assert torch.equal(out.feedback[..., 6:], torch.zeros_like(out.feedback[..., 6:]))
        else:
            assert torch.equal(out.lam_act, torch.ones_like(out.lam_act)) and (out.s != 1).any()
            assert torch.equal(out.feedback[..., :2], torch.zeros_like(out.feedback[..., :2]))
        loss = sum(v.square().mean() for v in run_fields(out).values())
        (loss + out.log_lam.sum() + out.log_alpha.sum()).backward()
        for head in (
            net.head_alpha,
            net.head_db,
            net.head_s if mask == "lam_only" else net.head_lam,
        ):
            assert head.bias.grad is None or torch.count_nonzero(head.bias.grad) == 0
        active = net.head_lam if mask == "lam_only" else net.head_s
        assert active.bias.grad.abs().sum() > 0
        results.append({k: v.detach() for k, v in run_fields(out).items()})
        grads.append(
            [None if p.grad is None else p.grad.detach().clone() for p in net.parameters()]
        )
    assert_run_within_contract(*results)
    assert grad_deviation(*grads) <= GRAD_RTOL


def test_c100_can_override_identity_lambda():
    # s-only fixes only network lambda; the inference guard remains an independent outer layer and must feed back its actual lam_act.
    d = P.native("B3", 2)
    z = d["z"][:, :4].copy()
    z[:, 0] += 1e6
    net = PolicyKFNet(hidden=32, actuator_mask="s_only").eval()
    net.r_train = 100.0
    with torch.no_grad():
        out = run(net, P._model(d), z, d["x0_hat"], RunConfig(influence_cap=100.0))
    assert (out.lam_act < 1).any()
    assert torch.equal(out.log_lam, out.feedback[..., :2])
