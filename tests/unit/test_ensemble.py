"""Candidate isolation, stopped-candidate updates, and numerical reference for shared core; uses no research data."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields

import pytest
import torch

from policykf.accel.ensemble import EnsembleNet
from policykf.core.net import PolicyKFNet
from policykf.core.run import RunConfig, run
from policykf.datagen.data import sample_batch
from policykf.datagen.model import trackset


def models(count=3):
    nets = []
    for seed in range(count):
        torch.manual_seed(81 + seed)
        net = PolicyKFNet(hidden=4)
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * .003)
        net.r_train = 100.0
        nets.append(net)
    return nets


def test_grouped_core_and_gradients_match_independent_models():
    nets = models()
    group = EnsembleNet(nets)
    model = trackset()
    d = sample_batch(model, 6, 4, 913, 0, 0).to_torch("cpu")
    combined = run(group, model, d["z"], d["x0_hat"], RunConfig(pref_r0_scale=False))
    total = 0
    for i, net in enumerate(nets):
        sl = slice(i * 2, (i + 1) * 2)
        reference = run(net, model, d["z"][sl], d["x0_hat"][sl],
                        RunConfig(pref_r0_scale=False))
        for field in fields(reference):
            a, b = getattr(reference, field.name), getattr(combined, field.name)
            if a is not None:
                torch.testing.assert_close(b[sl], a, rtol=2e-6, atol=2e-6)
        loss = reference.x.square().mean() + reference.log_gamma.square().mean()
        loss.backward()
        total = total + combined.x[sl].square().mean() + combined.log_gamma[sl].square().mean()
    total.backward()
    for i, net in enumerate(nets):
        for (_, ref), packed in zip(net.named_parameters(), group.weights, strict=True):
            if ref.grad is not None:
                torch.testing.assert_close(packed.grad[i], ref.grad, rtol=3e-5, atol=1e-4)


def test_independent_adamw_scheduler_and_stopped_candidate_are_isolated():
    nets = models()
    group = EnsembleNet(nets)
    views = [group.parameter_views(i) for i in range(3)]
    opts = [torch.optim.AdamW(v.values(), lr=(i + 1) * 1e-4) for i, v in enumerate(views)]
    refopts = [torch.optim.AdamW(n.parameters(), lr=(i + 1) * 1e-4)
               for i, n in enumerate(nets)]
    sched = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=10 + i)
             for i, o in enumerate(opts)]
    refsched = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=10 + i)
                for i, o in enumerate(refopts)]
    stopped = deepcopy(group.member_state(1))
    for step in range(3):
        group.zero_grad(set_to_none=True)
        # Independent, exactly representable gradients so this test isolates optimizer/stop isolation without network reduction error.
        for p in group.weights:
            p.grad = torch.full_like(p, .25)
        for i in [0, 2]:
            group.copy_gradients(i, views[i])
            for p in nets[i].parameters():
                p.grad = torch.full_like(p, .25)
            opts[i].step(); sched[i].step()
            refopts[i].step(); refsched[i].step()
            for name, param in nets[i].state_dict().items():
                assert torch.equal(group.member_state(i)[name], param), (step, i, name)
        assert all(torch.equal(group.member_state(1)[k], v) for k, v in stopped.items())
    assert not opts[1].state and sched[1].last_epoch == 0
    assert sched[0].get_last_lr() != sched[2].get_last_lr()


def test_group_requires_matching_network_and_reference():
    a, b = models(2)
    b.r_train = 10.0
    with pytest.raises(ValueError, match="identical architecture"):
        EnsembleNet([a, b])
    with pytest.raises(ValueError, match="cannot be empty"):
        EnsembleNet([])
