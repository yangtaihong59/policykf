"""Active reference-step influence guard: bitwise invariance when off, actual-action feedback, numerical caps, and explicit rejection."""
from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest
import torch

from policykf.core.net import LAM_MIN, PolicyKFNet
from policykf.core.run import run
from policykf.core.state import RunConfig
from policykf.datagen.model import trackset


def fixture():
    net = PolicyKFNet(16).eval()
    net.r_train = 100
    return trackset(), net, np.zeros((2, 4))


def test_disabled_and_nontrigger_are_bitwise_equal():
    model, net, x0 = fixture()
    z = np.ones((2, 1, 2))
    a = run(net, model, z, x0)
    b = run(net, model, z, x0, RunConfig(influence_cap=None))
    c = run(net, model, z, x0, RunConfig(influence_cap=100))
    for out in (b, c):
        for key in ("x", "P", "feedback", "lam", "log_lam", "alpha", "b", "s", "feat"):
            assert torch.equal(getattr(a, key), getattr(out, key))
    assert not c.guard_changed.any()
    assert b.guard_changed is None


def test_large_residual_cap_and_feedback_below_network_floor(monkeypatch):
    filt = import_module("policykf.core.step")
    model, net, x0 = fixture()
    original, captures = filt.kfupdate, []

    def update(ops, kf, y, active, *, Hk, Rk, diagnostics):
        u = y - kf.xk[..., :2]
        denom = kf.Pxk.diagonal(dim1=-2, dim2=-1)[..., :2] + Rk.diagonal(dim1=-2, dim2=-1)
        captures.append(u.abs() / denom.sqrt())
        return original(ops, kf, y, active, Hk=Hk, Rk=Rk, diagnostics=diagnostics)

    monkeypatch.setattr(filt, "kfupdate", update)
    z = np.array([[[1e6, 1.]], [[1., -1e7]]])
    out = run(net, model, z, x0, RunConfig(influence_cap=100))
    assert out.guard_changed[:, 0].tolist() == [[True, False], [False, True]]
    assert float(captures[0].max()) <= 100 * (1 + 1e-14)
    assert bool((out.lam[out.guard_changed] < LAM_MIN).all())
    assert torch.equal(out.feedback[..., :2], out.log_lam)
    assert float(out.x.abs().max()) < 200


@pytest.mark.parametrize("cap", [0., -1., float("nan"), float("inf"), 1e200, 1e-200])
def test_bad_cap_rejected_before_state_changes(cap):
    model, net, x0 = fixture()
    with pytest.raises(ValueError, match="influence_cap"):
        run(net, model, np.zeros((2, 1, 2)), x0, RunConfig(influence_cap=cap))
    assert not x0.any()


@pytest.mark.parametrize("compiled", [True, "graph", "fused", "fused-kf"])
def test_compiled_backend_rejected_explicitly(compiled):
    model, net, x0 = fixture()
    with pytest.raises(ValueError, match="accel"):
        run(net, model, np.zeros((2, 2, 2)), x0, RunConfig(influence_cap=100), compiled=compiled)


def test_training_and_correlated_model_rejected():
    model, net, x0 = fixture()
    net.train()
    with pytest.raises(ValueError, match="eval"):
        run(net, model, np.zeros((2, 1, 2)), x0, RunConfig(influence_cap=100))
    net.eval()
    correlated = replace(model, R0=np.array([[100., 1.], [1., 100.]]))
    with pytest.raises(ValueError, match="R0"):
        run(net, correlated, np.zeros((2, 1, 2)), x0, RunConfig(influence_cap=100))
