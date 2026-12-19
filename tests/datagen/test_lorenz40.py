from types import SimpleNamespace

import numpy as np
import pytest
import torch

from policykf.core.net import net_from_config
from policykf.train.loss import LossWeights, policykf_loss
from policykf_bench.baselines.huber import hkf_update
from policykf_bench.baselines.stkf import apivbkf_1_update
from policykf_bench.l96.filters import DEFAULT, iterative, track
from policykf_bench.l96.fit import plan
from policykf_bench.l96.lorenz import evaluation, training
from policykf_bench.l96.model import (
    CAP,
    D,
    chunk,
    initial,
    loss_terms,
    model,
    prepare,
    protect,
    run_window,
)
from policykf_bench.l96.splits import SPLITS


def test_splits():
    assert len(set(seed for seed, _ in SPLITS.values())) == 4
    for name in ("preview", "clean"):
        seed, _ = SPLITS[name]
        d = evaluation(0, seed, dim=D, clean=name == "clean")
        assert bool(d["mask"].any()) == (name == "preview")
        assert d["x"].shape == (1000, D)
        np.testing.assert_array_equal(d["mask"], d["z"] == 100)


def fixture():
    _, arrays = training(103, 0, 4, dim=D, cap=CAP, family="F9")
    arrays["var0"][:] = 1
    arrays["x0"][:] = 0
    d = prepare({k: torch.from_numpy(v) for k, v in arrays.items()})
    return chunk(d, 0), model()


def test_nominal_and_loss():
    d, net = fixture()
    copy = net_from_config(net.config())
    copy.load_state_dict(net.state_dict())
    assert net.gru.input_size == 248 and sum(p.numel() for p in net.parameters()) == 45300
    full = dict(
        d, x0=torch.zeros(4, D, dtype=torch.double), var0=torch.ones(4, 1, dtype=torch.double)
    )
    _, rows = run_window(copy, initial(copy, full), d)
    x, P, ll, al, s, lg, flags = rows
    assert flags[..., 0].all() and not flags[..., 1:].any()
    pred, _ = track(d["z"][0].numpy(), "EKF", {})
    np.testing.assert_allclose(pred, x[0].detach().numpy(), atol=1e-11)
    out = SimpleNamespace(x=x, P=P, lam_act=ll.exp(), log_lam=ll, log_alpha=al, s=s, log_gamma=lg)
    ref, _ = policykf_loss(
        out,
        d,
        LossWeights(),
        nll="robust",
        mse_reference=100.0,
        cal_mask=None,
        label_weight=d["weight"],
        blocks=[0] * D,
    )
    actual, _ = loss_terms(rows, d)
    torch.testing.assert_close(actual, ref)
    actual.backward()
    assert all(p.grad.isfinite().all() for p in copy.parameters())


def test_guard():
    I = torch.eye(D, dtype=torch.double)
    fixed, changed = protect(I[None] * 1.0e-16, torch.zeros(1, 1), I)
    assert changed.item() and torch.linalg.eigvalsh(fixed).min() >= 1.0e-9
    d, net = fixture()
    full = dict(
        d, x0=torch.zeros(4, D, dtype=torch.double), var0=torch.ones(4, 1, dtype=torch.double)
    )
    d["valid"][1, 7:] = False
    d["z"][2, 4] = 1.0e8
    _, rows = run_window(net, initial(net, full), d)
    x, *_, flags = rows
    assert flags[2, :, 3].sum() == 1 and not flags[2, 4:, 0].any()
    assert (x[1, 7:] == x[1, 6]).all() and (x[2, 4:] == x[2, 3]).all()
    value, stats = loss_terms(rows, d)
    assert value.isfinite() and stats[0] == 211
    value.backward()
    assert all(p.grad.isfinite().all() for p in net.parameters())


@pytest.mark.parametrize("method", ["VB", "Huber"])
def test_robust_update(method):
    rng = np.random.default_rng(23)
    A = rng.normal(size=(D, D)) / D
    I = np.eye(D)
    P = I + A @ A.T
    x = rng.normal(size=D)
    y = x + rng.normal(size=D)
    y[0] = 100.0
    fn, params = (
        (hkf_update, [1.345, 50]) if method == "Huber" else (apivbkf_1_update, [50, 5.0, 5.0, 4.0])
    )
    xt, post, *_ = fn(x[None], P[None], I, y[None], I, *params)
    a, b, _ = iterative(method, x, P, y, DEFAULT[method])
    np.testing.assert_allclose(a, xt[0], atol=1e-9)
    np.testing.assert_allclose(b, post[0], atol=1e-9)


def test_budget():
    for hours in (8, 9, 24, 25):
        summary = dict(timed=20, hours=hours, mean=hours * 3600 / 6400)
        if hours > 24:
            with pytest.raises(ValueError):
                plan(summary)
        else:
            n = plan(summary)
            assert n % 32 == 0 and n * summary["mean"] <= 28800
            assert (n == 6400) == (hours <= 8)
