"""Bounded robust NLL (Student-t form): limits, growth rate, and gradients."""

from __future__ import annotations

import math

import pytest
import torch

from policykf.core.net import PolicyKFNet
from policykf.core.run import run
from policykf.core.state import RunConfig
from policykf.datagen.data import fixed_set
from policykf.datagen.model import trackset
from policykf.datagen.noise import TRAIN_FAMILIES
from policykf.train.loss import NLL_DELTA, LossWeights, nll_terms, nll_value, policykf_loss

M = trackset()
NX = 4


def test_robust_grows_logarithmically_for_large_residual() -> None:
    maha = torch.logspace(2, 14, 13, dtype=torch.float64)  # 1e2 … 1e14
    zero = torch.zeros_like(maha)
    rob = nll_value(maha, zero, NX, "robust")
    gauss = nll_value(maha, zero, NX, "gaussian")
    assert bool((rob < gauss).all())
    # Increment per x10 approaches (delta+nx)/2 * ln(10) (logarithmic), independent of m
    inc = (rob[1:] - rob[:-1])[4:]
    target = 0.5 * (NLL_DELTA + NX) * math.log(10.0)
    assert torch.allclose(inc, torch.full_like(inc, target), rtol=1e-3)
    # Analytical upper bound (delta+nx)/2 * log(1 + m/delta)
    assert bool((rob <= 0.5 * (NLL_DELTA + NX) * torch.log1p(maha / NLL_DELTA) + 1e-12).all())
    # Small residuals: ~ (1 + nx/delta) * 0.5 * m
    small = torch.tensor([1e-6], dtype=torch.float64)
    assert float(
        nll_value(small, torch.zeros(1, dtype=torch.float64), NX, "robust")
    ) == pytest.approx(0.5 * (1 + NX / NLL_DELTA) * 1e-6, rel=1e-6)


def test_robust_gradient_finite_and_bounded() -> None:
    maha = torch.tensor([0.0, 1.0, 1e3, 1e8, 1e15], dtype=torch.float64, requires_grad=True)
    logdet = torch.zeros(5, dtype=torch.float64, requires_grad=True)
    nll_value(maha, logdet, NX, "robust").sum().backward()
    g = maha.grad
    assert bool(torch.isfinite(g).all())
    assert (
        float(g.max()) <= 0.5 * (NLL_DELTA + NX) / NLL_DELTA + 1e-12
    )  # Upper bound on derivative at m=0
    assert bool((g[1:] < g[:-1]).all()) and float(g[-1]) < 1e-12
    assert torch.equal(logdet.grad, torch.full_like(logdet.grad, 0.5))


def test_current_loss_modes_gradient_finite():
    torch.manual_seed(4)
    net = PolicyKFNet(64)
    net.r_train = 100.0
    with torch.no_grad():
        for head in (net.head_lam, net.head_alpha, net.head_db, net.head_s, net.head_cal):
            head.weight.normal_(0.0, 0.3)
            head.bias.normal_(0.0, 0.3)
    d = fixed_set(M, TRAIN_FAMILIES, 2, 80, seed=9).to_torch("cpu")
    out = run(net, M, d["z"], d["x0_hat"], RunConfig())
    kw = dict(mse_reference=100, cal_mask=None, label_weight=None)
    _, p_g = policykf_loss(out, d, LossWeights(), nll="gaussian", **kw)
    maha, logdet = nll_terms(d["x_true"], out.x, out.P)
    assert p_g["nll"] == float((0.5 * (maha + logdet)).sum(-1).mean())
    robust, p_r = policykf_loss(out, d, LossWeights(), nll="robust", **kw)
    assert p_r["nll"] != p_g["nll"]
    for k in ("mse", "label", "reg", "scale", "cal"):
        assert p_r[k] == p_g[k]
    robust.backward()
    for name, param in net.named_parameters():
        assert param.grad is not None and bool(torch.isfinite(param.grad).all()), name
        assert float(param.grad.abs().sum()) > 0.0, name
    with pytest.raises(ValueError, match="nll"):
        policykf_loss(out, d, LossWeights(), nll="huber", **kw)
