"""Zero-initialization identity property (design v1 §5.2): after identity_init, PolicyKF matches standard KF bitwise.

Standard KF is implemented independently in this file using only kf_primitives (kfcreate / kfpredict / kfupdate,
Torch backend, hidden batch axis, nominal Q0 and R0), compared bitwise against policykf.core.run.run. CUDA cases
fail rather than skip when CUDA is unavailable.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from policykf.core.kf_primitives import kfcreate, kfpredict, kfupdate, matrix_ops
from policykf.core.net import PolicyKFNet
from policykf.core.run import make_consts, run
from policykf.core.state import RunConfig
from policykf.datagen.data import fixed_set
from policykf.datagen.model import trackset
from policykf.datagen.noise import TRAIN_FAMILIES

M = trackset()


def nominal_kf(z: torch.Tensor, x0_hat: torch.Tensor, device: str):
    """Standard KF: kfpredict(F, Q0) -> kfupdate(H, R0), returning per-step x+ [B,T,nx] and P+ [B,T,nx,nx]."""
    c = make_consts(M, PolicyKFNet(64), x0_hat, None, False)
    B, T = int(z.shape[0]), int(z.shape[1])
    m = matrix_ops("torch", (B,), device=device, compile_steps=False)
    kf = kfcreate(m, x0_hat, c.kf0.Pxk)
    active = torch.ones(B, dtype=torch.bool, device=device)
    xs, Ps = [], []
    for k in range(T):
        kf = kfpredict(m, kf, c.F, c.Q0)
        kf, _ = kfupdate(m, kf, z[:, k], active, Hk=c.H, Rk=c.R0)
        xs.append(kf.xk)
        Ps.append(kf.Pxk)
    return torch.stack(xs, 1), torch.stack(Ps, 1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_identity_init_bitwise_equals_nominal_kf(device: str) -> None:
    torch.manual_seed(0)
    data = fixed_set(M, TRAIN_FAMILIES, 6, 120, seed=7)          # 60 trajectories covering F1-F10
    d = data.to_torch(device)
    net = PolicyKFNet(64).to(device)
    # Keep GRU weights random and hidden state nonzero; zero-initialize only the four heads
    with torch.no_grad():
        out = run(net, M, d["z"], d["x0_hat"], RunConfig(pref_r0_scale=False, truncate=100))
        x_ref, P_ref = nominal_kf(d["z"], d["x0_hat"], device)

    assert np.array_equal(out.x.cpu().numpy(), x_ref.cpu().numpy())
    assert np.array_equal(out.P.cpu().numpy(), P_ref.cpu().numpy())
    assert torch.equal(out.lam, torch.ones_like(out.lam))
    assert torch.equal(out.alpha, torch.ones_like(out.alpha))
    assert torch.equal(out.b, torch.zeros_like(out.b))
    assert torch.equal(out.s, torch.ones_like(out.s))
    assert int(out.status.abs().sum()) == 0
    assert out.x.dtype == torch.float64 and net.gru.weight_ih.dtype == torch.float32


def test_identity_holds_for_arbitrary_finite_features() -> None:
    """With zero-initialized heads, any finite features and hidden states map to exact identity outputs."""
    torch.manual_seed(1)
    net = PolicyKFNet(64)
    feat = 50.0 * torch.randn(256, 23)
    h = net.init_hidden(256, "cpu") + torch.randn(256, net.layers * net.hidden)
    out, h_new = net(feat, h)
    assert torch.count_nonzero(h_new) > 0
    for t in (out.log_lam, out.log_alpha, out.db_unit, out.log_s):
        assert bool((t == 0).all())
    assert torch.equal(torch.exp(out.log_lam.double()), torch.ones(256, M.nz, dtype=torch.float64))


def test_head_parameterization_ranges_and_slope() -> None:
    """Overshoot near lambda <= 1 is only O(e^{-c}), saturated ends reach lam_min/alpha_max, and derivatives at identity are nonzero."""
    from policykf.core.net import ALPHA_MAX, LAM_MIN, SHIFT_C, shifted_unit

    a = torch.linspace(-60, 60, 2001, dtype=torch.float32, requires_grad=True)
    u = shifted_unit(a)
    assert bool(torch.isfinite(u).all())
    assert float(u.min()) >= -np.exp(-SHIFT_C) - 1e-6 and float(u.max()) <= 1.0
    lam = np.exp(np.log(LAM_MIN) * u.detach().numpy())
    alpha = np.exp(np.log(ALPHA_MAX) * u.detach().numpy())
    assert lam.min() == pytest.approx(LAM_MIN, rel=1e-4)
    assert alpha.max() == pytest.approx(ALPHA_MAX, rel=1e-4)
    z = torch.zeros(1, requires_grad=True)
    shifted_unit(z).sum().backward()
    assert float(z.grad) == pytest.approx(float(torch.sigmoid(torch.tensor(-SHIFT_C))), rel=1e-6)
