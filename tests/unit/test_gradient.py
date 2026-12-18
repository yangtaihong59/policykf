"""Gradients flow through kfupdate / kfpredict (design v1 §5.3, §10)."""

from __future__ import annotations

import torch

from policykf.core.net import PolicyKFNet
from policykf.core.run import run
from policykf.core.state import RunConfig
from policykf.datagen.data import fixed_set
from policykf.datagen.model import trackset
from policykf.datagen.noise import TRAIN_FAMILIES
from policykf.train.loss import LossWeights, policykf_loss

M = trackset()


def _random_net(seed: int) -> PolicyKFNet:
    torch.manual_seed(seed)
    net = PolicyKFNet(64)
    with torch.no_grad():
        for head in (net.head_lam, net.head_alpha, net.head_db, net.head_s, net.head_cal):
            head.weight.normal_(0.0, 0.3)
            head.bias.normal_(0.0, 0.3)
    return net


def _batch(T: int):
    return fixed_set(M, TRAIN_FAMILIES, 4, T, seed=11).to_torch("cpu")


def _grads(net: PolicyKFNet, T: int, truncate: int | None):
    d = _batch(T)
    net.zero_grad()
    out = run(net, M, d["z"], d["x0_hat"], RunConfig(pref_r0_scale=False, truncate=truncate))
    loss, _ = policykf_loss(out, d, LossWeights(), nll="robust", mse_reference=100,
                        cal_mask=None, label_weight=None)
    loss.backward()
    return out, {n: p.grad for n, p in net.named_parameters()}


def test_gradient_nonzero_and_finite_through_kf() -> None:
    net = _random_net(0)
    out, grads = _grads(net, 60, None)
    for name, g in grads.items():
        assert g is not None, name
        assert bool(torch.isfinite(g).all()), name
        assert float(g.abs().sum()) > 0.0, name
    # Network actually modifies KF inputs (not identity)
    assert float((out.lam - 1).abs().max()) > 1e-3
    assert float((out.alpha - 1).abs().max()) > 1e-3


def test_gradient_reaches_gru_only_through_kf_state() -> None:
    """With only L_nll + L_mse (no direct label terms on lambda/alpha), GRU still receives gradients: gradients flow through kfupdate."""
    from policykf.train.loss import LossWeights

    net = _random_net(1)
    d = _batch(80)
    out = run(net, M, d["z"], d["x0_hat"], RunConfig(pref_r0_scale=False))
    loss, _ = policykf_loss(out, d, LossWeights(mse=1.0, label=0.0, reg=0.0, scale=0.0),
                        nll="robust", mse_reference=100, cal_mask=None, label_weight=None)
    loss.backward()
    assert float(net.gru.weight_ih.grad.abs().sum()) > 0.0
    assert float(net.head_db.weight.grad.abs().sum()) > 0.0   # b affects loss only via z_eff
    assert float(net.head_s.weight.grad.abs().sum()) > 0.0    # s affects loss only via Qd, R_eff


def test_tbptt_truncation_keeps_gradients() -> None:
    net = _random_net(2)
    _, full = _grads(net, 250, None)
    full = {k: v.clone() for k, v in full.items()}
    _, trunc = _grads(net, 250, 100)
    for name, g in trunc.items():
        assert bool(torch.isfinite(g).all()), name
        assert float(g.abs().sum()) > 0.0, name
    # Truncation indeed cuts gradients across segments
    assert any(not torch.equal(full[k], trunc[k]) for k in full)


def test_identity_init_heads_receive_gradient() -> None:
    """Under identity initialization, head gradients are nonzero (nonzero derivative at identity), so training can leave the identity point."""
    torch.manual_seed(3)
    net = PolicyKFNet(64)
    _, grads = _grads(net, 60, None)
    for head in ("head_lam", "head_alpha", "head_db", "head_s"):
        assert float(grads[f"{head}.weight"].abs().sum()) > 0.0, head
        assert bool(torch.isfinite(grads[f"{head}.weight"]).all()), head


def test_posterior_covariance_symmetric_positive_definite() -> None:
    net = _random_net(4)
    d = fixed_set(M, TRAIN_FAMILIES, 8, 200, seed=5).to_torch("cpu")
    with torch.no_grad():
        out = run(net, M, d["z"], d["x0_hat"], RunConfig(pref_r0_scale=False, truncate=100))
    P = out.P
    assert P.dtype == torch.float64
    assert torch.equal(P, P.transpose(-1, -2))
    assert int(torch.linalg.cholesky_ex(P).info.abs().sum()) == 0
    assert float(torch.linalg.eigvalsh(P).min()) > 0.0
    assert int(out.status.abs().sum()) == 0
