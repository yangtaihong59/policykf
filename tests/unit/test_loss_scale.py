"""L_scale: clean-step supervision of the s head on q_scale/r_scale (design v1 §6, v3 revision)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from policykf.core.net import PolicyKFNet
from policykf.core.run import run
from policykf.core.state import RunConfig
from policykf.datagen.data import family_batch
from policykf.datagen.model import trackset
from policykf.train.loss import LossWeights, policykf_loss, scale_loss

M = trackset()
T = 80


def _batch(fam: str, B: int = 16, seed: int = 0) -> dict[str, torch.Tensor]:
    return family_batch(M, fam, B, T, np.random.default_rng(seed)).to_torch("cpu")


def _true_s(d: dict[str, torch.Tensor]) -> torch.Tensor:
    """Ground-truth s: s_R[k] = r_scale[k] (equal across channels), s_Q[k] = exp(mean log q_scale[k+1])."""
    r = d["r_scale"]
    sq = torch.exp(torch.log(d["q_scale"]).mean(-1))                     # [B,T]
    sq = torch.cat([sq[:, 1:], sq[:, -1:]], dim=1)                       # Final-step s_Q is unsupervised
    return torch.stack([sq, r[..., 0]], dim=-1)


def _loss(s: torch.Tensor, d: dict[str, torch.Tensor]) -> torch.Tensor:
    return scale_loss(s, d["meas_contam"], d["proc_contam"], d["q_scale"], d["r_scale"], None)


def test_f9_identity_scale_zero() -> None:
    d = _batch("F9")
    assert torch.all(d["q_scale"] == 1) and torch.all(d["r_scale"] == 1)
    s = torch.ones(16, T, 2, dtype=torch.float64)
    assert torch.all(_loss(s, d) == 0)
    assert float(_loss(s * 2.0, d).min()) > 0


def test_f7_true_scale_zero_identity_positive() -> None:
    d = _batch("F7", seed=3)
    assert not d["meas_contam"].any() and not d["proc_contam"].any()
    assert torch.equal(d["r_scale"][..., 0], d["r_scale"][..., 1])
    l_true = _loss(_true_s(d), d)
    assert float(l_true.abs().max()) < 1e-20
    l_one = _loss(torch.ones(16, T, 2, dtype=torch.float64), d)
    assert bool((l_one > 0).all())
    # Theoretical value: sum_k sum_i log^2(r_scale) + sum_{k>=1} (mean log q_scale)^2
    lr = (torch.log(d["r_scale"]) ** 2).sum((-1, -2))
    lq = (torch.log(d["q_scale"][:, 1:]).mean(-1) ** 2).sum(-1)
    assert torch.allclose(l_one, lr + lq, rtol=1e-12)


def test_contaminated_steps_do_not_contribute() -> None:
    d = _batch("F10", B=32, seed=5)                              # F1+F2 combined with F5/F6/F7
    mc, pc = d["meas_contam"].any(-1), d["proc_contam"]
    assert mc.any() and pc.any()
    s = _true_s(d)
    base = _loss(s, d)
    assert float(base.abs().max()) < 1e-20
    s2 = s.clone()
    s2[..., 1] = torch.where(mc, 50.0, s2[..., 1])                # Perturb s_R on contaminated measurement steps
    pc_next = torch.cat([pc[:, 1:], torch.zeros_like(pc[:, :1])], dim=1)
    s2[..., 0] = torch.where(pc_next, 0.01, s2[..., 0])           # Next-step process contamination -> perturb s_Q
    s2[:, -1, 0] = 7.0                                            # Final-step s_Q is unsupervised
    assert float(_loss(s2, d).abs().max()) < 1e-20
    s3 = s.clone()
    s3[..., 1] = torch.where(mc, s3[..., 1], 2.0)                 # Perturbing clean steps -> contributes to loss
    assert float(_loss(s3, d).min()) > 0


def test_policykfloss_scale_part_and_gradient() -> None:
    torch.manual_seed(0)
    net = PolicyKFNet(64)
    with torch.no_grad():
        for head in (net.head_lam, net.head_alpha, net.head_db, net.head_s, net.head_cal):
            head.weight.normal_(0.0, 0.3)
            head.bias.normal_(0.0, 0.3)
    d = _batch("F7", B=8, seed=7)
    out = run(net, M, d["z"], d["x0_hat"], RunConfig(pref_r0_scale=False))
    only = LossWeights(mse=0.0, label=0.0, reg=0.0, scale=1.0, cal=0.0)
    kw = dict(nll="robust", mse_reference=100, cal_mask=None, label_weight=None)
    loss, parts = policykf_loss(out, d, only, **kw)
    full, parts_full = policykf_loss(out, d, LossWeights(), **kw)
    assert parts["scale"] > 0 and parts["scale"] == pytest.approx(parts_full["scale"])
    assert parts_full["total"] == pytest.approx(
        parts_full["nll"] + parts_full["mse"] + 0.5 * parts_full["label"]
        + 0.1 * parts_full["reg"] + 0.5 * parts_full["scale"] + 1.0 * parts_full["cal"],
        rel=1e-9)
    (loss - parts["nll"]).backward()          # Subtract constant NLL to leave only L_scale gradient path
    g = net.head_s.weight.grad
    assert g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0
