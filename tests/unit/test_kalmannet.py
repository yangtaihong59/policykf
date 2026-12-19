"""KalmanNet / Adaptive KalmanNet baselines (B2 supplement): legacy checkpoint loading, finite bench interface, and shift equivariance."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from policykf_bench.baselines.learned import adaptive_kalmannet, kalmannet
from tests import _assets as P


def _ckpt(release_name: str, legacy_rel: str) -> str:
    """Search release assets (POLICYKF_ASSETS, downloaded via tools/fetch_assets.py) first, then legacy layout (POLICYKF_KN_V2_ROOT)."""
    assets = os.environ.get("POLICYKF_ASSETS", "")
    if assets and os.path.isfile(os.path.join(assets, release_name)):
        return os.path.join(assets, release_name)
    legacy = os.environ.get("POLICYKF_KN_V2_ROOT", "")
    return os.path.join(legacy, legacy_rel) if legacy else ""


CASES = [
    (
        kalmannet,
        _ckpt(
            "kn-v2-A-kalmannet-s2026311101-u00828.pt",
            "r5/returned/runs/kalmannet-formal/update-00828.pt",
        ),
    ),
    (
        adaptive_kalmannet,
        _ckpt(
            "kn-v2-A-adaptive-s2026311101-u00767.pt",
            "r9/returned/runs/Adaptive-adaptive-A-0118/update-00767.pt",
        ),
    ),
]


@pytest.mark.parametrize("mod,ckpt", CASES)
def test_os_checkpoint_runs_and_push_shifts_position(mod, ckpt):
    if not (ckpt and os.path.isfile(ckpt)):
        pytest.skip(
            "KalmanNet v2 checkpoint not found: run tools/fetch_assets.py --groups kn-v2 and set POLICYKF_ASSETS"
        )
    d = P.native("B3", 2)
    net = mod.load_checkpoint(ckpt)
    batch = dict(model=P._model(d), z=d["z"][:, :120], x0=d["x0_hat"])
    base = mod.run(net, batch)
    assert base["x"].shape == (2, 120, 4) and np.isfinite(base["x"]).all()
    pushed = mod.run(net, {**batch, "shift": np.array([[50.0, 0.0], [0.0, 50.0]])})
    assert np.array_equal(base["x"][:, :99], pushed["x"][:, :99])
    assert np.allclose(pushed["x"][0, 99, :2] - base["x"][0, 99, :2], [50.0, 0.0])


def test_adaptive_hyper_freezes_base_and_trains_only_hypernet():
    torch.manual_seed(0)
    net = adaptive_kalmannet.AdaptiveNet()
    assert {id(p) for p in net.trainable()} == {id(getattr(net, k)) for k in net.base_names()}
    net.enable_hyper()
    assert {id(p) for p in net.trainable()} == {id(p) for p in net.hyper.parameters()}
    assert all(not getattr(net, k).requires_grad for k in net.base_names())
    cm = net.hyper(torch.tensor([0.5, 2.0]))
    assert sum(g.shape[1] for g, _ in cm.values()) == adaptive_kalmannet.CM_SIZE == 364
