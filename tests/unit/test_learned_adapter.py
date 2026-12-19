"""Shared entry point for learned baselines: static dispatch, fixed denominator, and PolicyKF arm isolation."""

from __future__ import annotations

import numpy as np
import pytest

from policykf_bench import model_adapter as adapter
from policykf_bench.baselines import learned


@pytest.mark.parametrize("kind", learned.KINDS)
def test_dispatch_and_fixed_denominator(kind, monkeypatch, tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"test")
    sentinel = object()
    monkeypatch.setattr(adapter, "verify_file", lambda p, s: checkpoint)
    monkeypatch.setattr(learned, "load_checkpoint", lambda k, p: sentinel)
    x = np.zeros((2, 3, 4))
    x[1, 1, 0] = np.nan
    P = np.broadcast_to(np.eye(4), (2, 3, 4, 4)).copy()

    def run(k, model, batch):
        assert k == kind and model is sentinel
        return dict(x=x, P=P)

    monkeypatch.setattr(learned, "run", run)
    model = adapter.load_checkpoint(dict(kind=kind, path=str(checkpoint), sha256="test"))
    batch = dict(z=np.zeros((2, 3, 2)), truth=np.zeros_like(x))
    out = adapter.run(model, batch, "plain")
    assert out["err2_pos"].shape == (2, 3)
    assert out["finite"].tolist() == [True, False]
    assert out["P_rep"] is P
    assert not out["guard_trigger"].any()
    assert np.all(out["s"] == 1)
    with pytest.raises(ValueError, match="plain"):
        adapter.run(model, batch, "c100_fb")


def test_unknown_kind_rejected_before_loading(monkeypatch, tmp_path):
    monkeypatch.setattr(adapter, "verify_file", lambda p, s: tmp_path)
    with pytest.raises(ValueError, match="kind"):
        adapter.load_checkpoint(dict(kind="typo", path=str(tmp_path), sha256="test"))
    with pytest.raises(ValueError, match="kind"):
        learned.implementation("typo")
