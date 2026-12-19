"""Explicit GPU micro-fixture: forward/backward of packed full-graph execution and real AdamW updates vs. individual networks."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest
import torch
from tests.unit import test_train_group as group_fixtures

from policykf.core.checkpoint import load_checkpoint
from policykf_bench.finetune.group import train_group
from policykf_bench.finetune.pool import train_pool

pytestmark = pytest.mark.cuda


@pytest.fixture
def cuda_case(tmp_path):
    return group_fixtures.group_case.__wrapped__(tmp_path)


def test_grouped_cuda_graph_training_matches_independent_graphs(cuda_case, monkeypatch):
    assert torch.cuda.is_available(), "GPU contract must neither skip nor fall back"
    root, rows = group_fixtures.prepare(cuda_case, monkeypatch)
    for row in rows:
        row["recipe"]["device"] = "cuda:0"
        row["recipe"]["compile"] = "fused-kf"
    train_group(rows, root / "group")
    for c in rows:
        train_pool(deepcopy(c["recipe"]), c["seed"], root / c["name"])
        a = root / "group" / c["name"]
        b = root / c["name"]
        left, _ = load_checkpoint(a / "best.pt")
        right, _ = load_checkpoint(b / "best.pt")
        for k, value in left.state_dict().items():
            torch.testing.assert_close(value, right.state_dict()[k], rtol=1e-4, atol=1e-5)
        x, y = [json.loads((p / "summary.json").read_text()) for p in [a, b]]
        assert x["best_update"] == y["best_update"] and x["updates"] == y["updates"]
        assert x["best_holdout_armse_m"] == pytest.approx(y["best_holdout_armse_m"], abs=1e-4)
