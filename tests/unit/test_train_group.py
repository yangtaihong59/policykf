"""Independent candidates with distinct shuffles/budgets, per-candidate early stopping, and transactional recovery."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest
import torch

from policykf.core.checkpoint import load_checkpoint
from policykf_bench.finetune.group import train_group
from policykf_bench.finetune.pool import load_pool, train_pool
from tests.unit import test_train_pool as pool_fixtures


@pytest.fixture
def group_case(tmp_path):
    return pool_fixtures.pool_case.__wrapped__(tmp_path)


def prepare(pool_case, monkeypatch):
    root, recipe, _ = pool_case
    model, data, cell = load_pool("tiny", root)
    import policykf_bench.finetune.group as group
    import policykf_bench.finetune.pool as single

    monkeypatch.setattr(single, "load_pool", lambda name: (model, data, cell))
    monkeypatch.setattr(group, "load_pool", lambda name: (model, data, cell))
    rows = []
    for i in range(2):
        r = deepcopy(recipe)
        r["optim"].update(lr=(i + 1) * 1e-4, epochs=2 + i)
        r["early_stop"]["patience"] = 9
        rows.append(dict(name=f"candidate-{i}", seed=123 + i, recipe=r))
    return root, rows


def test_grouped_training_matches_each_curve_checkpoint_and_update_budget(group_case, monkeypatch):
    from policykf_bench.finetune.pool import verify_stop

    root, rows = prepare(group_case, monkeypatch)
    train_group(rows, root / "group")
    for c in rows:
        train_pool(c["recipe"], c["seed"], root / c["name"])
        directory = root / "group" / c["name"]
        summary = json.loads((directory / "summary.json").read_text())
        cap = c["recipe"]["optim"]["epochs"] * 3
        verify_stop(dict(expected_updates=cap), directory, summary)
        assert summary["updates"] == cap
        a = [json.loads(x) for x in (directory / "train_log.jsonl").read_text().splitlines()]
        b = [json.loads(x) for x in (root / c["name"] / "train_log.jsonl").read_text().splitlines()]
        assert len(a) == len(b)
        for left, right in zip(a, b, strict=True):
            assert left["holdout"]["armse_m"] == pytest.approx(
                right["holdout"]["armse_m"], rel=1e-6
            )
            assert left["lr"] == right["lr"]
        left, _ = load_checkpoint(directory / "best.pt")
        right, _ = load_checkpoint(root / c["name"] / "best.pt")
        for k, value in left.state_dict().items():
            torch.testing.assert_close(value, right.state_dict()[k], rtol=2e-5, atol=2e-6)


def test_epoch_checkpoint_resumes_exactly_with_independent_stopping(group_case, monkeypatch):
    from policykf_bench.finetune.pool import verify_stop

    root, rows = prepare(group_case, monkeypatch)
    train_group(rows, root / "reference")
    import policykf_bench.finetune.group as group

    original = group.group_errors
    calls = []

    def interrupted(*args):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("synthetic interrupted second epoch before commit")
        return original(*args)

    monkeypatch.setattr(group, "group_errors", interrupted)
    with pytest.raises(RuntimeError, match="synthetic interrupted"):
        train_group(rows, root / "resumed")
    monkeypatch.setattr(group, "group_errors", original)
    train_group(rows, root / "resumed", resume=True)
    a, b = [
        torch.load(root / d / "group-last.pt", map_location="cpu", weights_only=False)
        for d in ["reference", "resumed"]
    ]
    assert a["fingerprint"] == b["fingerprint"] and a["epoch"] == b["epoch"] == 3
    for k in a["state_dict"]:
        assert torch.equal(a["state_dict"][k], b["state_dict"][k]), k
    for c in rows:
        d = root / "resumed" / c["name"]
        summary = json.loads((d / "summary.json").read_text())
        verify_stop(dict(expected_updates=c["recipe"]["optim"]["epochs"] * 3), d, summary)
    assert [s["updates"] for s in b["states"]] == [6, 9]


def test_one_candidates_holdout_stop_does_not_advance_its_optimizer(group_case, monkeypatch):
    import numpy as np

    import policykf_bench.finetune.group as group
    from policykf_bench.finetune.pool import verify_stop

    root, rows = prepare(group_case, monkeypatch)
    for c in rows:
        c["recipe"]["optim"]["epochs"] = 3
        c["recipe"]["early_stop"]["patience"] = 1
    calls = []

    def controlled_holdout(*args):
        epoch = len(calls)
        calls.append(epoch)
        # Candidate 0 worsens after epoch 0; candidate 1 keeps improving. Isolates early-stop control without simulating network math.
        return np.stack([np.full((2, 4), 1.0 if not epoch else 4.0), np.full((2, 4), 0.25**epoch)])

    monkeypatch.setattr(group, "group_errors", controlled_holdout)
    train_group(rows, root / "stopped")
    last = torch.load(root / "stopped/group-last.pt", weights_only=False, map_location="cpu")
    assert [s["updates"] for s in last["states"]] == [3, 9]
    assert [s["last_epoch"] for s in last["schedulers"]] == [3, 9]
    for i, c in enumerate(rows):
        path = root / "stopped" / c["name"]
        s = json.loads((path / "summary.json").read_text())
        verify_stop(dict(expected_updates=9), path, s)
        assert s["early_stopped"] == (i == 0)
