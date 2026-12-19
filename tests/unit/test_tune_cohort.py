"""Fixed-cohort scheduling: time cap, bitwise prefix, and checkpoint cache without mirroring filter formulas."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pytest

from policykf_bench.tune import cohort


def _answer(method, params, cell, ids):
    time.sleep(params.get("delay", 0))
    return np.array([[ids[0], params["x"]]], dtype=float)


def test_budget_is_separate_and_children_are_reaped(monkeypatch):
    monkeypatch.setattr(cohort, "evaluate", _answer)
    before = set(__import__("multiprocessing").active_children())
    row = cohort.timed_worker(({}, {"x": 3}, {}, 7, 2.0))
    np.testing.assert_array_equal(row["errors"], [[7, 3]])
    assert row["status"] == "ok"
    pruned = cohort.timed_worker(({}, {"x": 3, "delay": 2}, {}, 7, 0.05))
    assert pruned["status"] == "budget_pruned" and pruned["errors"] is None
    assert pruned["seconds"] < 1
    assert set(__import__("multiprocessing").active_children()) == before


def test_interleaving_order_and_durable_resume(monkeypatch, tmp_path):
    monkeypatch.setattr(cohort, "evaluate", _answer)
    monkeypatch.setattr(cohort, "resource_guard", lambda path: None)
    groups = [dict(trial=i, params={"x": i}, phase="tpe") for i in range(2)]
    out, scratch = tmp_path / "out", tmp_path / "scratch"
    out.mkdir()
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("fork")) as pool:
        rows = cohort.evaluate_groups(pool, groups, {}, {}, 4, 2, 2.0, scratch, out, "full")
        for i, row in enumerate(rows):
            with np.load(row["path"]) as data:
                np.testing.assert_array_equal(data["err2_pos"], [[j, i] for j in range(4)])
        assert len(set(pid for row in rows for pid in row["pids"])) == 2
        resumed = cohort.evaluate_groups(pool, groups, {}, {}, 4, 2, 2.0, scratch, out, "full")
        assert resumed == rows


def test_boundary_preserves_legal_domain():
    space = dict(
        method={"name": "ASTF"},
        params={
            "N": dict(type="int", low=1, high=1000, default=50),
            "v": dict(type="float", low=2.01, high=1000, default=5),
            "tau": dict(type="float", low=0, high=0.99, default=0.15),
        },
    )
    expanded, changes = cohort.expand_boundary({"N": 1, "v": 2.01, "tau": 0.99}, space)
    assert expanded["params"]["N"]["low"] == 1
    assert expanded["params"]["v"]["low"] == pytest.approx(2.001)
    assert expanded["params"]["tau"]["high"] == pytest.approx(0.999)
    assert len(changes) == 2 and space["params"]["tau"]["high"] == 0.99


def test_prefix_adapter_keeps_original_reader_contract(monkeypatch):
    from policykf_bench.tune import evaluators

    batch = dict(z=np.arange(20).reshape(1, 10, 2), truth=np.arange(40).reshape(1, 10, 4))
    monkeypatch.setattr(evaluators, "_batch", lambda c, ids: batch)
    prefix = evaluators.truncated_batch({"evaluation_T": 2}, [0])
    assert prefix["z"].shape == (1, 2, 2) and batch["z"].shape == (1, 10, 2)
    np.testing.assert_array_equal(prefix["truth"], batch["truth"][:, :2])


def test_regular_entry_metadata_keeps_registered_population(monkeypatch):
    from policykf_bench.tune import evaluators

    original = dict(n=1000, T=100, records=[{"sha256": "unchanged"}])
    monkeypatch.setattr(evaluators, "get_pool", lambda name: original)
    cell = evaluators.pool_cell(dict(registry="YH07", home="YH07", input_root="/explicit"))
    assert cell["records"] is original["records"] and cell["input_root"] == "/explicit"
    assert "input_root" not in original
    with pytest.raises(ValueError, match="Unknown pool"):
        evaluators.pool_cell(dict(registry="YH07", n=1))


@pytest.mark.parametrize("crash_at", [4, 5])
def test_cohort_replay_after_crash_keeps_future_top5(monkeypatch, tmp_path, crash_at):
    """Simulate crash after cohort 2 full-fidelity results hit disk but before tell; replaying cohort 1 must not delete future top-5."""
    space = dict(
        method={"adapter": "python_baseline", "name": "synthetic"},
        params={"x": dict(type="float", low=0.5, high=3.0, default=1.0)},
    )
    spec = dict(
        seed=37, bootstrap_seed=43, max_trials=40, workers=2, scratch=str(tmp_path / "cache")
    )
    cell = dict(T=5, n=1000)
    calls = [0]
    crash = [True]

    def evaluate_groups(pool, groups, method, cell, n, T, limit, scratch, out, stage):
        rows = []
        for g in groups:
            report = out / "groups" / f"{stage}-{g['trial']}.json"
            if report.exists():
                row = json.loads(report.read_text())
                assert row["params"] == g["params"]
            else:
                value = 1 + (g["params"]["x"] - 1.1) ** 2
                path = scratch / f"{stage}-{g['trial']}-complete.npz"
                cohort._save_array(path, np.full((n, T), value**2))
                row = dict(
                    g,
                    stage=stage,
                    n=n,
                    T=T,
                    value=value,
                    metrics={"armse_m": value},
                    budget_pruned=False,
                    path=str(path),
                    sha256=cohort.file_sha256(path),
                )
                cohort.write_json(report, row)
            rows.append(row)
        calls[0] += 1
        if crash[0] and calls[0] == crash_at:
            raise RuntimeError("injected crash after second full group")
        return rows

    monkeypatch.setattr(cohort, "evaluate_groups", evaluate_groups)
    out = tmp_path / "out"
    out.mkdir()
    (out / "groups").mkdir()
    cohort.write_json(out / "calibration.json", {"low": {"limit": 1}, "full": {"limit": 1}})
    with pytest.raises(RuntimeError, match="injected crash"):
        cohort.run_cohort(spec, space, space["method"], cell, cell, out)
    crash[0] = False
    resumed = cohort.run_cohort(spec, space, space["method"], cell, cell, out)
    assert resumed["attempts"] == 40
    assert all(Path(row["retained_path"]).exists() for row in resumed["top5"])
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "groups").mkdir()
    cohort.write_json(clean / "calibration.json", {"low": {"limit": 1}, "full": {"limit": 1}})
    clean_spec = dict(spec, scratch=str(tmp_path / "clean-cache"))
    uninterrupted = cohort.run_cohort(clean_spec, space, space["method"], cell, cell, clean)
    assert resumed["chosen"] == uninterrupted["chosen"]
