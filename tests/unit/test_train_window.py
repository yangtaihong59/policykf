"""Fixed training windows, original prior errors, full-length holdout, and single-model vs. packed consistency."""
import json
from copy import deepcopy

import numpy as np
import pytest

from policykf.train.pool import load_pool, train_pool
from policykf.train.pool_group import train_group
from policykf.train.window import training_windows
from tests.unit import test_train_pool as fixtures


@pytest.fixture
def case(tmp_path):
    return fixtures.pool_case.__wrapped__(tmp_path)


def test_disabled_window_is_same_object_without_reading_records():
    data = {"z": np.ones((2, 4, 2))}
    result, lookup, record = training_windows(data, {}, np.array([0]), None)
    assert result is data and lookup is None and record is None


def test_fixed_starts_labels_and_original_prior_error(case):
    root, _, _ = case
    _, data, cell = load_pool("tiny", root)
    original = {k: v.copy() for k, v in data.items()}
    indices = np.arange(6)
    spec = dict(length=2, seed=7, initial_state="truth_previous_plus_original_prior_error")
    cropped, lookup, record = training_windows(data, cell, indices, spec)
    assert record["starts"] == [2, 1, 2, 2, 1, 2]
    assert lookup.tolist() == [0, 1, 2, 3, 4, 5, -1, -1]
    again, _, replay = training_windows(data, cell, indices, spec)
    assert record == replay
    for k, v in original.items():
        np.testing.assert_array_equal(data[k], v)
        np.testing.assert_array_equal(cropped[k], again[k])
    for row, start in enumerate(record["starts"]):
        np.testing.assert_array_equal(cropped["z"][row], original["z"][row, start:start+2])
        np.testing.assert_array_equal(cropped["meas_contam"][row],
                                      original["meas_contam"][row, start:start+2])
        with np.load(cell["records"][row]["path"]) as raw:
            expected = original["x_true"][row, start-1] + (
                original["x0_hat"][row] - raw["x0"].reshape(4))
        np.testing.assert_array_equal(cropped["x0_hat"][row], expected)


def test_start_zero_keeps_original_prior_and_invalid_length_rejected(case):
    root, _, _ = case
    _, data, cell = load_pool("tiny", root)
    spec = dict(length=4, seed=7, initial_state="truth_previous_plus_original_prior_error")
    cropped, _, record = training_windows(data, cell, np.arange(6), spec)
    assert record["starts"] == [0]*6
    np.testing.assert_array_equal(cropped["x0_hat"], data["x0_hat"][:6])
    with pytest.raises(ValueError, match="native trajectory length"):
        training_windows(data, cell, np.arange(6), dict(spec, length=5))


def test_window_group_matches_single_and_holdout_stays_full_length(case, monkeypatch):
    root, recipe, _ = case
    model, data, cell = load_pool("tiny", root)
    import policykf.train.pool as single
    import policykf.train.pool_group as group
    monkeypatch.setattr(single, "load_pool", lambda _: (model, data, cell))
    monkeypatch.setattr(group, "load_pool", lambda _: (model, data, cell))
    rows = []
    for i in range(2):
        r = deepcopy(recipe)
        r["data"]["window"] = dict(length=2, seed=7,
            initial_state="truth_previous_plus_original_prior_error")
        r["optim"].update(lr=(i+1)*1e-4, epochs=2)
        r["early_stop"]["patience"] = 9
        rows.append(dict(name=f"member-{i}", seed=123+i, recipe=r))
    train_group(rows, root/"group")
    for c in rows:
        train_pool(c["recipe"], c["seed"], root/c["name"])
        a, b = [json.loads((p/"config.json").read_text()) for p in
                [root/"group"/c["name"], root/c["name"]]]
        assert a["training_window"] == b["training_window"]
        assert a["training_window"]["holdout_T"] == 4
        assert not set(a["holdout_indices"]) & set(a["training_window"]["trajectory_indices"])
        for directory in [root/"group"/c["name"], root/c["name"]]:
            log = [json.loads(x) for x in (directory/"train_log.jsonl").read_text().splitlines()]
            assert len(log) == 2 and all(x["holdout"]["T"] == 4 for x in log)
        left, right = [json.loads((p/"summary.json").read_text())["best_holdout_armse_m"]
                       for p in [root/"group"/c["name"], root/c["name"]]]
        assert left == pytest.approx(right, rel=1e-6)
