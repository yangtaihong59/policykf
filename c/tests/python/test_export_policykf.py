"""Contract tests for reading nominal training R in blob v2 (without loading data or checkpoints)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "export_weights", Path(__file__).resolve().parents[2] / "tools/export_weights.py"
)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


@pytest.mark.parametrize(
    "config,expected",
    [
        ({"model": {"r": 100.0}}, 100.0),
        ({"nominal_model": {"R0": 10.0}}, 10.0),
        ({"nominal_model": {"R0": [[10.0, 0.0], [0.0, 10.0]]}}, 10.0),
    ],
)
def test_training_variance_schemas(config, expected):
    assert exporter.checkpoint_r_train({"config": config}) == expected


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"model": {"r": 0}},
        {"model": {"r": -1}},
        {"model": {"r": np.nan}},
        {"model": {"r": np.inf}},
        {"nominal_model": {"R0": [[1.0, 0.0], [0.0, 2.0]]}},
        {"nominal_model": {"R0": [[1.0, 0.1], [0.1, 1.0]]}},
        {"nominal_model": {"R0": [1.0, 1.0]}},
    ],
)
def test_missing_or_invalid_training_variance_rejected(config):
    with pytest.raises(ValueError):
        exporter.checkpoint_r_train({"config": config})
