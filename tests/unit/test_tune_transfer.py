"""Transfer input contract: target model, per-trajectory prior, and source-method dispatch."""

import numpy as np
import pytest
from scripts.tuning import tune_transfer as transfer


def fixture_values():
    model = dict(F=np.eye(4), H=np.eye(2, 4), Q0=3 * np.eye(4), R0=7 * np.eye(2), x0=np.arange(4))
    return model, np.ones((3, 2)), np.zeros(4), np.ones((3, 4))


def test_target_model_and_individual_prior_are_preserved():
    model, z, x0, truth = fixture_values()
    for p0 in (np.eye(4), 31 * np.eye(4)):
        fields = transfer.nominal_input(model, z, x0, truth, p0)
        for key in ("F", "H", "Q0", "R0"):
            np.testing.assert_array_equal(fields[key], model[key])
            np.testing.assert_array_equal(fields["lh_" + key], model[key])
        np.testing.assert_array_equal(fields["lh_P0"], p0)
        np.testing.assert_array_equal(fields["lh_truth"][:, 1:].T, truth)
        for i, scale in enumerate(transfer.Q_SCALES):
            np.testing.assert_array_equal(fields["Qk"][4 * i : 4 * i + 4], scale * model["Q0"])


def test_incompatible_measurement_is_explicit():
    model, z, x0, truth = fixture_values()
    with pytest.raises(ValueError, match="incompatible"):
        transfer.nominal_input(model, z[:, :1], x0, truth, np.eye(4))


def test_regular_dispatch_uses_source_home(monkeypatch):
    transfer._CELLS = {"target": {"home": "YH21", "kind": "native"}}

    def check(method, params, cell, ids):
        assert cell["home"] == "YH07"
        assert ids == [9]
        return np.zeros((1, 3))

    monkeypatch.setattr(transfer, "evaluate", check)
    i, errors, _, _ = transfer.trajectory(({}, {}, "YH07", "target", 9))
    assert i == 9 and errors.shape == (1, 3)
