"""Trajectory simulation contract: state recursion, measurement equation, NPZ round-trip, and initial estimate distribution."""

from __future__ import annotations

import numpy as np
import pytest

from policykf.datagen.model import trackset
from policykf.datagen.noise import NoiseSpec, noiseset, paper_specs
from policykf.datagen.sim import TrajBatch, trajsim

M = trackset()


def test_trackset_constants():
    assert np.array_equal(M.F, [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]])
    assert np.array_equal(M.H, [[1, 0, 0, 0], [0, 1, 0, 0]])
    assert np.allclose(
        M.Q0,
        0.5
        * np.array(
            [[1 / 3, 0, 1 / 2, 0], [0, 1 / 3, 0, 1 / 2], [1 / 2, 0, 1, 0], [0, 1 / 2, 0, 1]]
        ),
    )
    assert np.array_equal(M.R0, 100 * np.eye(2)) and np.array_equal(M.x0, [0, 0, 10, 10])
    assert np.array_equal(M.P0, np.diag([1e4, 1e4, 100, 100]))
    for a in (M.F, M.H, M.Q0, M.R0, M.P0, M.x0):
        assert a.dtype == np.float64


def test_state_recursion_and_measurement():
    tb = trajsim(
        M,
        NoiseSpec(
            "F10",
            {
                "proc": {"p": 0.2, "kappa": 500.0},
                "meas": {"p": 0.2, "kappa": 500.0},
                "combo": "F6",
                "extra": {"a": 0.5},
            },
        ),
        50,
        16,
        np.random.default_rng(0),
    )
    w, x = tb.noise.w, tb.x_true
    # Manual first step: x_true[:,0] = F·x0 + w[:,0]
    px, py, vx, vy = M.x0
    first = np.stack(
        [px + vx + w[:, 0, 0], py + vy + w[:, 0, 1], vx + w[:, 0, 2], vy + w[:, 0, 3]], axis=-1
    )
    assert np.array_equal(x[:, 0], first)
    for k in range(1, 50):
        assert np.array_equal(x[:, k], x[:, k - 1] @ M.F.T + w[:, k])
    assert np.array_equal(tb.z, x @ M.H.T + tb.noise.v)


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    specs = tuple(noiseset("F5", rng, M, 120) for _ in range(12))
    for spec in (specs, paper_specs()["P_MULTI"]):
        T = 120 if isinstance(spec, tuple) else 1000
        tb = trajsim(M, spec, T, 12, np.random.default_rng(2))
        tb.save(tmp_path / "b.npz")
        tb2 = TrajBatch.load(tmp_path / "b.npz")
        for name in ("x_true", "z", "x0_hat"):
            a, b = getattr(tb, name), getattr(tb2, name)
            assert a.dtype == b.dtype and np.array_equal(a, b)
        for name in tb.noise.__dataclass_fields__:
            a, b = getattr(tb.noise, name), getattr(tb2.noise, name)
            if a is None:
                assert b is None, name
            else:
                assert a.dtype == b.dtype and np.array_equal(a, b), name
        for name in ("F", "H", "Q0", "R0", "P0", "x0"):
            assert np.array_equal(getattr(tb.model, name), getattr(tb2.model, name))
        assert (tb.model.T, tb.model.nx, tb.model.nz) == (tb2.model.T, tb2.model.nx, tb2.model.nz)
        assert tb2.spec == tb.spec


def test_x0_hat_covariance():
    tb = trajsim(M, NoiseSpec("F9", {}), 2, 20000, np.random.default_rng(3))
    d = tb.x0_hat - M.x0
    C = d.T @ d / d.shape[0]
    for i in range(4):
        assert abs(C[i, i] - M.P0[i, i]) / M.P0[i, i] < 0.05
    corr = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
    assert np.all(np.abs(corr - np.eye(4)) < 0.03)
    assert np.all(np.abs(d.mean(0)) < 3 * np.sqrt(np.diag(M.P0) / d.shape[0]))


@pytest.mark.parametrize("with_latents", [False, True])
def test_optional_skew_latents_roundtrip(tmp_path, with_latents):
    spec = NoiseSpec("F8", {"p": 0.2, "nu": 3.0, "delta": (1.0, -1.0)})
    tb = trajsim(M, spec, 20, 4, np.random.default_rng(123), with_latents=with_latents)
    path = tmp_path / "latents.npz"
    tb.save(path)
    restored = TrajBatch.load(path)
    with np.load(path, allow_pickle=False) as arrays:
        for name in ("skew_precision", "skew_shift"):
            original = getattr(tb.noise, name)
            loaded = getattr(restored.noise, name)
            assert (f"noise_{name}" in arrays) == with_latents
            if with_latents:
                assert original is not None and loaded is not None
                assert original.dtype == loaded.dtype
                assert np.array_equal(original, loaded)
            else:
                assert original is None and loaded is None
