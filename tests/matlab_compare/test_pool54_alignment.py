"""Alignment framework contract tests and opt-in local pool54 Octave/C verification.

Run always-on contract tests (no external files needed)::

    pytest tests/matlab_compare/test_pool54_alignment.py -q

Run opt-in local Octave/C pool54 alignment check::

    POLICYKF_POOL54_REF_DIR=/path/to/pool54-ref \
    POLICYKF_POOL54_LIMIT=60 \
    POLICYKF_POOL54_FAMILIES=F1 \
    pytest tests/matlab_compare/test_pool54_alignment.py -q
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from tests.matlab_compare.alignment import (
    POOL54_ALGORITHMS,
    AlignmentTier,
    MethodAlignmentSpec,
    assert_rollout_aligned,
    assert_teacher_forced_aligned,
    compare_pool_err2,
    compute_err2,
    load_pool54_configs,
    load_pool54_family_data,
    load_pool54_ref_err2,
    resolve_algorithm_key,
)

from policykf.datagen.model import trackset
from policykf.datagen.noise import NoiseSpec
from policykf.datagen.sim import trajsim
from policykf_bench.baselines import BaselineResult

FAMILIES_15 = tuple([f"F{i}" for i in range(1, 15)] + ["F10m"])


def _ref_root() -> Path | None:
    raw = os.environ.get("POLICYKF_POOL54_REF_DIR", "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


def _selected_families() -> tuple[str, ...]:
    raw = os.environ.get("POLICYKF_POOL54_FAMILIES", "F1").strip()
    if raw.upper() == "ALL":
        return FAMILIES_15
    return tuple(f.strip() for f in raw.split(",") if f.strip())


def _traj_limit() -> int | None:
    raw = os.environ.get("POLICYKF_POOL54_LIMIT", "60").strip()
    if raw.lower() in ("", "all", "none", "0"):
        return None
    return int(raw)


def test_alignment_registry_invariants():
    """Every registered algorithm has a valid tier and consistent spec."""
    assert len(POOL54_ALGORITHMS) == 26
    implemented = [k for k, v in POOL54_ALGORITHMS.items() if v.runner is not None]
    pending = [k for k, v in POOL54_ALGORITHMS.items() if v.runner is None]
    assert len(implemented) == 26
    assert len(pending) == 0
    for key, spec in POOL54_ALGORITHMS.items():
        assert spec.key == key
        assert isinstance(spec.tier, AlignmentTier)
        if spec.runner is not None:
            assert spec.param_adapter is not None


def test_implemented_runners_accept_batched_P0():
    """All currently implemented pool54 Python runners accept per-trajectory P0 [B, nx, nx]."""
    M = trackset()
    tb = trajsim(M, NoiseSpec("F9", {}), T=10, B=2, rng=np.random.default_rng(7))
    P0_batch = np.stack([M.P0, 2.0 * M.P0], axis=0)
    for key, spec in POOL54_ALGORITHMS.items():
        if spec.runner is None:
            continue
        res = spec.runner(M, tb.z, tb.x0_hat, P0=P0_batch)
        assert isinstance(res, BaselineResult), key
        assert res.x.shape == (2, 10, 4), key
        assert res.P.shape == (2, 10, 4, 4), key
        assert np.isfinite(res.x).all() and np.isfinite(res.P).all(), key


def test_alignment_helpers_enforce_tiers():
    """Unit-test rollout, teacher-forced, and pool comparison helpers across all tiers."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal((2, 6, 4))
    P = np.broadcast_to(np.eye(4), (2, 6, 4, 4)).copy()
    res = BaselineResult(x=x, P=P, diag={"w": np.ones((2, 6))})

    assert_rollout_aligned(
        res, x.copy(), P.copy(), tier=AlignmentTier.BITWISE, ref_diag={"w": np.ones((2, 6))}
    )
    res_eps = BaselineResult(x=x + 1e-8, P=P, diag={})
    assert_rollout_aligned(res_eps, x, P, tier=AlignmentTier.TIGHT, rtol=1e-6, atol=1e-7)
    with pytest.raises(AssertionError):
        assert_rollout_aligned(res_eps, x, P, tier=AlignmentTier.BITWISE)

    checked = assert_teacher_forced_aligned(
        lambda xp, Pp, zk: (xp + zk[:, :1], Pp),
        x0_hat=np.zeros((2, 4)),
        P0=np.eye(4),
        z=np.ones((2, 6, 2)),
        ref_x=np.arange(1, 7, dtype=np.float64)[None, :, None] * np.ones((2, 6, 4)),
        ref_P=P,
    )
    assert checked == 12

    spec_tight = MethodAlignmentSpec("dummy", AlignmentTier.TIGHT, runner=None)
    e2 = np.full((4, 20), 9.0)
    ok = compare_pool_err2("dummy:default", "F1", e2, e2 * (1.0 + 1e-9), spec_tight)
    assert ok.passed and ok.finite_match and ok.n_div_py == ok.n_div_ref == 0
    bad = compare_pool_err2("dummy:default", "F1", e2, e2 * 1.05, spec_tight)
    assert not bad.passed and bad.failures


def test_pool54_local_reference_alignment():
    """Verify all currently implemented Python baselines against local Octave/C pool54 outputs."""
    ref_root = _ref_root()
    if ref_root is None:
        pytest.skip("Set POLICYKF_POOL54_REF_DIR to run local Octave/C pool54 alignment checks")

    configs = load_pool54_configs(ref_root)
    assert len(configs) == 54
    for cfg in configs:
        key = resolve_algorithm_key(cfg)
        assert key in POOL54_ALGORITHMS, f"Unregistered pool54 algorithm key: {key} ({cfg['id']})"

    families = _selected_families()
    limit = _traj_limit()
    failures: list[str] = []
    checked = 0

    for fam in families:
        model, z, x0_hat, x_true, P0f = load_pool54_family_data(ref_root, fam, limit=limit)
        for cfg in configs:
            key = resolve_algorithm_key(cfg)
            spec = POOL54_ALGORITHMS[key]
            if spec.runner is None:
                continue
            params = (
                spec.param_adapter(cfg["params"]) if spec.param_adapter else dict(cfg["params"])
            )
            with np.errstate(all="ignore"):
                res = spec.runner(model, z, x0_hat, P0=P0f, **params)
            py_err2 = compute_err2(res, x_true)
            ref_err2 = load_pool54_ref_err2(ref_root, cfg["id"], fam, limit=limit)
            rep = compare_pool_err2(cfg["id"], fam, py_err2, ref_err2, spec)
            checked += 1
            if not rep.passed:
                failures.append(f"{rep.config_id} [{rep.family}]: {'; '.join(rep.failures)}")

    assert checked > 0
    assert not failures, "Pool54 alignment failures:\n" + "\n".join(failures)
