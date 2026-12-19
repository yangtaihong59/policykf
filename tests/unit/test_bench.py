"""Small-array contracts for fixed denominators, recovery boundaries, paired statistics, and fixed artifact protocol."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from policykf_bench.metrics import (
    consistency_arrays,
    consistency_metrics,
    nees,
    position_metrics,
    recovery_metrics,
    recovery_step,
    recovery_steps,
)
from policykf_bench.numbers import (
    check_ledger_sources,
    csv_sources,
    make_entry,
    read_ledger,
    write_ledger,
)
from policykf_bench.pools import check_forbidden, get_baseline, get_model, get_pool, load_registry
from policykf_bench.report import SCHEMAS, cell_rows, read_csv, write_csv
from policykf_bench.stats import (
    bootstrap_block,
    paired_bootstrap,
    ratio_interval,
    retention,
    seed_mean_retention,
    seed_summary,
    win_count,
)
from tests import _assets


def test_armse_is_time_average_of_population_rmse():
    ep = np.array([[0.0, 4.0], [0.0, 4.0]])
    result = position_metrics(ep)
    assert result["armse_m"] == 1.0
    assert result["mse_m2"] == 2.0
    assert result["armse_m"] != np.sqrt(ep.mean(1)).mean()


@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_nonfinite_keeps_whole_trajectory_and_denominator(invalid):
    ep = np.ones((3, 100))
    ep[1, 0] = invalid
    result = position_metrics(ep)
    assert result["n"] == 3 and result["T"] == 100
    assert result["n_nonfinite"] == result["n_divergent"] == 1
    assert result["armse_m"] == result["mse_m2"] == np.inf
    assert result["rmse_median_m"] == 1.0
    assert result["rmse_p95_m"] == np.inf


def test_state_nonfinite_and_last_50_strict_threshold():
    ep = np.zeros((4, 100))
    ep[0, :50] = (
        1e10  # Only inspect the last 50 steps; early large errors do not directly count as divergence.
    )
    ep[1, -50:] = 100**2
    ep[2, -50:] = 100.001**2
    result = position_metrics(ep, np.array([True, True, True, False]))
    assert result["n_nonfinite"] == 1
    assert result["n_divergent"] == 2


def test_p95_is_ceiling_rank():
    ep = np.arange(1.0, 22.0)[:, None] ** 2
    assert position_metrics(ep)["rmse_p95_m"] == 20.0


def test_recovery_threshold_equality_and_three_consecutive():
    assert recovery_step(np.array([100.0, 10.0, 10.0, 10.0])) == 1
    assert recovery_step(np.array([100.0, 10.0, 10.0, 11.0])) == 101
    assert recovery_step(np.array([100.0, 10.0, 11.0, 0.0, 0.0, 0.0])) == 3


def test_recovery_window_last_allowed_start_and_late_peak():
    curve = np.full(101, 20.0)
    curve[0] = 100.0
    curve[98:] = 10.0
    assert recovery_step(curve) == 98
    curve[99] = 200.0
    assert recovery_step(curve) == 101
    curve[20] = np.nan
    assert recovery_step(curve) == 101


def test_recovery_uses_extra_squared_error_at_index_99():
    baseline = np.full((2, 200), 17.0)
    ep = baseline.copy()
    ep[:, :99] += 1000.0  # Outside the window; does not contribute to peak.
    ep[0, 99] += 100.0
    ep[0, 100:103] += 10.0
    ep[1, 99:] += 50.0
    steps = recovery_steps(ep, baseline)
    np.testing.assert_array_equal(steps, [1, 101])
    assert recovery_metrics(steps) == dict(
        unrecovered=1, recovery_median_steps=51.0, recovery_mean_steps=51.0, unrecovered_ids="1"
    )


def test_recovery_does_not_clip_negative_extra_error():
    assert recovery_step(np.array([-1.0, -2.0, -3.0, -4.0])) == 1
    assert recovery_step(np.zeros(101)) == 1


def test_nees_and_reported_covariance_keep_invalid_points():
    error = np.ones((1, 4, 4))
    cov = np.broadcast_to(np.eye(4), (1, 4, 4, 4)).copy()
    reported = cov * 2
    cov[0, 1] = 0
    cov[0, 2, 0, 0] = -1
    error[0, 3] = np.nan
    values = consistency_arrays(error, cov, reported, np.zeros_like(error))
    np.testing.assert_array_equal(values[0, 0], [2.0, 4.0, 1.0, 2.0])
    assert np.isinf(values[0, 1, :2]).all()
    assert np.isinf(values[0, 2, :2]).all()
    assert np.isinf(values[0, 3]).all()
    summary = consistency_metrics(values[..., 0], 2)
    assert summary["denominator"] == 4 and summary["invalid_points"] == 3
    assert summary["coverage95_upper"] == 0.25
    assert summary["anees"] == np.inf
    diagnostics = {}
    nees(error, cov, diagnostics)
    assert diagnostics["total_points"] == 4
    assert diagnostics["nonfinite_input_points"] == 1


def test_paired_bootstrap_uses_whole_trajectories_and_fixed_order():
    a = np.arange(24.0, dtype=float).reshape(6, 4)
    b = a * 4
    seed = (20261110, 3)
    result = bootstrap_block(np.concatenate([a, b], 1), 2, seed, 0, count=3)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([*seed, 0])))
    weights = rng.multinomial(6, np.full(6, 1 / 6), size=3)
    expected = [np.sqrt(a[np.repeat(np.arange(6), w)].mean(0)).mean() for w in weights]
    np.testing.assert_allclose(result[:, 0], expected, rtol=2e-15, atol=0)
    np.testing.assert_array_equal(result[:, 1], result[:, 0] * 2)
    assert ratio_interval(result, [1], [0]) == dict(ci95_lower=2.0, ci95_upper=2.0)
    np.testing.assert_array_equal(
        paired_bootstrap([a], 2, blocks=1), bootstrap_block(a, 1, (20261118, 104, 2), 0)
    )


def test_strict_seed_mean_wins_and_range():
    assert win_count([[0.0, 2.0, 3.0], [2.0, 2.0, 3.0]], [1.0, 3.0, 2.0], ["a", "b", "c"]) == {
        "wins": 1,
        "total": 3,
        "cases": "b",
    }
    summary = seed_summary([1.0, 2.0, 3.0, 4.0, 5.0])
    assert summary["n_seeds"] == 5 and summary["mean"] == 3.0
    assert summary["min"] == 1.0 and summary["max"] == 5.0


def test_retention_keeps_negative_denominator_and_averages_before_ratio():
    assert retention(1.0, 0.0, 2.0)["retention"] == -1.0
    assert retention(1.0, 2.0, 1.0) == dict(
        gain_denominator=0.0, retention=None, zero_denominator=True, positive_full_gain=False
    )
    assert seed_mean_retention(10.0, [2.0, 6.0], [4.0, 8.0])["retention"] == 1.5
    assert seed_mean_retention(10.0, [2.0, 6.0], [4.0, 8.0])["retention"] != np.mean([8 / 6, 4 / 2])


def test_registry_and_guard_cover_lexical_mapped_and_symlink_paths(tmp_path, monkeypatch):
    from policykf_bench.pools import MissingManifestError, load_forbidden

    rules = load_forbidden()
    assert rules and all(set(rule) == {"label", "pattern"} for rule in rules)
    target = tmp_path / "test64" / "missing.npy"
    with pytest.raises(PermissionError):
        check_forbidden(target)
    monkeypatch.setenv("POLICYKF_DATA", str(target.parent))
    with pytest.raises(PermissionError):
        check_forbidden("$POLICYKF_DATA/missing.npy")
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(PermissionError):
        check_forbidden(link)
    try:
        pools = load_registry("pools")["pools"]
    except MissingManifestError:
        return
    required = {"kind", "cell", "path", "n", "T", "sha256", "P0", "R0"}
    assert pools and all(required <= set(record) for record in pools.values())
    assert get_pool("B7")["R0"] == [[10.0, 0.0], [0.0, 10.0]]


def test_static_registry_readers_preserve_original_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("POLICYKF_BASELINES_DIR", str(tmp_path / "empty-baselines"))
    model = get_model("W16-L2-resln-push03-2026311101")
    assert model["width"] == 16 and model["updates"] == 6400
    assert model["status"] == "active" and model["training_hardware"] == "RTX3090"
    baseline = get_baseline("B7/VB_tuned")
    assert baseline["n"] == 1000 and baseline["T"] == 1000
    assert baseline["storage"] == "npy"
    assert baseline["baseline_source"] == "release"
    assert baseline["path"].startswith("$POLICYKF_ASSETS/")
    _assets.assets_root()  # Path resolution requires POLICYKF_ASSETS; skips if unset
    assert Path(baseline["path_resolved"]).is_absolute()


def test_get_baseline_dual_source_local_first_and_explicit(tmp_path, monkeypatch):
    import json

    from policykf_bench.aggregate import baseline_errors
    from policykf_bench.pools import file_sha256
    from policykf_bench.storage import write_shard

    local_root = tmp_path / "local-baselines"
    monkeypatch.setenv("POLICYKF_BASELINES_DIR", str(local_root))
    monkeypatch.delenv("POLICYKF_BASELINE_SOURCE", raising=False)

    # 1. Absent local artifact -> auto falls back to Release; source="local" fails loudly.
    rel = get_baseline("B7/VB_tuned")
    assert rel["baseline_source"] == "release"
    assert rel["storage"] == "npy"
    with pytest.raises(FileNotFoundError, match="python -m policykf_bench baselines"):
        get_baseline("B7/VB_tuned", source="local")

    # 2. Write a verified local baseline artifact for B7/VB_tuned.
    err2 = np.full((64, 10), 4.0, dtype=np.float64)
    fin = np.ones(64, dtype=bool)
    npz_path = write_shard(local_root / "B7" / "VB_tuned.npz", {"err2_pos": err2, "finite": fin})
    sidecar = {
        "status": "completed",
        "key": "B7/VB_tuned",
        "cell": "B7",
        "method": "VB_tuned",
        "n": 64,
        "T": 10,
        "storage": "local_npz",
        "error_key": "err2_pos",
        "finite_key": "finite",
        "sha256": file_sha256(npz_path),
    }
    npz_path.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")

    # 3. auto prefers local; release explicitly reads Release registry.
    loc = get_baseline("B7/VB_tuned")
    assert loc["baseline_source"] == "local"
    assert loc["storage"] == "local_npz"
    assert loc["n"] == 64 and loc["T"] == 10
    np.testing.assert_array_equal(baseline_errors("B7/VB_tuned"), err2)

    forced_rel = get_baseline("B7/VB_tuned", source="release")
    assert forced_rel["baseline_source"] == "release"
    assert forced_rel["storage"] == "npy"
    assert forced_rel["path"].startswith("$POLICYKF_ASSETS/")

    # 4. Env var POLICYKF_BASELINE_SOURCE=release overrides default auto.
    monkeypatch.setenv("POLICYKF_BASELINE_SOURCE", "release")
    assert get_baseline("B7/VB_tuned")["baseline_source"] == "release"
    monkeypatch.setenv("POLICYKF_BASELINE_SOURCE", "local")
    assert get_baseline("B7/VB_tuned")["baseline_source"] == "local"

    # 5. Local-only key (not in configs/baselines.yaml) works under local/auto.
    extra_npz = write_shard(
        local_root / "B1" / "pool54" / "KF-nominal_default.npz",
        {"err2_pos": err2[:8], "finite": fin[:8]},
    )
    extra_npz.with_suffix(".json").write_text(
        json.dumps(
            {
                "status": "completed",
                "key": "B1/pool54/KF-nominal_default",
                "cell": "B1",
                "method": "KF-nominal_default",
                "n": 8,
                "T": 10,
                "sha256": file_sha256(extra_npz),
            }
        ),
        encoding="utf-8",
    )
    extra_rec = get_baseline("B1/pool54/KF-nominal_default", source="local")
    assert extra_rec["baseline_source"] == "local"
    assert baseline_errors("B1/pool54/KF-nominal_default", source="local").shape == (8, 10)

    # 6. Tampering triggers SHA-256 verification failure.
    npz_path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        baseline_errors("B7/VB_tuned", source="local")


def test_all_fixed_tables_roundtrip_and_dry_run(tmp_path):
    for table, fields in SCHEMAS.items():
        row = dict.fromkeys(fields, None)
        directory = tmp_path / table
        path = write_csv(directory, table, [row], dry_run=True)
        assert not directory.exists()
        assert write_csv(directory, table, [row]) == path
        assert read_csv(directory, table) == [row]
    with pytest.raises(ValueError):
        write_csv(tmp_path, "cells", [{"unexpected": 1}])


def test_fixed_csv_numbers_have_verifiable_sources(tmp_path):
    identity = dict(
        checkpoint="W16",
        arm="c100_fb",
        cell="sample",
        kind="native",
        width=16,
        seed="seed_mean",
        recipe="push03",
    )
    rows = cell_rows(identity, dict(n=2, T=3, armse_m=2.5, mse_m2=9.0))
    write_csv(tmp_path, "cells", rows)
    values, sources = csv_sources(tmp_path, "cells", {"metric": "armse_m"}, "value")
    entry = make_entry("N00001", values, sources, unit="m")
    path = tmp_path / "numbers-ledger.csv"
    assert write_ledger(path, [entry], dry_run=True) == path and not path.exists()
    write_ledger(path, [entry])
    assert read_ledger(path) == [entry]
    assert check_ledger_sources(read_ledger(path)) == dict(entries=1, source_csvs=1, references=1)
    rows[0]["value"] = 99.0
    write_csv(tmp_path, "cells", rows)
    with pytest.raises(ValueError, match="source mismatch"):
        check_ledger_sources(read_ledger(path))
