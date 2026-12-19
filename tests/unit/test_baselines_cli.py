"""Unit and integration tests for configs/pool54.yaml, `python -m policykf_bench baselines`, and local baseline wiring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from policykf.datagen.model import trackset
from policykf.datagen.noise import NoiseSpec
from policykf.datagen.sim import trajsim
from policykf_bench.__main__ import main as cli_main
from policykf_bench.aggregate import _compare, baseline_errors
from policykf_bench.baselines import BASELINES
from policykf_bench.baselines.pool54 import (
    PROFILES,
    completed_baseline,
    config_slug,
    get_pool54_configs,
    load_pool54_spec,
    plan_baselines,
    resolve_config_spec,
    run_baselines,
)
from policykf_bench.pools import get_baseline, load_registry
from policykf_bench.report import SCHEMAS


def test_pool54_yaml_invariants_and_registry_match():
    spec = load_pool54_spec()
    cfgs = get_pool54_configs()
    assert len(cfgs) == 54
    ids = [c["id"] for c in cfgs]
    slugs = [c["slug"] for c in cfgs]
    assert len(set(ids)) == 54
    assert len(set(slugs)) == 54
    for c in cfgs:
        assert c["slug"] == config_slug(c["id"])
        assert c["algorithm"] in BASELINES, f"Missing runner in BASELINES: {c['algorithm']}"

    # Every slug matches the frozen prior54/F1/* keys in configs/baselines.yaml.
    reg = load_registry("baselines")["baselines"]
    f1_slugs = sorted(k.split("/")[-1] for k in reg if k.startswith("prior54/F1/"))
    assert sorted(slugs) == f1_slugs

    # All bench_homes and named_candidates resolve cleanly.
    for bench, bh in spec["bench_homes"].items():
        assert bench.startswith("B")
        for field in ("VB_default", "VB_tuned", "VB_tuned_legacy", "OM"):
            resolved = resolve_config_spec(bh[field], spec)
            assert resolved["algorithm"] in BASELINES
    for cname in spec["named_candidates"]:
        resolved = resolve_config_spec(cname, spec)
        assert resolved["algorithm"] in BASELINES


def test_plan_baselines_profiles_and_exp_dry_run(tmp_path, capsys):
    out_dir = tmp_path / "baselines-dry"

    # quick vs paper-core vs paper-full on bench suite
    jobs_q, _ = plan_baselines(suites=("bench",), profile="quick", out_dir=out_dir)
    jobs_core, _ = plan_baselines(suites=("bench",), profile="paper-core", out_dir=out_dir)
    jobs_full, _ = plan_baselines(suites=("bench",), profile="paper-full", out_dir=out_dir)
    jobs_nobayes, _ = plan_baselines(
        suites=("bench",), profile="paper-core", out_dir=out_dir, include_bayes=False
    )

    assert len(jobs_q) == 8 * 4  # KF, VB_default, VB_tuned, GPB1
    assert all(j["limit"] == PROFILES["quick"]["limit"] == 64 for j in jobs_q)
    assert len(jobs_core) == 8 * 4
    assert all(j["limit"] is None for j in jobs_core)
    # paper-full adds 8 R-gen + 5 R-prior = 13 expensive Bayes jobs
    assert len(jobs_full) == 8 * 4 + 8 + 5
    assert len(jobs_nobayes) == 8 * 3

    # --suite all in paper-full includes bench54 (432 keys)
    all_core, _ = plan_baselines(suites=("all",), profile="paper-core", out_dir=out_dir)
    all_full, _ = plan_baselines(suites=("all",), profile="paper-full", out_dir=out_dir)
    assert len(all_full) == len(all_core) + 13 + 8 * 54

    # CLI --exp --dry-run must select exact compare.baselines keys without creating output dir
    rc = cli_main(
        [
            "baselines",
            "--exp",
            "configs/experiments/paper/demo-lamcap.yaml",
            "--profile",
            "quick",
            "--out",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["writes"] is False
    assert payload["profile"] == "quick"
    assert payload["total_jobs"] == 8 * 3  # VB_tuned, VB_default, GPB1 per B1..B8
    assert not out_dir.exists()


def _write_synthetic_prior_pool(path: Path, n: int = 8, T: int = 20) -> None:
    model = trackset()
    tb = trajsim(
        model,
        NoiseSpec("F1", {"p": 0.05, "kappa": 100.0}),
        T=T,
        B=n,
        rng=np.random.default_rng(123),
    )
    p0f = np.broadcast_to(model.P0, (n, 4, 4)).copy()
    np.savez_compressed(
        path,
        z=tb.z,
        x0_hat=tb.x0_hat,
        x_true=tb.x_true,
        P0_filter=p0f,
        F=model.F,
        H=model.H,
        Q0=model.Q0,
        R0=model.R0,
        P0=model.P0,
        x0=model.x0,
    )


def _write_synthetic_temporal_pool(path: Path, n: int = 6, T: int = 20) -> None:
    model = trackset()
    tb = trajsim(model, NoiseSpec("F9", {}), T=T, B=n, rng=np.random.default_rng(456))
    np.savez_compressed(
        path,
        z=tb.z,
        x0_hat=tb.x0_hat,
        x_true=tb.x_true,
        model_F=model.F,
        model_H=model.H,
        model_Q0=model.Q0,
        model_R0=model.R0,
        model_P0=model.P0,
        model_x0=model.x0,
    )


def test_baselines_run_spawn_resume_corruption_and_compare(tmp_path):
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    _write_synthetic_prior_pool(assets_dir / "pool-prior-F1.npz", n=8, T=20)
    _write_synthetic_temporal_pool(
        assets_dir / "pool-temporal-dev-C1a_meas_d20_k1000_T200.npz", n=6, T=20
    )

    out_dir = tmp_path / "baselines-out"
    jobs, root = plan_baselines(
        suites=("prior54",),
        profile="quick",
        out_dir=out_dir,
        cells=("prior-F1",),
        configs=("KF-nominal:default", "Huber-KF:default", "MB:AM:p01"),
        limit=6,
        assets_dir=assets_dir,
    )
    assert len(jobs) == 3

    # Run with spawn multiprocessing (workers=2)
    records = run_baselines(jobs, root, workers=2, quiet=True)
    assert len(records) == 3
    assert all(not r["reused"] for r in records)
    assert len({r["pid"] for r in records}) >= 1
    assert (root / "events/baselines.json").is_file()

    # Check local get_baseline + baseline_errors
    key = "prior54/F1/KF-nominal_default"
    rec = get_baseline(key, baselines_dir=root, source="local")
    assert rec["baseline_source"] == "local"
    assert rec["n"] == 6 and rec["T"] == 20
    arr = baseline_errors(key, baselines_dir=root, source="local")
    assert arr.shape == (6, 20)
    assert np.isfinite(arr).all()

    # Resume must reuse verified artifacts without rewriting files
    mtimes_before = {r["path"]: Path(r["path"]).stat().st_mtime_ns for r in records}
    resumed = run_baselines(jobs, root, workers=2, quiet=True)
    assert all(r["reused"] for r in resumed)
    assert mtimes_before == {r["path"]: Path(r["path"]).stat().st_mtime_ns for r in resumed}

    # Changing limit without --force must reject identity mismatch; force=True overwrites
    jobs_n8, _ = plan_baselines(
        suites=("prior54",),
        profile="quick",
        out_dir=out_dir,
        cells=("prior-F1",),
        configs=("KF-nominal:default",),
        limit=8,
        assets_dir=assets_dir,
    )
    with pytest.raises(ValueError, match="identity changed"):
        completed_baseline(jobs_n8[0])
    overwritten = run_baselines(jobs_n8, root, workers=1, force=True, quiet=True)
    assert overwritten[0]["n"] == 8 and not overwritten[0]["reused"]

    # Temporal best_VB selection picks lowest ARMSE candidate and records underlying_method
    t_jobs, _ = plan_baselines(
        suites=("temporal",),
        profile="quick",
        out_dir=out_dir,
        cells=("temporal-C1a_meas_d20_k1000_T200",),
        configs=("best_VB",),
        limit=6,
        include_bayes=False,
        assets_dir=assets_dir,
    )
    assert len(t_jobs) == 1
    t_rec = run_baselines(t_jobs, root, workers=1, quiet=True)[0]
    assert t_rec["underlying_method"] in {
        "SWRKF-temporal",
        "SWVAKF-temporal",
        "VBAKF-PR-temporal",
    }
    assert set(t_rec["candidates"]) == {
        "SWRKF-temporal",
        "SWVAKF-temporal",
        "VBAKF-PR-temporal",
    }

    # bench.aggregate._compare reads local baselines cleanly and catches size mismatch
    spec_ok = {
        "pools": ["prior-F1"],
        "arms": ["c100_fb"],
        "compare": {
            "arms": [],
            "baselines": {"prior-F1": ["prior54/F1/Huber-KF_default"]},
        },
        "stats": {"bootstrap": False},
    }
    groups_ok = {
        ("W16", "c100_fb"): [{"identity": {"start": 0, "stop": 6}}],
    }
    arrays_ok = {("W16", "c100_fb"): np.full((6, 20), 2.0)}
    summaries_ok = [
        {
            "checkpoint": "W16",
            "arm": "c100_fb",
            "width": 16,
            "recipe": "push03",
            "seed": 1,
            "kind": "prior",
            "armse_m": float(np.sqrt(2.0)),
            "n": 6,
        }
    ]
    tables_ok = {k: [] for k in SCHEMAS}
    _compare(
        spec_ok,
        "prior-F1",
        groups_ok,
        arrays_ok,
        summaries_ok,
        tables_ok,
        baselines_dir=root,
        baseline_source="local",
    )
    assert len(tables_ok["wins"]) == 1
    assert tables_ok["wins"][0]["comparator"] == "Huber-KF:default"

    groups_too_big = {("W16", "c100_fb"): [{"identity": {"start": 0, "stop": 8}}]}
    with pytest.raises(ValueError, match="has 6 trajectories"):
        _compare(
            spec_ok,
            "prior-F1",
            groups_too_big,
            arrays_ok,
            summaries_ok,
            {k: [] for k in SCHEMAS},
            baselines_dir=root,
            baseline_source="local",
        )


def test_confirm_check_baseline_options(tmp_path):
    import importlib.util

    # Build minimal scratch repo layout for confirm_check.py
    scratch = tmp_path / "scratch-repo"
    (scratch / "configs/experiments/paper").mkdir(parents=True)
    (scratch / "configs/manifests").mkdir(parents=True)
    (scratch / "src/policykf_bench/datagen/seeds/B1").mkdir(parents=True)
    (scratch / "src/policykf_bench/datagen/seeds/B1/sha256-confirm.txt").write_text(
        "0" * 64 + "  traj_0000.npz\n", encoding="utf-8"
    )
    manifest_src = tmp_path / "pools.manifest.json"
    manifest_src.write_text(json.dumps({"B1": {"path": "$POLICYKF_ASSETS/old", "records": []}}))
    (scratch / "configs/experiments/paper/paper-seeds5.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "name": "paper-seeds5",
                "pools": ["B1", "B2"],
                "models": ["M1"],
                "arms": ["c100_fb"],
                "compare": {
                    "arms": ["c100_fb"],
                    "baselines": {"B1": ["B1/VB_tuned"], "B2": ["B2/VB_tuned"]},
                },
            }
        ),
        encoding="utf-8",
    )

    spec_mod = importlib.util.spec_from_file_location(
        "confirm_check", Path("tools/confirm_check.py")
    )
    assert spec_mod is not None and spec_mod.loader is not None
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    # --no-baselines clears compare.baselines
    rc = mod.main(
        [
            "--repo",
            str(scratch),
            "--bench",
            "B1",
            "--manifest",
            str(manifest_src),
            "--no-baselines",
        ]
    )
    assert rc == 0
    out_exp = yaml.safe_load(
        (scratch / "configs/experiments/paper/confirm-check.yaml").read_text(encoding="utf-8")
    )
    assert out_exp["compare"]["baselines"] == {}

    # --baselines-dir + --baseline-source records local comparator config and filters to selected benches
    bdir = tmp_path / "confirm-baselines"
    rc = mod.main(
        [
            "--repo",
            str(scratch),
            "--bench",
            "B1",
            "--manifest",
            str(manifest_src),
            "--baselines-dir",
            str(bdir),
            "--baseline-source",
            "local",
        ]
    )
    assert rc == 0
    out_exp = yaml.safe_load(
        (scratch / "configs/experiments/paper/confirm-check.yaml").read_text(encoding="utf-8")
    )
    assert out_exp["compare"]["baselines"] == {"B1": ["B1/VB_tuned"]}
    assert out_exp["compare"]["baselines_dir"] == str(bdir.resolve())
    assert out_exp["compare"]["baseline_source"] == "local"
