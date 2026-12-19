"""Unit tests for ad-hoc local checkpoint evaluation (--extra-ckpt) in bench CLI and confirm_check."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from policykf.core.checkpoint import CHECKPOINT_SCHEMA, save_checkpoint, state_dict_sha256
from policykf.core.net import PolicyKFNet
from policykf_bench import pools as bench_pools
from policykf_bench.rollout import apply_extra_ckpts, load_experiment, plan


def _make_local_ckpt(
    path: Path, *, hidden: int = 32, layers: int = 2, seed: int = 2026311101
) -> Path:
    net = PolicyKFNet(hidden=hidden, layers=layers)
    sd = net.state_dict()
    save_checkpoint(
        path,
        {
            "schema": CHECKPOINT_SCHEMA,
            "net_config": net.config(),
            "state_dict": sd,
            "state_dict_sha256": state_dict_sha256(sd),
            "config": {
                "seed": seed,
                "model": {"r": 100.0},
                "recipe": {"name": "push03", "schema": "policykf.recipe.v1"},
            },
            "updates": 6400,
            "epoch": 200,
        },
    )
    return path


def _load_confirm_check_module():
    script = Path(__file__).resolve().parents[2] / "tools" / "confirm_check.py"
    spec = importlib.util.spec_from_file_location("confirm_check", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_extra_ckpt_validation():
    name, path = bench_pools.parse_extra_ckpt("my-w32=outputs/epoch_200.pt")
    assert name == "my-w32"
    assert path.name == "epoch_200.pt"

    with pytest.raises(ValueError, match="Expected NAME=PATH"):
        bench_pools.parse_extra_ckpt("no-equals-sign")
    with pytest.raises(ValueError, match="Invalid checkpoint name"):
        bench_pools.parse_extra_ckpt("bad/name=a.pt")
    with pytest.raises(ValueError, match="Empty checkpoint path"):
        bench_pools.parse_extra_ckpt("ok-name=")


def test_model_record_from_checkpoint_reads_metadata(tmp_path):
    ckpt = _make_local_ckpt(tmp_path / "epoch_200.pt", hidden=32, layers=2, seed=42)
    rec = bench_pools.model_record_from_checkpoint(ckpt)
    assert rec["width"] == 32
    assert rec["layers"] == 2
    assert rec["seed"] == 42
    assert rec["recipe"] == "push03"
    assert rec["status"] == "local"
    assert rec["updates"] == 6400
    assert rec["path"] == str(ckpt.resolve())
    assert rec["sha256"] == bench_pools.file_sha256(ckpt)


def test_apply_extra_ckpts_and_plan(tmp_path, monkeypatch):
    ckpt = _make_local_ckpt(tmp_path / "epoch_200.pt", hidden=16, layers=2, seed=7)
    exp_path = tmp_path / "exp.yaml"
    exp_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "name": "demo-local",
                "recipe": "push03",
                "models": ["W32-L2-resln-push03-2026311101"],
                "pools": ["prior-F1"],
                "arms": ["c100_fb"],
                "resources": {"workers": 2, "shard_size": 512, "device": "cpu"},
                "output_root": str(tmp_path / "out"),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "policykf_bench.rollout.get_pool",
        lambda cell: {
            "kind": "prior",
            "cell": cell,
            "n": 1024,
            "T": 400,
            "path": "x",
            "sha256": "a" * 64,
        },
    )

    base = load_experiment(exp_path)
    with pytest.raises(ValueError, match="requires at least one"):
        apply_extra_ckpts(base, [], only_extra=True)

    spec_both = apply_extra_ckpts(base, [f"my-w16={ckpt}"], only_extra=False)
    assert spec_both["models"] == ["W32-L2-resln-push03-2026311101", "my-w16"]

    spec_only = apply_extra_ckpts(base, [f"my-w16={ckpt}"], only_extra=True, name="my-w16-prior15")
    assert spec_only["models"] == ["my-w16"]
    assert spec_only["name"] == "my-w16-prior15"
    assert Path(spec_only["output"]).name == "my-w16-prior15"

    with pytest.raises(ValueError, match="already in use"):
        apply_extra_ckpts(base, [f"a={ckpt}", f"a={ckpt}"])
    with pytest.raises(ValueError, match="already in use"):
        apply_extra_ckpts(base, [f"W32-L2-resln-push03-2026311101={ckpt}"])

    jobs = plan(spec_only)
    assert len(jobs) == 2
    assert {j["identity"]["model"] for j in jobs} == {"my-w16"}
    assert jobs[0]["model"]["width"] == 16
    assert jobs[0]["model"]["sha256"] == bench_pools.file_sha256(ckpt)


def test_confirm_check_extra_ckpt_registers_model_and_writes_exp(tmp_path):
    mod = _load_confirm_check_module()
    fake_repo = tmp_path / "worktree"
    (fake_repo / "configs/experiments/paper").mkdir(parents=True)
    (fake_repo / "src/policykf_bench/datagen/seeds/B1").mkdir(parents=True)

    # Minimal pools.yaml, models.yaml and paper-seeds5.yaml in scratch repo
    (fake_repo / "configs/pools.yaml").write_text(
        yaml.safe_dump({"schema_version": 1, "forbidden": [], "pools": {}}),
        encoding="utf-8",
    )
    (fake_repo / "configs/models.yaml").write_text(
        yaml.safe_dump(
            {"schema_version": 1, "models": {"existing-m": {"path": "x", "sha256": "0" * 64}}}
        ),
        encoding="utf-8",
    )
    (fake_repo / "configs/experiments/paper/paper-seeds5.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "name": "paper-seeds5",
                "recipe": "push03",
                "models": ["existing-m"],
                "pools": ["B1"],
                "arms": ["c100_fb"],
                "compare": {"arms": ["c100_fb"], "baselines": {"B1": ["B1/GPB1"]}},
                "resources": {"workers": 2, "shard_size": 64, "device": "cpu"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (fake_repo / "src/policykf_bench/datagen/seeds/B1/sha256-confirm-python.txt").write_text(
        f"{'a' * 64}  selection-P_KL-0001.npz\n", encoding="utf-8"
    )
    manifest_src = tmp_path / "pools.manifest.json"
    manifest_src.write_text(json.dumps({"B1": {"path": "old", "records": []}}), encoding="utf-8")

    ckpt = _make_local_ckpt(tmp_path / "retrain.pt", hidden=32, layers=2, seed=2026311101)
    common = ["--repo", str(fake_repo), "--bench", "B1", "--manifest", str(manifest_src)]
    with pytest.raises(ValueError, match="already in use"):
        mod.main([*common, "--no-baselines", "--extra-ckpt", f"existing-m={ckpt}"])
    rc = mod.main(
        [
            "--repo",
            str(fake_repo),
            "--bench",
            "B1",
            "--manifest",
            str(manifest_src),
            "--no-baselines",
            "--extra-ckpt",
            f"retrain-w32={ckpt}",
            "--only-extra-ckpts",
        ]
    )
    assert rc == 0

    models_out = yaml.safe_load((fake_repo / "configs/models.yaml").read_text(encoding="utf-8"))
    assert "retrain-w32" in models_out["models"]
    entry = models_out["models"]["retrain-w32"]
    assert entry["width"] == 32
    assert entry["status"] == "local"
    assert entry["sha256"] == bench_pools.file_sha256(ckpt)

    exp_out = yaml.safe_load(
        (fake_repo / "configs/experiments/paper/confirm-check.yaml").read_text(encoding="utf-8")
    )
    assert exp_out["models"] == ["retrain-w32"]
    assert exp_out["compare"]["baselines"] == {}
