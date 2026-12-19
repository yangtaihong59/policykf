"""Tests for repository root discovery and root-variable path expansion."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from policykf.paths import (
    configs_dir,
    expand_root,
    is_rooted,
    repo_root,
    resource_path,
    resource_text,
    with_resource_locations,
)


def test_repo_root_prefers_env_var(monkeypatch, tmp_path):
    fake = tmp_path / "custom-repo"
    fake.mkdir()
    monkeypatch.setenv("POLICYKF_REPO", str(fake))
    assert repo_root() == fake.resolve()
    assert configs_dir() == fake.resolve() / "configs"


def test_repo_root_walks_up_from_cwd(monkeypatch, tmp_path):
    root = tmp_path / "myrepo"
    nested = root / "a" / "b"
    nested.mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "policykf"\n')
    monkeypatch.delenv("POLICYKF_REPO", raising=False)
    monkeypatch.chdir(nested)
    assert repo_root() == root.resolve()


def test_expand_root_and_resource_path(monkeypatch, tmp_path):
    assets = tmp_path / "assets"
    data = tmp_path / "data"
    monkeypatch.setenv("POLICYKF_ASSETS", str(assets))
    monkeypatch.setenv("POLICYKF_DATA", str(data))
    assert expand_root("$POLICYKF_ASSETS/foo/bar.npz") == str(assets / "foo/bar.npz")
    assert resource_path("$POLICYKF_DATA/out/x.json") == data / "out/x.json"
    assert resource_path("relative/input.npz") == Path("relative/input.npz")
    assert resource_text("relative/input.npz") == "relative/input.npz"
    assert is_rooted("$POLICYKF_ASSETS/a")
    assert is_rooted("/abs/path")
    assert not is_rooted("relative/path")

    monkeypatch.delenv("POLICYKF_DATA", raising=False)
    assert expand_root("$POLICYKF_DATA/out/x.json") == "$POLICYKF_DATA/out/x.json"


def test_provenance_keeps_original(monkeypatch, tmp_path):
    assets = tmp_path / "assets"
    monkeypatch.setenv("POLICYKF_ASSETS", str(assets))
    original = {"execution_path": "$POLICYKF_ASSETS/trajectory.npz", "sha256": "abc"}
    result = with_resource_locations(original)
    assert result["execution_path"] == original["execution_path"]
    assert result["resource_locations"] == {
        "$POLICYKF_ASSETS/trajectory.npz": str(assets / "trajectory.npz")
    }
    assert "resource_locations" not in original


def test_native_record_sha_and_input_mapping(monkeypatch, tmp_path):
    mod_path = Path(__file__).resolve().parents[2] / "scripts/pools/native_home_common.py"
    spec = importlib.util.spec_from_file_location("native_home_common", mod_path)
    common = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(common)

    assets = tmp_path / "assets"
    assets.mkdir()
    path = assets / "inputs.npz"
    arrays = {k: np.eye(2) for k in ("F", "H", "Q0", "R0", "P0")}
    arrays.update(
        x0=np.zeros(2),
        time=np.arange(3),
        z=np.zeros((1, 3, 2)),
        x0_hat=np.zeros((1, 2)),
        x_true=np.zeros((1, 3, 2)),
        q_event=np.zeros((1, 3)),
        r_event=np.zeros((1, 3)),
    )
    np.savez(path, **arrays)
    ref = {
        "npz": "$POLICYKF_ASSETS/inputs.npz",
        "npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    monkeypatch.setenv("POLICYKF_ASSETS", str(assets))
    loaded = common.load_records([ref, ref])
    assert loaded["z"].shape == (2, 3, 2)
    common.write("$POLICYKF_ASSETS/new-provenance.json", {"inputs": [ref]})
    record = json.loads((assets / "new-provenance.json").read_text())
    assert record["inputs"][0]["npz"] == ref["npz"]
    assert record["resource_locations"][ref["npz"]] == str(path)
    with pytest.raises(ValueError, match="input changed"):
        common.load_records([{**ref, "npz_sha256": "0" * 64}])


def test_filter_input_provenance_preserves_original(monkeypatch, tmp_path):
    from policykf_bench.baselines.bayes_ref.inputs import load_filter_input

    assets = tmp_path / "assets"
    assets.mkdir()
    arrays = {k: np.eye(4) for k in ("F", "Q0", "P0")}
    arrays.update(H=np.zeros((2, 4)), R0=np.eye(2), x0_hat=np.zeros(4), z=np.zeros((2, 3)))
    np.savez(assets / "input.npz", **arrays)
    monkeypatch.setenv("POLICYKF_ASSETS", str(assets))
    record = load_filter_input("$POLICYKF_ASSETS/input.npz")
    assert record.source == "$POLICYKF_ASSETS/input.npz"
    assert record.source_resolved == str(assets / "input.npz")
    assert record.z.shape == (3, 2)
