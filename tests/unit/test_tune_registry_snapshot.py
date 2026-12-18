"""Cross-file registration gap does not affect independent evaluation snapshots; population, SHA, and forbidden-read contracts hold."""

from __future__ import annotations

import hashlib
import json

import pytest
import yaml
from scripts.pools.freeze_pool_registry import freeze

from policykf.bench.pools import check_forbidden, get_pool, verify_file


def test_snapshot_survives_incomplete_registry_publication(tmp_path, monkeypatch):
    live, frozen = tmp_path / "live", tmp_path / "frozen"
    live.mkdir()
    data = tmp_path / "input.bin"
    data.write_bytes(b"unchanged trajectory population")
    record = dict(
        kind="prior", path=str(data), n=2, T=3, sha256=hashlib.sha256(data.read_bytes()).hexdigest()
    )
    forbidden = [dict(label="sealed", pattern="/sealed(?:/|$)")]
    registry = dict(
        schema_version=1,
        manifest="pools.manifest.json",
        forbidden=forbidden,
        pools={"stable": {"n": 2, "T": 3}},
    )
    yaml_path = live / "pools.yaml"
    yaml_path.write_text(yaml.safe_dump(registry))
    manifest = live / "pools.manifest.json"
    manifest.write_text(json.dumps({"stable": record}))
    original = get_pool("stable", live)
    freeze(["stable"], frozen, live)
    # Writer replaced the detailed table before replacing the digest; preserve strict rejection in the original loader.
    manifest.write_text(json.dumps({"stable": record, "new": record}))
    with pytest.raises(ValueError, match="do not match"):
        get_pool("stable", live)
    assert get_pool("stable", frozen) == original
    # Default guard entry also uses the frozen snapshot without bypassing verification.
    monkeypatch.setattr("policykf.bench.pools.CONFIGS", frozen)
    assert verify_file(data, record["sha256"]) == data
    with pytest.raises(ValueError, match="SHA-256"):
        verify_file(data, "0" * 64)
    with pytest.raises(PermissionError, match="sealed"):
        check_forbidden(tmp_path / "sealed/input.bin")


def test_snapshot_does_not_publish_inconsistent_source(tmp_path):
    live, frozen = tmp_path / "live", tmp_path / "frozen"
    live.mkdir()
    (live / "pools.yaml").write_text(
        yaml.safe_dump(
            dict(schema_version=1, manifest="pools.manifest.json", forbidden=[], pools={"a": {}})
        )
    )
    (live / "pools.manifest.json").write_text(json.dumps({"b": {}}))
    with pytest.raises(ValueError, match="do not match"):
        freeze(["a"], frozen, live)
    assert not (frozen / "pools.yaml").exists()
