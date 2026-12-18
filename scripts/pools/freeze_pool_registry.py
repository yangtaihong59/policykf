"""Save a standalone, self-contained pool registry snapshot for fixed-population evaluation.

Inlines full target records and forbidden-path rules into a single snapshot directory
so evaluation runs do not depend on a concurrently updated registry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from policykf.bench.pools import CONFIGS, check_forbidden, get_pool, load_registry


def freeze(targets: list[str], destination: Path, config_dir: Path = CONFIGS) -> dict:
    """Verify source files remain stable during capture, then inline target records and forbidden-path rules."""
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Target cells must be non-empty and unique")
    destination = check_forbidden(destination, config_dir)
    files = [config_dir / "pools.yaml"]
    details = config_dir / "pools.manifest.json"
    if details.exists():
        files.append(details)
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    registry = load_registry("pools", config_dir)
    captured = {key: get_pool(key, config_dir) for key in targets}
    after = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    if before != after:
        raise RuntimeError("Registry changed during capture; snapshot not published")
    snapshot = dict(registry, pools={key: registry["pools"][key] for key in targets})
    assert "manifest" not in snapshot
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "pools.yaml"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False))
    assert load_registry("pools", destination)["forbidden"] == registry["forbidden"]
    assert all(get_pool(key, destination) == captured[key] for key in targets)
    result = dict(
        source_files=before,
        targets=targets,
        snapshot=str(path),
        snapshot_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        same_target_records=True,
        same_forbidden_rules=True,
    )
    # Check output against its own forbidden-path rules to avoid re-reading the writer's two-file view.
    provenance = check_forbidden(destination / "provenance.json", destination)
    temporary = provenance.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(provenance)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--targets-from", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    protocol = json.loads(args.targets_from.read_text())
    print(json.dumps(freeze(protocol["targets"], args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
