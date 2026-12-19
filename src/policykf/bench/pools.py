"""Data pool, model, and baseline registry loader and forbidden-path guard."""

from __future__ import annotations

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from policykf.paths import configs_dir, resource_path, with_resource_locations

from .content_check import lookup_content_spec, notify_content_fallback, verify_npz_content

try:
    CONFIGS = configs_dir()
except FileNotFoundError:
    CONFIGS = Path("configs")


class MissingManifestError(FileNotFoundError):
    """Raised when an externalized release manifest (pools.manifest.json) is absent."""


def _resolve_manifest(yaml_path: Path, manifest_rel: str) -> Path:
    candidates = [
        yaml_path.parent / manifest_rel,
        yaml_path.parent / Path(manifest_rel).name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    if Path(manifest_rel).name == "pools.manifest.json":
        asset_cand = resource_path("$POLICYKF_ASSETS/pools.manifest.json")
        if asset_cand.is_file():
            return asset_cand
        raise MissingManifestError(
            "pools.manifest.json not found in $POLICYKF_ASSETS or configs/manifests/. "
            "Download it with: python tools/fetch_assets.py --dest $POLICYKF_ASSETS --groups manifests"
        )
    raise FileNotFoundError(f"Manifest file not found: {yaml_path.parent / manifest_rel}")


def pools_manifest_path(config_dir: str | Path | None = None) -> Path:
    """Locate pools.manifest.json in config_dir, configs/manifests/, or $POLICYKF_ASSETS."""
    root = Path(config_dir) if config_dir is not None else CONFIGS
    return _resolve_manifest(root / "pools.yaml", "manifests/pools.manifest.json")


@lru_cache(maxsize=8)
def _yaml_raw(path: Path, mtime_ns: int) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        result = yaml.safe_load(stream)
    if not isinstance(result, dict) or result.get("schema_version") != 1:
        raise ValueError(f"Registry schema_version must be 1: {path}")
    return result


@lru_cache(maxsize=8)
def _yaml(
    path: Path, mtime_ns: int, manifest_path: Path | None, manifest_mtime_ns: int
) -> dict[str, Any]:
    """Load and cache a static YAML registry merged with its optional manifest JSON."""
    result = dict(_yaml_raw(path, mtime_ns))
    if "manifest" in result:
        result.pop("manifest")
        assert manifest_path is not None
        details = json.loads(manifest_path.read_text(encoding="utf-8"))
        name = path.stem
        if result[name].keys() != details.keys():
            raise ValueError(f"Registry summary and manifest keys do not match: {path}")
        merged = {}
        for key, row in result[name].items():
            full = dict(details[key])
            for field, value in row.items():
                full[field] = (
                    {**full[field], **value} if isinstance(value, dict) and field in full else value
                )
            merged[key] = full
        result[name] = merged
    return result


def load_registry(name: str, config_dir: str | Path | None = None) -> dict[str, Any]:
    """Load the static pools, baselines, or models registry."""
    if name not in ("pools", "baselines", "models"):
        raise ValueError(f"Unknown registry: {name}")
    root = Path(config_dir) if config_dir is not None else CONFIGS
    path = resource_path(root / (name + ".yaml"))
    raw = _yaml_raw(path, path.stat().st_mtime_ns)
    manifest_path: Path | None = None
    manifest_mtime = 0
    if "manifest" in raw:
        manifest_path = _resolve_manifest(path, raw["manifest"])
        manifest_mtime = manifest_path.stat().st_mtime_ns
    return _yaml(path, path.stat().st_mtime_ns, manifest_path, manifest_mtime)


def load_forbidden(config_dir: str | Path | None = None) -> list[dict[str, str]]:
    """Read forbidden-path rules from pools.yaml without requiring pools.manifest.json."""
    root = Path(config_dir) if config_dir is not None else CONFIGS
    path = resource_path(root / "pools.yaml")
    return list(_yaml_raw(path, path.stat().st_mtime_ns)["forbidden"])


def check_forbidden(path: str | os.PathLike, config_dir: str | Path | None = None) -> Path:
    """Check original, expanded, and resolved paths against pools.yaml forbidden rules."""
    source = Path(path)
    actual = resource_path(source)
    rules = load_forbidden(config_dir)
    candidates = (source, actual, actual.resolve())
    for candidate in candidates:
        text = str(candidate).replace("\\", "/").lower()
        for rule in rules:
            if re.search(rule["pattern"], text):
                raise PermissionError(f"Access forbidden ({rule['label']}): {source}")
    return actual


def get_pool(name: str, config_dir: str | Path | None = None) -> dict[str, Any]:
    """Fetch a pool record by cell name, keeping original paths and adding path_resolved."""
    record = dict(load_registry("pools", config_dir)["pools"][name])
    if record.get("path"):
        record["path_resolved"] = str(check_forbidden(record["path"], config_dir))
    if "records" in record:
        record["records"] = [
            dict(r, path_resolved=str(check_forbidden(r["path"], config_dir)))
            for r in record["records"]
        ]
    return record


def file_sha256(path: str | os.PathLike) -> str:
    """Compute SHA-256 for an explicit file after passing the forbidden-path guard."""
    digest = hashlib.sha256()
    with check_forbidden(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path: str | os.PathLike, sha256: str | tuple[str, ...]) -> Path:
    """Verify a registered file's SHA-256 digest, with Level-2 content fallback for registered pools.

    Level 1 (fast path) checks the whole-file SHA-256 against ``sha256``.
    If that mismatches for a registered ``.npz`` pool whose reference SHA-256 appears in
    ``configs/manifests/pools.content.json``, Level 2 verifies exact array shapes, dtypes,
    exact raw-byte SHA-256 for non-transcendental arrays, and ULP-tolerance sketches only
    for the explicitly registered transcendental-affected float arrays.
    """
    actual = check_forbidden(path)
    allowed = (sha256,) if isinstance(sha256, str) else tuple(sha256)
    if file_sha256(path) in allowed:
        return actual
    if actual.suffix == ".npz":
        hit = lookup_content_spec(allowed)
        if hit is not None:
            pool_name, spec, header = hit
            result = verify_npz_content(
                actual,
                pool_name,
                spec,
                block_size=header["sketch_block_size"],
                n_proj=header["sketch_n_proj"],
                default_rtol=header["default_rtol"],
            )
            notify_content_fallback(actual, result)
            return actual
    raise ValueError(f"SHA-256 mismatch: {path}")


def record_digests(record: dict[str, Any]) -> tuple[str, ...]:
    """Return accepted SHA-256 digests for a pool record (reference + optional sha256_python)."""
    extra = record.get("sha256_python")
    return (record["sha256"],) + ((extra,) if extra else ())


def parse_extra_ckpt(spec: str) -> tuple[str, Path]:
    """Parse a CLI ``NAME=PATH`` checkpoint specification."""
    if "=" not in spec:
        raise ValueError(f"Expected NAME=PATH for --extra-ckpt, got: {spec!r}")
    name, raw_path = spec.split("=", 1)
    name = name.strip()
    raw_path = raw_path.strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        raise ValueError(f"Invalid checkpoint name for --extra-ckpt: {name!r}")
    if not raw_path:
        raise ValueError(f"Empty checkpoint path for --extra-ckpt {name!r}")
    return name, Path(raw_path).expanduser().resolve()


def model_record_from_checkpoint(
    path: str | os.PathLike,
    *,
    default_recipe: str = "push03",
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build a models-registry record directly from a local PolicyKF ``.pt`` checkpoint."""
    from policykf.core.checkpoint import load_checkpoint

    actual = check_forbidden(path, config_dir)
    if not actual.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {actual}")
    sha = file_sha256(actual)
    net, payload = load_checkpoint(actual, map_location="cpu")
    cfg = payload.get("config") or {}
    rec_cfg = cfg.get("recipe")
    recipe = (
        str(rec_cfg["name"])
        if isinstance(rec_cfg, dict) and rec_cfg.get("name")
        else (str(rec_cfg) if isinstance(rec_cfg, str) and rec_cfg else default_recipe)
    )
    seed = cfg.get("seed", payload.get("seed", 0))
    record: dict[str, Any] = {
        "path": str(actual),
        "path_resolved": str(actual),
        "sha256": sha,
        "width": int(net.hidden),
        "layers": int(net.layers),
        "seed": int(seed) if isinstance(seed, (int, float)) else seed,
        "recipe": recipe,
        "status": "local",
    }
    if payload.get("updates") is not None:
        record["updates"] = int(payload["updates"])
    return record


def get_model(name: str, config_dir: str | Path | None = None) -> dict[str, Any]:
    """Fetch a checkpoint record by name, preserving original paths and adding resolved locations."""
    record = dict(load_registry("models", config_dir)["models"][name])
    record["path_resolved"] = str(check_forbidden(record["path"], config_dir))
    return with_resource_locations(record)


BASELINE_SOURCES = ("auto", "local", "release")


def default_baselines_dir() -> Path:
    """Default directory for locally computed baselines.

    Resolution order:
    1. ``$POLICYKF_BASELINES_DIR`` (if set and non-empty),
    2. ``$POLICYKF_DATA/baselines`` (if ``POLICYKF_DATA`` is set and non-empty),
    3. ``<repo>/outputs/baselines``.
    """
    if env := os.environ.get("POLICYKF_BASELINES_DIR", "").strip():
        return Path(env).expanduser().resolve()
    if env := os.environ.get("POLICYKF_DATA", "").strip():
        return Path(env).expanduser().resolve() / "baselines"
    return CONFIGS.parent / "outputs" / "baselines"


def default_baseline_source() -> str:
    """Default baseline resolution policy: ``$POLICYKF_BASELINE_SOURCE`` or ``'auto'``."""
    raw = os.environ.get("POLICYKF_BASELINE_SOURCE", "").strip().lower()
    if not raw:
        return "auto"
    if raw not in BASELINE_SOURCES:
        raise ValueError(
            f"Invalid POLICYKF_BASELINE_SOURCE={raw!r}; expected one of {BASELINE_SOURCES}"
        )
    return raw


def _local_baseline_record(
    name: str,
    root: Path,
    registry_record: dict[str, Any] | None,
    config_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return a normalized local baseline record if ``<root>/<name>.npz`` exists."""
    npz_path = check_forbidden(root / f"{name}.npz", config_dir)
    if not npz_path.is_file():
        return None
    meta: dict[str, Any] = {}
    sidecar = npz_path.with_suffix(".json")
    if sidecar.is_file():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if meta.get("status") not in (None, "completed"):
            raise ValueError(f"Local baseline artifact is not completed: {npz_path}")

    record: dict[str, Any] = dict(registry_record) if registry_record is not None else {}
    record.pop("shards", None)
    parts = name.split("/")
    default_cell = f"prior-{parts[1]}" if parts[0] == "prior54" and len(parts) == 3 else parts[0]
    default_method = parts[-1]
    record.setdefault("cell", meta.get("cell", default_cell))
    record.setdefault("method", meta.get("method", default_method))
    record.setdefault("kind", meta.get("kind", "local"))
    if meta.get("config_id") is not None:
        record["config_id"] = meta["config_id"]
    if "n" in meta:
        record["n"] = int(meta["n"])
    if "T" in meta:
        record["T"] = int(meta["T"])
    if "metrics" in meta:
        record["metrics"] = meta["metrics"]
    if "profile" in meta:
        record["profile"] = meta["profile"]
    if "split" in meta:
        record["split"] = meta["split"]
    if "underlying_method" in meta:
        record["underlying_method"] = meta["underlying_method"]

    record["storage"] = "local_npz"
    record["path"] = str(npz_path)
    record["path_resolved"] = str(npz_path)
    record["error_key"] = str(meta.get("error_key", "err2_pos"))
    record["finite_key"] = str(meta.get("finite_key", "finite"))
    record["sha256"] = meta.get("sha256")
    record["baseline_source"] = "local"
    return with_resource_locations(record)


def get_baseline(
    name: str,
    config_dir: str | Path | None = None,
    *,
    baselines_dir: str | Path | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Fetch a baseline record from local generated outputs and/or the Release registry.

    Source selection (``source`` argument or ``$POLICYKF_BASELINE_SOURCE``):
    - ``"auto"`` (default): **local-first** — returns ``<baselines_dir>/<name>.npz`` if it
      exists (where ``baselines_dir`` defaults to ``$POLICYKF_BASELINES_DIR``,
      ``$POLICYKF_DATA/baselines``, or ``outputs/baselines``); otherwise returns the
      static Release registry record from ``configs/baselines.yaml``.
    - ``"local"``: requires ``<baselines_dir>/<name>.npz`` to exist; never falls back to Release.
    - ``"release"``: always returns the static Release registry record (``$POLICYKF_ASSETS/...``).
    """
    eff_source = default_baseline_source() if source is None else source.strip().lower()
    if eff_source not in BASELINE_SOURCES:
        raise ValueError(
            f"Unknown baseline source: {eff_source!r} (expected one of {BASELINE_SOURCES})"
        )

    baselines = load_registry("baselines", config_dir)["baselines"]
    registry_record = baselines.get(name)

    if eff_source in ("auto", "local"):
        local_root = check_forbidden(
            Path(baselines_dir).expanduser().resolve()
            if baselines_dir is not None
            else default_baselines_dir(),
            config_dir,
        )
        local = _local_baseline_record(name, local_root, registry_record, config_dir)
        if local is not None:
            return local
        if eff_source == "local":
            raise FileNotFoundError(
                f"Local baseline artifact not found for {name!r} at {local_root / f'{name}.npz'}. "
                "Generate local baselines with `python -m policykf baselines ...` "
                "or select Release assets with `--baseline-source release`."
            )

    if registry_record is None:
        raise KeyError(name)
    record = dict(registry_record)
    if "path" in record:
        record["path_resolved"] = str(check_forbidden(record["path"], config_dir))
    if "shards" in record:
        record["shards"] = [
            dict(s, path_resolved=str(check_forbidden(s["path"], config_dir)))
            for s in record["shards"]
        ]
    record["baseline_source"] = "release"
    return with_resource_locations(record)
