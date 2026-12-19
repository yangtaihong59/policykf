"""Array-content verification for locally generated .npz data pools.

The whole-file SHA-256 in the manifests is checked first. It matches on CPUs with the same
NumPy SIMD dispatch as the reference build (AVX-512). Elsewhere (e.g. AVX2 or ARM64),
``np.exp`` / ``np.log`` can return results a few ULP apart; in a handful of generators these
values feed later arithmetic, so a few float arrays differ at round-off level and the
compressed archive gets a different SHA-256.

When that happens, the archive is checked against ``configs/manifests/pools.content.json``:

- the key set, and every array's shape and dtype, must match exactly;
- every array must match its raw-byte SHA-256, except the arrays registered in
  ``APPROX_ARRAYS_BY_POOL``;
- a registered array that differs must be finite and match a deterministic sketch (sum, L1,
  L2, min, max and 32 random-sign projections) to a relative tolerance of ``1e-12``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from policykf.paths import configs_dir

CONTENT_MANIFEST_REL = Path("manifests") / "pools.content.json"
SKETCH_VERSION = 1
SKETCH_BLOCK_SIZE = 4096
SKETCH_N_PROJ = 32
SKETCH_SEED_TAG = 0x504B4653
DEFAULT_RTOL = 1e-12

# Explicitly registered ULP-sensitive float arrays per pool file.
# Root cause: NumPy 2.x SIMD dispatch differences in np.exp(rng.uniform(np.log(...)))
# (datagen/data.py:with_initial_covariance, datagen/noise.py:_temporal_log_uniform,
# datagen/lorenz.py:training).
APPROX_ARRAYS_BY_POOL: dict[str, tuple[str, ...]] = {
    **{f"pool-prior-F{i}.npz": ("P0_filter", "x0_hat") for i in range(1, 13)},
    "pool-prior-F10m.npz": ("P0_filter", "x0_hat"),
    "pool-prior-F13.npz": ("P0_filter", "x0_hat", "z", "x_true"),
    "pool-prior-F14.npz": ("P0_filter", "x0_hat", "z", "x_true"),
    "pool-long-F13-T10000.npz": ("z", "x_true"),
    "pool-long-F13-T100000.npz": ("z", "x_true"),
    "data-l96-40d-tune.npz": ("x0", "var0", "z"),
    "data-l96-40d-test.npz": ("x0", "var0", "z"),
}


def array_sha256(arr: np.ndarray) -> str:
    """SHA-256 of an array's contiguous raw bytes."""
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def array_sketch(
    arr: np.ndarray,
    *,
    block_size: int = SKETCH_BLOCK_SIZE,
    n_proj: int = SKETCH_N_PROJ,
) -> dict[str, Any]:
    """Compute a compact, deterministic moment + random-sign projection sketch of a float array.

    Uses only exact ``{-1.0, +1.0}`` weights (no transcendental functions) folded across
    fixed blocks. Round-off differences move every statistic by far less than ``1e-12`` of the
    array's L2 norm; a wrong seed or family, a permutation, a truncation, or any change larger
    than that bound does not.
    """
    flat = np.ascontiguousarray(arr, dtype=np.float64).ravel()
    n = flat.size
    if n == 0:
        return {"sum": 0.0, "l1": 0.0, "l2": 0.0, "min": 0.0, "max": 0.0, "proj": [0.0] * n_proj}
    n_blocks = (n + block_size - 1) // block_size
    pad = n_blocks * block_size - n
    padded = np.concatenate([flat, np.zeros(pad, dtype=np.float64)]) if pad else flat
    mat = padded.reshape(n_blocks, block_size)
    rng = np.random.default_rng(np.random.SeedSequence([SKETCH_SEED_TAG, n]))
    signs = np.array([-1.0, 1.0], dtype=np.float64)
    w_blk = rng.choice(signs, size=(n_proj, n_blocks))
    w_col = rng.choice(signs, size=(n_proj, block_size))
    proj = ((w_blk @ mat) * w_col).sum(axis=1)
    return {
        "sum": float(flat.sum()),
        "l1": float(np.abs(flat).sum()),
        "l2": float(np.sqrt(np.dot(flat, flat))),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "proj": [float(v) for v in proj],
    }


def build_file_spec(
    npz_path: Path,
    ref_sha256: str,
    approx_keys: tuple[str, ...] = (),
    *,
    rtol: float = DEFAULT_RTOL,
) -> dict[str, Any]:
    """Build a content-verification record from a verified reference .npz pool."""
    approx_set = set(approx_keys)
    arrays: dict[str, dict[str, Any]] = {}
    with np.load(npz_path, allow_pickle=False) as data:
        unknown = approx_set - set(data.files)
        if unknown:
            raise ValueError(f"Unknown approx keys {sorted(unknown)} in {npz_path.name}")
        for key in data.files:
            arr = data[key]
            entry: dict[str, Any] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "sha256": array_sha256(arr),
            }
            if key in approx_set:
                if not np.issubdtype(arr.dtype, np.floating):
                    raise ValueError(f"Approx key {key!r} in {npz_path.name} is not float")
                entry["mode"] = "approx"
                entry["rtol"] = rtol
                entry["sketch"] = array_sketch(arr)
            else:
                entry["mode"] = "exact"
            arrays[key] = entry
    return {"sha256": ref_sha256, "arrays": arrays}


def content_manifest_path(config_dir: str | Path | None = None) -> Path:
    """Return the path to ``configs/manifests/pools.content.json``."""
    root = Path(config_dir) if config_dir is not None else configs_dir()
    return root / CONTENT_MANIFEST_REL


@lru_cache(maxsize=4)
def _specs_by_sha(path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    header = (
        raw.get("schema_version"),
        raw.get("sketch_version"),
        raw.get("sketch_block_size"),
        raw.get("sketch_n_proj"),
    )
    if header != (1, SKETCH_VERSION, SKETCH_BLOCK_SIZE, SKETCH_N_PROJ):
        raise ValueError(f"Unsupported content manifest header {header} in {path}")
    return {entry["sha256"]: entry for entry in raw["files"].values()}


def _fail(path: Path, message: str) -> ValueError:
    return ValueError(f"Content verification failed for {path}: {message}")


def verify_npz_content(path: Path, spec: dict[str, Any]) -> list[str]:
    """Check an .npz archive against one content record.

    Returns the registered approx arrays whose bytes differ but whose sketches agree within
    ``rtol``; raises ``ValueError`` on any other difference.
    """
    try:
        archive = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise _fail(path, f"cannot read .npz ({exc})") from exc
    expected: dict[str, dict[str, Any]] = spec["arrays"]
    near: list[str] = []
    with archive as data:
        if set(data.files) != set(expected):
            missing = sorted(set(expected) - set(data.files))
            extra = sorted(set(data.files) - set(expected))
            raise _fail(path, f"key mismatch (missing={missing}, extra={extra})")
        for key, meta in expected.items():
            arr = data[key]
            if list(arr.shape) != meta["shape"]:
                raise _fail(path, f"array {key!r} shape {list(arr.shape)} != {meta['shape']}")
            if str(arr.dtype) != meta["dtype"]:
                raise _fail(path, f"array {key!r} dtype {arr.dtype} != {meta['dtype']}")
            if array_sha256(arr) == meta["sha256"]:
                continue
            if meta["mode"] != "approx":
                raise _fail(path, f"exact array {key!r} SHA-256 mismatch")
            if not np.isfinite(arr).all():
                raise _fail(path, f"approx array {key!r} has non-finite values")
            rtol = float(meta["rtol"])
            exp = meta["sketch"]
            got = array_sketch(arr)
            l2 = max(exp["l2"], 1.0)
            l1 = max(exp["l1"], 1.0)
            mm = max(abs(exp["min"]), abs(exp["max"]), 1.0)
            checks = {
                "l2": abs(got["l2"] - exp["l2"]) / l2,
                "l1": abs(got["l1"] - exp["l1"]) / l1,
                "sum": abs(got["sum"] - exp["sum"]) / l1,
                "min": abs(got["min"] - exp["min"]) / mm,
                "max": abs(got["max"] - exp["max"]) / mm,
                "projection": max(abs(g - e) for g, e in zip(got["proj"], exp["proj"])) / l2,
            }
            for metric, rel in checks.items():
                if rel > rtol:
                    raise _fail(
                        path, f"array {key!r} {metric} rel diff {rel:.3e} > rtol {rtol:.1e}"
                    )
            near.append(key)
    return near


def verify_content(path: Path, allowed_digests: Iterable[str]) -> bool:
    """Second-level check for an .npz whose whole-file SHA-256 is not in ``allowed_digests``.

    Returns ``False`` when ``pools.content.json`` has no record for any allowed digest, so the
    caller reports a plain SHA-256 mismatch. Raises ``ValueError`` when a record exists but the
    content differs beyond the registered tolerance. Returns ``True`` and prints a notice on
    stderr when the content matches.
    """
    try:
        manifest = content_manifest_path()
    except FileNotFoundError:
        return False
    if not manifest.is_file():
        return False
    specs = _specs_by_sha(manifest)
    spec = next((specs[d] for d in allowed_digests if d in specs), None)
    if spec is None:
        return False
    near = verify_npz_content(path, spec)
    detail = f"round-off differences in {', '.join(near)}" if near else "all arrays bit-identical"
    print(
        f"[policykf] {path.name}: file SHA-256 differs from the manifest; array content verified "
        f"({detail}).",
        file=sys.stderr,
    )
    return True
