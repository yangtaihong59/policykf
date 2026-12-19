"""Array-level fallback verification for locally generated .npz data pools.

Whole-file SHA-256 verification (Level 1) is the fast path and succeeds whenever the host
matches the reference AVX-512 NumPy SIMD dispatch and zlib build. On CPUs without AVX-512
(e.g. AVX2 or ARM64), ``np.exp`` / ``np.log`` in a small set of pool generators can differ
by 1-2 ULP, which changes the compressed ``.npz`` SHA-256 while leaving all filter outcomes
scientifically equivalent.

Level 2 verifies the archive contents against ``configs/manifests/pools.content.json``:
- Exact key set, shape, and dtype for every array in the archive.
- Exact raw-byte SHA-256 for every integer, boolean, model-constant, and non-transcendental
  float array.
- Tolerance-bounded deterministic linear-projection + moment sketches (``rtol = 1e-12``)
  only for the explicitly registered transcendental-affected float arrays.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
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

_NOTIFIED: set[tuple[str, tuple[str, ...]]] = set()


@dataclass(frozen=True)
class ContentCheckResult:
    """Outcome of Level-2 .npz content verification."""

    pool_name: str
    ulp_arrays: tuple[str, ...]
    max_rel_diff: float
    rtol: float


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
    fixed blocks so elementwise ULP differences stay O(1e-15) relative to the L2 norm while
    wrong seeds, wrong families, permutations, truncations, or localized corruptions cause
    large projection discrepancies.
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
def _load_manifest_by_sha(
    path: Path, mtime_ns: int
) -> dict[str, tuple[str, dict[str, Any], dict[str, Any]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1 or raw.get("sketch_version") != SKETCH_VERSION:
        raise ValueError(f"Unsupported pools.content.json schema in {path}")
    header = {
        "sketch_block_size": int(raw.get("sketch_block_size", SKETCH_BLOCK_SIZE)),
        "sketch_n_proj": int(raw.get("sketch_n_proj", SKETCH_N_PROJ)),
        "default_rtol": float(raw.get("default_rtol", DEFAULT_RTOL)),
    }
    by_sha: dict[str, tuple[str, dict[str, Any], dict[str, Any]]] = {}
    for name, entry in raw["files"].items():
        by_sha[entry["sha256"]] = (name, entry, header)
    return by_sha


def lookup_content_spec(
    allowed_digests: tuple[str, ...] | set[str],
    config_dir: str | Path | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """Look up a pool content spec by any of its registered whole-file SHA-256 digests."""
    try:
        path = content_manifest_path(config_dir)
    except FileNotFoundError:
        return None
    if not path.is_file():
        return None
    by_sha = _load_manifest_by_sha(path, path.stat().st_mtime_ns)
    for digest in allowed_digests:
        hit = by_sha.get(digest)
        if hit is not None:
            return hit
    return None


def verify_npz_content(
    path: Path,
    pool_name: str,
    spec: dict[str, Any],
    *,
    block_size: int = SKETCH_BLOCK_SIZE,
    n_proj: int = SKETCH_N_PROJ,
    default_rtol: float = DEFAULT_RTOL,
) -> ContentCheckResult:
    """Verify an .npz file's arrays against a registered content spec; raise ValueError on mismatch."""
    expected_arrays: dict[str, dict[str, Any]] = spec["arrays"]
    ulp_arrays: list[str] = []
    max_rel_diff = 0.0
    eff_rtol = default_rtol

    try:
        archive = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise ValueError(
            f"Content verification failed for {path}: cannot read .npz ({exc})"
        ) from exc

    with archive as data:
        got_keys = set(data.files)
        exp_keys = set(expected_arrays)
        if got_keys != exp_keys:
            missing = sorted(exp_keys - got_keys)
            extra = sorted(got_keys - exp_keys)
            raise ValueError(
                f"Content verification failed for {path}: key mismatch "
                f"(missing={missing}, extra={extra})"
            )

        for key, meta in expected_arrays.items():
            arr = data[key]
            if list(arr.shape) != meta["shape"]:
                raise ValueError(
                    f"Content verification failed for {path}: array {key!r} shape "
                    f"{list(arr.shape)} != expected {meta['shape']}"
                )
            if str(arr.dtype) != meta["dtype"]:
                raise ValueError(
                    f"Content verification failed for {path}: array {key!r} dtype "
                    f"{arr.dtype} != expected {meta['dtype']}"
                )

            got_sha = array_sha256(arr)
            if got_sha == meta["sha256"]:
                continue

            if meta["mode"] != "approx":
                raise ValueError(
                    f"Content verification failed for {path}: exact array {key!r} SHA-256 mismatch"
                )

            if not np.issubdtype(arr.dtype, np.floating) or not bool(np.isfinite(arr).all()):
                raise ValueError(
                    f"Content verification failed for {path}: approx array {key!r} has non-finite values"
                )

            rtol = float(meta.get("rtol", default_rtol))
            eff_rtol = max(eff_rtol, rtol)
            exp = meta["sketch"]
            got = array_sketch(arr, block_size=block_size, n_proj=n_proj)

            l2_scale = max(float(exp["l2"]), 1.0)
            l1_scale = max(float(exp["l1"]), 1.0)
            mm_scale = max(abs(float(exp["min"])), abs(float(exp["max"])), 1.0)

            checks = (
                ("l2", abs(got["l2"] - exp["l2"]) / l2_scale),
                ("l1", abs(got["l1"] - exp["l1"]) / l1_scale),
                ("sum", abs(got["sum"] - exp["sum"]) / l1_scale),
                ("min", abs(got["min"] - exp["min"]) / mm_scale),
                ("max", abs(got["max"] - exp["max"]) / mm_scale),
            )
            for metric, rel in checks:
                if rel > rtol:
                    raise ValueError(
                        f"Content verification failed for {path}: array {key!r} {metric} "
                        f"rel diff {rel:.3e} > rtol {rtol:.1e}"
                    )
                max_rel_diff = max(max_rel_diff, rel)

            exp_proj = exp["proj"]
            got_proj = got["proj"]
            if len(got_proj) != len(exp_proj):
                raise ValueError(
                    f"Content verification failed for {path}: projection length mismatch for {key!r}"
                )
            proj_rel = max(abs(g - e) / l2_scale for g, e in zip(got_proj, exp_proj))
            if proj_rel > rtol:
                raise ValueError(
                    f"Content verification failed for {path}: array {key!r} projection "
                    f"rel diff {proj_rel:.3e} > rtol {rtol:.1e}"
                )
            max_rel_diff = max(max_rel_diff, proj_rel)
            ulp_arrays.append(key)

    return ContentCheckResult(
        pool_name=pool_name,
        ulp_arrays=tuple(ulp_arrays),
        max_rel_diff=max_rel_diff,
        rtol=eff_rtol,
    )


def notify_content_fallback(path: Path, result: ContentCheckResult) -> None:
    """Emit a one-time stderr notice when a pool passes via Level-2 content verification."""
    key = (str(path.resolve()), result.ulp_arrays)
    if key in _NOTIFIED:
        return
    _NOTIFIED.add(key)
    if result.ulp_arrays:
        cols = ", ".join(result.ulp_arrays)
        print(
            f"[policykf] ULP-level float difference in {path.name} ({cols}; "
            f"max rel diff {result.max_rel_diff:.2e} <= {result.rtol:.0e}); "
            "passed array-content verification.",
            file=sys.stderr,
        )
    else:
        print(
            f"[policykf] Archive SHA-256 differs for {path.name}; all arrays verified bit-for-bit.",
            file=sys.stderr,
        )
