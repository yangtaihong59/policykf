"""Lossless shard storage and content-based array digests (independent of ZIP container bytes)."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .pools import check_forbidden


def array_digest(array: np.ndarray) -> dict:
    """Digest as SHA256(dtype JSON + NUL + shape JSON + NUL + C-order raw bytes).

    dtype uses NumPy dtype_to_descr (preserving byte order); shape uses compact JSON.
    Does not canonicalize NaN, negative zero, or precision; rejects object-dtype arrays.
    Corresponds to: none (pure Python).
    """
    value = np.asarray(array)
    if value.dtype.hasobject:
        raise ValueError("Array digest does not support object dtype")
    dtype = json.loads(json.dumps(np.lib.format.dtype_to_descr(value.dtype)))
    shape = list(value.shape)
    digest = hashlib.sha256()
    for header in (dtype, shape):
        digest.update(json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("ascii"))
        digest.update(b"\0")
    contiguous = np.ascontiguousarray(value)
    if contiguous.size:
        digest.update(memoryview(contiguous).cast("B"))
    return dict(dtype=dtype, shape=shape, sha256=digest.hexdigest())


def write_shard(
    path: str | Path, arrays: Mapping[str, np.ndarray], *, compress: bool = True
) -> Path:
    """Atomically write NPZ; compression only alters container bytes and np.load reads both transparently.

    Corresponds to: none (pure Python).
    """
    if not isinstance(compress, bool):
        raise ValueError("compress must be a bool")
    actual = check_forbidden(path)
    actual.parent.mkdir(parents=True, exist_ok=True)
    tmp = actual.with_name(actual.stem + f".{os.getpid()}.tmp.npz")
    try:
        (np.savez_compressed if compress else np.savez)(tmp, **arrays)
        tmp.replace(actual)
    finally:
        tmp.unlink(missing_ok=True)
    return actual
