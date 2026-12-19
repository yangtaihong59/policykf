"""Static call contract for archived public NUV-OIKF AM / MCKF C kernels without altering numerical formulas."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache

import numpy as np

from policykf_bench.metrics import fixed_errors
from policykf_bench.pools import verify_file


def implementation_sources(method: dict) -> dict[str, str]:
    """Bind both the shared library and its public source closure to explicit SHA-256 digests."""
    sources = dict(method["sources"])
    sources[method["library"]] = method["library_sha256"]
    for path, sha in sources.items():
        verify_file(path, sha)
    return sources


@lru_cache(maxsize=4)
def _library(path: str, sha: str):
    library = ct.CDLL(str(verify_file(path, sha)))
    ar = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ai = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    library.mb_run.argtypes = [
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ct.c_int,
        ar,
        ar,
        ct.c_int,
        ar,
        ar,
        ai,
        ai,
    ]
    library.mb_run.restype = ct.c_int
    return library


def errors(method: dict, params: dict, batch: dict) -> np.ndarray:
    """Preserve exact AM iteration count; mark whole trajectory Inf on MCKF cap non-convergence, singularity, or nonfinite output."""
    if method["name"] == "NUV-OIKF" and set(params) == {"I"}:
        value = params["I"]
        if not np.isfinite(value) or value < 1 or int(value) != value:
            raise ValueError("NUV-OIKF I must be a positive integer AM iteration count")
        code = 1
    elif method["name"] == "MCKF" and set(params) == {"sigma"}:
        value = params["sigma"]
        if not np.isfinite(value) or value <= 0:
            raise ValueError("MCKF kernel bandwidth sigma must be positive")
        code = 3
    else:
        raise ValueError("Unknown model-based method or parameters")
    library = _library(method["library"], method["library_sha256"])
    model = batch["model"]
    if model.F.shape != (4, 4) or model.H.shape != (2, 4):
        raise ValueError("Public C kernel supports only nx=4, nz=2")
    z = np.ascontiguousarray(batch["z"], dtype=np.float64)
    n, T, _ = z.shape
    result = np.full((n, T), np.inf, dtype=np.float64)
    for i in range(n):
        p0 = batch["P0_filter"][i] if "P0_filter" in batch else model.P0
        packed = np.ascontiguousarray(
            np.concatenate(
                [np.ravel(v) for v in (model.F, model.H, model.Q0, model.R0, p0, batch["x0"][i])]
            ),
            dtype=np.float64,
        )
        x, p = np.full((T, 4), np.nan), np.full((T, 4, 4), np.nan)
        iterations, failed = np.zeros(T, np.int32), np.zeros(T, np.int32)
        rc = library.mb_run(code, value, 1e-6, 1000, packed, z[i], T, x, p, iterations, failed)
        if rc < 0:
            raise ValueError(f"Public C kernel input/config error: {rc}")
        if rc == 0 and not failed.any() and np.isfinite(x).all() and np.isfinite(p).all():
            result[i] = np.square(x[:, :2] - batch["truth"][i, :, :2]).sum(-1)
    return fixed_errors(result)
