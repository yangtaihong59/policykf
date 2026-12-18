"""Filter-input allowlist and evaluation ground-truth loader (information isolation enforced in code).

Reference filters obtain data exclusively via :func:`load_filter_input`, which reads only
``ALLOWED_FIELDS`` from the NPZ archive; all other members (ground truth, realized noise, true Q/R,
contamination labels, true initial state x0, RNG state) are never decompressed or returned.
Evaluation ground truth is loaded separately via :func:`load_truth`, which callers must invoke only
after filtering completes and never feed back into filter kernels. Unit test ``test_bayes_ref_inputs.py``
verifies that mutating forbidden fields leaves reference outputs unchanged.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from policykf.paths import resource_path

# Fields permitted as filter input (fairness contract item 2).
ALLOWED_FIELDS: tuple[str, ...] = ("F", "H", "Q0", "R0", "P0", "x0_hat", "z")
# Known forbidden fields; listed only for auditing and tests (the loader itself uses the allowlist).
FORBIDDEN_FIELDS: tuple[str, ...] = (
    "x_true",
    "truth",
    "x0",
    "w",
    "v",
    "Q",
    "R",
    "q_scale",
    "r_scale",
    "q_event",
    "r_event",
)


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with resource_path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class FilterInput:
    """All permitted inputs for a single trajectory (canonical shapes).

    Attributes:
        F: [4,4] state transition matrix.
        H: [2,4] measurement matrix.
        Q0: [4,4] nominal process covariance (NaN for YH17, which is excluded here).
        R0: [2,2] nominal measurement covariance.
        P0: [4,4] initial estimation error covariance.
        x0_hat: [4] initial state estimate.
        z: [T,2] measurements, z[k] matching original MATLAB loop t=k+1.
        source: source NPZ path.
    """

    F: np.ndarray
    H: np.ndarray
    Q0: np.ndarray
    R0: np.ndarray
    P0: np.ndarray
    x0_hat: np.ndarray
    z: np.ndarray
    source: str
    source_resolved: str | None = None


def _norm_z(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 3 and z.shape[0] == 1 and z.shape[2] == 2:  # Original five homes [1,T,2]
        return z[0].copy()
    if z.ndim == 2 and z.shape[0] == 2:  # New seven homes [2,T]
        return z.T.copy()
    raise ValueError(f"Unrecognized measurement shape {z.shape}")


def load_filter_input(path: str | Path) -> FilterInput:
    """Read allowlisted fields only; other NPZ members are never decompressed."""
    original_path = Path(path)
    path = resource_path(original_path)
    with np.load(resource_path(path), allow_pickle=False) as a:
        missing = [k for k in ALLOWED_FIELDS if k not in a.files]
        if missing:
            raise KeyError(f"{path} is missing required allowed fields {missing}")
        got = {k: np.asarray(a[k], dtype=np.float64) for k in ALLOWED_FIELDS}
    return FilterInput(
        F=got["F"].reshape(4, 4),
        H=got["H"].reshape(2, 4),
        Q0=got["Q0"].reshape(4, 4),
        R0=got["R0"].reshape(2, 2),
        P0=got["P0"].reshape(4, 4),
        x0_hat=got["x0_hat"].reshape(4),
        z=_norm_z(got["z"]),
        source=str(original_path),
        source_resolved=str(path) if path != original_path else None,
    )


def load_truth(path: str | Path) -> np.ndarray:
    """Evaluation only: return [T,4] ground truth aligned with z[k] (excluding true initial state at t=0)."""
    with np.load(resource_path(path), allow_pickle=False) as a:
        if "x_true" in a.files:  # Original five homes [1,T,4]
            x = np.asarray(a["x_true"], dtype=np.float64)
            return x[0].copy() if x.ndim == 3 else x.copy()
        if "truth" in a.files:  # New seven homes [4,T+1], column 0 is true initial state
            return np.asarray(a["truth"], dtype=np.float64)[:, 1:].T.copy()
    raise KeyError(f"{path} has no ground-truth field")


# Allowed fields for legacy PolicyKF evaluation sets (outputs/eval, series eval data): nominal model and obs/init.
EVALSET_ALLOWED: tuple[str, ...] = (
    "model_F",
    "model_H",
    "model_Q0",
    "model_R0",
    "model_P0",
    "x0_hat",
    "z",
)


def load_evalset_inputs(path: str | Path, n: int) -> list[FilterInput]:
    """Load allowed inputs for the first n trajectories of a legacy evalset; never reads noise_*, x_true, spec_json, or model_x0."""
    original_path = Path(path)
    path = resource_path(original_path)
    with np.load(resource_path(path), allow_pickle=False) as a:
        g = {k: np.asarray(a[k], dtype=np.float64) for k in EVALSET_ALLOWED}
    return [
        FilterInput(
            F=g["model_F"],
            H=g["model_H"],
            Q0=g["model_Q0"],
            R0=g["model_R0"],
            P0=g["model_P0"],
            x0_hat=g["x0_hat"][i].copy(),
            z=g["z"][i].copy(),
            source=f"{original_path}#{i}",
            source_resolved=f"{path}#{i}" if path != original_path else None,
        )
        for i in range(n)
    ]


def load_evalset_truth(path: str | Path, n: int) -> np.ndarray:
    """Evaluation only: [n,T,4] ground truth."""
    with np.load(resource_path(path), allow_pickle=False) as a:
        return np.asarray(a["x_true"][:n], dtype=np.float64)


__all__ = [
    "ALLOWED_FIELDS",
    "EVALSET_ALLOWED",
    "FORBIDDEN_FIELDS",
    "FilterInput",
    "load_evalset_inputs",
    "load_evalset_truth",
    "load_filter_input",
    "load_truth",
    "sha256",
]
