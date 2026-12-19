"""Shared test helpers for reading release assets and generated data pools.

All asset lookups go through ``policykf_bench.pools.get_model`` and ``get_pool``.
When a required asset or manifest is absent, tests skip with the exact command to obtain it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from policykf.datagen.model import TrackModel
from policykf_bench.pools import MissingManifestError, get_model, get_pool

HERE = Path(__file__).resolve().parent
HINT_MODEL = "run: python tools/fetch_assets.py --dest $POLICYKF_ASSETS --groups models"
HINT_MANIFEST = "run: python tools/fetch_assets.py --dest $POLICYKF_ASSETS --groups manifests"
HINT_POOL = "run: python -m policykf_bench pools --kind bench (writes to POLICYKF_ASSETS)"
HINT_ASSETS = (
    "set POLICYKF_ASSETS, run python tools/fetch_assets.py --dest $POLICYKF_ASSETS, "
    "and generate pools with python -m policykf_bench pools"
)


def assets_root() -> Path:
    """Return POLICYKF_ASSETS directory, or skip if unset/missing."""
    root = os.environ.get("POLICYKF_ASSETS", "")
    if not root or not Path(root).is_dir():
        pytest.skip(f"POLICYKF_ASSETS not set or missing: {HINT_ASSETS}")
    return Path(root)


def require(path: str | Path, hint: str) -> Path:
    """Return path if file exists, otherwise skip with hint."""
    p = Path(path)
    if not p.is_file():
        pytest.skip(f"Missing asset {p}: {hint}")
    return p


def checkpoint(name: str) -> str:
    """Return resolved path for a model registered in configs/models.yaml."""
    return str(require(get_model(name)["path_resolved"], HINT_MODEL))


def pool_record(name: str) -> dict:
    """Fetch pool metadata from pools registry, skipping if pools.manifest.json is absent."""
    try:
        return get_pool(name)
    except MissingManifestError as exc:
        pytest.skip(str(exc))


def pool_files(name: str, hint: str = HINT_POOL, n: int | None = None) -> dict:
    """Return pool metadata if all referenced data files exist, else skip."""
    cell = pool_record(name)
    records = cell.get("records")
    for r in records[:n] if records else [cell]:
        require(r["path_resolved"], hint)
    return cell


def _model(a: dict) -> TrackModel:
    pre = "" if "F" in a else "model_"
    return TrackModel(
        **{k: np.asarray(a[pre + k], dtype=np.float64) for k in ("F", "H", "Q0", "R0", "P0")},
        x0=np.asarray(a[pre + "x0"], dtype=np.float64).reshape(4),
        T=1.0,
        nx=4,
        nz=2,
    )


def native(cell: str, n: int) -> dict:
    """Load the first n trajectories of a native development pool (e.g. B3) into a batch dict."""
    rows = []
    for r in pool_record(cell)["records"][:n]:
        with np.load(require(r["path_resolved"], HINT_POOL), allow_pickle=False) as a:
            rows.append({k: a[k] for k in a.files})
    if "x_true" in rows[0]:
        z = np.concatenate([r["z"] for r in rows])
        x0 = np.concatenate([r["x0_hat"] for r in rows])
        truth = np.concatenate([r["x_true"] for r in rows])
    else:
        z = np.stack([r["z"].T for r in rows])
        x0 = np.stack([r["x0_hat"].reshape(4) for r in rows])
        truth = np.stack([r["truth"][:, 1:].T for r in rows])
    m = _model(rows[0])
    return dict(
        F=m.F,
        H=m.H,
        Q0=m.Q0,
        R0=m.R0,
        P0=m.P0,
        x0=m.x0,
        z=np.ascontiguousarray(z),
        x0_hat=x0,
        truth=np.ascontiguousarray(truth),
    )


__all__ = [
    "HERE",
    "HINT_ASSETS",
    "HINT_MANIFEST",
    "HINT_MODEL",
    "HINT_POOL",
    "assets_root",
    "checkpoint",
    "native",
    "pool_files",
    "pool_record",
    "require",
]
