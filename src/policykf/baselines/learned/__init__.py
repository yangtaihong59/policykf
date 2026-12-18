"""Static dispatch for learned baselines; each method owns its filter and checkpoint contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

KINDS = ("ma_ukf", "rkn", "kalmannet", "adaptive_kalmannet")


def implementation(kind: str) -> Any:
    """Explicitly import known methods without directory scanning or dynamic module names."""
    if kind == "ma_ukf":
        from . import ma_ukf

        return ma_ukf
    if kind == "rkn":
        from . import rkn

        return rkn
    if kind == "kalmannet":
        from . import kalmannet

        return kalmannet
    if kind == "adaptive_kalmannet":
        from . import adaptive_kalmannet

        return adaptive_kalmannet
    raise ValueError(f"Unknown learned baseline kind: {kind}")


def load_checkpoint(kind: str, path: Path) -> Any:
    """Each method module exposes load_checkpoint(Path) returning an eval-mode model."""
    return implementation(kind).load_checkpoint(path)


def run(kind: str, model: Any, batch: dict) -> dict:
    """Each method module's run(model, batch) returns NumPy x[B,T,nx] and P[B,T,nx,nx].

    batch matches bench.load_batch (model/z/x0/truth, optional P0_filter, shift[B,2] applied to
    position at index 99, and p_scale applied to P at the same step). Methods must never read
    truth; metrics are computed by the bench adapter. Optional P_rep and diagnostics allowed.
    """
    return implementation(kind).run(model, batch)
