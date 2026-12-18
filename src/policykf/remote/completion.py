"""Separate completion checks for home-pool compute vs external comparison readiness."""

from __future__ import annotations

from pathlib import Path

from . import read, sha


def home_completion(directory: str | Path) -> dict:
    """Allow VB comparison to remain pending, but require training, freeze, and full dev eval to be complete."""
    root = Path(directory)
    selection = read(root / "selection.json")
    training = read(root / "training-complete.json")
    evaluation = read(root / "evaluation-complete.json")
    digest = sha(root / "selection.json")
    if (
        selection.get("status") != "frozen"
        or len(selection.get("candidates", [])) != 90
        or len(selection.get("selected", [])) != 15
        or selection.get("development_arrays_read") is not False
        or training.get("status") != "completed"
        or training.get("candidates") != 90
        or training.get("selected") != 15
        or training.get("retained_holdout") != 75
        or evaluation.get("status") != "completed"
        or evaluation.get("shards") != 240
        or any(row.get("selection_sha256") != digest for row in (training, evaluation))
    ):
        raise ValueError(
            "Home training/freeze/dev evaluation is incomplete or selection SHA mismatch"
        )
    analysis = read(root / "analysis.json")
    if analysis.get("status") == "completed":
        if analysis.get("selection_sha256") != digest:
            raise ValueError("Analysis selection SHA mismatch")
        return dict(
            status="completed",
            development_complete=True,
            comparison_complete=True,
            selection_sha256=digest,
        )
    pending = read(root / "pending-vb.json")
    if (
        analysis.get("status") in (None, "pending_vb")
        and pending.get("status") == "pending_vb"
        and pending.get("evaluation_complete") is True
        and pending.get("selection_sha256") == digest
    ):
        return dict(
            status="completed_pending_vb",
            development_complete=True,
            comparison_complete=False,
            primary_method=pending["primary_method"],
            selection_sha256=digest,
        )
    raise ValueError(
        "Dev evaluation completed, but neither complete analysis nor valid pending_vb record exists"
    )
