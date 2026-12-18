"""External VB not yet ready should not falsely report training failure; pending markers must not mask missing evaluation."""

from __future__ import annotations

import pytest

from policykf.remote import sha, write
from policykf.remote.completion import home_completion


@pytest.fixture
def completed_home(tmp_path):
    write(
        tmp_path / "selection.json",
        dict(
            status="frozen", candidates=[{}] * 90, selected=[{}] * 15, development_arrays_read=False
        ),
    )
    digest = sha(tmp_path / "selection.json")
    write(
        tmp_path / "training-complete.json",
        dict(
            status="completed",
            candidates=90,
            selected=15,
            retained_holdout=75,
            selection_sha256=digest,
        ),
    )
    write(
        tmp_path / "evaluation-complete.json",
        dict(status="completed", shards=240, selection_sha256=digest),
    )
    write(
        tmp_path / "pending-vb.json",
        dict(
            status="pending_vb",
            evaluation_complete=True,
            primary_method="reference",
            selection_sha256=digest,
        ),
    )
    return tmp_path, digest


def test_missing_analysis_with_valid_pending_vb_is_complete(completed_home):
    path, _ = completed_home
    state = home_completion(path)
    assert state["development_complete"] and not state["comparison_complete"]
    assert state["status"] == "completed_pending_vb"


def test_completed_comparison_supersedes_old_pending_marker(completed_home):
    path, digest = completed_home
    write(path / "analysis.json", dict(status="completed", selection_sha256=digest))
    assert home_completion(path)["comparison_complete"]


def test_pending_vb_does_not_hide_incomplete_development(completed_home):
    path, digest = completed_home
    write(
        path / "evaluation-complete.json",
        dict(status="completed", shards=239, selection_sha256=digest),
    )
    with pytest.raises(ValueError, match="incomplete"):
        home_completion(path)


def test_stale_pending_selection_is_rejected(completed_home):
    path, _ = completed_home
    write(
        path / "pending-vb.json",
        dict(
            status="pending_vb",
            evaluation_complete=True,
            primary_method="reference",
            selection_sha256="stale",
        ),
    )
    with pytest.raises(ValueError, match="pending_vb"):
        home_completion(path)


def test_analysis_failure_is_not_hidden_by_pending_vb(completed_home):
    path, _ = completed_home
    write(path / "analysis.json", dict(status="failed"))
    with pytest.raises(ValueError, match="pending_vb"):
        home_completion(path)
