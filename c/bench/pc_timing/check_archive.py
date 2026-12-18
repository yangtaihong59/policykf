"""Validate gating thresholds, repeat counts, historical table rankings, and fixed figure points without running benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import summarize as s
from inputs import BAYES, CASES, P7, TAGS, TUNED
from measure import pass_gate, schedule


def test_gates():
    assert pass_gate([29.99, 4.99, 4.99])
    assert not pass_gate([30, 0, 0])
    assert not pass_gate([1, 5, 0])
    assert pass_gate([29, 100, 0], True)
    assert not pass_gate([1, 100, 5], True)


def test_counts():
    plan = list(schedule(False))
    assert len(plan) == 588
    assert len(set(tuple(v[:3]) for v in plan)) == 588
    assert all(
        sorted(row) == sorted(TAGS) for phase, i, r, row in plan if phase == "main"
    )
    assert sum(len(row) * 7 for _, _, _, row in plan) == 120456


def test_historical(monkeypatch, tmp_path: Path):
    required = [
        P7 / "csv/P7-timing-summary.csv",
        TUNED / "tuned-timing.csv",
        BAYES / "timing.csv",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        pytest.skip(f"Missing external historical archive data (set POLICYKF_DATA or PC_TIMING_DATA): {missing[0]}")
    monkeypatch.setattr(s, "OUT", tmp_path)
    h = pd.read_csv(P7 / "csv/P7-timing-summary.csv").set_index("method")
    h["new_us"] = h["step_only_us"] = h["old_us"] = h.ns_median_family / 1000
    t = pd.read_csv(TUNED / "tuned-timing.csv").set_index("tag").us_per_step_median
    trio = s.ranking(h, t)
    assert trio.default.tolist() == [14, 4, 0]
    assert trio.tuned.tolist() == [6, 2, 1]
    np.testing.assert_equal(trio.old_us.round(2).tolist(), [4.01, 8.90, 24.12])
    times = pd.read_csv(BAYES / "timing.csv")
    assert "YH21" in CASES and times["T"].max() == 5000
    old = pd.DataFrame(
        [dict(tag=t, family=c, total_ns=1000) for t in s.OTHERS for c in CASES]
    )
    s.ladder(trio, old, t)
    pts = pd.read_csv(tmp_path / "ladder_us.csv").set_index("method")
    assert np.isnan(pts.loc["R-prior", "new_B5"])
    assert pts.loc["GPB2", "new_min"].round(2) == 11.09
    assert pts.loc["GPB2", "new_max"].round(2) == 89.58
    assert pts.loc["SWRKF@YH21", "new_B5"] == 59.7473
