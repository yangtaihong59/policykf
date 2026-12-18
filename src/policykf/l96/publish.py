"""Publish verified trajectory tables from the run directory, preserving the historical sections."""

import csv
from pathlib import Path

import numpy as np

for split, num in [("eval", 3400), ("clean", 100)]:
    rows = list(csv.DictReader(open(f"{split}-rows.csv")))
    assert len(rows) == num and len(set((r["method"], r["tier"], r["track"]) for r in rows)) == num
    for r in rows:
        assert np.isfinite(float(r["rmse"]))
        assert int(r["diverged"]) == int(float(r["tail50_mse"]) > 9 or int(r["saturated"]))
report = Path("REPORT.before.md").read_text()
paper = Path("paper-draft.before.md").read_text()
report = report.replace("100D Lorenz-96 Experiment", "Lorenz-96 Experiment", 1).replace(
    "2026-12-13 · Steps 1-2 completed; step 3 paused at GPU budget check",
    "2026-12-14 · Steps 1-2 and step 3 (40D) completed. Section 3 keeps the 100D pilot record; 40D results are in Section 5.",
    1,
)
report = report.rstrip() + "\n" + Path("section5.md").read_text()
assert "## 100D Lorenz" in paper
paper = paper.split("## 100D Lorenz")[0].rstrip() + "\n" + Path("paper40.md").read_text()
for name, content in [("REPORT.md", report), ("paper-draft.md", paper)]:
    pending = Path(name + ".partial")
    pending.write_text(content)
    pending.replace(Path("..") / name)
