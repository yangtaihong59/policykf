"""Concatenate raw tables from two completed runs in a separate directory; recompute only overall counts and Fig 5 display markers."""

import csv
from collections import Counter

import preview
from fig5 import GROUPS, MODELS, code, draw

DERIVED = preview.ROOT / "derived"
ORIGINAL = DERIVED / "formal"
SUPPLEMENT = DERIVED / "o-pool"
DESTINATION = DERIVED / "formal-with-o"


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def combine(left, right, target):
    original, extra = left.read_bytes(), right.read_bytes()
    first, sep, tail = extra.partition(b"\n")
    if not sep or not original.endswith(b"\n") or original.partition(b"\n")[0] != first:
        raise ValueError(f"Header or newline mismatch between {left} and {right}")
    target.write_bytes(original + tail)


def table(head, rows):
    return "\n".join(
        "| " + " | ".join(str(s) for s in row) + " |" for row in (head, ["---"] * len(head), *rows)
    )


def report(rows):
    counts = []
    for ref in ("best54", "default_vb", "GPB2"):
        for m in MODELS:
            key = m + "_over_" + ref
            c = Counter(r[key + "_result"] for r in rows)
            counts.append(
                [
                    ref,
                    m,
                    sum(float(r[key]) < 1 for r in rows),
                    c["significantly better"],
                    c["tie"],
                    c["significantly worse"],
                ]
            )
    count_table = table(
        ["Reference", "Tier", "Ratio < 1", "Significantly better", "Tie", "Significantly worse"],
        counts,
    )
    results, div, ci = [], [], []
    for r in rows:
        cell = [code(r["cell"]), r["T"]]
        results.append(
            [
                *cell,
                r["best54"].removeprefix("vb:"),
                r["best54_armse"],
                *(
                    f"{float(r[m]):.3f} ({float(r[m + '_over_best54']):.3f})"
                    for m in (*MODELS, "GPB2")
                ),
                f"{float(r['KF']):.3f}",
                r["default_vb"].removeprefix("vb:"),
                f"{float(r['default_vb_armse']):.3f}",
            ]
        )
        div.append(
            [
                *cell,
                *(r[m + "_div_per_seed"] for m in MODELS),
                *(r[m + "_div"] for m in ("best54", "default_vb", "GPB2", "KF")),
            ]
        )
        intervals = []
        for ref in ("best54", "default_vb", "GPB2"):
            k = "W64-L2_over_" + ref
            intervals.append(
                f"{float(r[k]):.4f} [{float(r[k + '_lo']):.4f}, {float(r[k + '_hi']):.4f}]"
            )
        ci.append([*cell, *intervals])
    return f"""# Composite Noise Formal Evaluation · 28 Cells

Original 22 cells + 6 new O-library cells, 1000 trajectories each (28,000 total). Per-cell results come directly from each round's CSV. Fig 5 right column groups U6-O, U7-O, U8-O with U1 and U4 in the fully out-of-family group.

[Original 22-cell report & A-library breakdown](../formal/REPORT.md) · [O-library report & 15-family tuned comparison](../o-pool/REPORT.md) · [Per-cell results](formal.csv) · [Per-config results](cells-long.csv) · [Fig 5 right-column data](fig5-composite.csv)

![Fig 5 right column](fig5-right.png)

## Ratios and Per-Cell Verdicts

Denominator is 28 cells in all columns. With per-cell reference and model seeds fixed, paired trajectory bootstrap (2000 resamples) marks 95% CIs containing 1 as tie; no multiple-testing correction applied. The 15-family tuned configs are reported separately on the 6 O-cells and excluded from best54.

{count_table}

## ARMSE (m)

Model columns report 5-seed means, with ratios to best54 in parentheses. Best default VB is selected per cell from 21 default baselines.

{table(["Condition", "T", "Best config", "best54", *MODELS, "GPB2", "Nominal KF", "Best default VB", "Default VB error"], results)}

## Divergent Trajectories

Denominator is 1000 per cell; model columns are averaged per seed. Non-finite or tail-50 position RMSE > 100 m counts as divergent.

{table(["Condition", "T", *MODELS, "best54", "Default VB", "GPB2", "Nominal KF"], div)}

## W64 Ratios and 95% CIs

{table(["Condition", "T", "vs best54", "vs best default VB", "vs GPB2"], ci)}
"""


def merge(original, supplement, out):
    rows = []
    for source, size, methods in ((original, 22, 70), (supplement, 6, 80)):
        part = read(source / "formal.csv")
        long = read(source / "cells-long.csv")
        if len(part) != size or any(r["n"] != "1000" for r in part):
            raise ValueError(f"Cell count or sample size mismatch in {source}")
        if Counter(r["cell"] for r in long) != {r["cell"]: methods for r in part}:
            raise ValueError(f"Incomplete per-config entries in {source}")
        rows.extend(part)
    by_key = {(code(r["cell"]), int(r["T"])): r for r in rows}
    ordered = [by_key[c, t] for _, codes in GROUPS for c in codes for t in (200, 1000)]
    out.mkdir(exist_ok=True)
    for name in ("formal.csv", "cells-long.csv"):
        combine(original / name, supplement / name, out / name)
    keys = ["cell", "n", "T", "best54", "best54_armse"]
    for m in MODELS:
        keys.extend([m, m + "_div_per_seed", m + "_over_best54"])
    with (out / "fig5-composite.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)
    draw(out / "fig5-composite.csv", out / "fig5-right.png")
    (out / "REPORT.md").write_text(report(rows))
    print(out / "REPORT.md")


if __name__ == "__main__":
    for path in (ORIGINAL, SUPPLEMENT):
        if not (path / "DONE").is_file() or (path / "DONE").read_text().strip() != "0":
            raise SystemExit(f"{path} has not completed successfully; aborting merge")
    merge(ORIGINAL, SUPPLEMENT, DESTINATION)
