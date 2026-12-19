"""Formal per-cell aggregation sharing 2000 trajectory bootstrap weight vectors within each cell."""

import csv
import json
from datetime import datetime, timezone

import numpy as np
from preview import ROOT, run_batch
from preview import U678 as OUT
from report import GPB, MODELS, Preview, agg, reduce_cell
from report_u678 import CELLS, breakdown, short, summary, table, tables

from policykf_bench.stats import paired_bootstrap, ratio_interval

REFS = {"best54": "best54", "default_vb": "Best default VB", "GPB2": "GPB2"}
VERDICTS = ("significantly better", "tie", "significantly worse")


def formal_cell(cell, index):
    errors = {}
    item = reduce_cell(cell, CELLS[cell][1], OUT, errors)
    data = Preview(item["rows"])
    row = summary(data, cell)
    row["default_vb_div"] = data.rows[row["default_vb"], cell]["n_divergent"]
    refs = [row["best54"], row["default_vb"], GPB]
    sources = [s for w in agg.TIERS for s in agg.pk3(w)] + refs
    values = paired_bootstrap(
        [errors[s] for s in sources], index, seed_parts=(20261212, index), blocks=8
    )
    for j, model in enumerate(MODELS):
        for k, ref in enumerate(REFS):
            key = model + "_over_" + ref
            ci = ratio_interval(values, list(range(5 * j, 5 * j + 5)), [15 + k])
            a, b = ci["ci95_lower"], ci["ci95_upper"]
            row[key + "_lo"], row[key + "_hi"] = a, b
            row[key + "_result"] = VERDICTS[0 if b < 1 else 2 if a > 1 else 1]
    item["summary"] = row
    return item


def prior_rows():
    rows = []
    for name in ("preview", "preview-u678"):
        with (ROOT / "derived" / name / "cells-long.csv").open() as stream:
            for r in csv.DictReader(stream):
                r.update(
                    armse_m=float(r["armse_m"]),
                    n_nonfinite=int(r["n_nonfinite"]),
                    n_divergent=int(r["n_divergent"]),
                    T=int(r["T"]),
                )
                rows.append(r)
    data = Preview(rows)
    return {cell: summary(data, cell) for cell in CELLS}


def changes(rows):
    prior = prior_rows()
    diff = []
    for r in rows:
        c = r["cell"]
        for ref, label in REFS.items():
            for model in MODELS:
                key = model + "_over_" + ref
                a, b = prior[c][key], r[key]
                if np.sign(a - 1) != np.sign(b - 1):
                    diff.append(
                        [*short(c), label, model[:3], f"{a:.6f}", f"{b:.6f}", r[key + "_result"]]
                    )
    return (
        table(["Condition", "T", "Reference", "Tier", "Preview", "Formal", "Formal verdict"], diff)
        if diff
        else "No cells changed direction."
    )


def counts(rows):
    body = []
    for ref, label in REFS.items():
        for m in MODELS:
            results = [r[m + "_over_" + ref + "_result"] for r in rows]
            body.append([label, m[:3], *[results.count(v) for v in VERDICTS]])
    return table(["Reference", "Tier", *VERDICTS], body)


def interval(row, ref, model="W64-L2"):
    k = model + "_over_" + ref
    return f"{row[k]:.4f} [{row[k + '_lo']:.4f}, {row[k + '_hi']:.4f}]"


def ratio_figures(rows):
    from figures_u678 import NAMES, TITLES, draw_ratios

    labels = {k: NAMES[k] for k in ("U1", "U2", "U3", "U4", "U5")}
    labels.update({f"{k}-{lib}": v for k, v in TITLES.items() for lib in ("S", "A")})
    by_id = {short(r["cell"]): r for r in rows}
    note = "1,000 trajectories/cell. Horizontal bars show 95% CIs from 2,000 paired bootstrap resamples. S uses training families only; A adds 5 unseen mechanisms."
    for ref, filename in [("best54", "ratios"), ("default_vb", "ratios_default_vb")]:

        def matrix(suffix):
            return np.array(
                [
                    [[by_id[k, t][m + "_over_" + ref + suffix] for m in MODELS] for k in labels]
                    for t in (200, 1000)
                ]
            )

        ci = np.stack([matrix("_lo"), matrix("_hi")], axis=-1)
        draw_ratios(
            matrix(""), MODELS, labels, note, OUT / "figs" / f"{filename}.png", ci, REFS[ref]
        )


def timings():
    body = []
    for stage, label in (
        ("generation", "Data generation"),
        ("normalize", "Input adaptation"),
        ("vb", "54 baselines"),
        ("bench", "PolicyKF"),
        ("bayes", "GPB2"),
        ("reduce", "Aggregation & bootstrap"),
        ("figures", "Sample figures"),
    ):
        path = OUT / f"{stage}-timing.json"
        d = json.loads(path.read_text())
        body.append(
            [
                f"[{label}]({path.name})",
                d["items"],
                f"{d['seconds']:.1f}",
                d["workers"],
                len(d["pids"]),
                ", ".join(map(str, d["pids"])),
            ]
        )
    return table(
        ["Stage", "Work items", "Seconds", "Configured workers", "Observed workers", "Worker PIDs"],
        body,
    )


def write_report(rows, groups):
    main, div, by_draw = tables(rows, groups)
    ci_table = table(
        ["Condition", "T", "W64 / best54", "W64 / Best default VB"],
        [[*short(r["cell"]), interval(r, "best54"), interval(r, "default_vb")] for r in rows],
    )
    u4 = [r for r in rows if short(r["cell"])[0] == "U4"]
    u4_text = "; ".join(
        f"at T={r['T']}, W64 / best54 = {interval(r, 'best54')} "
        f"({r['W64-L2_over_best54_result']}), W64 avg divergent/seed = {r['W64-L2_div_per_seed']:g}, "
        f"best54 divergent = {r['best54_div']}"
        for r in u4
    )
    with (OUT / "run.log").open() as f:
        start = datetime.fromisoformat(f.readline().strip())
    end = datetime.now(timezone.utc).replace(microsecond=0)
    text = f"""# PolicyKF Unseen and Multi-Mechanism Composite Noise Formal Evaluation

22 cells x 1,000 trajectories = 22,000 trajectories total. Each cell evaluates 54 baselines, 15 PolicyKF checkpoints, and GPB2 on identical trajectories.

## Cell Counts vs. Three Reference Groups

{counts(rows)}

Per-cell 95% confidence intervals: upper bound < 1 is significantly better, lower bound > 1 is significantly worse, and intervals containing 1 are ties (indicating no statistically detected difference). Evaluated per cell without multiple-testing correction.

[Ratio plot vs best54](figs/ratios.png) · [Ratio plot vs best default VB](figs/ratios_default_vb.png)

## Per-Cell Results

ARMSE is in meters: mean 2-D squared position error across 1,000 trajectories at each step, then square root, then mean over time. W16, W32, and W64 are all L2 using push03 and `c100_fb`, computing ARMSE per seed and averaging across 5 seeds. Parentheses after models and GPB2 show ratios to best54 (< 1 means lower error).

{main}

Reuses P3's `agg.Data.best54` and `pick`. `best54` selects per cell among 54 configs including nominal KF; best default VB selects only among the 21 configs with `group=VBd` and source ending in `:default`. Both exclude configs with non-finite trajectories before picking the minimum ARMSE. Config names omit the `vb:` prefix.

### Model Ratios and Divergence Counts

Models are ordered W16 / W32 / W64. A trajectory is divergent if non-finite or tail-50 position RMSE > 100 m. Model columns report mean divergent trajectories per seed (denominator 1,000). Finite divergent trajectories remain included in ARMSE.

{div}

### W64 Ratios and 95% Confidence Intervals

Within each cell, 1,000 full trajectories are resampled with replacement using shared trajectory weights across all methods and seeds. Holding the two per-cell reference configs and five model seeds fixed, ARMSE, 5-seed means, and ratios are recomputed for each resample via `policykf_bench.stats.paired_bootstrap` and `ratio_interval` (8 blocks x 250 resamples; linear 2.5% and 97.5% quantiles). Seeds follow `SeedSequence([20261212, cell_idx, block_idx])` with `cell_idx` starting at 0 in main-table order and `block_idx` in 0-7. Intervals reflect trajectory sampling variability only, not re-selection or retraining variance.

{ci_table}

[Per-cell results & all tier CIs](formal.csv) · [Per-config & per-seed results](cells-long.csv)

## U4 Re-Check

U4 stacks O2a correlated contamination and O4a range-dependent measurement variance throughout the trajectory: {u4_text}.

## U6-U8 Library-A Breakdown by Sampled Mechanisms

With each cell's `best54` fixed, per-trajectory time-mean 2-D position error norm is computed, averaged over 5 seeds for W64, and divided per trajectory by `best54`. The table reports subgroup medians (trajectory count in parentheses; dash for empty groups). Note that this aggregation order differs from full-cell ARMSE ratios.

{by_draw}

Grouped by `label_selected`. "Only" distinguishes O4a vs. O2a while allowing other mechanisms. When both are sampled in U6/U8, their active windows may not overlap. In U7, four mechanisms are active throughout and other mechanisms vary by trajectory, so subgroup differences do not isolate the two-way interaction. [Breakdown data](breakdown.csv)

## Cells Changing Direction vs. Preview

Compares unrounded point estimates across all three model tiers and three references, listing items that crossed 1. Both rounds select references per cell from their own sharded summaries; U1-U5 default VB is backfilled from the preview long table under the same rule. Preview pool 0xD1 (64/cell) and formal pool 0xD2 (1,000/cell) are independent; direction flips alone do not imply a significant difference between rounds.

{changes(rows)}

## Generation and Samples

Reuses [U1-U5](generate.py) and [U6-U8](generate_u678.py) generation logic with seeds `SeedSequence([0x4F4F464556414C30, 0xD2, cond_idx, T, chunk_idx])`, where U1-U5 are 0-4 and U6-S, U6-A, U7-S, U7-A, U8-S, U8-A are 5-10 (fifteen 64-track chunks plus a 40-track tail chunk per cell). Library S has 8 training families; A adds 5 unseen mechanisms.

[U6-A Random Series](figs/U6.png) · [U7-A Full-Track Stack](figs/U7.png) · [U8-A Random Switching](figs/U8.png)

Samples follow the preview rule: first trajectory in each T=200 Library-A cell that draws both O4a and O2a. Plots show ground-truth/measured positions, nominal KF normalized innovation norm, and per-step mechanism switches.

## Run Record

CPU only, single-threaded numerical libraries. From {start.isoformat()} to report completion {end.isoformat()}, wall-clock elapsed {end - start}. Per-stage timings exclude inter-stage startup overhead.

{timings()}

[Run log](run.log) · [Exit code](DONE) · [Config & provenance](../../manifest.yaml)
"""
    (OUT / "REPORT.md").write_text(text)


if __name__ == "__main__":
    results = run_batch("reduce", formal_cell, [(c, i) for i, c in enumerate(CELLS)], 12, out=OUT)
    by_cell = {item["cell"]: item for item in results}
    rows = [by_cell[c]["summary"] for c in CELLS]
    groups = [g for c in CELLS if "-A_T" in c for g in breakdown(c, by_cell[c]["track_ratio"])]
    agg.write_csv(OUT / "cells-long.csv", [r for c in CELLS for r in by_cell[c]["rows"]])
    agg.write_csv(OUT / "formal.csv", rows)
    agg.write_csv(OUT / "breakdown.csv", groups)

    from figures_u678 import FIGS, sample_plot

    FIGS.mkdir(exist_ok=True)
    run_batch("figures", sample_plot, [(c,) for c in CELLS if c.endswith("-A_T200")], 3, out=OUT)
    ratio_figures(rows)
    write_report(rows, groups)
