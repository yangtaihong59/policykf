"""12-cell preview aggregation, Library-A breakdown, and combined ratio plot with the existing 10 cells."""

import json

import numpy as np
from generate_u678 import CELLS, O
from preview import FORMAL, U678, run_batch
from report import MODELS, Preview, agg, ratios, reduce_cell


def short(cell):
    condition, T = CELLS[cell]
    return condition[:2] + (condition[-2:] if "-" in condition else ""), T


def summary(data, cell):
    row = ratios(data.summary(cell))
    defaults = [s for s in data.ids("VBd") if s.endswith(":default")]
    best = data.pick(defaults, cell)
    row["default_vb"] = best
    row["default_vb_armse"] = data.a(best, cell)
    for m in MODELS:
        row[m + "_over_default_vb"] = row[m] / row["default_vb_armse"]
    return row


def breakdown(cell, ratio):
    with np.load(U678 / "data" / f"{cell}.npz") as a:
        draw = dict(zip(a["label_names"], a["label_selected"].T))
    d, c = draw["O4a"], draw["O2a"]
    count = sum(draw[key] for key in O)
    groups = {
        "With O4a": d,
        "No O4a": ~d,
        "With O2a": c,
        "No O2a": ~c,
        "Both O4a & O2a": d & c,
        "O4a only": d & ~c,
        "O2a only": ~d & c,
        "Neither": ~d & ~c,
    }
    groups.update({f"Unseen {k}": count == k for k in range(len(O) + 1)})
    return [
        dict(
            cell=cell,
            group=key,
            n=int(mask.sum()),
            median_W64_over_best54=float(np.median(ratio[mask])),
        )
        for key, mask in groups.items()
        if mask.any()
    ]


def table(headers, rows):
    def line(items):
        return "| " + " | ".join(map(str, items)) + " |"

    return "\n".join(
        [line(headers), line(["---"] + ["---:"] * (len(headers) - 1)), *[line(r) for r in rows]]
    )


def tables(rows, groups):
    main, div = [], []
    div_keys = ["best54", "GPB2", "KF"]
    if FORMAL:
        div_keys.append("default_vb")
    for r in rows:
        key, T = short(r["cell"])
        main.append(
            [
                key,
                T,
                r["best54"].removeprefix("vb:"),
                f"{r['best54_armse']:.2f}",
                *(f"{r[m]:.2f} ({r[m + '_over_best54']:.3f})" for m in [*MODELS, "GPB2"]),
                f"{r['KF']:.2f}",
                f"{r['default_vb'].removeprefix('vb:')} ({r['default_vb_armse']:.2f})",
            ]
        )
        div.append(
            [
                key,
                T,
                *[
                    " / ".join(f"{r[m + '_over_' + ref]:.3f}" for m in MODELS)
                    for ref in ("default_vb", "GPB2")
                ],
                " / ".join(f"{r[m + '_div_per_seed']:g}" for m in MODELS),
                " / ".join(str(r[m + "_div"]) for m in div_keys),
            ]
        )
    cells = [c for c in CELLS if "-A_T" in c]
    values = {
        (g["group"], g["cell"]): f"{g['median_W64_over_best54']:.3f} ({g['n']})" for g in groups
    }
    keys = list(dict.fromkeys(g["group"] for g in groups))
    keys.sort(key=lambda k: (k.startswith("Unseen "), k if k.startswith("Unseen ") else ""))
    return (
        table(
            [
                "Condition",
                "T",
                "Best config",
                "best54",
                "W16",
                "W32",
                "W64",
                "GPB2",
                "Nominal KF",
                "Best default VB (m)",
            ],
            main,
        ),
        table(
            [
                "Condition",
                "T",
                "Models / Best default VB",
                "Models / GPB2",
                "Model div",
                "best54 / GPB2 / KF" + (" / Default VB" if FORMAL else "") + " div",
            ],
            div,
        ),
        table(
            ["Group", *(f"{short(c)[0]} · {short(c)[1]}" for c in cells)],
            [[k, *(values.get((k, c), "—") for c in cells)] for k in keys],
        ),
    )


def duration():
    seconds = sum(
        json.loads((U678 / f"{stage}-timing.json").read_text())["seconds"]
        for stage in ("generation", "normalize", "vb", "bench", "bayes")
    )
    # The 893 s recorded in the previous REPORT.md already includes 563 shards completed prior to handoff.
    minutes = round((893 + seconds) * 1000 / 64 / 60)
    return f"~{minutes // 60}h {minutes % 60}m", seconds


def write_report(rows, groups):
    main, div, by_draw = tables(rows, groups)
    eta, elapsed = duration()
    text = f"""# PolicyKF Multi-Mechanism Composite Noise U6-U8 Preview

**12 cells x 64 trajectories = 768 trajectories (directional preview only).** This round runs only U6-U8; U1-U5 reuse prior results and the formal run has not started.

All three tiers beat `best54` on the same **8/12 cells** and beat GPB2 on all 12 cells. All four U6 cells beat `best54`, with W64 ratios 0.573-0.779. Under full-track stacking, U7-A W64 changes from 0.414 at T=200 to 1.151 at T=1000, with per-seed mean divergences increasing from 10.6 to 23.2 (different T are sampled independently, so differences cannot be attributed solely to duration).

## Per-Cell Results

Units are meters. W16, W32, W64 are all L2 with push03 checkpoints and `c100_fb`, computing ARMSE per seed and averaging across 5 seeds. Parentheses after models and GPB2 show ratios to `best54` (< 1 means lower error). Config names omit the `vb:` prefix.

{main}

Reuses P3's `agg.Data.best54` and `pick`: exclude configs with non-finite trajectories from the 54 `pool54` configs (which include nominal KF), then pick the minimum ARMSE. Best default VB applies the same rule to the 21 configs with `group=VBd` and source ending in `:default`.

### Model Ratios and Divergence Counts

Models are ordered W16 / W32 / W64. A trajectory is divergent if non-finite or tail-50 position RMSE > 100 m. Model columns report mean divergent count per seed (denominator 64). Finite divergent trajectories remain included in ARMSE.

{div}

Of 36 ratios across the three model tiers vs. best default VB, 35 are < 1. The remaining case (U7-A, T=1000, W32) is 1.000026, displayed as 1.000 at 3 decimals.

[Per-cell data](preview.csv) · [Per-config & per-seed](cells-long.csv)

## Library-A Breakdown by Sampled Mechanisms

Median per-trajectory W64 / `best54` (trajectory count in parentheses; dash for empty groups), holding the full-cell `best54` fixed. Per-trajectory ARMSE sets n=1 in `position_metrics` (time-mean 2-D position error norm), averages W64 across 5 seeds, divides per trajectory, and takes the subgroup median.

{by_draw}

"Only" distinguishes O4a vs. O2a while allowing other mechanisms. Grouped by draw list; sampling both on the same track does not guarantee simultaneous activation. Each cell has only 64 trajectories and some subgroups are smaller. [Breakdown data](breakdown.csv)

**The prior U4 weakness cannot yet be attributed to O4a x O2a.** Across the 6 cells, O2a-present groups have higher medians than O2a-absent groups, while O4a has no consistent direction. In U7-A (closest to U4), at T=1000 the 7 tracks with both have median 0.777 vs. 1.099 for the 13 O2a-only tracks (and only 2 short tracks have both). Other mechanisms and per-cell winning baselines also vary, and subgroup medians can mask high-error tails, preventing direct comparison with U4's full-cell ratio.

## Mechanisms and Composite Implementation

The [outer generator](generate_u678.py) injects `oof.generate` conditions, pool codes, and `_chunk` inside generation workers. Library S contains 8 training families; Library A adds 5 unseen mechanisms without removing any. For each selected F-family on a trajectory, parameters are drawn via `noise.py`'s `noiseset` and full-length T noise is generated via `noisegen`, taking values only on active steps. Unseen mechanisms use matching entries in `oof.py`'s `CONDITIONS` and the prior `apply()` formulas.

| Mechanism | Parameters & composition |
|---|---|
| F1, F2 | `_draw_mix` and `_mixdraw` draw outliers: p ~ U[0.01, 0.20], kappa ~ logU[50, 2000]. F1 scales measurement `r_scale`, F2 scales process `q_scale`. |
| F5 | `_draw_bias` and `_biassched` generate step or ramp biases. `bias_true` is added to measurements after all noise scaling. |
| F6 | `noiseset` draws a in [0.2, 0.8] and `_draw_mix` draws driving contamination. AR(1) measurement `v` from `noisegen` serves as the base, preserving driving contamination. |
| F7 | `_draw_cos` draws Q and R parameters separately; `_cossched` returns slow cosine multipliers applied to each side's variance. |
| F8 | Skewed measurement `v` from `noisegen` serves as the base. When co-active with F6, F6 is retained by library order and only F8's `r_scale` (1/lam on anomalous channel, 1 elsewhere) is multiplied. |
| F13 | `_draw_temporal_spec` draws rate, duration, kappa, and side; `_generate_temporal_noise` generates persistent contamination via independent `_temporal_markov_mask` chains per side. |
| F14 | `_draw_temporal_spec` and `_generate_temporal_noise` generate single-sided or asynchronous Q/R steps, returning multipliers for both sides. |
| O1a, O1b | Draws lam via `oof._chunk`'s t-branch, scaling variance by 1/lam. O1a: meas nu=3. O1b: proc nu=3, meas nu=1.5 (independent). |
| O2a | Reuses corr branch (rho=0.7, p=0.1, kappa=300): standardizes current measurement base by nominal std, multiplies by correlated Cholesky factor on active steps, and scales variance by 300 on contaminated steps. |
| O3a | Turn branch partitions each contiguous active window into uniform slots (round(2 or 6 * window_frac), min 1), placing 20-60 step turns (capped by slot length) with |omega| in [0.02, 0.05] of random sign, propagated via `oof._ct` before adding process noise. |
| O4a | Range branch scales measurement variance by (1 + ||true_pos|| / 2000)^2 after truth propagation. |

When no replacement base is active, nominal Gaussian noise is used. Per-side contamination, Student-t, and variance multipliers are multiplied together and applied via square root. When F6 and F8 are co-active, F8's skew shift is omitted. When O2a co-occurs with a replacement base, the base is retained and transformed by the correlated factor, so realized correlation may deviate from 0.7.

- **U6**: uniformly draws 4-6 mechanisms in random order. Each segment reserves T/10 steps, with remainder split by sorted random integer cutpoints; each boundary draws r in [0, 0.2] independently and extends the preceding segment by floor(r * min_adjacent_len) steps.
- **U7**: draws 4 mechanisms without replacement, active throughout. Library A resamples if all 4 are seen mechanisms.
- **U8**: draws 6 mechanisms without replacement, with independent `_temporal_markov_mask` switches (p_init=1/3, p_off=8/T, p_on=4/T). Whenever > 4 are active on a step, excess items are randomly deactivated for that step without writing back to the underlying chains; all-off is permitted.

In [inputs & labels](data/), `label_names` gives mechanism order, `label_selected[B,M]` records sampled mechanisms, and boolean `label_active[B,T,M]` records post-cap active steps (active means participating in generation, though contamination may not fire or bias may be zero). Library A also records actual turn steps in `label_turn`.

Seeds follow `SeedSequence([0x4F4F464556414C30, 0xD1, cond_idx, T, 0])`, with U6-S, U6-A, U7-S, U7-A, U8-S, U8-A indexed 5-10 (one 64-track chunk per cell).

## Figures and Runtime

[U6-A Random Series](figs/U6.png) · [U7-A Full-Track Stack](figs/U7.png) · [U8-A Random Switching](figs/U8.png) · [Combined 22-cell U1-U8 ratio plot](figs/ratios.png)

Samples take the first trajectory in each T=200 Library-A cell drawing both O4a and O2a (tracks #1, #8, #1 respectively). Panels show truth/measurements, nominal KF normalized innovation norm sqrt(nu^T S^-1 nu), and per-step mechanism switches.

**Formal 22-cell run (1,000 tracks/cell) estimated at {eta}.** Prior 10 cells took ~893 s and this 12-cell round took {elapsed:.1f} s end-to-end, extrapolated linearly via (893 + {elapsed:.1f}) * 1000 / 64. CPU only (10/12 workers for generation/adaptation, 24 for 54 baselines and learned models, 8 for GPB2). Excludes aggregation, plotting, queueing, startup overhead, and host load. Per-stage worker PIDs are in `*-timing.json`.

Ran on CPU only (no GPU used).

[Run log](run.log) · [Seeds & provenance](../../manifest.yaml)
"""
    (U678 / "REPORT.md").write_text(text)


if __name__ == "__main__":
    results = run_batch(
        "reduce", reduce_cell, [(c, T, U678) for c, (_, T) in CELLS.items()], 8, out=U678
    )
    by_cell = {item["cell"]: item for item in results}
    long = [row for c in CELLS for row in by_cell[c]["rows"]]
    data = Preview(long)
    rows = [summary(data, c) for c in CELLS]
    groups = [g for c in CELLS if "-A_T" in c for g in breakdown(c, by_cell[c]["track_ratio"])]
    agg.write_csv(U678 / "cells-long.csv", long)
    agg.write_csv(U678 / "preview.csv", rows)
    agg.write_csv(U678 / "breakdown.csv", groups)

    from figures_u678 import FIGS, ratio_plot, sample_plot

    FIGS.mkdir(exist_ok=True)
    run_batch("figures", sample_plot, [(c,) for c in CELLS if c.endswith("-A_T200")], 3, out=U678)
    ratio_plot(rows, MODELS)
    write_report(rows, groups)
