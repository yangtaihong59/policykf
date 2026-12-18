"""Report P3's 15-family tuned transfer comparison separately; primary results reuse original per-cell aggregation and bootstrap."""

import json

from pool_o import CELLS, FORMAL, INDEX, OUT, N, base
from preview import P3, SCRATCH, run_batch
from report import Preview, agg, reduce_cell
from report_formal import counts, formal_cell, interval
from report_u678 import short, summary, table, tables

# Both short() and formal_cell() look up condition names and T from this dict; the task list uses only this file's 6 cells.
base.CELLS.update(CELLS)
PT = json.loads((P3 / "code/vb/configs-pt.json").read_text())


def prior_tuned():
    from evaluate import init_vb, rollout, vb_eval

    inputs = SCRATCH / "derived/transfer/inputs"
    cells = {c: json.loads((inputs / c / "manifest.json").read_text())["cell"] for c in CELLS}
    jobs = []
    for c, (_, T) in CELLS.items():
        block = max(1, min(16, 4000 // T))
        for start in range(0, N, block):
            for cfg in PT:
                jobs.append(
                    dict(
                        config=cfg,
                        cell=c,
                        start=start,
                        stop=min(start + block, N),
                        out=str(OUT / "pt"),
                    )
                )
    jobs.sort(key=lambda j: (-cells[j["cell"]]["T"], j["start"], j["config"]["id"]))
    workers, _ = rollout.worker_budget(24, len(jobs))
    run_batch("pt", vb_eval.work, [(j,) for j in jobs], workers, init_vb, (cells,), out=OUT)


def reduce_o(cell):
    T = CELLS[cell][1]
    if FORMAL:
        item = formal_cell(cell, INDEX[cell])
    else:
        item = reduce_cell(cell, T, OUT)
        item["summary"] = summary(Preview(item["rows"]), cell)
    for cfg in PT:
        key = cfg["id"].replace("@", "-").replace(":", "_")
        arrays, _ = agg.load(dict(kind="vb", dir=OUT / "pt" / key / cell, n=N, T=T))
        if "problem" in arrays:
            raise ValueError((cell, key, arrays["problem"]))
        m = agg.position_metrics(arrays["err"])
        item["rows"].append(
            dict(
                cell=cell,
                src="pt:" + cfg["id"][3:],
                n=N,
                T=T,
                armse_m=m["armse_m"],
                n_nonfinite=m["n_nonfinite"],
                n_divergent=m["n_divergent"],
            )
        )
    data = Preview(item["rows"])
    data.pt = PT
    best = data.bestpt(cell)
    item["pt"] = dict(
        cell=cell,
        best_pt=best,
        best_pt_armse=data.a(best, cell),
        best_pt_div=data.rows[best, cell]["n_divergent"] if best else None,
    )
    assert len(data.rows) == 80 and len(data.ids("VBd")) == 21
    return item


def write_report(rows, pts, filename):
    main, div, _ = tables(rows, [])
    pt_table = table(
        ["Condition", "T", "Best 15-family tuned config", "ARMSE (m)", "Divergent"],
        [[*short(r["cell"]), r["best_pt"], r["best_pt_armse"], r["best_pt_div"]] for r in pts],
    )
    if FORMAL:
        ci = table(
            ["Condition", "T", "W64 / best54", "W64 / Best default VB"],
            [[*short(r["cell"]), interval(r, "best54"), interval(r, "default_vb")] for r in rows],
        )
        note = f"""2000 paired trajectory bootstrap resamples per cell, holding per-cell references and 5 model seeds fixed. Cell indices 22-27 follow the original formal CI and verdict rules.

{ci}

{counts(rows)}"""
    else:
        note = "Only 16 trajectories per cell for pipeline and plot verification; not indicative of formal results."
    (
        OUT / "REPORT.md"
    ).write_text(f"""# U6-O, U7-O, U8-O {"Formal Evaluation" if FORMAL else "Preview"}

Samples exclusively from O1a, O1b, O2a, O2b, O3a, O3b, O4a, O4b ({N} trajectories/cell). See [notes](../../RESULT.md) for mechanisms/seeds and [label counts](label-counts.csv) for per-cell checks.

![Fig 5 right-column new conditions](fig5-right.png)

## Per-Cell ARMSE (m)

W16, W32, W64 are 5-seed means with ratios to best54 in parentheses. best54 includes nominal KF; best default VB is selected separately from 21 default candidates.

{main}

Models are ordered W16 / W32 / W64, with divergence counts averaged per seed. Non-finite or tail-50 position RMSE > 100 m counts as divergent; finite divergent trajectories remain in ARMSE.

{div}

{note}

## Separately Reported 15-Family Tuned Comparison

These 10 configs were not included in the original formal entry point. Following P3 step7, we select the best independently here while preserving best54's original denominator and candidate pool.

{pt_table}

[Per-cell table]({filename}) · [Per-config table](cells-long.csv) · [Tuned comparison](pt-best.csv) · [Progress & timing](run.log)
""")


if __name__ == "__main__":
    prior_tuned()
    results = run_batch("reduce", reduce_o, [(c,) for c in CELLS], 6, out=OUT)
    by_cell = {r["cell"]: r for r in results}
    rows = [by_cell[c]["summary"] for c in CELLS]
    pts = [by_cell[c]["pt"] for c in CELLS]
    name = "formal.csv" if FORMAL else "preview.csv"
    agg.write_csv(OUT / "cells-long.csv", [r for c in CELLS for r in by_cell[c]["rows"]])
    agg.write_csv(OUT / "pt-best.csv", pts)
    agg.write_csv(OUT / name, rows)
    from fig5 import draw

    draw(OUT / name, OUT / "fig5-right.png")
    write_report(rows, pts, name)
    print("REPORT", OUT / "REPORT.md")
