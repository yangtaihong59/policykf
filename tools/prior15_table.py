#!/usr/bin/env python3
"""Reproduce the 15-family training-prior table from released or locally computed prior54 baselines.

Examples::

    # Baseline-only summary using Release assets (or local baselines if present):
    python tools/prior15_table.py

    # Explicit local baselines computed via `python -m policykf_bench baselines --suite prior54`:
    python tools/prior15_table.py --baselines-dir outputs/baselines --baseline-source local

    # Compute missing local prior54 baselines on the fly (e.g. quick n=64 preset):
    python tools/prior15_table.py --baselines-dir outputs/baselines --run-missing --profile quick

    # Full table with PolicyKF W16/W32/W64 five-seed evaluation:
    python -m policykf_bench eval --exp configs/experiments/paper/paper-prior15.yaml
    python tools/prior15_table.py --eval-dir outputs/experiments/paper-prior15
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
from pathlib import Path

from policykf_bench.aggregate import baseline_errors
from policykf_bench.metrics import position_metrics
from policykf_bench.pools import BASELINE_SOURCES, get_baseline, load_registry

FAMILIES = tuple([f"F{i}" for i in range(1, 15)] + ["F10m"])
WIDTHS = (16, 32, 64)


def compute_baselines(
    *,
    baselines_dir: Path | None = None,
    baseline_source: str | None = None,
) -> tuple[dict[str, dict], dict[str, int], dict[str, int]]:
    reg = load_registry("baselines")["baselines"]
    p54_keys = [k for k in reg if k.startswith("prior54/")]
    if len(p54_keys) != 15 * 54:
        raise ValueError(f"Expected 810 prior54 registry entries, found {len(p54_keys)}")

    per_family: dict[str, dict] = {}
    total_div: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    for fam in FAMILIES:
        keys = [k for k in p54_keys if k.startswith(f"prior54/{fam}/")]
        if len(keys) != 54:
            raise ValueError(f"Expected 54 prior54 keys for {fam}, found {len(keys)}")
        rows = {}
        for key in keys:
            rec = get_baseline(key, baselines_dir=baselines_dir, source=baseline_source)
            src = rec.get("baseline_source", "release")
            source_counts[src] = source_counts.get(src, 0) + 1
            cid = rec["config_id"]
            pm = position_metrics(
                baseline_errors(key, baselines_dir=baselines_dir, source=baseline_source)
            )
            rows[cid] = pm
            total_div[cid] = total_div.get(cid, 0) + int(pm["n_divergent"])

        eligible = {
            cid: pm
            for cid, pm in rows.items()
            if pm["n_nonfinite"] == 0 and math.isfinite(pm["armse_m"])
        }
        best_cid = min(rows, key=lambda c: rows[c]["armse_m"])
        n = int(rows[best_cid]["n"])
        per_family[fam] = {
            "best_config": best_cid,
            "best_armse_m": float(rows[best_cid]["armse_m"]),
            "best_rmse_median_m": float(rows[best_cid]["rmse_median_m"]),
            "median54_armse_m": float(statistics.median(pm["armse_m"] for pm in eligible.values())),
            "eligible": len(eligible),
            "div_best_pct": 100.0 * rows[best_cid]["n_divergent"] / n,
            "div_med_pct": float(
                statistics.median(100.0 * pm["n_divergent"] / n for pm in rows.values())
            ),
            "n": n,
        }
    return per_family, total_div, source_counts


def load_policykf_cells(
    eval_dir: Path, arm: str = "c100_fb"
) -> dict[str, dict[int, dict[str, dict[str, float]]]]:
    cells_csv = eval_dir / "csv" / "cells.csv"
    if not cells_csv.is_file():
        raise FileNotFoundError(
            f"Missing {cells_csv}; run `python -m policykf_bench eval --exp ...` first"
        )
    data: dict[str, dict[int, dict[str, dict[str, float]]]] = {}
    with cells_csv.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] != arm or not row["cell"].startswith("prior-"):
                continue
            fam = row["cell"].removeprefix("prior-")
            if fam not in FAMILIES:
                continue
            width = int(row["width"])
            seed = str(row["seed"])
            metric = row["metric"]
            if metric in ("armse_m", "rmse_median_m", "n_divergent"):
                slot = data.setdefault(fam, {}).setdefault(width, {}).setdefault(seed, {})
                slot[metric] = float(row["value"])
                slot["n"] = float(row["n"])
    for fam in FAMILIES:
        for w in WIDTHS:
            seeds = data.get(fam, {}).get(w, {})
            if len(seeds) != 5:
                raise ValueError(f"Expected 5 seeds for {fam} W{w} arm={arm}, found {len(seeds)}")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--eval-dir",
        type=Path,
        help="Experiment output directory containing csv/cells.csv (e.g. outputs/experiments/paper-prior15)",
    )
    parser.add_argument("--arm", default="c100_fb", help="PolicyKF arm name (default: c100_fb)")
    parser.add_argument(
        "--baselines-dir",
        type=Path,
        default=None,
        help="Optional directory with locally generated prior54 baselines",
    )
    parser.add_argument(
        "--baseline-source",
        choices=BASELINE_SOURCES,
        default=None,
        help="Baseline resolution policy: auto (local-first, default), local, or release",
    )
    parser.add_argument(
        "--run-missing",
        action="store_true",
        help="Compute any missing local prior54 baselines before building the table",
    )
    parser.add_argument(
        "--profile",
        choices=("quick", "paper-core", "paper-full"),
        default="paper-core",
        help="Profile used with --run-missing (default: paper-core)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, max(1, (os.cpu_count() or 2) - 1)),
        help="Worker processes used with --run-missing",
    )
    parser.add_argument(
        "--json-out", type=Path, help="Optional path to write machine-readable summary JSON"
    )
    args = parser.parse_args(argv)

    eff_source = args.baseline_source
    if args.run_missing:
        from policykf_bench.baselines.pool54 import plan_baselines, run_baselines

        jobs, out_root = plan_baselines(
            suites=("prior54",),
            profile=args.profile,
            out_dir=args.baselines_dir,
        )
        run_baselines(jobs, out_root, workers=args.workers)
        args.baselines_dir = out_root
        if eff_source is None:
            eff_source = "local"

    per_family, total_div, source_counts = compute_baselines(
        baselines_dir=args.baselines_dir,
        baseline_source=eff_source,
    )
    min_div_cfg = min(total_div, key=total_div.get)
    min_div_total = int(total_div[min_div_cfg])

    pk = load_policykf_cells(args.eval_dir, arm=args.arm) if args.eval_dir else None

    if pk is None:
        print(
            "| Fam. | Best baseline (54 configs) | ARMSE (m) | Med54 (m) | Div. best (%) | Div. med. (%) |"
        )
        print("|---|---|---:|---:|---:|---:|")
        for fam in FAMILIES:
            b = per_family[fam]
            print(
                f"| {fam} | {b['best_config']} | {b['best_armse_m']:.2f} | "
                f"{b['median54_armse_m']:.2f} | {b['div_best_pct']:.2f} | {b['div_med_pct']:.2f} |"
            )
        print(
            f"\nSmallest 15-family divergence total among 54 baselines: {min_div_total} ({min_div_cfg})"
        )
        summary = {
            "per_family": per_family,
            "min_config_total_div": [min_div_cfg, min_div_total],
            "baseline_sources": source_counts,
        }
    else:
        print(
            "| Fam. | Best baseline (54 configs) | ARMSE | W16 | W32 | W64 | "
            "Div. best (%) | Div. med. (%) | Div. PolicyKF (%) |"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        wins_best = {f"W{w}": 0 for w in WIDTHS}
        wins_median = {f"W{w}": 0 for w in WIDTHS}
        median_all5 = {f"W{w}": 0 for w in WIDTHS}
        seed_total_div: dict[str, dict[str, int]] = {f"W{w}": {} for w in WIDTHS}
        per_fam_out = {}

        for fam in FAMILIES:
            b = per_family[fam]
            pk_armse = {}
            pk_div_pct = {}
            for w in WIDTHS:
                seeds = pk[fam][w]
                wkey = f"W{w}"
                mean_armse = statistics.fmean(s["armse_m"] for s in seeds.values())
                pk_armse[wkey] = mean_armse
                if mean_armse < b["best_armse_m"]:
                    wins_best[wkey] += 1
                if mean_armse < b["median54_armse_m"]:
                    wins_median[wkey] += 1
                if all(s["rmse_median_m"] < b["best_rmse_median_m"] for s in seeds.values()):
                    median_all5[wkey] += 1
                for sd, vals in seeds.items():
                    seed_total_div[wkey][sd] = seed_total_div[wkey].get(sd, 0) + int(
                        round(vals["n_divergent"])
                    )
                pk_div_pct[wkey] = (
                    100.0
                    * sum(s["n_divergent"] for s in seeds.values())
                    / sum(s["n"] for s in seeds.values())
                )
            div_pk_max = max(pk_div_pct.values())
            per_fam_out[fam] = {
                **b,
                "W16_armse_m": pk_armse["W16"],
                "W32_armse_m": pk_armse["W32"],
                "W64_armse_m": pk_armse["W64"],
                "div_pk_max_pct": div_pk_max,
            }
            print(
                f"| {fam} | {b['best_config']} | {b['best_armse_m']:.2f} | "
                f"{pk_armse['W16']:.2f} | {pk_armse['W32']:.2f} | {pk_armse['W64']:.2f} | "
                f"{b['div_best_pct']:.2f} | {b['div_med_pct']:.2f} | {div_pk_max:.2f} |"
            )

        div_range = {wkey: [min(d.values()), max(d.values())] for wkey, d in seed_total_div.items()}
        print()
        print(
            f"Wins vs. best (fam.):   W16={wins_best['W16']}, W32={wins_best['W32']}, W64={wins_best['W64']}"
        )
        print(
            f"Wins vs. median:        W16={wins_median['W16']}, W32={wins_median['W32']}, W64={wins_median['W64']}"
        )
        print(
            f"Median wins (all 5):    W16={median_all5['W16']}, W32={median_all5['W32']}, W64={median_all5['W64']}"
        )
        print(
            "Divergences (15 fam.):  "
            f"W16={div_range['W16'][0]}--{div_range['W16'][1]}, "
            f"W32={div_range['W32'][0]}--{div_range['W32'][1]}, "
            f"W64={div_range['W64'][0]}--{div_range['W64'][1]}"
        )
        print(
            f"Smallest 15-family divergence total among 54 baselines: {min_div_total} ({min_div_cfg})"
        )
        summary = {
            "per_family": per_fam_out,
            "wins_best": wins_best,
            "wins_median": wins_median,
            "median_all5": median_all5,
            "seed_total_div": seed_total_div,
            "seed_total_div_range": div_range,
            "min_config_total_div": [min_div_cfg, min_div_total],
            "baseline_sources": source_counts,
        }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
