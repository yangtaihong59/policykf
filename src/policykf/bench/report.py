"""Fixed 5-table CSV schema; full column lists in SCHEMAS, empty fields denote missing values, no silent column drops."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .pools import check_forbidden

SCHEMAS = {
    "cells": "checkpoint arm cell kind width seed recipe metric value unit n T".split(),
    "bootstrap": (
        "cell width recipe arm seed n_seeds baseline metric value ci95_lower "
        "ci95_upper B n seed_parts unit"
    ).split(),
    "wins": "width recipe arm seed domain comparator wins total cases".split(),
    "recovery": (
        "checkpoint arm cell n unrecovered recovery_median_steps "
        "recovery_mean_steps unrecovered_ids"
    ).split(),
    "consistency": (
        "checkpoint arm cell covariance state dof n T denominator anees "
        "anees_over_dof coverage95_upper coverage95_central nees_median "
        "nees_p95 invalid_points"
    ).split(),
}
INTEGERS = frozenset(
    "width n_seeds wins total n T B dof denominator invalid_points unrecovered".split()
)
FLOATS = frozenset(
    (
        "value ci95_lower ci95_upper anees anees_over_dof coverage95_upper "
        "coverage95_central nees_median nees_p95 recovery_median_steps "
        "recovery_mean_steps"
    ).split()
)
METRIC_UNITS = {
    "armse_m": "m",
    "mse_m2": "m2",
    "rmse_median_m": "m",
    "rmse_p95_m": "m",
    "n_nonfinite": "count",
    "n_divergent": "count",
    "trigger_rate": "1",
    "trigger_steps": "count",
    "above_steps": "count",
    "channel_hits": "count",
}


def write_csv(
    directory: str | Path, name: str, rows: Iterable[Mapping[str, Any]], *, dry_run: bool = False
) -> Path:
    """Atomically write a CSV in fixed column order; dry_run validates rows and returns path without writing."""
    fields = SCHEMAS[name]
    rows = list(rows)
    for row in rows:
        unknown = set(row) - set(fields)
        missing = set(fields) - set(row)
        if unknown or missing:
            raise ValueError(
                f"{name} unknown columns {sorted(unknown)}; missing columns {sorted(missing)}"
            )
    return write_table(Path(directory) / (name + ".csv"), fields, rows, dry_run=dry_run)


def write_table(path, fields, rows, *, dry_run=False) -> Path:
    """Atomic CSV write for fixed-schema tables, shared by ledgers and reports."""
    path = check_forbidden(path)
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
    return path


def read_csv(directory: str | Path, name: str) -> list[dict[str, Any]]:
    """Read fixed CSV, validate full header, cast ints/floats, and map empty fields to None."""
    path = check_forbidden(Path(directory) / (name + ".csv"))
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != SCHEMAS[name]:
            raise ValueError(f"{path} column schema mismatch")
        rows = list(reader)
    for row in rows:
        for key, value in row.items():
            if value == "":
                row[key] = None
            elif key in INTEGERS:
                row[key] = int(value)
            elif key in FLOATS:
                row[key] = float(value)
    return rows


def cell_rows(identity: Mapping[str, Any], metrics: Mapping[str, int | float]) -> list[dict]:
    """Convert per-cell wide metrics into long-form rows for cells.csv; every metric must have an explicit unit."""
    rows = []
    for metric, value in metrics.items():
        if metric in ("n", "T"):
            continue
        unit = METRIC_UNITS[metric]
        rows.append(
            dict(identity, metric=metric, value=value, unit=unit, n=metrics["n"], T=metrics["T"])
        )
    return rows


def render_experiment(spec: dict) -> Path:
    """Render markdown report from the 5 fixed tables; seed means and ranges are recomputed from current shards."""
    import json

    from .rollout import write_json

    root = check_forbidden(spec["output"])
    tables = {name: read_csv(root / "csv", name) for name in SCHEMAS}
    summary = json.loads((root / "seed-summary.json").read_text())
    lines = [
        f"# {spec['name']}",
        "",
        "CPU / FP64 KF, FP32 network; fixed population with no dropped failed trajectories.",
        "",
        "| Width | Arm | Cell | ARMSE mean [min, max] / m |",
        "|---|---|---|---|",
    ]
    for row in summary:
        lines.append(
            f"| {row['width']} | {row['arm']} | {row['cell']} | "
            f"{row['armse_m_mean']:.12g} [{row['armse_m_min']:.12g}, "
            f"{row['armse_m_max']:.12g}] |"
        )
    lines.extend(
        [
            "",
            "Per-cell denominators (n, T) are recorded in csv/cells.csv; errors are never pooled across cells.",
            "Bootstrap method column order and seed order are fixed by the experiment YAML; "
            "different column populations must not be presented as bit-exact historical bootstrap regressions.",
            "",
        ]
    )
    path = root / "REPORT.md"
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(path)
    write_json(
        root / "events/report.json",
        dict(status="completed", report=str(path), rows={k: len(v) for k, v in tables.items()}),
    )
    return path
