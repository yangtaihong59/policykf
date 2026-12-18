"""N-key numerical ledger: reads only fixed CSVs and stored ledgers without executing paper or task scripts.

Ledger columns: number_id,section,label,display,value_json,unit,operation,sources_json.
Each entry in sources_json has source_csv, csv_line (1-based including header; first data row is 2),
row_key, columns, and values. Verifies every source value and row key without pretending to replay
unimplemented complex operations.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .pools import check_forbidden
from .report import read_csv, write_table

FIELDS = "number_id section label display value_json unit operation sources_json".split()


def read_ledger(path: str | Path) -> list[dict[str, str]]:
    """Read an N-key ledger and validate columns, unique N-keys, and JSON structure."""
    with check_forbidden(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("Numerical ledger column schema mismatch")
        rows = list(reader)
    ids = [r["number_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate N-key in ledger")
    for row in rows:
        if not (row["number_id"].startswith("N") and row["number_id"][1:].isdigit()):
            raise ValueError("Ledger key must be 'N' followed by digits")
        json.loads(row["value_json"])
        if not isinstance(json.loads(row["sources_json"]), list):
            raise ValueError("sources_json must decode to a list")
    return rows


def check_ledger_sources(rows: Sequence[Mapping[str, str]]) -> dict[str, int]:
    """Verify source CSV row keys and field values verbatim; fail on missing data, out-of-range lines, or drift."""
    cache: dict[Path, list[dict[str, str]]] = {}
    references = 0
    for entry in rows:
        for source in json.loads(entry["sources_json"]):
            path = check_forbidden(source["source_csv"])
            if path not in cache:
                with path.open(newline="", encoding="utf-8") as stream:
                    cache[path] = list(csv.DictReader(stream))
            line = source["csv_line"]
            if not 2 <= line < len(cache[path]) + 2:
                raise ValueError(
                    f"{entry['number_id']} source CSV line out of range: {path}:{line}"
                )
            row = cache[path][line - 2]
            expected = [*source["row_key"].items(), *source["values"].items()]
            if any(row.get(k) != str(v) for k, v in expected):
                raise ValueError(f"{entry['number_id']} source mismatch: {path}:{line}")
            if set(source["columns"]) != set(source["values"]):
                raise ValueError(f"{entry['number_id']} source columns and values keys mismatch")
            references += 1
    return dict(entries=len(rows), source_csvs=len(cache), references=references)


def _json_value(value: Any) -> Any:
    """Convert non-finite floats to strings (legacy ledger convention) to produce strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


def _historical_value(operation: str, sources: list[dict]) -> tuple[bool, Any]:
    """Statically replay basic legacy ledger operations; explicitly mark complex paper statistics unsupported."""
    if operation == "count rows":
        return True, len(sources)
    if not sources or any(len(s["columns"]) != 1 for s in sources):
        return False, None
    raw = [s["values"][s["columns"][0]] for s in sources]
    if operation in ("count True", "count significantly_better == True"):
        return True, sum(x == "True" for x in raw)
    if operation.startswith("identity * "):
        if len(raw) != 1:
            raise ValueError("Legacy ledger identity operation must have a single value")
        return True, float(raw[0]) * float(operation.removeprefix("identity * "))
    prefix = "mean,min,max over selected rows; each value * "
    if operation.startswith(prefix):
        values = [float(x) * float(operation.removeprefix(prefix)) for x in raw]
        return True, dict(
            mean=statistics.mean(values), min=min(values), max=max(values), n=len(values)
        )
    if operation == "ordered identity vector":
        return True, [float(x) for x in raw]
    if operation == "sum":
        return True, sum(float(x) for x in raw)
    if operation == "float of verbatim paper devnum" and len(raw) == 1:
        return True, float(raw[0])
    return False, None


def check_ledger_values(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Recompute supported legacy N-key operations and explicitly list uncovered operations."""
    checked, unsupported = 0, {}
    for row in rows:
        supported, value = _historical_value(row["operation"], json.loads(row["sources_json"]))
        if not supported:
            operation = row["operation"]
            unsupported[operation] = unsupported.get(operation, 0) + 1
            continue
        if _json_value(value) != json.loads(row["value_json"]):
            raise ValueError(f"{row['number_id']} ledger value does not match recomputed operation")
        checked += 1
    return dict(
        checked=checked, unsupported_entries=len(rows) - checked, unsupported_operations=unsupported
    )


def csv_sources(
    directory: str | Path, table: str, selector: Mapping[str, Any], column: str
) -> tuple[list[float], list[dict[str, Any]]]:
    """Select one column from a fixed CSV by explicit row key, returning numbers and traceable row evidence."""
    path = check_forbidden(Path(directory) / (table + ".csv"))
    typed = read_csv(directory, table)
    with path.open(newline="", encoding="utf-8") as stream:
        raw = list(csv.DictReader(stream))
    chosen = [
        (i, r) for i, r in enumerate(typed) if all(r.get(k) == v for k, v in selector.items())
    ]
    if not chosen:
        raise ValueError(f"No matching fixed CSV row for selector: {selector}")
    values, sources = [], []
    for index, row in chosen:
        values.append(float(row[column]))
        sources.append(
            dict(
                source_csv=str(path),
                csv_line=index + 2,
                row_key={k: raw[index][k] for k in selector},
                columns=[column],
                values={column: raw[index][column]},
            )
        )
    return values, sources


def make_entry(
    number_id: str,
    values: Sequence[float],
    sources: Sequence[dict[str, Any]],
    *,
    operation: str = "identity",
    section: str = "",
    label: str = "",
    unit: str = "",
    decimals: int = 3,
) -> dict[str, str]:
    """Build one N-key ledger entry using static identity/sum/mean/range/vector operations."""
    if not len(values):
        raise ValueError("Numeric values input cannot be empty")
    if operation == "identity":
        if len(values) != 1:
            raise ValueError("identity operation requires exactly one value")
        value: Any = values[0]
    elif operation == "sum":
        value = sum(values)
    elif operation == "mean":
        value = float(np.mean(values))
    elif operation == "range":
        value = dict(mean=float(np.mean(values)), min=min(values), max=max(values), n=len(values))
    elif operation == "vector":
        value = list(values)
    else:
        raise ValueError(f"Unimplemented ledger operation: {operation}")
    display = f"{value:.{decimals}f}" if isinstance(value, (int, float)) else json.dumps(value)
    return dict(
        number_id=number_id,
        section=section,
        label=label,
        display=display,
        value_json=json.dumps(_json_value(value), ensure_ascii=False, allow_nan=False),
        unit=unit,
        operation=operation,
        sources_json=json.dumps(list(sources), ensure_ascii=False),
    )


def write_ledger(
    path: str | Path, rows: Sequence[Mapping[str, str]], *, dry_run: bool = False
) -> Path:
    """Write numerical ledger with fixed columns; dry_run returns path without writing."""
    return write_table(path, FIELDS, rows, dry_run=dry_run)
