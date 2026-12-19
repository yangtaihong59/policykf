"""Shards -> 5 fixed CSV tables; formulas call metrics/stats only, published by parent in stable key order."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .metrics import consistency_metrics, fixed_errors, position_metrics, recovery_metrics
from .pools import check_forbidden, get_baseline, verify_file
from .report import SCHEMAS, cell_rows, write_csv
from .rollout import completed, prepared_jobs, worker_budget, write_json
from .stats import group_seed_rows, paired_bootstrap, ratio_interval, win_count

HOMES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"]


def read_shards(jobs: list[dict]) -> dict[str, np.ndarray]:
    """Concatenate complete shards for one cell/arm in start-index order; fail on any missing, corrupt, or changed shard."""
    fields: dict[str, list] = {}
    for job in sorted(jobs, key=lambda j: j["identity"]["start"]):
        if completed(job) is None:
            raise FileNotFoundError(job["path"])
        with np.load(check_forbidden(job["path"]), allow_pickle=False) as a:
            for key in ("err2_pos", "finite", "trigger_steps", "channel_hits", "nees", "recovery"):
                if key in a:
                    fields.setdefault(key, []).append(a[key])
    return {k: np.concatenate(v) for k, v in fields.items()}


def _missing_release_hint(key: str, exc: FileNotFoundError) -> FileNotFoundError:
    return FileNotFoundError(
        f"Baseline asset missing for {key!r} ({exc}). Either download Release results "
        "(`python tools/fetch_assets.py --dest $POLICYKF_ASSETS --groups results`) or "
        "compute baselines locally (`python -m policykf_bench baselines --suite bench prior54 ...`)."
    )


def baseline_errors(
    key: str,
    *,
    baselines_dir: str | Path | None = None,
    source: str | None = None,
) -> np.ndarray:
    """Only per-trajectory baselines participate in pairing; never synthesize error arrays from summary-only entries."""
    record = get_baseline(key, baselines_dir=baselines_dir, source=source)
    storage = record["storage"]
    if storage == "local_npz":
        sha = record.get("sha256")
        path = verify_file(record["path"], sha) if sha else check_forbidden(record["path"])
        err_key = record.get("error_key", "err2_pos")
        fin_key = record.get("finite_key", "finite")
        with np.load(path, allow_pickle=False) as a:
            fin = a[fin_key] if fin_key in a else None
            return fixed_errors(a[err_key], fin)
    if storage == "npy":
        try:
            actual = verify_file(record["path"], record["sha256"])
        except FileNotFoundError as exc:
            raise _missing_release_hint(key, exc) from exc
        return np.load(actual, allow_pickle=False)
    if storage == "npz_shards":
        errors = []
        for shard in record["shards"]:
            try:
                actual = verify_file(shard["path"], shard["sha256"])
            except FileNotFoundError as exc:
                raise _missing_release_hint(key, exc) from exc
            with np.load(actual, allow_pickle=False) as a:
                errors.append(fixed_errors(a[shard["error_key"]], a[shard["finite_key"]]))
        return np.concatenate(errors)
    raise ValueError(f"Baseline has summary only and cannot be paired-bootstrapped: {key}")


def _reduce(job: dict) -> dict:
    spec, cell, jobs = job["spec"], job["cell"], job["jobs"]
    groups: dict[tuple, list] = {}
    for j in jobs:
        groups.setdefault((j["identity"]["model"], j["identity"]["arm"]), []).append(j)
    tables = {k: [] for k in SCHEMAS}
    arrays, summaries = {}, []
    for (name, arm), parts in groups.items():
        data = read_shards(parts)
        model, pool = parts[0]["model"], parts[0]["pool"]
        values = position_metrics(data["err2_pos"], data["finite"])
        values.update(
            trigger_steps=int(data["trigger_steps"].sum()),
            channel_hits=int(data["channel_hits"].sum()),
            trigger_rate=float(data["trigger_steps"].sum() / data["err2_pos"].size),
        )
        identity = dict(
            checkpoint=name,
            arm=arm,
            cell=cell,
            kind=pool["kind"],
            width=model["width"],
            seed=model["seed"],
            recipe=model["recipe"],
        )
        tables["cells"].extend(cell_rows(identity, values))
        summaries.append(dict(identity, **values))
        if "recovery" in data:
            tables["recovery"].append(
                dict(
                    checkpoint=name,
                    arm=arm,
                    cell=cell,
                    n=values["n"],
                    **recovery_metrics(data["recovery"]),
                )
            )
        if "nees" in data:
            for i, (cov, state, dof) in enumerate(
                (
                    ("P_plus", "position", 2),
                    ("P_plus", "full", 4),
                    ("P_rep", "position", 2),
                    ("P_rep", "full", 4),
                )
            ):
                tables["consistency"].append(
                    dict(
                        checkpoint=name,
                        arm=arm,
                        cell=cell,
                        covariance=cov,
                        state=state,
                        **consistency_metrics(data["nees"][..., i], dof),
                    )
                )
        arrays[name, arm] = fixed_errors(data["err2_pos"], data["finite"])
    _compare(
        spec,
        cell,
        groups,
        arrays,
        summaries,
        tables,
        baselines_dir=job.get("baselines_dir"),
        baseline_source=job.get("baseline_source"),
    )
    return dict(tables=tables, summaries=summaries, pid=os.getpid())


def _compare(
    spec,
    cell,
    groups,
    arrays,
    summaries,
    tables,
    *,
    baselines_dir=None,
    baseline_source=None,
):
    """Compare arms and explicit per-cell baseline keys; column order is preserved for bit-exact auditing."""
    compare = spec.get("compare", {})
    eff_dir = baselines_dir if baselines_dir is not None else compare.get("baselines_dir")
    eff_source = baseline_source if baseline_source is not None else compare.get("baseline_source")
    baseline_keys = compare.get("baselines", {}).get(cell, [])
    refs = {}
    parts = next(iter(groups.values()))
    for key in baseline_keys:
        full = baseline_errors(key, baselines_dir=eff_dir, source=eff_source)
        slices = []
        for j in parts:
            start, stop = j["identity"]["start"], j["identity"]["stop"]
            if stop > full.shape[0]:
                raise ValueError(
                    f"Baseline {key!r} has {full.shape[0]} trajectories, but shard requires "
                    f"[{start}:{stop}]. Recompute baselines with `--profile paper-core` or match "
                    "shard_starts to the quick subset."
                )
            slices.append(full[start:stop])
        refs[key] = np.concatenate(slices)
    labels = list(arrays) + list(refs)
    all_arrays = list(arrays.values()) + list(refs.values())
    boot = None
    if spec.get("stats", {}).get("bootstrap", False):
        columns = spec["stats"].get("columns")
        if columns:
            ordered = [
                r["baseline"] if "baseline" in r else (r["model"], r["arm"]) for r in columns
            ]
            if len(set(ordered)) != len(ordered) or set(ordered) != set(labels):
                raise ValueError(
                    "stats.columns must cover all model-arm and baseline columns exactly"
                )
            all_arrays = [all_arrays[labels.index(k)] for k in ordered]
            labels = ordered
        ordered_cells = spec["stats"].get("cell_order", HOMES if cell in HOMES else spec["pools"])
        index = ordered_cells.index(cell)
        boot = paired_bootstrap(
            all_arrays, index, home=cell in HOMES, seed_parts=spec["stats"].get("seed_parts")
        )
    for row in summaries:
        key = (row["checkpoint"], row["arm"])
        comparisons = [
            (arm, arrays[row["checkpoint"], arm])
            for arm in compare.get("arms", [])
            if arm != row["arm"]
        ]
        comparisons += list(refs.items())
        for comparator, reference in comparisons:
            label = (
                get_baseline(comparator, baselines_dir=eff_dir, source=eff_source)["method"]
                if comparator in refs
                else comparator
            )
            refkey = (row["checkpoint"], comparator) if comparator in spec["arms"] else comparator
            base = position_metrics(reference)["armse_m"]
            tables["wins"].append(
                dict(
                    width=row["width"],
                    recipe=row["recipe"],
                    arm=row["arm"],
                    seed=row["seed"],
                    domain=row["kind"],
                    comparator=label,
                    **win_count([row["armse_m"]], [base], [cell]),
                )
            )
            if boot is not None:
                interval = ratio_interval(boot, [labels.index(key)], [labels.index(refkey)])
                seed = spec["stats"].get(
                    "seed_parts",
                    [20261110, HOMES.index(cell)]
                    if cell in HOMES
                    else [20261118, 104, spec["pools"].index(cell)],
                )
                tables["bootstrap"].append(
                    dict(
                        cell=cell,
                        width=row["width"],
                        recipe=row["recipe"],
                        arm=row["arm"],
                        seed=row["seed"],
                        n_seeds=1,
                        baseline=label,
                        metric="armse_ratio",
                        value=row["armse_m"] / base,
                        **interval,
                        B=len(boot),
                        n=row["n"],
                        seed_parts=json.dumps(seed),
                        unit="1",
                    )
                )


def calculate(
    spec: dict,
    *,
    baselines_dir: str | Path | None = None,
    baseline_source: str | None = None,
) -> dict[str, list]:
    """One spawned worker item per pool cell, merged in fixed order; stats never re-runs models."""
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    jobs, _ = prepared_jobs(spec)
    dir_arg = str(baselines_dir) if baselines_dir is not None else None
    items = [
        dict(
            spec=spec,
            cell=cell,
            jobs=[j for j in jobs if j["identity"]["cell"] == cell],
            baselines_dir=dir_arg,
            baseline_source=baseline_source,
        )
        for cell in spec["pools"]
    ]
    workers, budget = worker_budget(spec["resources"].get("workers", 16), len(items))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as executor:
        results = list(executor.map(_reduce, items))
    tables = {key: [r for result in results for r in result["tables"][key]] for key in SCHEMAS}
    # Aggregate wins across cells for matching seed/domain/comparator while keeping explicit cell order.
    win_groups = {}
    for row in tables["wins"]:
        key = tuple(row[k] for k in ("width", "recipe", "arm", "seed", "domain", "comparator"))
        if key not in win_groups:
            win_groups[key] = dict(row)
        else:
            target = win_groups[key]
            target["wins"] += row["wins"]
            target["total"] += row["total"]
            target["cases"] = ";".join(filter(None, (target["cases"], row["cases"])))
    tables["wins"] = list(win_groups.values())
    for key, rows in tables.items():
        write_csv(Path(spec["output"]) / "csv", key, rows)
    summary = group_seed_rows(
        [r for result in results for r in result["summaries"]],
        ["width", "recipe", "arm", "kind", "cell"],
        ["armse_m", "mse_m2", "rmse_median_m", "rmse_p95_m", "trigger_rate"],
    )
    write_json(Path(spec["output"]) / "seed-summary.json", summary)
    write_json(
        Path(spec["output"]) / "events/stats.json",
        dict(
            status="completed",
            workers=workers,
            budget=budget,
            pids=sorted({r["pid"] for r in results}),
            rows={k: len(v) for k, v in tables.items()},
        ),
    )
    return tables
