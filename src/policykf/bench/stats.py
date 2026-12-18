"""Paired trajectory bootstrap, seed summaries, strict win counts, and gain retention ratios.

Bootstrap preserves historical column ordering, FP64 precision, 32-draw mini-batches, and matmul reduction order.
Home cells use seed_parts=(20261110, home_idx) with block as the last SeedSequence element;
15-family / E8 cells default to seed_parts=(20261118, 104, cell_idx), matching lambda-cap-check.
40 blocks x 250 draws; all methods share multinomial trajectory weights with fixed checkpoints.
"""

from __future__ import annotations

import os
import resource
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

_BOOTSTRAP_DATA = None


def _bootstrap_init(errors, methods, seed, statistic):
    global _BOOTSTRAP_DATA
    _BOOTSTRAP_DATA = errors, methods, seed, statistic


def _bootstrap_work(block):
    errors, methods, seed, statistic = _BOOTSTRAP_DATA
    start = time.monotonic()
    value = bootstrap_block(errors, methods, seed, block, statistic=statistic)
    return value, dict(
        block=block,
        pid=os.getpid(),
        seconds=time.monotonic() - start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )


def bootstrap_block(
    errors: np.ndarray,
    methods: int,
    seed_parts: Sequence[int],
    block: int,
    count: int = 250,
    step: int = 32,
    statistic: str = "armse",
) -> np.ndarray:
    """Compute one paired multinomial-weight ARMSE bootstrap block over flattened [n, methods*T] errors."""
    errors = np.asarray(errors, dtype=np.float64)
    n, columns = errors.shape
    if n < 1 or methods < 1 or columns % methods or count < 1 or step < 1:
        raise ValueError("Invalid bootstrap dimensions or count")
    if statistic not in ("armse", "mse"):
        raise ValueError("Unknown bootstrap statistic")
    steps = columns // methods
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([*seed_parts, block])))
    result = np.empty((count, methods))
    for start in range(0, count, step):
        take = min(step, count - start)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=take).astype(np.float64)
        mse = ((weights / n) @ errors).reshape(take, methods, steps)
        result[start : start + take] = (np.sqrt(mse) if statistic == "armse" else mse).mean(2)
    return result


def paired_bootstrap(
    arrays: Sequence[np.ndarray],
    cell_index: int,
    *,
    seed_parts: Sequence[int] | None = None,
    home: bool = False,
    blocks: int = 40,
    statistic: str = "armse",
    workers: int = 1,
    observer: Callable[[dict], None] | None = None,
) -> np.ndarray:
    """Concatenate [n, T] arrays in caller-specified column order and return [blocks*250, methods] ARMSE draws."""
    if not arrays or any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("All methods must share the same [n, T] population and horizon")
    seed = (
        seed_parts
        if seed_parts is not None
        else ((20261110, cell_index) if home else (20261118, 104, cell_index))
    )
    errors = np.concatenate(arrays, axis=1).astype(np.float64)
    if type(workers) is not int or workers < 1 or blocks < 1:
        raise ValueError("workers and blocks must be positive integers")
    if workers > 1:
        from policykf.bench.rollout import worker_budget

        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            os.environ[key] = "1"
        count, budget = worker_budget(workers, blocks)
        if count < 2:
            raise ValueError(
                "Parallel bootstrap requires at least 2 work items and available workers"
            )
        start, results, pids = time.monotonic(), [], set()
        with ProcessPoolExecutor(
            count,
            mp_context=get_context("spawn"),
            initializer=_bootstrap_init,
            initargs=(errors, len(arrays), seed, statistic),
        ) as executor:
            for value, event in executor.map(_bootstrap_work, range(blocks)):
                results.append(value)
                pids.add(event["pid"])
                if observer:
                    observer(
                        dict(
                            event,
                            completed=len(results),
                            total=blocks,
                            workers=count,
                            pids=sorted(pids),
                            budget=budget,
                            elapsed_seconds=time.monotonic() - start,
                        )
                    )
        return np.concatenate(results)
    # Workers run BLAS single-threaded; do the same here so serial and parallel draws are
    # bitwise identical (a multi-threaded GEMM may reduce in a different order).
    with threadpool_limits(limits=1, user_api="blas"):
        return np.concatenate(
            [
                bootstrap_block(errors, len(arrays), seed, b, statistic=statistic)
                for b in range(blocks)
            ]
        )


def ratio_interval(
    values: np.ndarray, numerator: Sequence[int], denominator: Sequence[int]
) -> dict[str, float]:
    """Average checkpoint ARMSE per resample first, then take the ratio and linear percentile CI."""
    ratio = values[:, numerator].mean(1) / values[:, denominator].mean(1)
    lo, hi = np.percentile(ratio, [2.5, 97.5], method="linear")
    return dict(ci95_lower=float(lo), ci95_upper=float(hi))


def independent_bootstrap(
    left: Sequence[np.ndarray],
    right: Sequence[np.ndarray],
    *,
    seed_parts: Sequence[int],
    blocks: int = 40,
    statistic: str = "armse",
    workers: int = 1,
    observer: Callable[[dict], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Independently resample two pools; methods within each pool remain paired without cross-pool index pairing."""
    return (
        paired_bootstrap(
            left,
            0,
            seed_parts=(*seed_parts, 0),
            blocks=blocks,
            statistic=statistic,
            workers=workers,
            observer=observer,
        ),
        paired_bootstrap(
            right,
            0,
            seed_parts=(*seed_parts, 1),
            blocks=blocks,
            statistic=statistic,
            workers=workers,
            observer=observer,
        ),
    )


def seed_summary(values: Sequence[float]) -> dict[str, float | int]:
    """Return mean, sample std (ddof=1), and [min, max] in caller-specified seed order."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not len(a):
        raise ValueError("At least one seed is required")
    return dict(
        n_seeds=len(a),
        mean=float(a.mean()),
        std=float(a.std(ddof=1)) if len(a) > 1 else float("nan"),
        min=float(a.min()),
        max=float(a.max()),
    )


def group_seed_rows(
    rows: Sequence[dict[str, Any]], keys: Sequence[str], metrics: Sequence[str]
) -> list[dict[str, Any]]:
    """Group rows by explicit keys, sort by seed, and summarize mean/std/min/max per metric."""
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    result = []
    for key, group in sorted(groups.items()):
        ordered = sorted(group, key=lambda r: int(r["seed"]))
        row = dict(zip(keys, key, strict=True))
        row["n_seeds"] = len(group)
        for metric in metrics:
            summary = seed_summary([float(r[metric]) for r in ordered])
            row.update({metric + "_" + k: summary[k] for k in ("mean", "std", "min", "max")})
        result.append(row)
    return result


def win_count(
    armse: np.ndarray, comparator: np.ndarray, cases: Sequence[str]
) -> dict[str, int | str]:
    """Average ARMSE across seeds per cell; count strict wins (< comparator) only (ties do not win)."""
    values, baseline = np.asarray(armse, dtype=float), np.asarray(comparator, dtype=float)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or baseline.shape != (len(cases),) or values.shape[1] != len(cases):
        raise ValueError("Shape mismatch between armse [seeds, cells] and comparator [cells]")
    winners = [c for c, won in zip(cases, values.mean(0) < baseline, strict=True) if won]
    return dict(wins=len(winners), total=len(cases), cases=";".join(winners))


def retention(kf: float, alternative: float, full: float) -> dict[str, float | bool | None]:
    """Compute (KF - X) / (KF - PolicyKF), preserving negative denominators and returning None when denominator is 0."""
    denominator = float(kf) - float(full)
    return dict(
        gain_denominator=denominator,
        retention=(float(kf) - float(alternative)) / denominator if denominator else None,
        zero_denominator=denominator == 0,
        positive_full_gain=denominator > 0,
    )


def seed_mean_retention(
    kf: float, alternative: Sequence[float], full: Sequence[float]
) -> dict[str, float | bool | None]:
    """Average metrics across seeds in a cell before computing gain retention, rather than averaging per-seed ratios."""
    if len(alternative) != len(full) or not len(full):
        raise ValueError("Full and alternative models must have the same non-empty seed population")
    return retention(kf, float(np.mean(alternative)), float(np.mean(full)))
