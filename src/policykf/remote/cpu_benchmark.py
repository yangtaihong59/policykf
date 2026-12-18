"""Bounded CPU throughput benchmark for fixed-pool fine-tuning; calls train_pool directly with unchanged formulas."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import read, sha, write

_barrier = None


def _initialize(barrier) -> None:
    global _barrier
    _barrier = barrier


def cpu_sample() -> dict[int, list[int]]:
    """Read-only per-core cumulative counters without claiming or altering other processes' affinity."""
    rows = {}
    for line in Path("/proc/stat").read_text().splitlines():
        fields = line.split()
        if fields[0].startswith("cpu") and fields[0][3:].isdigit():
            rows[int(fields[0][3:])] = [int(v) for v in fields[1:]]
    return rows


def free_cpus(
    before: dict, after: dict, allowed: set[int], busy_limit: float = 0.25
) -> tuple[list[int], float]:
    """Concurrency must not exceed measured idle capacity and requires matching low-busy cores."""
    fractions = {}
    for cpu in sorted(allowed & before.keys() & after.keys()):
        delta = [b - a for a, b in zip(before[cpu], after[cpu], strict=True)]
        total = sum(delta[:8])
        if total > 0:
            fractions[cpu] = (delta[3] + delta[4]) / total
    available = sorted(
        (c for c in fractions if fractions[c] >= 1 - busy_limit), key=lambda c: (-fractions[c], c)
    )
    return available, sum(fractions.values())


def aggregate(rows: list[dict]) -> dict:
    """Steady state spans full epoch 1->5 boundaries, including four holdout evals and checkpoint saves."""
    if not rows or len({r["pid"] for r in rows}) != len(rows):
        raise ValueError("Each item must be completed by a distinct process")
    for r in rows:
        if r["updates"] != 20 or r["steady_updates"] != 16:
            raise ValueError("Short benchmark must complete 20 total and 16 steady-state updates")
        if r["steady_end"] <= r["steady_start"]:
            raise ValueError("Invalid timing interval")
    span = max(r["steady_end"] for r in rows) - min(r["steady_start"] for r in rows)
    rates = [16 / (r["steady_end"] - r["steady_start"]) for r in rows]
    return dict(
        processes=len(rows),
        observed_pids=sorted(r["pid"] for r in rows),
        steady_candidate_updates_per_second=16 * len(rows) / span,
        per_process_updates_per_second=rates,
        mean_per_process_updates_per_second=sum(rates) / len(rows),
        steady_window_seconds=span,
        per_process=rows,
    )


def worker(plan: dict, index: int, cpu: int, directory: str) -> dict:
    os.sched_setaffinity(0, {cpu})
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TORCHINDUCTOR_COMPILE_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    from policykf.train import loop
    from policykf.train.pool import train_pool
    from policykf.train.recipe import load_recipe

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    candidate = plan["candidate"]
    recipe = load_recipe(plan["recipe"], [*candidate["overrides"], "device=cpu", "compile=eager"])
    assert recipe["data"]["pool"] == "YH10-tune1000" and recipe["data"]["batch"] == 200
    assert recipe["optim"]["microbatch"] == 0 and recipe["net"]["hidden"] == 32
    out = Path(directory) / f"worker{index}"
    loss_records, origin = [], []
    original = loop.atomic_write_json
    progress = Path(directory) / f"worker{index}-progress.json"
    os.environ["POLICYKF_PROGRESS_PATH"] = str(progress)

    def observe(path, value):
        result = original(path, value)
        if Path(path) == out / "config.json":
            origin.append(time.monotonic())
        if Path(path) == progress:
            assert math.isfinite(value["loss"])
            loss_records.append(
                dict(update=value["updates"], loss=value["loss"], monotonic=time.monotonic())
            )
        return result

    loop.atomic_write_json = observe
    try:
        if _barrier is not None:
            _barrier.wait(timeout=300)
        start = time.monotonic()
        summary = train_pool(recipe, candidate["seed"], out, max_updates=20)
        elapsed = time.monotonic() - start
    finally:
        loop.atomic_write_json = original
    epochs = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert [r["updates"] for r in epochs] == [4, 8, 12, 16, 20]
    assert summary["updates"] == len(loss_records) == 20 and not summary["early_stopped"]
    result = dict(
        pid=os.getpid(),
        cpu=cpu,
        threads=1,
        updates=20,
        steady_updates=16,
        steady_start=origin[0] + epochs[0]["elapsed_seconds"],
        steady_end=origin[0] + epochs[-1]["elapsed_seconds"],
        elapsed_seconds_including_pool_setup=elapsed,
        loss_first10=loss_records[:10],
        config_sha256=sha(out / "config.json"),
        probe_only=True,
        formal_candidate=False,
        GPU_visible=False,
    )
    write(out / "cpu-profile.json", result)
    return result


def run(plan_path: Path) -> dict:
    plan = read(plan_path)
    assert plan["requested_processes"] == [1, 8, 16] and plan["updates_each"] == 20
    assert plan["probe_only"] and not plan["promote_checkpoint"]
    output, root = Path(plan["result"]), Path(plan["output_root"])
    if output.exists() or root.exists():
        raise FileExistsError("CPU benchmark output already exists; refusing to overwrite")
    root.mkdir(parents=True)
    allowed = set(os.sched_getaffinity(0)) - set(plan["formal_reserved_cpus"])
    assert not allowed & set(plan["formal_reserved_cpus"])
    ctx = mp.get_context("spawn")
    results = []
    for count in plan["requested_processes"]:
        before = cpu_sample()
        time.sleep(2)
        after = cpu_sample()
        cores, capacity = free_cpus(before, after, allowed)
        # Reserve two cores for parent/OS; mark 8/16 tiers resource_limited instead of shrinking concurrency.
        limit = min(max(0, len(cores) - 2), max(0, math.floor(capacity) - 2))
        audit = dict(
            allowed_cpus=sorted(allowed),
            low_busy_cpus=cores,
            idle_core_equivalents=capacity,
            process_limit=limit,
            formal_reserved_cpus=plan["formal_reserved_cpus"],
        )
        if count > limit:
            results.append(
                dict(
                    requested_processes=count,
                    status="resource_limited",
                    launched_processes=0,
                    resource_audit=audit,
                )
            )
        else:
            directory = root / f"processes{count}"
            directory.mkdir()
            with ProcessPoolExecutor(
                count, mp_context=ctx, initializer=_initialize, initargs=(ctx.Barrier(count),)
            ) as pool:
                rows = list(
                    pool.map(
                        worker,
                        [plan] * count,
                        range(count),
                        cores[:count],
                        [str(directory)] * count,
                    )
                )
            result = aggregate(rows)
            result.update(status="completed", requested_processes=count, resource_audit=audit)
            results.append(result)
        write(root / "progress.json", dict(status="running", results=results, utc=time.time()))
    value = dict(
        status="completed",
        plan_sha256=sha(plan_path),
        backend="CPU eager train_pool, FP64 KF/FP32 network, one native thread/process",
        results=results,
        probe_only=True,
        promoted_checkpoint=False,
        numerical_comparison_pending=True,
        utc=time.time(),
    )
    write(output, value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.plan)
    print(json.dumps({k: v for k, v in result.items() if k != "results"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
