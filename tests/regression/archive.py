"""Historical artifact adapter: only concatenates arrays and row keys; all statistical formulas delegate to bench."""

from __future__ import annotations

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np

from policykf_bench.metrics import (
    consistency_metrics,
    fixed_errors,
    position_metrics,
    recovery_metrics,
    recovery_steps,
)
from policykf_bench.pools import check_forbidden, get_pool
from policykf_bench.stats import bootstrap_block

FOLLOWUP = "evaluation-archive"
HOMES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"]
PUSHES = ("P1a", "P1b", "P2a", "P2b", "P3")
POSITION = ["armse_m", "mse_m2", "rmse_median_m", "rmse_p95_m", "n_divergent", "trigger_rate"]


def read_json(path):
    return json.loads(check_forbidden(path).read_text())


def csv_read(path):
    with check_forbidden(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def remap(path, root):
    """Explicitly remap test relocation root; production paths still resolve through the unified resource_path."""
    path = check_forbidden(path)
    return (
        root / path.relative_to("$POLICYKF_DATA") if path.is_relative_to("$POLICYKF_DATA") else path
    )


def csv_write(path, rows, fields=None):
    rows = list(rows)
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def assert_csv_exact(actual, expected):
    """Assert historical CSV values and formatting match byte-for-byte; print first differing record on mismatch."""
    if actual.read_bytes() != check_forbidden(expected).read_bytes():
        left, right = csv_read(actual), csv_read(expected)
        assert len(left) == len(right), (actual, len(left), len(right))
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            assert a == b, (
                expected,
                index,
                {k: (a.get(k), b.get(k)) for k in a if a.get(k) != b.get(k)},
            )
        raise AssertionError(f"CSV byte mismatch: {actual} / {expected}")


def run_items(function, jobs, output, tag):
    """Run independent reductions in a spawn pool, logging real PID, progress, throughput, and ETA."""
    workers = min(int(os.environ.get("POLICYKF_BENCH_WORKERS", "16")), len(jobs))
    if not 2 <= workers <= min(24, len(os.sched_getaffinity(0)) - 1):
        raise ValueError(
            "Regression batch requires 2..24 workers and must reserve a CPU for the main process"
        )
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    results = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(function, job) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results) <= 2 or len(results) % 40 == 0 or len(results) == len(jobs):
                elapsed = time.monotonic() - start
                progress = dict(
                    stage=tag,
                    done=len(results),
                    total=len(jobs),
                    workers=workers,
                    pids=sorted({r["pid"] for r in results}),
                    elapsed_s=elapsed,
                    items_per_s=len(results) / elapsed,
                    eta_s=elapsed * (len(jobs) - len(results)) / len(results),
                )
                (output / (tag + "-progress.json")).write_text(json.dumps(progress) + "\n")
                print(json.dumps(progress), flush=True)
    assert len({r["pid"] for r in results}) >= 2
    return results


def parts(folder, n):
    """Explicitly require 64-trajectory shards; fail if any shard is missing."""
    paths = [check_forbidden(folder / f"{s:05d}.npz") for s in range(0, n, 64)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def arrays(paths, prefix, fields):
    result = {k: [] for k in fields}
    for path in paths:
        with np.load(check_forbidden(path), allow_pickle=False) as saved:
            for key in fields:
                result[key].append(np.atleast_1d(saved[prefix + key]))
    return {k: np.concatenate(v) for k, v in result.items()}


def error_source(root, mode, model, arm, cell):
    """Pass a read-only historical shard descriptor to bootstrap without saving error copies in basetemp."""
    folder = root / ("evaluation/shards" if mode == "seeds" else "shards")
    name, _, push = cell.partition("/")
    prefix = arm + "__" + (push + "__" if push else "")
    return dict(paths=parts(folder / model / name, get_pool(cell)["n"]), prefix=prefix)


def read_errors(source):
    """Preserve bitwise semantics of fixed_errors; new R2 home-benchmark errors may be passed directly as in-memory arrays."""
    if isinstance(source, np.ndarray):
        return source
    if isinstance(source, dict):
        data = arrays(source["paths"], source["prefix"], ["err2_pos", "finite"])
        return fixed_errors(data["err2_pos"], data["finite"])
    return np.load(check_forbidden(source), mmap_mode="r")


def seed_case(job):
    root, output, model, case = job
    paths = parts(root / "evaluation/shards" / model["name"] / case["name"], case["n"])
    rows, consistency = [], []
    for arm in ("plain", "c100_fb") if model["arm"] == "push03" else ("plain",):
        base = (
            arrays(paths, arm + "__none__", ["err2_pos"])["err2_pos"]
            if case["kind"] == "e8"
            else None
        )
        for push in PUSHES if base is not None else ("",):
            prefix = arm + "__" + (push + "__" if push else "")
            keys = [
                "err2_pos",
                "finite",
                "trigger_steps",
                "above_steps",
                "channel_hits",
                "min_actual_lambda",
                "max_cap_excess",
            ]
            keys += ["recovery"] if push else []
            keys += ["nees"] if case["kind"] == "native" else []
            data = arrays(paths, prefix, keys)
            ep, finite = data["err2_pos"], data["finite"]
            assert len(ep) == case["n"]
            row = dict(
                model=model["name"],
                width=model["width"],
                seed=model["seed"],
                training_host=model["training_host"],
                training_gpu=model["gpu_model"],
                recipe=model["arm"],
                arm=arm,
                kind=case["kind"],
                case=case["name"] + ("/" + push if push else ""),
                **position_metrics(ep, finite),
                trigger_steps=int(data["trigger_steps"].sum()),
                total_steps=ep.size,
                above_steps=int(data["above_steps"].sum()),
                channel_hits=int(data["channel_hits"].sum()),
                max_cap_excess=float(data["max_cap_excess"].max()),
                min_actual_lambda=float(data["min_actual_lambda"].min()),
                unrecovered=None,
            )
            row["trigger_rate"] = row["trigger_steps"] / ep.size
            if push:
                recovery = recovery_steps(ep, base)
                np.testing.assert_array_equal(recovery, data["recovery"])
                assert recovery.dtype == data["recovery"].dtype
                assert recovery.tobytes() == data["recovery"].tobytes()
                row.update(recovery_metrics(recovery))
            if case["kind"] == "native":
                for i, (cov, state, dof) in enumerate(
                    [
                        ("P_plus", "position", 2),
                        ("P_plus", "full", 4),
                        ("P_rep", "position", 2),
                        ("P_rep", "full", 4),
                    ]
                ):
                    consistency.append(
                        dict(
                            model=model["name"],
                            width=model["width"],
                            seed=model["seed"],
                            recipe=model["arm"],
                            arm=arm,
                            case=case["name"],
                            covariance=cov,
                            state=state,
                            **consistency_metrics(data["nees"][..., i], dof),
                        )
                    )
            rows.append(row)
    return dict(rows=rows, consistency=consistency, pid=os.getpid())


def lambda_case(job):
    root, output, model, case = job
    paths = parts(root / "shards" / model["name"] / case["name"], case["n"])
    rows = []
    for push in PUSHES if case["kind"] == "e8" else ("",):
        cell = case["name"] + ("/" + push if push else "")
        for arm in ("c100_fb", "lamcap"):
            prefix = arm + "__" + (push + "__" if push else "")
            fields = ["err2_pos", "finite", "nees_pos_rep", "trigger_steps"] + (
                ["recovery"] if push else []
            )
            data = arrays(paths, prefix, fields)
            ep, finite = data["err2_pos"], data["finite"]
            assert len(ep) == case["n"]
            ne = consistency_metrics(data["nees_pos_rep"], 2)
            row = dict(
                model=model["name"],
                width=model["width"],
                seed=model["seed"],
                kind=case["kind"],
                case=cell,
                arm=arm,
                **position_metrics(ep, finite),
                position_anees=ne["anees"],
                position_anees_over_2=ne["anees_over_dof"],
                position_nees_median=ne["nees_median"],
                position_nees_p95=ne["nees_p95"],
                position_coverage95_upper=ne["coverage95_upper"],
                nees_denominator=ne["denominator"],
                nees_invalid_points=ne["invalid_points"],
                guard_trigger_steps=int(data["trigger_steps"].sum()),
                unrecovered=int((data["recovery"] == 101).sum()) if push else None,
            )
            rows.append(row)
    return dict(rows=rows, pid=os.getpid())


def ablation_case(job):
    root, model, case = job
    paths = parts(root / "results/ablation" / model["name"] / case["name"], case["n"])
    rows = []
    for variant in ("ko_lam", "ko_alpha", "ko_b", "ko_s", "static", "gate_policy"):
        for push in PUSHES if case["kind"] == "e8" else ("",):
            prefix = variant + "__" + (push + "__" if push else "")
            data = arrays(paths, prefix, ["err2_pos", "finite"])
            assert len(data["err2_pos"]) == case["n"]
            rows.append(
                dict(
                    model=model["name"],
                    width=model["width"],
                    seed=model["seed"],
                    variant=variant,
                    case=case["name"] + ("/" + push if push else ""),
                    kind=case["kind"],
                    **position_metrics(data["err2_pos"], data["finite"]),
                )
            )
    return dict(rows=rows, pid=os.getpid())


def bootstrap_case(job):
    """One work item covers all 40 blocks of a cell to avoid repeatedly loading huge error matrices."""
    paths, methods, seed, expected_dir, output = job
    errors = np.concatenate([read_errors(p) for p in paths], 1).astype(np.float64)
    values = []
    for block in range(40):
        value = bootstrap_block(errors, methods, seed, block)
        old = np.load(check_forbidden(expected_dir / f"{block:04d}.npy"))
        np.testing.assert_array_equal(value, old, err_msg=f"{expected_dir}:{block}")
        assert value.dtype == old.dtype and value.tobytes() == old.tobytes()
        values.append(value)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, np.concatenate(values), allow_pickle=False)
    return dict(path=output, pid=os.getpid(), blocks=40)
