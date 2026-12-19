"""YAML -> readable plan -> single-method tuning; --dry-run creates no artifacts."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

from policykf_bench.pools import CONFIGS, check_forbidden
from policykf_bench.rollout import default_output_root
from policykf_bench.tune import run, warm_starts
from policykf_bench.tune.evaluators import ADAPTERS, pool_cell


def plan(path: str | Path) -> tuple[dict, dict, dict, dict, Path]:
    """Read config and pool manifest only; runs no evaluation and creates no output directory."""
    exp = yaml.safe_load(check_forbidden(path).read_text())
    if set(exp) - {"schema_version", "name", "spaces", "methods", "pools", "tune", "output_root"}:
        raise ValueError("Unknown experiment keys")
    if exp["schema_version"] != 1 or not re.fullmatch(r"[A-Za-z0-9_-]+", exp["name"]):
        raise ValueError("Invalid experiment schema_version or name")
    spaces = yaml.safe_load(
        check_forbidden(CONFIGS / exp.get("spaces", "experiments/tuning/spaces.yaml")).read_text()
    )
    spaces = {name: spaces[name] for name in exp["methods"]}
    tuning, evaluation = (pool_cell(exp["pools"][key]) for key in ("tuning", "evaluation"))
    spec = exp["tune"]
    allowed = {
        "mode",
        "seed",
        "bootstrap_seed",
        "max_trials",
        "fidelities",
        "workers",
        "batch",
        "metric",
        "reduction_factor",
        "stop_window",
        "epsilon",
        "top_k",
        "candidates",
        "scheduler",
        "scratch",
        "pilot",
        "pilot_selected",
    }
    if set(spec) - allowed:
        raise ValueError("Unknown tune keys")
    if spec.get("scheduler") not in (None, "cohort_v2"):
        raise ValueError("Unknown scheduler protocol")
    if spec.get("scheduler") == "cohort_v2":
        if n := spec.get("fidelities"):
            if n != [100, 1000] or not spec.get("scratch"):
                raise ValueError("cohort_v2 requires explicit fidelities [100, 1000] and scratch")
    n = spec["fidelities"]
    if not n or n != sorted(set(n)) or any(type(i) is not int or i < 1 for i in n):
        raise ValueError("fidelities must be strictly increasing positive integers")
    if n[-1] > tuning["n"] or spec.get("metric", "armse_m") not in ("armse_m", "mse_m2"):
        raise ValueError("Fidelity exceeds pool population or unknown metric")
    if not 2 <= spec.get("workers", 8) <= 40 or spec.get("batch", 8) < 1:
        raise ValueError("workers must be in 2..40 and batch must be positive")
    if spec.get("mode", "tpe") not in ("tpe", "grid") or spec["max_trials"] < 1:
        raise ValueError("Unknown optimizer mode or empty trial budget")
    for name, space in spaces.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+(?:@[A-Za-z0-9_-]+)?", name):
            raise ValueError("Invalid method name")
        if space["method"]["adapter"] not in ADAPTERS:
            raise ValueError("Unknown adapter")
        for s in space["params"].values():
            if s["type"] not in ("float", "int", "ordinal"):
                raise ValueError("Unknown parameter type")
            if s["type"] != "ordinal":
                if s.get("scale", "linear") not in ("linear", "log") or s["low"] > s["high"]:
                    raise ValueError("Invalid parameter bounds or scale")
                if s.get("scale") == "log" and s["low"] <= 0:
                    raise ValueError("Log-scale parameter lower bound must be positive")
        if spec.get("mode", "tpe") == "tpe" and spec["max_trials"] < len(warm_starts(space)):
            raise ValueError("Trial budget is smaller than the number of warm-start candidates")
    if spec.get("mode") == "grid" and len(spec["candidates"]) != spec["max_trials"]:
        raise ValueError("Grid budget must equal the candidate list length")
    out = check_forbidden(
        Path(exp.get("output_root", default_output_root())) / exp["name"] / "tune"
    )
    return spec, spaces, tuning, evaluation, out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m policykf_bench tune", description=__doc__)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Measure full-trajectory cost of a fixed grid only, without parameter selection",
    )
    parser.add_argument(
        "--benchmark-workers",
        type=int,
        help="Override worker count for cost benchmark without altering candidates",
    )
    parser.add_argument(
        "--benchmark-output", type=Path, help="New output directory for cost benchmark"
    )
    parser.add_argument(
        "--benchmark-reuse-from",
        type=Path,
        help="Read-only reuse of verified cost benchmark batches",
    )
    parser.add_argument(
        "--benchmark-reuse-identity", help="Full identity hash of the referenced benchmark run"
    )
    args = parser.parse_args(argv)
    spec, spaces, tuning, evaluation, out = plan(args.exp)
    if not args.benchmark and any(
        v is not None
        for v in [
            args.benchmark_workers,
            args.benchmark_output,
            args.benchmark_reuse_from,
            args.benchmark_reuse_identity,
        ]
    ):
        raise ValueError("Benchmark resource options require --benchmark")
    if (args.benchmark_reuse_from is None) != (args.benchmark_reuse_identity is None):
        raise ValueError("Reusing a benchmark run requires both path and identity")
    if args.benchmark:
        if spec.get("mode") != "grid" or len(spec["fidelities"]) != 1:
            raise ValueError("Cost benchmark requires a single-fidelity fixed grid")
        out = out.parent / "benchmark"
        if args.benchmark_output is not None:
            out = check_forbidden(args.benchmark_output)
    print(
        json.dumps(
            dict(
                methods=spaces,
                tuning_n=tuning["n"],
                evaluation_n=evaluation["n"],
                budget=spec,
                output=str(out),
                writes=not args.dry_run,
            ),
            indent=2,
        )
    )
    if not args.dry_run:
        for name, space in spaces.items():
            target = out if len(spaces) == 1 else out / name
            if args.benchmark:
                from policykf_bench.tune.benchmark import benchmark

                benchmark(
                    spec,
                    space,
                    tuning,
                    target,
                    workers=args.benchmark_workers,
                    reuse_from=args.benchmark_reuse_from,
                    reuse_identity=args.benchmark_reuse_identity,
                )
            else:
                if spec.get("scheduler") == "cohort_v2":
                    from policykf_bench.tune.cohort import run_cohort

                    run_cohort(spec, space, space["method"], tuning, evaluation, target)
                else:
                    run(spec, space, space["method"], tuning, evaluation, target)
    return 0
