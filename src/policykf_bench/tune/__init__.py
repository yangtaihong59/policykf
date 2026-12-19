"""TPE + ASHA hyperparameter tuning: deterministic serial proposals, spawn-parallel trajectory evaluation, JSONL replay resume."""

from __future__ import annotations

import fcntl
import json
import math
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import optuna

from policykf_bench.metrics import position_metrics
from policykf_bench.pools import check_forbidden, file_sha256, get_model
from policykf_bench.report import write_table
from policykf_bench.rollout import code_record, fingerprint, write_json
from policykf_bench.stats import paired_bootstrap
from policykf_bench.tune.evaluators import evaluate


def sampler_seed(seed: int) -> int:
    """Keep valid 32-bit seeds; deterministically fold larger integers via SeedSequence independent of condition identity."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Sampler seed must be a nonnegative integer")
    seed = int(seed)
    return (
        seed
        if seed < 2**32
        else int(np.random.SeedSequence(seed).generate_state(1, dtype=np.uint32)[0])
    )


def valid(params: dict, space: dict) -> bool:
    """Validate params against bounds and {left, op, right} constraints (right may be {param: name}); no eval."""
    for key, spec in space["params"].items():
        value = params[key]
        if spec["type"] == "ordinal":
            if value not in spec["choices"]:
                return False
        elif (
            not math.isfinite(value)
            or not spec["low"] <= value <= spec["high"]
            or (spec["type"] == "int" and int(value) != value)
        ):
            return False
    for c in space.get("constraints", []):
        right = params[c["right"]["param"]] if isinstance(c["right"], dict) else c["right"]
        left = params[c["left"]]
        if not {
            "<": left < right,
            "<=": left <= right,
            ">": left > right,
            ">=": left >= right,
            "==": left == right,
        }[c["op"]]:
            return False
    return set(params) == set(space["params"])


def suggest(trial: optuna.Trial, space: dict) -> dict:
    """Suggest parameters across the three supported types; ordinal indices also drive final tie-break distance."""
    result = {}
    for key, s in space["params"].items():
        if s["type"] == "ordinal":
            result[key] = trial.suggest_categorical(key, s["choices"])
        else:
            fn = trial.suggest_int if s["type"] == "int" else trial.suggest_float
            result[key] = fn(key, s["low"], s["high"], log=s.get("scale", "linear") == "log")
    return result


def warm_starts(space: dict) -> list[dict]:
    """Author default comes first, followed by any explicit warm_start entries."""
    return [
        dict((k, s["default"]) for k, s in space["params"].items()),
        *space.get("warm_start", []),
    ]


def stopped(values: list[float], window: int = 50, epsilon: float = 0.005) -> bool:
    """Stop when the last K full-fidelity trials fail to improve best by epsilon (never stops before K trials)."""
    if len(values) <= window:
        return False
    old, new = min(values[:-window]), min(values)
    return np.isfinite(old) and (old - new) / max(abs(old), 1e-300) < epsilon


def distance(params: dict, space: dict) -> float:
    """Euclidean distance to author default: log-ratio for positive params, index diff for ordinals, range-scaled otherwise."""
    terms = []
    for key, s in space["params"].items():
        x, d = params[key], s["default"]
        if s["type"] == "ordinal":
            terms.append(s["choices"].index(x) - s["choices"].index(d))
        else:
            terms.append(
                math.log(x / d) if min(x, d) > 0 else (x - d) / max(s["high"] - s["low"], 1)
            )
    return float(np.linalg.norm(terms))


def select(
    rows: list[dict],
    arrays: list[np.ndarray],
    space: dict,
    seed: int,
    top_k: int = 5,
    metric: str = "armse_m",
) -> tuple[dict, list[dict]]:
    """Among full-fidelity top-k candidates whose paired bootstrap CI includes 0, pick the one closest to author default."""
    order = sorted(
        (i for i, r in enumerate(rows) if np.isfinite(r["value"])),
        key=lambda i: (rows[i]["value"], rows[i]["trial"]),
    )[:top_k]
    if not order:
        raise ValueError("No finite full-fidelity candidates")
    boot = paired_bootstrap(
        [arrays[i] for i in order],
        0,
        seed_parts=(seed,),
        statistic="mse" if metric == "mse_m2" else "armse",
    )
    table = []
    for j, i in enumerate(order):
        lo, hi = np.percentile(boot[:, j] - boot[:, 0], [2.5, 97.5])
        table.append(
            dict(
                trial=rows[i]["trial"],
                value=rows[i]["value"],
                ci95_low=float(lo),
                ci95_high=float(hi),
                tied=bool(lo <= 0 <= hi),
                distance=distance(rows[i]["params"], space),
                params=rows[i]["params"],
            )
        )
    chosen = min((r for r in table if r["tied"]), key=lambda r: (r["distance"], r["trial"]))
    for r in table:
        r["selected"] = r["trial"] == chosen["trial"]
    return chosen, table


def _worker(job: tuple) -> tuple[np.ndarray, int, float]:
    started = time.monotonic()
    return evaluate(*job), os.getpid(), time.monotonic() - started


def parallel_errors(
    executor: ProcessPoolExecutor,
    method: dict,
    params: dict,
    cell: dict,
    ids: list[int],
    batch: int,
) -> tuple[np.ndarray, list, float]:
    jobs = [(method, params, cell, ids[i : i + batch]) for i in range(0, len(ids), batch)]
    results = list(executor.map(_worker, jobs))
    return (
        np.concatenate([r[0] for r in results]),
        sorted({r[1] for r in results}),
        sum(r[2] for r in results),
    )


def _append(stream, row: dict) -> None:
    stream.write(json.dumps(row) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _csv(path: Path, rows: list[dict]) -> None:
    write_table(
        path,
        list(rows[0]),
        [
            {
                k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                for k, v in r.items()
            }
            for r in rows
        ],
    )


def run(spec: dict, space: dict, method: dict, tuning: dict, evaluation: dict, out: Path) -> dict:
    """JSONL is the single durable trial log; replaying ask/report/tell reconstructs TPE/ASHA state."""
    out = check_forbidden(out)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if method["adapter"] == "policykf_arm":
        method = dict(method, checkpoint=get_model(method["model"]))
    source = code_record()
    if method["adapter"] == "modelbased_c":
        from policykf_bench.tune.modelbased import implementation_sources

        source["sources"].update(implementation_sources(method))
    source["sources"].update(
        {
            str(p): file_sha256(p)
            for p in Path(__file__).parents[1].joinpath("baselines").glob("*.py")
        }
    )
    versions = {k: version(k) for k in ("numpy", "scipy", "torch", "optuna", "matplotlib")}
    identity = fingerprint(
        dict(
            source=source["sources"],
            versions=versions,
            spec=spec,
            space=space,
            method=method,
            tuning=tuning,
            evaluation=evaluation,
            code={p.name: file_sha256(p) for p in Path(__file__).parent.glob("*.py")},
        )
    )
    prov = out / "provenance.json"
    if prov.exists() and json.loads(prov.read_text())["identity"] != identity:
        raise ValueError("Resume config or implementation changed; use a new experiment name")
    write_json(
        prov,
        dict(
            identity=identity,
            spec=spec,
            space=space,
            method=method,
            sampler_seed=dict(original=spec["seed"], effective=sampler_seed(spec["seed"])),
            tuning=tuning,
            evaluation=evaluation,
            source=source,
            versions=versions,
            hardware=dict(machine=platform.machine(), cpus=sorted(os.sched_getaffinity(0))),
        ),
    )
    journal = out / "trials.jsonl"
    # Trim only an incomplete trailing line left by a crash; never rewrite synced records.
    raw = journal.read_bytes() if journal.exists() else b""
    complete = raw[: raw.rfind(b"\n") + 1]
    if raw != complete:
        journal.write_bytes(complete)
    history = [json.loads(line) for line in complete.splitlines()]
    cached = {(r["trial"], r["n"]): r for r in history if "error" not in r}
    seed, budgets = spec["seed"], spec["fidelities"]
    pruner = optuna.pruners.SuccessiveHalvingPruner(
        min_resource=1, reduction_factor=spec.get("reduction_factor", 4)
    )
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=sampler_seed(seed)),
        pruner=pruner,
    )
    starts = warm_starts(space) if spec.get("mode", "tpe") == "tpe" else spec["candidates"]
    for p in starts:
        if not valid(p, space):
            raise ValueError(f"Invalid warm-start/grid candidate: {p}")
        study.enqueue_trial(p)
    full, arrays, curve, completed = [], [], [], []
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    workers = spec.get("workers", 8)
    if not 2 <= workers <= min(40, len(os.sched_getaffinity(0))):
        raise ValueError("workers must be in 2..min(40, CPU affinity)")
    with lock, ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        with journal.open("a") as stream:
            for _ in range(spec["max_trials"]):
                trial = study.ask()
                params = suggest(trial, space)
                if not valid(params, space):
                    row = dict(
                        trial=trial.number,
                        n=0,
                        params=params,
                        metrics={},
                        value=float("inf"),
                        seconds=0,
                        worker_seconds=0,
                        pids=[],
                        failure="constraint",
                        sha256=None,
                    )
                    if (trial.number, 0) not in cached:
                        _append(stream, row)
                    completed.append(row)
                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                    continue
                errors = np.empty((0, tuning.get("T", 0)))
                for rung, n in enumerate(budgets):
                    key, started = (trial.number, n), time.monotonic()
                    path = out / f"trial-{trial.number:04d}-{n}.npz"
                    if key in cached:
                        row = cached[key]
                        if row["params"] != params or file_sha256(path) != row["sha256"]:
                            raise ValueError("Resume trial/array identity mismatch")
                        with np.load(path) as data:
                            errors = data["err2_pos"]
                    else:
                        try:
                            ep, pids, cpu = parallel_errors(
                                pool,
                                method,
                                params,
                                tuning,
                                list(range(len(errors), n)),
                                spec.get("batch", 8),
                            )
                            errors = np.concatenate([errors, ep]) if len(errors) else ep
                            metrics = position_metrics(errors)
                            row = dict(
                                trial=trial.number,
                                params=params,
                                n=n,
                                metrics=metrics,
                                value=metrics[spec.get("metric", "armse_m")],
                                failure=bool(metrics["n_nonfinite"]),
                                seconds=time.monotonic() - started,
                                worker_seconds=cpu,
                                pids=pids,
                            )
                            tmp = path.with_suffix(".tmp")
                            with tmp.open("wb") as f:
                                np.savez_compressed(f, err2_pos=errors)
                            tmp.replace(path)
                            row["sha256"] = file_sha256(path)
                        except Exception as exc:
                            _append(
                                stream,
                                dict(
                                    trial=trial.number,
                                    n=n,
                                    params=params,
                                    error=repr(exc),
                                    seconds=time.monotonic() - started,
                                ),
                            )
                            raise
                        _append(stream, row)
                    completed.append(row)
                    trial.report(row["value"], spec.get("reduction_factor", 4) ** rung)
                    prune = trial.should_prune()
                    # Warm-start trials always reach full fidelity; grid candidates always evaluate completely.
                    if n != budgets[-1] and trial.number >= len(starts) and prune:
                        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                        break
                else:
                    study.tell(trial, row["value"])
                    full.append(row)
                    arrays.append(errors)
                    curve.append(
                        dict(
                            trial=trial.number,
                            value=row["value"],
                            best=min(r["value"] for r in full),
                        )
                    )
                print(
                    json.dumps(
                        dict(
                            trial=trial.number,
                            n=row["n"],
                            value=row["value"],
                            state=study.trials[-1].state.name,
                        )
                    ),
                    flush=True,
                )
                if stopped(
                    [r["value"] for r in full],
                    spec.get("stop_window", 50),
                    spec.get("epsilon", 0.005),
                ):
                    break
            chosen, selection = select(
                full,
                arrays,
                space,
                spec["bootstrap_seed"],
                spec.get("top_k", 5),
                spec.get("metric", "armse_m"),
            )
            ep, pids, cpu = parallel_errors(
                pool,
                method,
                chosen["params"],
                evaluation,
                list(range(evaluation["n"])),
                spec.get("batch", 8),
            )
    np.savez_compressed(out / "evaluation.npz", err2_pos=ep)
    score = position_metrics(ep)
    result = dict(
        chosen=chosen,
        tuning=next(r["metrics"] for r in full if r["trial"] == chosen["trial"]),
        evaluation=score,
        gap=score[spec.get("metric", "armse_m")] - chosen["value"],
        evaluation_pids=pids,
        evaluation_worker_seconds=cpu,
    )
    _csv(out / "trials.csv", completed)
    _csv(out / "curve.csv", curve)
    _csv(out / "selection.csv", selection)
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots()
    fidelity_curve = []
    for n in budgets:
        rows = [r for r in completed if r["n"] == n]
        best = np.minimum.accumulate([r["value"] for r in rows])
        ax.plot([r["trial"] + 1 for r in rows], best, marker=".", label=f"n={n}")
        fidelity_curve.extend(
            dict(trial=r["trial"], n=n, value=r["value"], best=float(b))
            for r, b in zip(rows, best, strict=True)
        )
    _csv(out / "fidelity_curve.csv", fidelity_curve)
    ax.set(xlabel="trial count", ylabel=spec.get("metric", "armse_m"))
    ax.legend()
    fig.savefig(out / "curve.png")
    plt.close(fig)
    write_json(out / "result.json", result)
    return result
