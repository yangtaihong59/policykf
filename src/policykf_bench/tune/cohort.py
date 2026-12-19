"""Two-fidelity cohort TPE scheduler with per-trajectory timeout isolation, persistent shards, and top-5 retention."""

from __future__ import annotations

import copy
import fcntl
import json
import math
import os
import shutil
import signal
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import optuna

from policykf_bench.metrics import position_metrics
from policykf_bench.pools import check_forbidden, file_sha256
from policykf_bench.rollout import available_memory_bytes, code_record, fingerprint, write_json
from policykf_bench.tune import sampler_seed, select, stopped, suggest, valid, warm_starts
from policykf_bench.tune.evaluators import evaluate


def _isolated(conn, method, params, cell, tid):
    """Run one worker child per slot in its own session so timeouts can kill the whole Octave process group."""
    os.setsid()
    try:
        conn.send(("ok", evaluate(method, params, cell, [tid])))
    except BaseException as exc:
        conn.send(("error", repr(exc)))
    finally:
        conn.close()


def timed_worker(job: tuple) -> dict:
    """Budget covers load/startup/compute (excluding executor queue wait); separates numerical failures from timeouts."""
    method, params, cell, tid, limit = job
    started = time.monotonic()
    parent, child = get_context("fork").Pipe(duplex=False)
    process = get_context("fork").Process(target=_isolated, args=(child, method, params, cell, tid))
    process.start()
    child.close()
    try:
        if not parent.poll(limit):
            status, value = "budget_pruned", None
        else:
            status, value = parent.recv()
    finally:
        if process.is_alive():
            # Allow clean exit on ok; kill the entire process group on timeout so no Octave subprocesses linger.
            process.join(0.02 if "status" in locals() and status == "ok" else 0)
        if process.is_alive():
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.join()
        parent.close()
    elapsed = time.monotonic() - started
    if status == "error":
        raise RuntimeError(value)
    if status == "ok" and elapsed > limit:
        status, value = "budget_pruned", None
    return dict(
        status=status, errors=value, seconds=elapsed, pid=os.getpid(), tid=tid, threshold=limit
    )


def _save_array(path: Path, errors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, err2_pos=errors)
    tmp.replace(path)


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def resource_guard(path: Path) -> None:
    """Require at least 40 GiB free disk and available RAM; scheduling guard does not alter numerics."""
    memory = available_memory_bytes()
    if min(memory, shutil.disk_usage(path).free) < 40 * 1024**3:
        raise RuntimeError("needs_decision: disk or memory below 40GiB guard")


def replay_pilot(path: Path, seed: int) -> tuple:
    """Replay pilot ask/report/prune/tell verbatim before continuing on the same TPE sampler."""
    provenance = _load(path / "provenance.json")
    if provenance["spec"]["seed"] != seed:
        raise ValueError("Pilot resume seed mismatch")
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=sampler_seed(seed)),
        pruner=optuna.pruners.SuccessiveHalvingPruner(min_resource=1, reduction_factor=4),
    )
    for p in warm_starts(provenance["space"]):
        study.enqueue_trial(p)
    history = [json.loads(line) for line in (path / "trials.jsonl").read_text().splitlines()]
    full = []
    for number in range(provenance["spec"]["max_trials"]):
        trial = study.ask()
        params = suggest(trial, provenance["space"])
        rows = [r for r in history if r["trial"] == number]
        if not rows or any(r["params"] != params for r in rows):
            raise ValueError(f"Pilot TPE replay parameter mismatch at trial {number}")
        for rung, row in enumerate(rows):
            trial.report(row["value"], 4**rung)
            trial.should_prune()
        if rows[-1]["n"] == 1000:
            study.tell(trial, rows[-1]["value"])
            p = path / f"trial-{number:04d}-1000.npz"
            if file_sha256(p) != rows[-1]["sha256"]:
                raise ValueError("Pilot error array SHA mismatch")
            full.append(dict(rows[-1], path=str(p), phase="pilot", stage="full"))
        else:
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    return study, full


def evaluate_groups(
    pool,
    groups: list[dict],
    method: dict,
    cell: dict,
    n: int,
    T: int,
    limit: float,
    scratch: Path,
    out: Path,
    stage: str,
) -> list[dict]:
    """Interleave candidates x trajectories (at most 2*workers in flight); atomic resumable shards; any timeout prunes the candidate."""
    cell = dict(cell, evaluation_T=T)
    scratch.mkdir(parents=True, exist_ok=True)
    summaries, results, pruned, futures = {}, {}, set(), {}
    todo = []
    for group in groups:
        key = str(group["trial"])
        report = out / "groups" / f"{stage}-{key}.json"
        if report.exists():
            summaries[key] = _load(report)
            if any(summaries[key][k] != v for k, v in group.items()):
                raise ValueError("Completed candidate disagrees with replayed parameters")
            continue
        results[key] = {}
        for tid in range(n):
            part = scratch / f"{stage}-{key}-{tid:04d}.npz"
            if part.exists():
                with np.load(part, allow_pickle=False) as data:
                    result = json.loads(str(data["metadata"]))
                    result["errors"] = data["errors"] if result["status"] == "ok" else None
                results[key][tid] = result
                if result["status"] == "budget_pruned":
                    pruned.add(key)
            else:
                todo.append((tid, key, group, part))
    todo.sort(key=lambda item: (item[0], item[1]))
    queue = iter(todo)
    exhausted = False
    checked = 0.0
    while futures or not exhausted:
        if time.monotonic() - checked > 10:
            resource_guard(scratch)
            checked = time.monotonic()
        while not exhausted and len(futures) < pool._max_workers * 2:
            try:
                tid, key, group, part = next(queue)
            except StopIteration:
                exhausted = True
                break
            if key in pruned:
                continue
            future = pool.submit(timed_worker, (method, group["params"], cell, tid, limit))
            futures[future] = key, tid, part
        if not futures:
            continue
        ready, _ = wait(futures, return_when=FIRST_COMPLETED)
        for future in ready:
            key, tid, part = futures.pop(future)
            result = future.result()
            errors = result.pop("errors")
            tmp = part.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    metadata=json.dumps(result),
                    errors=errors if errors is not None else np.empty(0),
                )
            tmp.replace(part)
            results[key][tid] = dict(result, errors=errors)
            if result["status"] == "budget_pruned":
                pruned.add(key)
        write_json(
            out / "state.json",
            dict(
                status="pending_running",
                stage=stage,
                done=sum(len(r) for r in results.values()),
                total=len(results) * n,
                trials=[g["trial"] for g in groups],
                budget_pruned=sorted(pruned),
            ),
        )
    for group in groups:
        key = str(group["trial"])
        if key in summaries:
            continue
        rr = results[key]
        budget_pruned = key in pruned
        errors = (
            np.full((n, T), np.inf)
            if budget_pruned
            else np.concatenate([rr[i]["errors"] for i in range(n)])
        )
        metrics = position_metrics(errors)
        path = scratch / f"{stage}-{key}-complete.npz"
        _save_array(path, errors)
        summary = dict(
            group,
            stage=stage,
            n=n,
            T=T,
            value=metrics["armse_m"],
            metrics=metrics,
            budget_pruned=budget_pruned,
            threshold_seconds=limit,
            unfinished_count=n - len(rr),
            numerical_failure=bool(metrics["n_nonfinite"]) if not budget_pruned else False,
            worker_seconds=sum(r["seconds"] for r in rr.values()),
            pids=sorted({r["pid"] for r in rr.values()}),
            path=str(path),
            sha256=file_sha256(path),
        )
        (out / "groups").mkdir(exist_ok=True)
        write_json(out / "groups" / f"{stage}-{key}.json", summary)
        summaries[key] = summary
    return [summaries[str(g["trial"])] for g in groups]


def retain_top(full: list[dict], scratch: Path, out: Path, *, local_complete: bool = False) -> None:
    """Prune cached error arrays only under scratch; pools and pilot outputs remain strictly read-only."""
    # Do not delete already-completed top-5 arrays from later cohorts while replaying earlier cohorts.
    known = {r["trial"]: r for r in full}
    local_paths = set()
    for path in (out / "groups").glob("full-*.json"):
        row = _load(path)
        if row.get("phase") == "local":
            local_paths.add(Path(row["path"]).resolve())
        if row.get("phase") != "local" or row["trial"] in known:
            known[row["trial"]] = row
    top = sorted(
        (r for r in known.values() if math.isfinite(r["value"])),
        key=lambda r: (r["value"], r["trial"]),
    )[:5]
    keep = {Path(r["path"]).resolve() for r in top}
    if not local_complete:
        keep.update(local_paths)
    for p in scratch.glob("full-*-complete.npz"):
        if p.resolve() not in keep:
            p.unlink()
    # Shards are already aggregated; this helper is never called while a stage is in flight.
    for p in scratch.glob("*.npz"):
        if "-complete" not in p.name or p.name.startswith("low-"):
            p.unlink()


def local_points(params: dict, space: dict) -> list[dict]:
    """One round of coordinate neighbors around the full-fidelity best: half-decade for log, 5% of range for linear."""
    result = []
    for key, s in space["params"].items():
        if s["type"] == "ordinal":
            i = s["choices"].index(params[key])
            values = [s["choices"][j] for j in [i - 1, i + 1] if 0 <= j < len(s["choices"])]
        elif s.get("scale") == "log":
            values = [params[key] / math.sqrt(10), params[key] * math.sqrt(10)]
        else:
            delta = 0.05 * (s["high"] - s["low"])
            values = [params[key] - delta, params[key] + delta]
        for value in values:
            if s["type"] == "int":
                value = int(round(value))
            p = dict(params, **{key: value})
            if p != params and valid(p, space) and p not in result:
                result.append(p)
    return result[:40]


def expand_boundary(params: dict, space: dict) -> tuple[dict, list[dict]]:
    """Expand search bounds once if the optimum hits a boundary, preserving integer floor 1 and physical limits."""
    updated = copy.deepcopy(space)
    changes = []
    for key, s in space["params"].items():
        if s["type"] == "ordinal" or s["low"] == s["high"]:
            continue
        x, low, high = params[key], s["low"], s["high"]
        newlow, newhigh = low, high
        if x == low:
            floor = 2 if key == "v" and space["method"]["name"] == "ASTF" else 0
            if s["type"] == "int":
                newlow = max(1, int(low // 10))
            elif low > floor:
                newlow = floor + (low - floor) / 10
        if x == high:
            if key in ("tau", "lambda_"):
                newhigh = 1 - (1 - high) / 10
            elif key == "rou":
                newhigh = 1 if high == 1 else 1 - (1 - high) / 10
            else:
                newhigh = high * 10
        if (low, high) != (newlow, newhigh):
            updated["params"][key].update(low=newlow, high=newhigh)
            changes.append(dict(parameter=key, old=[low, high], new=[newlow, newhigh]))
    return updated, changes


def run_cohort(
    spec: dict, space: dict, method: dict, tuning: dict, evaluation: dict, out: Path
) -> dict:
    """Explicit entry point for the cohort_v2 protocol (legacy run/ASHA kept intact); promotions depend only on within-cohort rank."""
    out = check_forbidden(out)
    out.mkdir(parents=True, exist_ok=True)
    scratch = check_forbidden(spec["scratch"])
    scratch.mkdir(parents=True, exist_ok=True)
    sources = {str(p): file_sha256(p) for p in Path(__file__).parent.glob("*.py")}
    sources.update(
        {
            str(p): file_sha256(p)
            for p in Path(__file__).parents[1].joinpath("baselines").glob("*.py")
        }
    )
    code = code_record()
    sources.update(code["sources"])
    versions = {name: version(name) for name in ("numpy", "scipy", "torch", "optuna", "matplotlib")}
    if method["adapter"] == "modelbased_c":
        from policykf_bench.tune.modelbased import implementation_sources

        sources.update(implementation_sources(method))
    identity = fingerprint(
        dict(
            spec=spec,
            space=space,
            method=method,
            tuning=tuning,
            evaluation=evaluation,
            sources=sources,
            versions=versions,
        )
    )
    provenance = out / "provenance.json"
    if provenance.exists() and _load(provenance)["identity"] != identity:
        raise ValueError(
            "Cohort resume identity changed; preserve original evidence and do not mix runs"
        )
    write_json(
        provenance,
        dict(
            identity=identity,
            spec=spec,
            space=space,
            method=method,
            tuning=tuning,
            evaluation=evaluation,
            sources=sources,
            versions=versions,
            code=code,
            sampler_seed=dict(original=spec["seed"], effective=sampler_seed(spec["seed"])),
        ),
    )
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "result.json").exists():
            return _load(out / "result.json")
        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            os.environ[key] = "1"
        workers = spec["workers"]
        if not 2 <= workers <= min(40, len(os.sched_getaffinity(0))):
            raise ValueError("Cohort workers exceed allowed affinity bounds")
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        if spec.get("pilot"):
            study, full = replay_pilot(Path(spec["pilot"]), spec["seed"])
            study.enqueue_trial(spec["pilot_selected"])
        else:
            study = optuna.create_study(
                direction="minimize",
                sampler=optuna.samplers.TPESampler(seed=sampler_seed(spec["seed"])),
            )
            full = []
            for p in warm_starts(space):
                study.enqueue_trial(p)
        start = len(study.trials) - len(study.get_trials(states=(optuna.trial.TrialState.WAITING,)))
        T = tuning["T"]
        lowT = T // 5 if T >= 1000 else T
        curve = [r["value"] for r in full]
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            calibration_path = out / "calibration.json"
            if not calibration_path.exists():
                default = {k: s["default"] for k, s in space["params"].items()}
                calibration = {}
                for stage, steps in [("low", lowT), ("full", T)]:
                    jobs = [
                        (method, default, dict(tuning, evaluation_T=steps), i, 7200.0)
                        for i in range(20)
                    ]
                    rows = list(pool.map(timed_worker, jobs, chunksize=1))
                    if any(r["status"] != "ok" for r in rows):
                        raise RuntimeError("Author default calibration failed")
                    calibration[stage] = dict(
                        samples=20,
                        T=steps,
                        seconds=[r["seconds"] for r in rows],
                        limit=10 * float(np.median([r["seconds"] for r in rows])),
                        pids=sorted({r["pid"] for r in rows}),
                    )
                write_json(calibration_path, calibration)
            calibration = _load(calibration_path)
            converged = False
            extension = []
            for first in range(start, spec["max_trials"], 20):
                count = min(20, spec["max_trials"] - first)
                trials = [study.ask() for _ in range(count)]
                groups = [
                    dict(trial=t.number, params=suggest(t, space), phase="tpe") for t in trials
                ]
                if any(not valid(g["params"], space) for g in groups):
                    raise ValueError("Cohort candidate violates parameter constraints")
                group_path = out / "groups" / f"cohort-{first:04d}.json"
                group_path.parent.mkdir(exist_ok=True)
                if group_path.exists() and _load(group_path) != groups:
                    raise ValueError("Cohort TPE replay mismatch")
                write_json(group_path, groups)
                low = evaluate_groups(
                    pool,
                    groups,
                    method,
                    tuning,
                    100,
                    lowT,
                    calibration["low"]["limit"],
                    scratch,
                    out,
                    "low",
                )
                ranked = sorted(
                    (r for r in low if math.isfinite(r["value"]) and not r["budget_pruned"]),
                    key=lambda r: (r["value"], r["trial"]),
                )
                promoted = ranked[: count // 5]
                # Re-evaluate all 1000 trajectories for promoted candidates to ensure complete error arrays.
                high = evaluate_groups(
                    pool,
                    promoted,
                    method,
                    tuning,
                    1000,
                    T,
                    calibration["full"]["limit"],
                    scratch,
                    out,
                    "full",
                )
                by_trial = {r["trial"]: r for r in high}
                for trial, row in zip(trials, low, strict=True):
                    trial.report(row["value"], 1)
                    if trial.number in by_trial:
                        final = by_trial[trial.number]
                        study.tell(trial, final["value"])
                        full.append(final)
                        curve.append(final["value"])
                    else:
                        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                retain_top(full, scratch, out)
                progress = dict(
                    status="pending_running",
                    stage="tpe",
                    attempts=first + count,
                    budget=spec["max_trials"],
                    full_evaluations=len(full),
                    best=min(curve) if curve else None,
                    cohort=first,
                )
                write_json(out / "state.json", progress)
                print(json.dumps(progress), flush=True)
                boundary_check = min(200, spec["max_trials"] - 40)
                if (
                    first + count >= boundary_check
                    and first + count < spec["max_trials"]
                    and full
                    and not extension
                ):
                    best_so_far = min(full, key=lambda r: (r["value"], r["trial"]))
                    space, changes = expand_boundary(best_so_far["params"], space)
                    if changes:
                        extension = changes
                        write_json(
                            out / "boundary-extension.json",
                            dict(
                                after_attempts=first + count,
                                changes=changes,
                                params=best_so_far["params"],
                            ),
                        )
                        continue
                if first + count >= 200 and stopped(curve, 100, 0.005):
                    converged = True
                    break
            finite = sorted(
                (r for r in full if math.isfinite(r["value"])),
                key=lambda r: (r["value"], r["trial"]),
            )
            if not finite:
                raise ValueError("Cohort has no finite full-fidelity candidates")
            best = finite[0]
            _, remaining_boundary = expand_boundary(best["params"], space)
            if remaining_boundary and not extension:
                # Boundary extension must happen within the remaining TPE budget; pause and preserve evidence rather than faking the gate.
                write_json(
                    out / "state.json",
                    dict(
                        status="requires_review",
                        reason="boundary_extension_required_at_budget_limit",
                        parameters=remaining_boundary,
                        best=best,
                        full_task_complete=False,
                    ),
                )
                raise ValueError(
                    "Automatic boundary extension requires remaining TPE budget; run paused with evidence preserved"
                )
            points = local_points(best["params"], space)
            local = evaluate_groups(
                pool,
                [
                    dict(trial=spec["max_trials"] + i, params=p, phase="local")
                    for i, p in enumerate(points)
                ],
                method,
                tuning,
                1000,
                T,
                calibration["full"]["limit"],
                scratch,
                out,
                "full",
            )
            # Include local neighbors in final selection only if they improve over best; summaries of all local points are kept.
            full += [r for r in local if r["value"] < best["value"]]
            retain_top(full, scratch, out, local_complete=True)
            top = sorted(
                (r for r in full if math.isfinite(r["value"])),
                key=lambda r: (r["value"], r["trial"]),
            )[:5]
            arrays = []
            for row in top:
                p = Path(row["path"])
                if file_sha256(p) != row["sha256"]:
                    raise ValueError("Top-5 error array SHA mismatch")
                with np.load(p) as data:
                    arrays.append(data["err2_pos"])
            chosen, table = select(top, arrays, space, spec["bootstrap_seed"])
            _, chosen_boundary = expand_boundary(chosen["params"], space)
            if chosen_boundary and not extension:
                raise ValueError(
                    "needs_decision: bootstrap final selection hit a new boundary after budget exhaustion"
                )
            post_group = dict(trial="selected", params=chosen["params"], phase="post")
            selected = evaluate_groups(
                pool,
                [post_group],
                method,
                evaluation,
                1000,
                evaluation["T"],
                7200.0,
                scratch,
                out,
                "evaluation",
            )[0]
            finaldir = out / "selected"
            finaldir.mkdir(exist_ok=True)
            for row in [*top, selected]:
                dest = finaldir / f"{row['stage']}-{row['trial']}.npz"
                shutil.copyfile(row["path"], dest)
                row["retained_path"] = str(dest)
            result = dict(
                chosen=chosen,
                selection=table,
                tuning=next(r["metrics"] for r in top if r["trial"] == chosen["trial"]),
                evaluation=selected["metrics"],
                top5=top,
                evaluation_record=selected,
                converged=converged,
                stop_reason="plateau" if converged else "budget_exhausted",
                attempts=len(study.trials),
                budget=spec["max_trials"],
                identity=identity,
                local_evaluations=len(local),
                boundary_extension=extension,
                full_evaluations=len(full),
                full_task_complete=False,
            )
            write_json(out / "result.json", result)
            write_json(
                out / "state.json",
                dict(
                    status="completed",
                    scope="one_condition_search",
                    full_task_complete=False,
                    chosen=chosen,
                    attempts=len(study.trials),
                ),
            )
            return result
