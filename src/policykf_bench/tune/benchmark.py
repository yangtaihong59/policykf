"""Full-trajectory cost benchmarking for fixed candidates; persists every batch without selecting parameters."""

from __future__ import annotations

import fcntl
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from policykf_bench.pools import check_forbidden, file_sha256
from policykf_bench.rollout import fingerprint, write_json
from policykf_bench.tune import _append, _csv, _worker, valid


def benchmark(
    spec: dict,
    space: dict,
    cell: dict,
    out: Path,
    *,
    workers: int | None = None,
    reuse_from: Path | None = None,
    reuse_identity: str | None = None,
) -> dict:
    """Measure candidates in fixed order; trajectory batches run in spawn workers and completed batches resume by SHA."""
    if spec.get("mode") != "grid" or len(spec["fidelities"]) != 1:
        raise ValueError("Cost benchmark requires a single-fidelity fixed grid")
    candidates = spec["candidates"]
    if any(not valid(p, space) for p in candidates):
        raise ValueError("Invalid cost benchmark candidate")
    workers = spec.get("workers", 8) if workers is None else workers
    batch, n = spec.get("batch", 8), spec["fidelities"][0]
    if not 2 <= workers <= min(40, len(os.sched_getaffinity(0))) or n > cell["n"]:
        raise ValueError("Cost benchmark workers or population out of bounds")
    out = check_forbidden(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        method = space["method"]
        sources = list(Path(__file__).parent.glob("*.py"))
        source = {str(p): file_sha256(p) for p in sources}
        if method["adapter"] == "modelbased_c":
            from policykf_bench.tune.modelbased import implementation_sources

            source.update(implementation_sources(method))
        identity = fingerprint(dict(spec=spec, space=space, cell=cell, source=source))
        provenance = out / "provenance.json"
        if provenance.exists() and json.loads(provenance.read_text())["identity"] != identity:
            raise ValueError("Cost benchmark config or source changed; use a new directory")
        reused = None
        if reuse_from is not None:
            reuse_from = check_forbidden(reuse_from).resolve()
            if reuse_from == out.resolve():
                raise ValueError("Cross-run reuse requires a new output directory")
            old = json.loads((reuse_from / "provenance.json").read_text())
            if not reuse_identity or old["identity"] != reuse_identity:
                raise ValueError("Referenced run identity mismatch")
            if any(old[k] != v for k, v in [("spec", spec), ("space", space), ("cell", cell)]):
                raise ValueError("Referenced run scientific config changed")
            # Allow only benchmark scheduler/CLI edits; numerical executor and author source bytes must match.
            allowed = {str(Path(__file__)), str(Path(__file__).with_name("cli.py"))}
            if {k: v for k, v in old["source"].items() if k not in allowed} != {
                k: v for k, v in source.items() if k not in allowed
            }:
                raise ValueError("Referenced run numerical source changed")
            reused = dict(
                path=str(reuse_from), identity=reuse_identity, previous_source=old["source"]
            )
        if provenance.exists() and json.loads(provenance.read_text()).get("reused_from") != reused:
            raise ValueError("Referenced run configuration changed")
        write_json(
            provenance,
            dict(
                identity=identity,
                spec=spec,
                space=space,
                cell=cell,
                source=source,
                selection=False,
                reused_from=reused,
            ),
        )
        journal = out / "batches.jsonl"
        raw = journal.read_bytes() if journal.exists() else b""
        complete = raw[: raw.rfind(b"\n") + 1]
        if raw != complete:
            journal.write_bytes(complete)
        history = [json.loads(line) for line in complete.splitlines()]
        if reuse_from is not None:
            prior_raw = (reuse_from / "batches.jsonl").read_bytes()
            prior = [
                json.loads(line) for line in prior_raw[: prior_raw.rfind(b"\n") + 1].splitlines()
            ]
            history = [
                dict(
                    r,
                    path=r.get(
                        "path",
                        str(reuse_from / f"trial-{r['trial']:02d}-batch-{r['start']:04d}.npz"),
                    ),
                )
                for r in prior
                if "error" not in r
            ] + history
        cached = {(r["trial"], r["start"]): r for r in history if "error" not in r}
        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            os.environ[key] = "1"
        rows = []
        started = time.monotonic()
        with (
            journal.open("a") as stream,
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool,
        ):
            for trial, params in enumerate(candidates):
                tick = time.monotonic()
                pending, records = {}, []
                for start in range(0, n, batch):
                    stop = min(start + batch, n)
                    path = out / f"trial-{trial:02d}-batch-{start:04d}.npz"
                    if (trial, start) in cached:
                        row = cached[trial, start]
                        cached_path = check_forbidden(row.get("path", path))
                        if row["params"] != params or file_sha256(cached_path) != row["sha256"]:
                            raise ValueError("Cost benchmark resumed batch identity mismatch")
                        records.append(row)
                    else:
                        job = (method, params, cell, list(range(start, stop)))
                        pending[pool.submit(_worker, job)] = (start, stop, path)
                write_json(
                    out / "state.json",
                    dict(
                        status="running",
                        trial=trial,
                        n=n,
                        done=sum(r["stop"] - r["start"] for r in records),
                        workers=workers,
                        parent_pid=os.getpid(),
                        identity=identity,
                        reused_batches=len(records),
                    ),
                )
                for future in as_completed(pending):
                    start, stop, path = pending[future]
                    try:
                        errors, pid, seconds = future.result()
                        if errors.shape != (stop - start, cell["T"]):
                            raise ValueError(
                                f"Unexpected cost benchmark output shape: {errors.shape}"
                            )
                        tmp = path.with_suffix(".tmp")
                        with tmp.open("wb") as f:
                            np.savez_compressed(f, err2_pos=errors)
                        tmp.replace(path)
                        row = dict(
                            trial=trial,
                            params=params,
                            start=start,
                            stop=stop,
                            pid=pid,
                            worker_seconds=seconds,
                            sha256=file_sha256(path),
                            n_nonfinite=int((~np.isfinite(errors).all(1)).sum()),
                        )
                    except BaseException as exc:
                        _append(stream, dict(trial=trial, start=start, error=repr(exc)))
                        write_json(
                            out / "state.json",
                            dict(
                                status="failed",
                                trial=trial,
                                start=start,
                                error=repr(exc),
                                identity=identity,
                            ),
                        )
                        raise
                    _append(stream, row)
                    records.append(row)
                    state = dict(
                        status="running",
                        trial=trial,
                        n=n,
                        done=sum(r["stop"] - r["start"] for r in records),
                        workers=workers,
                        worker_pids=sorted({r["pid"] for r in records}),
                        parent_pid=os.getpid(),
                        elapsed_seconds=time.monotonic() - started,
                        trial_elapsed_seconds=time.monotonic() - tick,
                        identity=identity,
                    )
                    write_json(out / "state.json", state)
                    print(json.dumps(state), flush=True)
                occupied = sum(r["worker_seconds"] for r in records)
                row = dict(
                    trial=trial,
                    params=params,
                    n=n,
                    T=cell["T"],
                    workers=workers,
                    worker_seconds=occupied,
                    seconds_this_invocation=time.monotonic() - tick,
                    resumed_batches=sum((trial, i) in cached for i in range(0, n, batch)),
                    pids=sorted({r["pid"] for r in records}),
                    n_nonfinite=sum(r["n_nonfinite"] for r in records),
                )
                timing = out / f"trial-{trial:02d}-timing.json"
                prior_timing = reuse_from / timing.name if reuse_from else timing
                if timing.exists() and row["resumed_batches"] == len(records):
                    row = json.loads(timing.read_text())
                elif prior_timing.exists() and row["resumed_batches"] == len(records):
                    row = json.loads(prior_timing.read_text())
                    write_json(timing, row)
                else:
                    write_json(timing, row)
                rows.append(row)
        _csv(out / "timings.csv", rows)
        result = dict(
            status="completed",
            identity=identity,
            rows=rows,
            full_fidelity_trials=len(rows),
            n=n,
            T=cell["T"],
            selection=False,
            seconds_this_invocation=time.monotonic() - started,
        )
        write_json(out / "result.json", result)
        write_json(out / "state.json", result)
        return result
