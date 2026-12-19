"""Experiment planning, immutable inputs, and spawned CPU shard execution."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import re
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml

from policykf.bench import model_adapter
from policykf.bench.arms import get_arm
from policykf.bench.metrics import consistency_arrays, recovery_steps
from policykf.bench.pools import (
    CONFIGS,
    check_forbidden,
    file_sha256,
    get_model,
    get_pool,
    model_record_from_checkpoint,
    parse_extra_ckpt,
    record_digests,
    verify_file,
)
from policykf.datagen.model import TrackModel, trackset

from .storage import write_shard


def default_output_root() -> Path:
    """Output root: $POLICYKF_OUTPUT_ROOT, else $POLICYKF_DATA/experiments, else <repo>/outputs/experiments."""
    if env := os.environ.get("POLICYKF_OUTPUT_ROOT", "").strip():
        return Path(env).expanduser().resolve()
    if env := os.environ.get("POLICYKF_DATA", "").strip():
        return Path(env).expanduser().resolve() / "experiments"
    return CONFIGS.parent / "outputs/experiments"


OUTPUT_ROOT = default_output_root()


def fingerprint(value: object) -> str:
    """Stable JSON content fingerprint for resource sets and shard plans."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def load_experiment(path: str | Path) -> dict:
    """Load experiment YAML; reject typos, duplicate identities, and invalid resource budgets."""
    source = check_forbidden(path)
    spec = yaml.safe_load(source.read_text())
    allowed = {
        "schema_version",
        "name",
        "models",
        "recipe",
        "pools",
        "arms",
        "compare",
        "stats",
        "criteria",
        "resources",
        "output_root",
        "shard_starts",
    }
    if set(spec) - allowed:
        raise ValueError(f"Unknown experiment keys: {set(spec) - allowed}")
    if spec.get("schema_version") != 1 or not re.fullmatch(r"[A-Za-z0-9_-]+", spec["name"]):
        raise ValueError("Invalid experiment schema_version or name")
    resources = spec.setdefault("resources", {})
    if set(resources) - {
        "workers",
        "shard_size",
        "retain_steps",
        "consistency",
        "device",
        "compress",
    }:
        raise ValueError("Unknown resources keys")
    if resources.get("device", "cpu") != "cpu":
        raise ValueError("bench evaluation only supports device='cpu'")
    if not 2 <= resources.get("workers", 16) <= 24 or resources.get("shard_size", 64) < 1:
        raise ValueError("workers must be in 2..24 and shard_size must be positive")
    if not isinstance(resources.get("compress", True), bool):
        raise ValueError("compress must be a bool")
    for key in ("models", "pools", "arms"):
        if not spec[key] or len(set(spec[key])) != len(spec[key]):
            raise ValueError(f"{key} must be non-empty and contain no duplicates")
    for name in spec["arms"]:
        get_arm(name)
    spec["source"] = str(source)
    spec["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    spec["output"] = str(
        check_forbidden(Path(spec.get("output_root", default_output_root())) / spec["name"])
    )
    return spec


def apply_extra_ckpts(
    spec: dict,
    extra_ckpts: list[str] | tuple[str, ...],
    *,
    only_extra: bool = False,
    name: str | None = None,
) -> dict:
    """Attach ad-hoc local checkpoints (``NAME=PATH``) to an experiment spec in memory."""
    if only_extra and not extra_ckpts:
        raise ValueError("--only-extra-ckpts requires at least one --extra-ckpt NAME=PATH")
    if not extra_ckpts and not name:
        return spec
    spec = dict(spec)
    if name is not None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid experiment name: {name!r}")
        spec["name"] = name
        spec["output"] = str(
            check_forbidden(Path(spec.get("output_root", default_output_root())) / name)
        )
    if extra_ckpts:
        extra_models = dict(spec.get("extra_models", {}))
        added: list[str] = []
        default_recipe = str(spec.get("recipe") or "push03")
        for item in extra_ckpts:
            ckpt_name, ckpt_path = parse_extra_ckpt(item)
            if ckpt_name in extra_models:
                raise ValueError(f"Duplicate --extra-ckpt name: {ckpt_name!r}")
            extra_models[ckpt_name] = model_record_from_checkpoint(
                ckpt_path, default_recipe=default_recipe
            )
            added.append(ckpt_name)
        spec["extra_models"] = extra_models
        if only_extra:
            spec["models"] = added
        else:
            existing = list(spec["models"])
            spec["models"] = existing + [m for m in added if m not in existing]
    return spec


def plan(spec: dict) -> list[dict]:
    """Expand all shard jobs without scientific input I/O; explicit shard_starts is for sampled regression only."""
    jobs = []
    size = spec["resources"].get("shard_size", 64)
    extra_models = spec.get("extra_models", {})
    for model_name in spec["models"]:
        model = extra_models[model_name] if model_name in extra_models else get_model(model_name)
        if spec.get("recipe") and model["recipe"] != spec["recipe"]:
            raise ValueError("Experiment recipe does not match checkpoint registered recipe")
        for cell in spec["pools"]:
            pool = get_pool(cell)
            pool_sha = fingerprint(pool)
            for arm in spec["arms"]:
                starts = spec.get("shard_starts", {}).get(cell, range(0, pool["n"], size))
                if len(set(starts)) != len(starts):
                    raise ValueError("Duplicate shard start indices are not allowed")
                for start in sorted(starts):
                    if (
                        not isinstance(start, int)
                        or start < 0
                        or start >= pool["n"]
                        or start % size
                    ):
                        raise ValueError(
                            "Shard start must be within pool bounds and aligned to shard_size"
                        )
                    identity = dict(
                        model=model_name,
                        model_sha256=model["sha256"],
                        cell=cell,
                        pool_sha256=pool_sha,
                        arm=arm,
                        start=start,
                        stop=min(start + size, pool["n"]),
                        resources={
                            k: spec["resources"].get(k, False)
                            for k in ("retain_steps", "consistency")
                        },
                    )
                    relative = Path("shards") / model_name / cell / arm / f"{start:05d}.npz"
                    jobs.append(
                        dict(
                            identity=identity,
                            model=model,
                            pool=pool,
                            compress=spec["resources"].get("compress", True),
                            path=str(check_forbidden(Path(spec["output"]) / relative)),
                        )
                    )
    return jobs


def default_experiment(name: str) -> Path:
    for sub in ("experiments/paper", "experiments/tuning", "experiments"):
        cand = CONFIGS / sub / (name + ".yaml")
        if cand.is_file():
            return cand
    return CONFIGS / "experiments" / "paper" / (name + ".yaml")


@lru_cache(maxsize=128)
def _verified(path: str, sha: tuple[str, ...]):
    return verify_file(path, sha)


def _track_model(a) -> TrackModel:
    prefix = "" if "F" in a else "model_"
    return TrackModel(
        **{k: a[prefix + k] for k in ("F", "H", "Q0", "R0", "P0")},
        x0=a[prefix + "x0"].reshape(4),
        T=1.0,
        nx=4,
        nz=2,
    )


def load_batch(pool: dict, start: int, stop: int, *, unperturbed: bool = False) -> dict:
    """Load one shard batch; E8/bias-step are pool properties so all policy arms face the same physical intervention."""
    kind = pool["kind"]
    if kind == "native" or (kind == "tune" and pool.get("format") == "native"):
        rows = []
        for record in pool["records"][start:stop]:
            with np.load(
                _verified(record["path"], record_digests(record)), allow_pickle=False
            ) as a:
                rows.append(
                    {
                        k: a[k]
                        for k in ("F", "H", "Q0", "R0", "P0", "x0", "x0_hat", "z")
                        + tuple(k for k in ("x_true", "truth") if k in a)
                    }
                )
        model = _track_model(rows[0])
        if "x_true" in rows[0]:
            z, x0, truth = (np.concatenate([r[k] for r in rows]) for k in ("z", "x0_hat", "x_true"))
        else:
            z = np.stack([r["z"].T for r in rows])
            x0 = np.stack([r["x0_hat"].reshape(4) for r in rows])
            truth = np.stack([r["truth"][:, 1:].T for r in rows])
        batch = dict(model=model, z=z, x0=x0, truth=truth)
    else:
        with np.load(_verified(pool["path"], pool["sha256"]), allow_pickle=False) as a:
            if kind in ("e8", "bias_step"):
                data = {k: a[k][start:stop] for k in a.files}
                return _e8(pool, data, start, stop, unperturbed)
            batch = dict(
                model=_track_model(a),
                z=a["z"][start:stop],
                x0=a["x0_hat"][start:stop],
                truth=a["x_true"][start:stop],
            )
            if kind == "prior":
                batch["P0_filter"] = a["P0_filter"][start:stop]
    batch["z"] = np.ascontiguousarray(batch["z"])
    batch["truth"] = np.ascontiguousarray(batch["truth"])
    if batch["z"].shape != (stop - start, pool["T"], 2):
        raise ValueError("Registered population or length does not match input batch")
    return batch


def _e8(pool: dict, data: dict, start: int, stop: int, unperturbed: bool) -> dict:
    model = trackset()
    expected = np.asarray(
        [[2026110208, 0xE8, 0, int(pool["background"][1]), i] for i in range(start, stop)],
        dtype=np.uint64,
    )
    np.testing.assert_array_equal(data["seed"], expected)
    push = "none" if unperturbed else pool.get("intervention", "none")
    w = data["w"].copy()
    if push in ("P1a", "P1b"):
        w[:, 99] *= np.sqrt(100 if push == "P1a" else 1000)
    cur = np.broadcast_to(model.x0, (stop - start, 4)).copy()
    truth = np.empty((stop - start, 200, 4))
    for k in range(200):
        cur = cur @ model.F.T + w[:, k]
        truth[:, k] = cur
    z = truth @ model.H.T + data["v"]
    if pool["kind"] == "bias_step" and not unperturbed:
        z[:, 99:] += pool["amplitude_m"] * data["direction"][:, None, :]
    shift = (
        data["direction"] * (200 if push == "P2b" else 50) if push in ("P2a", "P2b", "P3") else None
    )
    return dict(
        model=model,
        z=z,
        x0=data["x0_hat"],
        truth=truth,
        shift=shift,
        p_scale=0.01 if push == "P3" else 1.0,
        random_stream=data["seed"].tolist(),
    )


def stamp() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def write_json(path: str | Path, value: object) -> None:
    """Atomically write JSON through the unified forbidden-path guard."""
    path = check_forbidden(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def code_record() -> dict:
    """Bind actual execution source bytes; git SHA/diff recorded separately so test/doc commits do not break resume."""
    root = Path(__file__).resolve().parents[1]
    files = list((root / "bench").glob("*.py"))
    files += model_adapter.implementation_sources()
    sources = {str(p.relative_to(root)): file_sha256(p) for p in sorted(files)}

    git_cwd = root
    try:
        from policykf.paths import repo_root

        cand = repo_root()
        if (cand / ".git").exists():
            git_cwd = cand
    except FileNotFoundError:
        pass

    def git(*args):
        try:
            return subprocess.check_output(
                ["git", *args], cwd=git_cwd, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return "installed" if args[:1] == ("rev-parse",) else ""

    return dict(
        commit=git("rev-parse", "HEAD"),
        diff_stat=git("diff", "--stat"),
        source_sha256=fingerprint(sources),
        sources=sources,
    )


def available_memory_bytes(
    meminfo: Path = Path("/proc/meminfo"), cgroup: Path = Path("/sys/fs/cgroup")
) -> int:
    """Treat reclaimable Linux page cache as available memory, capped by remaining cgroup headroom."""
    available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
                break
    for name in ("memory.max", "memory.high"):
        p = cgroup / name
        current = cgroup / "memory.current"
        if p.exists() and current.exists() and p.read_text().strip() != "max":
            available = min(available, int(p.read_text()) - int(current.read_text()))
    return max(0, available)


def worker_budget(requested: int, pending: int) -> tuple[int, dict]:
    """Limit workers by CPU affinity, cgroup quota, and available memory while reserving 1 core for parent; never silently downgrade to 1."""
    affinity = len(os.sched_getaffinity(0))
    cpus = float(affinity)
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.exists():
        limit, period = quota.read_text().split()
        if limit != "max":
            cpus = min(cpus, int(limit) / int(period))
    available = available_memory_bytes()
    workers = min(
        requested, 24, max(0, int(cpus) - 1), int(available * 0.8 // (1.5 * 1024**3)), pending
    )
    if pending > 1 and workers < 2:
        raise RuntimeError("Available CPU/memory budget is insufficient to run 2 workers")
    return max(1, workers), dict(
        affinity=affinity,
        effective_cpus=cpus,
        available_bytes=available,
        peak_estimate_per_worker_gib=1.5,
    )


def _initialize() -> None:
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


@lru_cache(maxsize=2)
def _model(serialized: str):
    return model_adapter.load_checkpoint(json.loads(serialized))


def completed(job: dict) -> dict | None:
    """Skip a shard only when identity, completion record, and NPZ SHA all match; fail immediately on corruption."""
    path = check_forbidden(job["path"])
    sidecar = path.with_suffix(".json")
    if not sidecar.exists():
        return None
    record = json.loads(sidecar.read_text())
    if record["identity"] != job["identity"] or record["code_sha256"] != job["code_sha256"]:
        raise ValueError(f"Shard resume identity changed: {path}")
    if record["status"] != "completed" or file_sha256(path) != record["sha256"]:
        raise ValueError(f"Shard incomplete or corrupted: {path}")
    return dict(record, reused=True)


def calculate_shard(job: dict) -> tuple[dict[str, np.ndarray], dict | list]:
    """Run one shard and return in-memory arrays and random-stream record without creating dirs or reading outputs."""
    identity, pool = job["identity"], job["pool"]
    net = _model(json.dumps(job["model"], sort_keys=True))
    batch = load_batch(pool, identity["start"], identity["stop"])
    values = model_adapter.run(net, batch, identity["arm"])
    return finish_shard(job, net, batch, values)


def finish_shard(
    job: dict, net, batch: dict, values: dict
) -> tuple[dict[str, np.ndarray], dict | list]:
    """Assemble shard arrays (NEES, perturbation recovery, retain_steps) from model outputs."""
    identity, pool = job["identity"], job["pool"]
    saved = {k: values[k] for k in ("err2_pos", "finite", "trigger_steps", "channel_hits")}
    if identity["resources"]["consistency"]:
        saved["nees"] = (
            values["nees"]
            if "nees" in values
            else consistency_arrays(values["x"], values["P"], values["P_rep"], batch["truth"])
        )
    if pool["kind"] == "e8":
        base = model_adapter.run(
            net,
            load_batch(pool, identity["start"], identity["stop"], unperturbed=True),
            identity["arm"],
        )
        np.testing.assert_array_equal(values["err2_pos"][:, :99], base["err2_pos"][:, :99])
        saved["baseline_err2"] = base["err2_pos"]
        saved["recovery"] = recovery_steps(values["err2_pos"], base["err2_pos"])
    if identity["resources"]["retain_steps"]:
        saved.update(values)
    return saved, batch.get(
        "random_stream",
        {
            "source": "registered immutable input",
            "trajectory_indices": [identity["start"], identity["stop"]],
            "generated_random_draws": 0,
        },
    )


def work(job: dict) -> dict:
    """Execute one work item (checkpoint x pool x arm x contiguous trajectory slice) without consuming shared RNG."""
    previous = completed(job)
    if previous:
        return previous
    begin = time.monotonic()
    saved, random_stream = calculate_shard(job)
    path = write_shard(job["path"], saved, compress=job.get("compress", True))
    record = dict(
        status="completed",
        identity=job["identity"],
        code_sha256=job["code_sha256"],
        code_commit=job["code_commit"],
        compress=job.get("compress", True),
        path=str(path),
        sha256=file_sha256(path),
        random_stream=random_stream,
        pid=os.getpid(),
        seconds=time.monotonic() - begin,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        utc8=stamp(),
    )
    write_json(path.with_suffix(".json"), record)
    return record


def prepared_jobs(spec: dict) -> tuple[list[dict], dict]:
    """Shared by eval and stats: shard plan + source identity."""
    code = code_record()
    jobs = [
        dict(j, code_sha256=code["source_sha256"], code_commit=code["commit"]) for j in plan(spec)
    ]
    return jobs, code


def evaluate(spec: dict) -> list[dict]:
    """Execute shard plan and record provenance/events; independent shards run in a spawned worker pool."""
    output = check_forbidden(spec["output"])
    jobs, code = prepared_jobs(spec)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "eval.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provenance = output / "provenance.json"
        if provenance.exists():
            old = json.loads(provenance.read_text())
            if (
                old["experiment_sha256"] != spec["source_sha256"]
                or old["code"]["source_sha256"] != code["source_sha256"]
            ):
                raise ValueError(
                    "Experiment config or source code changed; use a new experiment name"
                )
        else:
            import torch

            cpu = platform.processor()
            cpuinfo = Path("/proc/cpuinfo")
            if cpuinfo.exists():
                cpu = next(
                    (
                        line.split(":", 1)[1].strip()
                        for line in cpuinfo.read_text().splitlines()
                        if line.startswith("model name")
                    ),
                    cpu,
                )
            write_json(
                provenance,
                dict(
                    experiment=spec,
                    experiment_sha256=spec["source_sha256"],
                    code=code,
                    hardware=platform.platform(),
                    cpu=cpu,
                    numpy=np.__version__,
                    torch=torch.__version__,
                    cuda=torch.version.cuda,
                    registry_sha256={
                        name: file_sha256(CONFIGS / (name + ".yaml"))
                        for name in ("models", "pools", "baselines")
                    },
                    device="cpu",
                    utc8=stamp(),
                ),
            )
        previous = [completed(j) for j in jobs]
        results = [r for r in previous if r]
        pending = [j for j, r in zip(jobs, previous, strict=True) if r is None]
        if not pending:
            return results
        workers, budget = worker_budget(spec["resources"].get("workers", 16), len(pending))
        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            os.environ[key] = "1"
        begin, new = time.monotonic(), []
        try:
            with ProcessPoolExecutor(
                workers, mp_context=get_context("spawn"), initializer=_initialize
            ) as executor:
                futures = {executor.submit(work, j): j for j in pending}
                for future in as_completed(futures):
                    result = future.result()
                    new.append(result)
                    elapsed = time.monotonic() - begin
                    progress = dict(
                        status="running",
                        done=len(new),
                        total=len(pending),
                        reused=len(results),
                        workers=workers,
                        budget=budget,
                        pids=sorted({r["pid"] for r in new}),
                        elapsed_s=elapsed,
                        items_per_s=len(new) / elapsed,
                        eta_s=elapsed * (len(pending) - len(new)) / len(new),
                        utc8=stamp(),
                    )
                    write_json(output / "events/progress.json", progress)
                    if len(new) <= 2 or len(new) % 20 == 0 or len(new) == len(pending):
                        print(json.dumps(progress), flush=True)
            if len(pending) > 1 and len({r["pid"] for r in new}) < 2:
                raise RuntimeError(
                    "Fewer than 2 worker processes observed; check concurrency configuration"
                )
            write_json(output / "events/eval.json", dict(progress, status="completed"))
        except BaseException as exc:
            write_json(
                output / "events/eval.json", dict(status="failed", error=repr(exc), utc8=stamp())
            )
            raise
    return sorted(results + new, key=lambda r: str(r["path"]))
