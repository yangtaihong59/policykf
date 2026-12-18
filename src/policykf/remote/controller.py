"""GPU-holding controller: 3-level lease, GPU-hour budget, child monitoring, training observation, and verification."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Any, BinaryIO

from . import checked_files, expand, identity, inside, name, read, sha, write
from .watch import controller_environment


def probe(
    card: str, uuid: str, *, min_free_mib: int | None = None, allow_external_compute: bool = False
) -> dict:
    """Reject compute processes by UUID; default used <= 1024 MiB, or explicit local free >= threshold policy."""

    def query(args: list[str]) -> str:
        return subprocess.check_output(
            ["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True, timeout=15
        )

    info = [
        x.strip()
        for x in query(["-i", uuid, "--query-gpu=index,uuid,name,memory.used,driver_version"])
        .strip()
        .split(",")
    ]
    if len(info) != 5 or info[0] != str(card) or info[1] != uuid:
        raise RuntimeError("GPU index/UUID changed")
    apps = query(["--query-compute-apps=gpu_uuid,pid,used_gpu_memory"])
    entries = [row for row in apps.splitlines() if row.split(",")[0].strip() == uuid]
    memory = int(info[3])  # Fail closed on N/A or corrupted output.
    if memory < 0:
        raise ValueError("invalid GPU memory reading")
    free = None
    if min_free_mib is not None:
        free = int(query(["-i", uuid, "--query-gpu=memory.free"]).strip())
        if free < 0:
            raise ValueError("invalid GPU free memory reading")
    memory_ok = memory <= 1024 if free is None else free >= min_free_mib
    if allow_external_compute and min_free_mib is None:
        raise ValueError("external compute requires explicit free-memory gate")
    allowed = (not entries or allow_external_compute) and memory_ok
    return dict(
        status="completed" if allowed else "pending_busy",
        card=str(card),
        uuid=uuid,
        gpu=info,
        compute_entries=entries,
        memory_mib=memory,
        threshold_mib=1024 if free is None else None,
        free_mib=free,
        min_free_mib=min_free_mib,
        allow_external_compute=allow_external_compute,
    )


@dataclass
class Lease:
    """Lock file descriptors can be passed to child training processes so locks survive unexpected controller exit."""

    handles: list[BinaryIO] = field(default_factory=list)
    observation: dict = field(default_factory=dict)
    acquired_at: float = 0

    @property
    def fds(self) -> tuple[int, ...]:
        return tuple(h.fileno() for h in self.handles)

    def close(self) -> None:
        for h in reversed(self.handles):
            h.close()
        self.handles.clear()


def acquire(
    lock_root: Path,
    card: str,
    uuid: str,
    *,
    min_free_mib: int | None = None,
    allow_external_compute: bool = False,
) -> Lease | None:
    """Return None (busy) without waiting if the card is occupied; raise on probe failure, never treat as idle."""
    name(str(card))
    lease = Lease()
    lock_root.mkdir(parents=True, exist_ok=True)
    try:
        levels = [("gpu-exclusive.lock", fcntl.LOCK_SH), (f"gpu{card}.lock", fcntl.LOCK_EX)]
        for filename, mode in levels:
            h = (lock_root / filename).open("a+b")
            lease.handles.append(h)
            fcntl.flock(h.fileno(), mode | fcntl.LOCK_NB)
        lease.acquired_at = time.monotonic()
        lease.observation = (
            probe(str(card), uuid)
            if min_free_mib is None
            else probe(
                str(card),
                uuid,
                min_free_mib=min_free_mib,
                allow_external_compute=allow_external_compute,
            )
        )
        if lease.observation["status"] == "pending_busy":
            lease.close()
            return None
        return lease
    except BlockingIOError:
        lease.close()
        return None
    except BaseException:
        lease.close()
        raise


class ResourceLimit(RuntimeError):
    """Explicit resource cap reached; controller must stop its own children."""


class Budget:
    """Sum wall-clock duration across all held cards, including smoke, verification, and compile time."""

    def __init__(self, hours: float, prior_seconds: float = 0):
        self.limit = hours * 3600
        self.settled = prior_seconds
        self.active: dict[str, float] = {}
        self.mutex = threading.RLock()

    def used(self) -> float:
        with self.mutex:
            return self.settled + sum(time.monotonic() - t for t in self.active.values())

    def start(self, card: str, since: float | None = None) -> None:
        with self.mutex:
            self.check()
            self.active[card] = time.monotonic() if since is None else since
            self.check()

    def finish(self, card: str) -> None:
        with self.mutex:
            if card in self.active:
                self.settled += time.monotonic() - self.active.pop(card)

    def check(self, reserve_seconds: float = 0) -> None:
        if self.used() + reserve_seconds >= self.limit:
            raise ResourceLimit("GPU-hour budget reached")

    def snapshot(self) -> dict:
        with self.mutex:
            return dict(
                used_gpu_seconds=self.used(),
                settled_seconds=self.settled,
                active_cards=list(self.active),
                limit_seconds=self.limit,
            )


def disk_gate(root: Path, limit: int, min_free: int) -> dict:
    """Walk without following symlinks or escaping root; enforce task byte cap and filesystem free-space floor."""
    size = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(directory) / d).is_symlink()]
        for filename in files:
            path = Path(directory) / filename
            try:
                size += path.lstat().st_size
            except FileNotFoundError:  # Transient temp file from an atomic event replacement.
                pass
    free = shutil.disk_usage(root).free
    if size >= limit:
        raise ResourceLimit(f"task disk cap reached: {size} >= {limit}")
    if free < min_free:
        raise ResourceLimit(f"filesystem free space too small: {free} < {min_free}")
    return dict(bytes=size, limit_bytes=limit, free_bytes=free, min_free_bytes=min_free)


NONFINITE = re.compile(r"(?i)(?<![\w])(?:nan|[+-]?inf(?:inity)?|non[- ]?finite)(?![\w])")


class NonFinite(RuntimeError):
    """Raised when training or numerical smoke produces a nonfinite value."""


def finite(value: Any, path: str = "progress") -> None:
    """Recursively check numbers and reject common string NaN/Inf tokens in logs."""
    if isinstance(value, float) and not math.isfinite(value):
        raise NonFinite(f"nonfinite at {path}")
    if isinstance(value, str) and NONFINITE.fullmatch(value.strip()):
        raise NonFinite(f"nonfinite at {path}")
    if isinstance(value, dict):
        for key, item in value.items():
            finite(item, f"{path}.{key}")
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            finite(item, f"{path}[{i}]")


def scan_log(path: Path, offset: int, fragment: str, check: Callable[[], None]) -> tuple[int, str]:
    """Scan all appended log bytes, including large bursts flushed just before process exit."""
    with path.open("r", errors="replace") as stream:
        stream.seek(offset)
        while chunk := stream.read(65536):
            check()
            text = fragment + chunk
            if NONFINITE.search(text):
                raise NonFinite(f"nonfinite in {path.name}")
            fragment = text[-64:]
        return stream.tell(), fragment


def stop_child(child: subprocess.Popen, grace: float) -> None:
    """Stop only the child's own start_new_session process group without touching the tmux server."""
    # Clean up remaining members of the process group even if the leader exited; PGID is not reused afterward.
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        child.wait()
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        child.poll()
        try:
            os.killpg(child.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(min(0.05, grace))
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait()


def run_job(
    p: dict,
    label: str,
    command: list[str],
    env: dict,
    fds: tuple[int, ...],
    progress: Path,
    budget: Budget,
    stopped: Event,
) -> dict:
    """Check final progress and logs even on exit code 0 to catch transient NaN or budget violations."""
    root = Path(p["remote_dir"])
    logpath, hb = root / "logs" / f"{label}.log", root / "events" / f"{label}-heartbeat.json"
    start = last = time.monotonic()
    updates, offset, fragment = 0, 0, ""
    child = None
    try:
        with logpath.open("x") as log:
            child = subprocess.Popen(
                command,
                cwd=root / "source",
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=fds,
            )
            while True:
                code = (
                    child.poll()
                )  # Observe exit first, then check final progress and log with the same checks.
                now = time.monotonic()
                budget.check(reserve_seconds=p["stop_grace_seconds"] * len(p["cards"]))
                if stopped.is_set():
                    raise InterruptedError("controller stop requested")
                pr = read(progress)
                finite(pr)
                n = pr.get("updates", 0)
                if not isinstance(n, int) or n < updates:
                    raise ValueError("progress updates must be monotonically increasing integers")
                if n > updates:
                    updates, last = n, now
                offset, fragment = scan_log(logpath, offset, fragment, budget.check)
                event = dict(
                    status="pending_running",
                    label=label,
                    pid=child.pid,
                    proc_start=identity(child.pid),
                    updates=updates,
                    progress=pr,
                    elapsed_seconds=now - start,
                    utc=time.time(),
                )
                write(hb, event)
                if code is not None:
                    if code:
                        raise RuntimeError(f"{label} exit={code}; inspect {logpath}")
                    result = dict(
                        status="completed",
                        exit_code=code,
                        label=label,
                        updates=pr.get("updates", updates),
                        seconds=now - start,
                        utc=time.time(),
                    )
                    write(hb, result)
                    return result
                if now - last > p["stall_seconds"]:
                    raise TimeoutError(f"{label}: no updates for {p['stall_seconds']} seconds")
                time.sleep(p["poll_seconds"])
    except json.JSONDecodeError as exc:
        raise ValueError("progress must be written atomically") from exc
    finally:
        if child is not None:
            stop_child(child, p["stop_grace_seconds"])


def verify_pool_stop(job: dict, out: Path, summary: dict) -> int:
    """Replay fixed-pool early stopping and best selection so truncated/interrupted runs cannot masquerade as completed."""
    import json

    config = read(out / "config.json")
    recipe = config["recipe"]
    if recipe["data"].get("source") != "pool":
        raise ValueError("holdout completion requires pool recipe")
    stop = recipe["early_stop"]
    if stop["metric"] != "armse_m" or stop["arm"] != "c100_fb":
        raise ValueError("holdout completion requires c100_fb ARMSE")
    maximum = job["expected_updates"]
    steps = recipe["data"]["steps_per_epoch"]
    if (
        summary["max_updates"] != maximum
        or summary["recipe_updates"] != maximum
        or recipe["optim"]["epochs"] * steps != maximum
    ):
        raise ValueError("pool training budget mismatch")
    best, best_update, stale = summary["initial_holdout"]["armse_m"], 0, 0
    rows = [json.loads(x) for x in (out / "train_log.jsonl").read_text().splitlines()]
    if not rows:
        raise ValueError("pool training needs completed epochs")
    for epoch, row in enumerate(rows, 1):
        if stale >= stop["patience"]:
            raise ValueError("pool training continued past early stop")
        if row["epoch"] != epoch or row["updates"] != epoch * steps:
            raise ValueError("pool training epoch/update sequence mismatch")
        armse = row["holdout"]["armse_m"]
        improved = armse < best - stop["min_delta"]
        if armse < best:
            best, best_update = armse, row["updates"]
        stale = 0 if improved else stale + 1
        if (
            row["best_armse_m"] != best
            or row["best_update"] != best_update
            or row["stale_epochs"] != stale
        ):
            raise ValueError("pool training best/stale replay mismatch")
    early = stale >= stop["patience"]
    if (
        summary["updates"] != len(rows) * steps
        or summary["updates"] > maximum
        or summary["epochs_completed"] != len(rows)
        or summary["early_stopped"] != early
        or (not early and summary["updates"] != maximum)
        or summary["stop_reason"] != ("holdout_patience" if early else "max_updates")
        or summary["best_holdout_armse_m"] != best
        or summary["best_update"] != best_update
    ):
        raise ValueError("pool training stop/selection mismatch")
    return best_update


def verify(p: dict, job: dict, out: Path) -> dict:
    """Generic commands make no model assumptions; training jobs must satisfy the declared completion contract."""
    if job["kind"] == "command":
        return {}
    summary = read(inside(out, job.get("summary", "summary.json")))
    finite(summary, "summary")
    pool_stop = job.get("completion") == "holdout_armse"
    selected_update = verify_pool_stop(job, out, summary) if pool_stop else job["expected_updates"]
    if not pool_stop and summary.get("updates") != job["expected_updates"]:
        raise ValueError("training summary update count mismatch")
    if not pool_stop and summary.get("early_stopped") is not False:
        raise ValueError("training ended early or missing early_stopped=false")
    if "expected_epochs" in job and summary.get("epochs_completed") != job["expected_epochs"]:
        raise ValueError("training epoch count mismatch")
    checkpoint = inside(out, job["checkpoint"])
    digest = sha(checkpoint)
    if checkpoint.with_suffix(checkpoint.suffix + ".sha256").read_text().split()[0] != digest:
        raise ValueError("checkpoint SHA256 sidecar mismatch")
    final = summary.get("final_checkpoint", {})
    if not isinstance(final, dict) or final.get("sha256") != digest:
        raise ValueError("summary final_checkpoint SHA256 mismatch")
    # Deserialize only SHA-verified checkpoints produced by this controller.
    import torch

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)

    def tensors(value):
        if torch.is_tensor(value):
            if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(
                value
            ).all():
                raise FloatingPointError("nonfinite checkpoint tensor")
        elif isinstance(value, dict):
            for item in value.values():
                tensors(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                tensors(item)
        else:
            finite(value, "checkpoint")

    tensors(payload)
    if payload.get("updates") != selected_update:
        raise ValueError("checkpoint update count mismatch")
    config = read(out / "config.json")
    for key, value in job.get("expected_config", {}).items():
        if config.get(key) != value:
            raise ValueError(f"training config mismatch: {key}")
    artifacts = Path(p["remote_dir"]) / "artifacts" / job["name"]
    for rel in job["loss_files"]:
        source = inside(Path(p["remote_dir"]) / "source", rel)
        target = inside(artifacts, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
        shutil.copyfile(source, target)
    write(artifacts / "training-reference.json", dict(job=job, config=config))
    return dict(
        checkpoint=str(checkpoint),
        checkpoint_sha256=digest,
        updates=summary["updates"],
        checkpoint_tensors_finite=True,
    )


def lane(controller: Controller, card: dict) -> None:
    index, lease = str(card["index"]), None
    try:
        if controller.stop.is_set():
            return
        lease = acquire(
            Path(controller.p["connection"]["lock_root"]),
            index,
            card["uuid"],
            min_free_mib=controller.p.get("gpu_min_free_mib"),
            allow_external_compute=controller.p.get("gpu_allow_external_compute", False),
        )
        if lease is None:
            with controller.mu:
                controller.busy.append(index)
            write(
                controller.events / f"gpu{index}-lease.json",
                dict(status="pending_busy", card=index, utc=time.time()),
            )
            return
        controller.budget.start(index, since=lease.acquired_at)
        write(controller.events / f"gpu{index}-lease.json", lease.observation)
        smoked = set()
        env = environment(controller, card)
        while not controller.stop.is_set():
            with controller.mu:
                job = controller.queue.popleft() if controller.queue else None
            if job is None:
                break
            controller.budget.check(controller.p["stop_grace_seconds"] * len(controller.p["cards"]))
            if job["kind"] == "training":
                key = tuple(job["smoke_args"])
                if key not in smoked:
                    label = f"smoke-{job['name']}-gpu{index}"
                    command = [controller.p["connection"]["python"], "-m", "remote.smoke", *key]
                    run(
                        controller,
                        label,
                        command,
                        env,
                        lease.fds,
                        controller.root / "progress" / f"{label}.json",
                    )
                    if (
                        "Compiled-path smoke check: PASS"
                        not in (controller.root / "logs" / f"{label}.log").read_text()
                    ):
                        raise RuntimeError("GPU smoke missing numerical-contract success marker")
                    smoked.add(key)
            train(controller, job, card, env, lease.fds)
    except InterruptedError:
        if not controller.stop.is_set():
            controller.fail("aborted", traceback.format_exc())
    except ResourceLimit as exc:
        controller.fail("aborted", str(exc))
    except BaseException:
        controller.fail("requires_review", traceback.format_exc())
    finally:
        controller.budget.finish(index)
        if lease is not None:
            lease.close()


def environment(controller: Controller, card: dict) -> dict:
    env = os.environ.copy()
    env.update(controller_environment(controller.p))
    env.update(
        CUDA_VISIBLE_DEVICES=card["uuid"], POLICYKF_SOURCE_ROOT=str(controller.root / "source")
    )
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TORCHINDUCTOR_COMPILE_THREADS",
        "MAX_JOBS",
    ):
        env[key] = "1"
    for key, rel in {
        "TMPDIR": "tmp",
        "XDG_CACHE_HOME": "cache",
        "MPLCONFIGDIR": "cache/mpl",
        "TORCH_HOME": "cache/torch",
        "TORCHINDUCTOR_CACHE_DIR": f"cache/gpu{card['index']}/inductor",
        "TRITON_CACHE_DIR": f"cache/gpu{card['index']}/triton",
        "CUDA_CACHE_PATH": f"cache/gpu{card['index']}/cuda",
    }.items():
        path = controller.root / rel
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    return env


def parallel_lane(controller: Controller, card: dict) -> None:
    """One lease and budget clock per card; up to 3 clients, reserving peak memory of all running jobs.

    Schedules explicit command jobs only; candidate groups still run their own training/verification.
    May admit a smaller queued job when memory is tight; if no client is running and none fit, release
    the card rather than holding it while waiting on external workloads.
    """
    index, lease = str(card["index"]), None
    try:
        if controller.stop.is_set():
            return
        lease = acquire(
            Path(controller.p["connection"]["lock_root"]),
            index,
            card["uuid"],
            min_free_mib=controller.p["gpu_min_free_mib"],
            allow_external_compute=controller.p.get("gpu_allow_external_compute", False),
        )
        if lease is None:
            with controller.mu:
                controller.busy.append(index)
            return
        controller.budget.start(index, since=lease.acquired_at)
        write(controller.events / f"gpu{index}-lease.json", lease.observation)
        env = environment(controller, card)
        running = {}
        with ThreadPoolExecutor(max_workers=controller.p["jobs_per_card"]) as pool:
            try:
                while not controller.stop.is_set():
                    for future in list(running):
                        if future.done():
                            future.result()
                            del running[future]
                    if len(running) < controller.p["jobs_per_card"]:
                        observation = probe(
                            index,
                            card["uuid"],
                            min_free_mib=controller.p["gpu_min_free_mib"],
                            allow_external_compute=controller.p.get(
                                "gpu_allow_external_compute", False
                            ),
                        )
                        # First update does not represent peak memory: full holdout and CUDA Graph memory pools
                        # can continue growing. Conservatively retain peak reservations until job completion.
                        pending = sum(j["gpu_memory_mib"] for j in running.values())
                        with controller.mu:
                            job = next(
                                (
                                    j
                                    for j in controller.queue
                                    if observation["status"] == "completed"
                                    and observation["free_mib"]
                                    >= j["gpu_memory_mib"] + pending + 1024
                                ),
                                None,
                            )
                            if job is not None:
                                controller.queue.remove(job)
                        write(
                            controller.events / f"gpu{index}-capacity.json",
                            dict(
                                status="pending_running",
                                observation=observation,
                                pending_reserved_mib=pending,
                                active_jobs=[j["name"] for j in running.values()],
                                admitted_job=None if job is None else job["name"],
                                utc=time.time(),
                            ),
                        )
                        if job is not None:
                            running[pool.submit(train, controller, job, card, env, lease.fds)] = job
                            continue
                        if not running:
                            if controller.queue:
                                with controller.mu:
                                    controller.busy.append(index)
                            break
                    controller.stop.wait(controller.p["poll_seconds"])
            except ResourceLimit as exc:
                controller.fail("aborted", str(exc))
                raise
            except BaseException:
                controller.fail("requires_review", traceback.format_exc())
                raise
    except BaseException:
        if not controller.stop.is_set():
            controller.fail("requires_review", traceback.format_exc())
    finally:
        controller.budget.finish(index)
        if lease is not None:
            lease.close()


def run(
    controller: Controller,
    label: str,
    command: list[str],
    env: dict[str, str],
    fds: tuple[int, ...],
    progress: Path,
) -> dict:
    return run_job(
        controller.p,
        label,
        command,
        dict(env, POLICYKF_PROGRESS_PATH=str(progress)),
        fds,
        progress,
        controller.budget,
        controller.stop,
    )


def train(controller: Controller, job: dict, card: dict, env: dict, fds: tuple[int, ...]) -> None:
    out = controller.root / "training" / job["name"]
    if out.exists():
        raise FileExistsError(out)
    command = expand(job["command"], controller.p, out)
    job = dict(job, resolved_command=command, card=card, out=str(out))
    jobpath = controller.events / f"{job['name']}-job.json"
    write(jobpath, dict(status="pending_running", **job))
    if job["kind"] == "training":
        command = [
            controller.p["connection"]["python"],
            "-m",
            "remote.controller",
            "--job",
            str(jobpath),
        ]
    progress = (
        inside(out, job["progress"])
        if "progress" in job
        else controller.root / "progress" / f"{job['name']}.json"
    )
    result = run(
        controller, job["name"], command, dict(env, POLICYKF_OUTPUT_DIR=str(out)), fds, progress
    )
    result.update(verify(controller.p, job, out), card=card)
    controller.budget.check()
    write(controller.events / f"{job['name']}-result.json", result)
    with controller.mu:
        controller.results[job["name"]] = result


def observe_main(job_path: Path) -> None:
    job = read(job_path)
    command = job["resolved_command"]
    if command[1:3] != ["-m", "policykf.train"]:
        raise ValueError("training command must be {python} -m policykf.train ...")
    import torch

    from policykf.train import loop as train

    progress = Path(os.environ["POLICYKF_PROGRESS_PATH"])
    log = progress.with_suffix(".jsonl")
    original_write, original_clip = train.atomic_write_json, torch.nn.utils.clip_grad_norm_
    updates = 0
    with log.open("x", buffering=1) as stream:

        def observe(path, value):
            nonlocal updates
            finite(value, str(path))
            result = original_write(path, value)
            if Path(path) == progress and value.get("status") == "training":
                n = value["updates"]
                if n != updates + 1:
                    raise ValueError(f"non-consecutive training updates: {updates} -> {n}")
                updates = n
                import json

                stream.write(json.dumps(value, allow_nan=False) + "\n")
                if updates % 32 == 0:
                    os.fsync(stream.fileno())
            return result

        def clip(*args, **kwargs):
            norm = original_clip(*args, **kwargs)
            if not math.isfinite(float(norm)):
                raise FloatingPointError("nonfinite gradient norm")
            return norm

        train.atomic_write_json = observe
        torch.nn.utils.clip_grad_norm_ = clip
        try:
            train.main(command[3:])
            expected = (
                read(Path(job["out"]) / job.get("summary", "summary.json"))["updates"]
                if job.get("completion") == "holdout_armse"
                else job["expected_updates"]
            )
            if updates != expected:
                raise ValueError(f"observer updates {updates} != {job['expected_updates']}")
            write(
                progress.parent / (job["name"] + "-observer.json"),
                dict(status="completed", updates=updates, utc=time.time()),
            )
        finally:
            train.atomic_write_json = original_write
            torch.nn.utils.clip_grad_norm_ = original_clip


class Controller:
    """Explicit controller state; contains no model or loss formulas."""

    def __init__(self, p: dict):
        self.p, self.root = p, Path(p["remote_dir"])
        self.events = self.root / "events"
        self.stop, self.mu = threading.Event(), threading.RLock()
        self.queue = deque(p["jobs"])
        self.budget = Budget(p["gpu_hours"], p["prior_gpu_seconds"])
        self.results, self.busy, self.errors = {}, [], []
        self.failure = None

    def snapshot(self, status: str) -> dict:
        with self.mu:
            return dict(
                status=status,
                pid=os.getpid(),
                proc_start=identity(os.getpid()),
                results=dict(self.results),
                busy_cards=list(self.busy),
                errors=list(self.errors),
                queued_jobs=[j["name"] for j in self.queue],
                budget=self.budget.snapshot(),
                utc=time.time(),
            )

    def fail(self, status: str, reason: str) -> None:
        with self.mu:
            self.stop.set()
            if self.failure is None or status == "requires_review":
                self.failure = status
            event = dict(status=status, reason=reason, utc=time.time())
            self.errors.append(event)
            write(self.events / "anomaly.json", event)

    def execute(self) -> str:
        payload = read(self.root / "payload-manifest.json")
        checked_files(self.root, payload["files"])
        write(
            self.root / "provenance.json",
            dict(
                status="pending_running",
                source_commit=payload["source_commit"],
                source_mode=payload["source_mode"],
                runtime_revision=payload["runtime_revision"],
                payload_sha256=payload["archive_sha256"],
                python=sys.version,
                hostname=platform.node(),
                platform=platform.platform(),
                host=self.p["connection"]["name"],
                cards=self.p["cards"],
                note="GPU/driver: events/*-lease.json; torch/CUDA: numerical smoke logs/config",
            ),
        )
        self.budget.check(self.p["stop_grace_seconds"] * len(self.p["cards"]))
        disk_gate(self.root, self.p["disk_limit_bytes"], self.p["min_free_bytes"])
        pool = ThreadPoolExecutor(max_workers=len(self.p["cards"]))
        try:
            execute_lane = parallel_lane if self.p.get("jobs_per_card", 1) > 1 else lane
            futures = [pool.submit(execute_lane, self, c) for c in self.p["cards"]]
            while True:
                try:
                    self.budget.check(self.p["stop_grace_seconds"] * len(self.p["cards"]))
                    disk = disk_gate(
                        self.root, self.p["disk_limit_bytes"], self.p["min_free_bytes"]
                    )
                    write(self.events / "disk.json", dict(status="pending_running", **disk))
                except ResourceLimit as exc:
                    if not self.stop.is_set():
                        self.fail("aborted", str(exc))
                except BaseException:
                    self.fail("requires_review", traceback.format_exc())
                snap = self.snapshot("pending_running")
                write(self.events / "heartbeat.json", snap)
                write(self.events / "pipeline.json", snap)
                write(
                    self.events / "budget.json",
                    dict(status="pending_running", **self.budget.snapshot()),
                )
                if all(f.done() for f in futures):
                    for f in futures:
                        f.result()
                    break
                self.stop.wait(self.p["poll_seconds"]) if not self.stop.is_set() else time.sleep(
                    0.05
                )
        finally:
            self.stop.set()
            pool.shutdown(wait=True)
        checked_files(self.root, payload["files"])
        return self.failure or (
            "completed" if len(self.results) == len(self.p["jobs"]) else "pending_busy"
        )

    def finalize(self, status: str) -> None:
        """All children have stopped; freeze the return manifest and publish the terminal event last."""
        snap = self.snapshot(status)
        for filename in ("heartbeat.json", "pipeline.json"):
            write(self.events / filename, snap)
        write(self.events / "budget.json", dict(status=status, **self.budget.snapshot()))
        files = {}
        for directory in ("events", "logs", "training", "artifacts", "progress"):
            for path in sorted((self.root / directory).rglob("*")):
                if path.is_file() and not path.name.endswith((".lock", ".tmp")):
                    rel = path.relative_to(self.root).as_posix()
                    files[rel] = sha(inside(self.root, rel))
        for rel in ("plan.json", "payload-manifest.json", "provenance.json"):
            if not (self.root / rel).exists():
                continue
            files[rel] = sha(self.root / rel)
        manifest = self.events / "return-manifest.json"
        write(manifest, dict(status=status, files=files, utc=time.time()))
        write(self.events / "event.json", dict(snap, return_manifest_sha256=sha(manifest)))


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", type=Path)
    mode.add_argument("--job", type=Path)
    a = parser.parse_args()
    if a.job is not None:
        return observe_main(a.job)
    controller = Controller(read(a.plan))
    for d in ("events", "logs", "training", "artifacts", "progress"):
        (controller.root / d).mkdir(exist_ok=True)
    with (controller.events / "controller.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (controller.events / "pipeline.json").exists():
            raise FileExistsError("controller cannot overwrite an earlier attempt")
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: controller.fail("aborted", "controller signal received"))
        status = "requires_review"
        try:
            write(controller.events / "heartbeat.json", controller.snapshot("pending_running"))
            status = controller.execute()
        except ResourceLimit as exc:
            controller.fail("aborted", str(exc))
            status = "aborted"
        except BaseException:
            controller.fail("requires_review", traceback.format_exc())
        try:
            controller.finalize(status)
        except BaseException:
            controller.fail("requires_review", "return manifest failed: " + traceback.format_exc())
            write(controller.events / "event.json", controller.snapshot("requires_review"))


if __name__ == "__main__":
    main()
