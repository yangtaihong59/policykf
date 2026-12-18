"""Remote execution plans and shared event/path contracts: read-only loading, atomic events, and per-file SHA-256."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from pathlib import Path
from typing import Any

TERMINAL = frozenset({"completed", "failed", "aborted", "requires_review", "pending_busy"})
STATUSES = TERMINAL | {"pending_running"}
DENIED_COMPONENTS = frozenset({"private", "test64", "confirm", "oof-b"})


def read(path: Path) -> dict:
    """Read an atomic JSON file; return {} if missing, raise immediately if corrupted."""
    return json.loads(path.read_text()) if path.exists() else {}


def write(path: Path, value: dict) -> None:
    """Atomic replace in the same directory using per-thread temp filenames."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path: Path) -> str:
    """Streaming SHA-256 so full checkpoints are never buffered in RAM."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def name(value: str) -> str:
    """Restrict task names, card IDs, and tmux sockets to simple auditable identifiers."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
        raise ValueError(f"invalid identifier: {value!r}")
    return value


def relative(value: str) -> Path:
    """Reject path traversal, control characters, and sealed evaluation directories."""
    p = Path(value)
    if (
        not value
        or p.is_absolute()
        or ".." in p.parts
        or "\\" in value
        or any(ord(c) < 32 for c in value)
        or any(x.lower() in DENIED_COMPONENTS for x in p.parts)
    ):
        raise ValueError(f"invalid relative path: {value!r}")
    return p


def inside(root: Path, value: str) -> Path:
    """Reject symlinks along the path so packaging/pulling cannot escape root."""
    path = root
    for part in relative(value).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"symlink not allowed: {path}")
    return path


def identity(pid: int) -> str | None:
    """Linux PID + starttime token, rejecting PID reuse and zombie processes."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19] if fields[0] != "Z" else None
    except (FileNotFoundError, ProcessLookupError):
        return None


def checked_files(root: Path, files: dict[str, Any]) -> None:
    """Verify every file in a return manifest by SHA-256, failing on any existing mismatch."""
    for rel, digest in files.items():
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid SHA256: {rel}")
        if sha(inside(root, rel)) != digest:
            raise ValueError(f"SHA256 mismatch: {rel}")


DEFAULT_INCLUDE = ["src/policykf", "configs"]


def load(path: Path) -> dict:
    """Read-only plan parser; --dry-run calls this without creating directories or contacting remotes."""
    import yaml

    from policykf.paths import configs_dir, resource_path

    def local(value: str) -> str:
        p = resource_path(value)
        if any(x.lower() in DENIED_COMPONENTS for x in p.parts):
            raise ValueError("plan path enters a sealed/private directory")
        return str(p if p.is_absolute() else (path.parent / p).absolute())

    p = yaml.safe_load(path.read_text())
    if not isinstance(p, dict):
        raise ValueError("plan must be a mapping")
    p = dict(p)
    p["run_id"] = name(p["run_id"])
    host_file = Path(local(p.get("hosts_file", str(configs_dir() / "hosts.example.yaml"))))
    hosts = yaml.safe_load(host_file.read_text())["hosts"]
    host_name = p.get("host", "local")
    host = dict(hosts[host_name])
    # Overrides are limited to local paths/Python; real remote host connections must edit hosts.yaml.
    overrides = p.get("local_host", {})
    if overrides and host_name != "local":
        raise ValueError("local_host overrides require host=local")
    if set(overrides) - {"root", "python", "lock_root"}:
        raise ValueError("unknown local_host path")
    host.update(overrides)
    host["name"] = host_name
    for key in ("root", "lock_root"):
        if not Path(host[key]).is_absolute():
            raise ValueError(f"host {key} must be absolute")
    if host_name == "local":
        for key in ("root", "lock_root", "python"):
            host[key] = local(host[key])
    p["connection"] = host
    if "gpu_min_free_mib" in p:
        value = p["gpu_min_free_mib"]
        if host_name != "local" or type(value) is not int or value < 4096:
            raise ValueError("gpu_min_free_mib requires host=local and integer >= 4096")
    if "gpu_allow_external_compute" in p:
        if (
            host_name != "local"
            or type(p["gpu_allow_external_compute"]) is not bool
            or "gpu_min_free_mib" not in p
        ):
            raise ValueError("gpu_allow_external_compute requires local explicit free-memory gate")
    p["remote_dir"] = str(Path(host["root"]) / "policykf-remote" / p["run_id"])
    p["local_dir"] = local(p["local_dir"])
    p["socket"] = name(p.get("socket", "policykf-" + p["run_id"]))
    if p["socket"] == "default":
        raise ValueError("default tmux socket is forbidden")
    source = dict(p["source"])
    source["root"] = local(source["root"])
    if ("commit" in source) == bool(source.get("frozen", False)):
        raise ValueError("source needs exactly one of commit or frozen=true")
    source["include"] = source.get("include", DEFAULT_INCLUDE)
    if not source["include"]:
        raise ValueError("source.include cannot be empty")
    for item in source["include"]:
        relative(item)
    p["source"] = source
    if "resource_config" in p:
        relative(
            p["resource_config"]
        )  # Explicit path map inside this frozen source; never uses a remote default file.
    _validate_jobs(p)
    clients = p.get("jobs_per_card", 1)
    if type(clients) is not int or not 1 <= clients <= 3:
        raise ValueError("jobs_per_card must be an integer in1..3")
    if clients > 1 and (
        host_name != "local"
        or "gpu_min_free_mib" not in p
        or any(
            j["kind"] != "command"
            or type(j.get("gpu_memory_mib")) is not int
            or j["gpu_memory_mib"] <= 0
            for j in p["jobs"]
        )
    ):
        raise ValueError(
            "parallel card clients require local free-memory gate and command gpu_memory_mib"
        )
    for key, default in [
        ("gpu_hours", 20),
        ("disk_limit_bytes", 30 * 1024**3),
        ("min_free_bytes", 1024**3),
        ("poll_seconds", 2),
        ("watch_seconds", 30),
        ("startup_grace_seconds", 60),
        ("stall_seconds", 1800),
        ("stop_grace_seconds", 20),
    ]:
        value = p.setdefault(key, default)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid {key}")
    if p["stall_seconds"] > 1800:
        raise ValueError("stall_seconds cannot exceed 1800")
    p.setdefault("prior_gpu_seconds", 0)
    if not math.isfinite(p["prior_gpu_seconds"]) or p["prior_gpu_seconds"] < 0:
        raise ValueError("invalid prior_gpu_seconds")
    # Only local fake jobs may inject PATH probe scripts; remotes never replace nvidia-smi.
    if p.get("controller_env") and host_name != "local":
        raise ValueError("controller_env is local test only")
    return p


def _validate_jobs(p: dict) -> None:
    cards = p["cards"]
    if (
        not isinstance(cards, list)
        or not cards
        or len(cards) > 32
        or len({str(c["index"]) for c in cards}) != len(cards)
        or len({c["uuid"] for c in cards}) != len(cards)
    ):
        raise ValueError("cards must have unique indices and UUIDs (1..32)")
    for card in cards:
        if not str(card["index"]).isdigit() or not re.fullmatch(r"GPU-[\w-]+", card["uuid"]):
            raise ValueError("invalid GPU index or UUID")
    jobs = p["jobs"]
    if not jobs or len({j["name"] for j in jobs}) != len(jobs):
        raise ValueError("jobs must have unique names")
    for job in jobs:
        name(job["name"])
        command = job["command"]
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(x, str) and "\x00" not in x for x in command)
        ):
            raise ValueError("command must be a nonempty argv list")
        job.setdefault("kind", "training")
        if job["kind"] not in {"training", "command"}:
            raise ValueError("kind must be training or command")
        if job["kind"] == "training":
            if job.get("completion", "fixed_updates") not in {"fixed_updates", "holdout_armse"}:
                raise ValueError("unknown training completion contract")
            if not isinstance(job.get("expected_updates"), int) or job["expected_updates"] <= 0:
                raise ValueError("training needs expected_updates")
            if not job.get("smoke_args"):
                raise ValueError("training needs smoke_args (numerical contract)")
            smoke = job["smoke_args"]
            if not isinstance(smoke, list) or not all(isinstance(x, str) for x in smoke):
                raise ValueError("smoke_args must be an argv list")
            if any(x.split("=")[0] in {"--dry-run-cpu", "--batch", "--T"} for x in smoke):
                raise ValueError("controller smoke requires GPU and the fixed B=64/T=400 contract")
            if command[1:3] != ["-m", "policykf.train"]:
                raise ValueError("training command must be {python} -m policykf.train ...")
            if not job.get("checkpoint") or not job.get("loss_files"):
                raise ValueError("training needs checkpoint and loss_files for archival")
        for item in job.get("loss_files", []):
            relative(item)
        for key in ("checkpoint", "summary", "progress"):
            if key in job:
                relative(job[key])


def expand(command: list[str], p: dict, out: Path) -> list[str]:
    """Expand only the four known placeholders without shell expansion."""
    substitutions = {
        "{python}": p["connection"]["python"],
        "{run}": p["remote_dir"],
        "{source}": str(Path(p["remote_dir"]) / "source"),
        "{out}": str(out),
    }
    result = []
    for arg in command:
        for token, value in substitutions.items():
            arg = arg.replace(token, value)
        result.append(arg)
    return result
