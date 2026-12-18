"""SSH transport, remote launch, status watcher, and SHA-verified artifact pull."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import time
import traceback
from pathlib import Path

from . import STATUSES, TERMINAL, checked_files, inside, payload, read, write
from . import payload as bootstrap


class Transport:
    """Shared command/transfer boundary for local and SSH hosts; never reads password contents."""

    def __init__(self, host: dict):
        self.host = host
        self.local = host["name"] == "local"

    def ssh(self) -> list[str]:
        h = self.host
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", h["target"]):
            raise ValueError("invalid SSH target")
        args = [
            "ssh",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=2",
            "-o",
            "StrictHostKeyChecking=yes",
        ]
        if "port" in h:
            args += ["-p", str(h["port"])]
        if "known_hosts" in h:
            args += ["-o", "UserKnownHostsFile=" + h["known_hosts"]]
        if "password_file" in h:
            args = ["sshpass", "-f", h["password_file"], *args]
        else:
            args += ["-o", "BatchMode=yes"]
        return args

    def run(
        self, argv: list[str], *, input: str | None = None, timeout: float = 60
    ) -> subprocess.CompletedProcess:
        """Check exit code before returning; SSH errors and model failures are separated at higher layers."""
        command = argv if self.local else [*self.ssh(), self.host["target"], shlex.join(argv)]
        return subprocess.run(
            command, input=input, text=True, capture_output=True, check=True, timeout=timeout
        )

    def python(self, script: str, payload: dict, *, timeout: float = 60) -> dict:
        result = self.run(
            [self.host["python"], "-B", "-c", script], input=json.dumps(payload), timeout=timeout
        )
        return json.loads(result.stdout)

    def rsync(
        self, source: str, dest: str, *, pull: bool = False, files_from: Path | None = None
    ) -> None:
        """Never overwrite existing files or delete anything during deploy or pull."""
        args = ["rsync", "-rlt", "--ignore-existing", "--no-owner", "--no-group", "--protect-args"]
        if files_from:
            args += ["--files-from=" + str(files_from)]
        if not self.local:
            args += ["-e", shlex.join(self.ssh())]
            if pull:
                source = self.host["target"] + ":" + source
            else:
                dest = self.host["target"] + ":" + dest
        subprocess.run(
            [*args, "--", source, dest], check=True, capture_output=True, text=True, timeout=600
        )


def controller_environment(p: dict) -> dict[str, str]:
    """Point PYTHONPATH at the frozen payload without depending on remote workspace state."""
    r = Path(p["remote_dir"])
    paths = [r / "runtime", r / "source/src", r / "source"]
    env = dict(PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONDONTWRITEBYTECODE="1")
    env.update(p.get("controller_env", {}))
    return env


def launch(p: dict) -> dict:
    """Return immediately after starting tmux; watch verifies heartbeat and process identity."""
    local = Path(p["local_dir"])
    existed = local.exists()
    try:
        return _launch(p)
    except BaseException:
        # Duplicate launch attempts must not overwrite events of an existing run.
        if not existed and local.exists():
            event = dict(
                status="requires_review",
                reason="launch failed; inspect remote state",
                error=traceback.format_exc(),
                utc=time.time(),
            )
            write(local / "events/event.json", event)
            write(local / "events/anomaly.json", event)
        raise


def _launch(p: dict) -> dict:
    manifest = payload.build(p)
    local, remote = Path(p["local_dir"]), Path(p["remote_dir"])
    transport = Transport(p["connection"])
    transport.python(bootstrap.RESERVE, dict(root=str(remote)))
    transport.rsync(str(local / "payload.tar"), str(remote / "payload.tar"))
    verified = transport.python(bootstrap.EXTRACT, dict(root=str(remote), manifest=manifest))
    command = [
        "env",
        "-u",
        "TMUX",
        *[f"{k}={v}" for k, v in controller_environment(p).items()],
        p["connection"]["python"],
        "-B",
        "-m",
        "remote.controller",
        "--plan",
        str(remote / "plan.json"),
    ]
    # Escape the entire bash exec argv once via shlex.join; quote the redirection target as well.
    script = (
        "exec "
        + shlex.join(command)
        + " > "
        + shlex.quote(str(remote / "controller.log"))
        + " 2>&1"
    )
    shell = shlex.join(["env", "-u", "TMUX", "bash", "--noprofile", "--norc", "-c", script])
    transport.run(
        [
            "env",
            "-u",
            "TMUX",
            "tmux",
            "-L",
            p["socket"],
            "-f",
            "/dev/null",
            "new-session",
            "-d",
            "-s",
            "controller",
            "-c",
            str(remote),
            shell,
        ]
    )
    event = dict(
        status="pending_running",
        remote_dir=str(remote),
        socket=p["socket"],
        payload=manifest["archive_sha256"],
        deployment=verified,
        utc=time.time(),
    )
    write(local / "events/launch.json", event)
    write(
        local / "TASK_STATE.json",
        dict(
            status="pending_running",
            complete=False,
            current_watch={
                k: str(local / "events" / f"{v}.json")
                for k, v in [
                    ("heartbeat", "watch-heartbeat"),
                    ("event", "event"),
                    ("anomaly_event", "anomaly"),
                ]
            },
            remote_dir=str(remote),
        ),
    )
    return event


def pull(p: dict, snapshot: dict | None = None) -> dict:
    """Reject active runs without a frozen manifest, existing destination conflicts, or manifest SHA mismatches."""
    local = Path(p["local_dir"])
    transport = Transport(p["connection"])
    snapshot = snapshot or transport.python(bootstrap.SNAPSHOT, dict(root=p["remote_dir"]))
    event = snapshot["event"]
    if event.get("status") not in TERMINAL:
        raise RuntimeError("remote terminal event/return manifest is not ready")
    local.mkdir(parents=True, exist_ok=True)
    with (local / "pull.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = transport.python(bootstrap.MANIFEST, dict(root=p["remote_dir"]))["text"]
        if hashlib.sha256(raw.encode()).hexdigest() != event["return_manifest_sha256"]:
            raise ValueError("return manifest SHA256 mismatch")
        manifest = json.loads(raw)
        if manifest["status"] != event["status"]:
            raise ValueError("return manifest status mismatch")
        dest = local / "returned"
        dest.mkdir(exist_ok=True)
        # Reject symlinks and existing SHA mismatches on the destination before starting rsync.
        existing = {}
        for rel, digest in manifest["files"].items():
            path = inside(dest, rel)
            if path.exists():
                existing[rel] = digest
        checked_files(dest, existing)
        listing = local / "pull-files.txt"
        listing.write_text("\n".join(manifest["files"]) + "\n")
        transport.rsync(p["remote_dir"] + "/", str(dest) + "/", pull=True, files_from=listing)
        checked_files(dest, manifest["files"])
        write(local / "events/return-manifest.json", manifest)
        result = dict(
            status="completed",
            remote_status=event["status"],
            root=str(dest),
            files=len(manifest["files"]),
            manifest_sha256=event["return_manifest_sha256"],
            sha_verified=True,
            utc=time.time(),
        )
        write(local / "events/returned.json", result)
        return result


def status(p: dict) -> dict:
    """Read-only status snapshot; creates no files."""
    return Transport(p["connection"]).python(bootstrap.SNAPSHOT, dict(root=p["remote_dir"]))


def _state(local: Path, event: dict) -> None:
    path = local / "TASK_STATE.json"
    state = read(path)
    state.update(
        status=event["status"], complete=event["status"] == "completed", updated_utc=time.time()
    )
    state["current_watch"] = {
        k: str(local / "events" / f"{v}.json")
        for k, v in [
            ("heartbeat", "watch-heartbeat"),
            ("event", "event"),
            ("anomaly_event", "anomaly"),
        ]
    }
    write(path, state)


def watch(p: dict, *, once: bool = False) -> dict:
    """Stop local watching and alert after 3 consecutive SSH failures or 2 missing controller identity checks."""
    local = Path(p["local_dir"])
    local.mkdir(parents=True, exist_ok=True)
    with (local / "watch.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _loop(p, local, once)


def _loop(p: dict, local: Path, once: bool) -> dict:
    errors = dead = checks = 0
    launched = read(local / "events/launch.json").get("utc", time.time())
    while True:
        checks += 1
        try:
            snap = status(p)
            errors = 0
        except Exception:
            errors += 1
            event = dict(
                status="pending_running",
                reason="SSH/snapshot retry",
                errors=errors,
                error=traceback.format_exc(),
                utc=time.time(),
            )
            write(local / "events/watch-heartbeat.json", event)
            write(local / "events/anomaly.json", event)
            if errors >= 3:
                event.update(
                    status="failed", reason="three SSH/snapshot failures; remote state unknown"
                )
                return _terminal(local, event)
            if once:
                return event
            time.sleep(p["watch_seconds"])
            continue
        for key in ("heartbeat", "event", "pipeline", "budget", "disk", "anomaly"):
            value = snap[key]
            if value:
                if value.get("status") not in STATUSES:
                    return _terminal(
                        local,
                        dict(
                            status="requires_review",
                            reason="unknown remote status",
                            component=key,
                            utc=time.time(),
                        ),
                    )
                write(local / "events" / f"remote-{key}.json", value)
                if key == "anomaly":
                    write(local / "events/anomaly.json", value)
        hb = dict(status="pending_running", checks=checks, snapshot=snap, utc=time.time())
        write(local / "events/watch-heartbeat.json", hb)
        remote_event = snap["event"]
        if remote_event.get("status") in TERMINAL:
            # event.json is written after freezing the return manifest; separate pull failures from remote training failures.
            try:
                returned = pull(p, snap)
            except Exception:
                return _terminal(
                    local,
                    dict(
                        status="requires_review",
                        remote_status=remote_event["status"],
                        reason="return transfer/SHA failure; inspect remote state",
                        error=traceback.format_exc(),
                        utc=time.time(),
                    ),
                )
            return _terminal(
                local,
                dict(
                    status=remote_event["status"],
                    remote_status=remote_event["status"],
                    returned=returned,
                    snapshot=snap,
                    utc=time.time(),
                ),
            )
        missing = snap["controller_alive"] is False or (
            snap["controller_alive"] is None and time.time() - launched > p["startup_grace_seconds"]
        )
        dead = dead + 1 if missing else 0
        if dead >= 2:
            return _terminal(
                local,
                dict(
                    status="failed",
                    reason="controller identity missing for two checks",
                    remote_status="unknown",
                    snapshot=snap,
                    utc=time.time(),
                ),
            )
        _state(local, hb)
        if once:
            return hb
        time.sleep(p["watch_seconds"])


def _terminal(local: Path, event: dict) -> dict:
    if event["status"] != "completed":
        write(local / "events/anomaly.json", event)
    elif (local / "events/anomaly.json").exists():
        write(
            local / "events/anomaly.json", dict(status="completed", resolved=True, utc=time.time())
        )
    write(local / "events/event.json", event)
    _state(local, event)
    return event
