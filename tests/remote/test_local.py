"""Local end-to-end test with real isolated tmux + rsync, without launching model training."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from policykf.remote import checked_files, read
from policykf.remote.__main__ import main
from policykf.remote.watch import launch, pull, status, watch


def test_local_end_to_end_and_sha_conflict(fake_plan):
    p, _, _ = fake_plan
    # Queue two jobs on 1 GPU to verify only one command runs per card at a time.
    p["jobs"] += [dict(p["jobs"][0], name="fake1")]
    launch(p)
    result = watch(p)
    assert result["status"] == "completed", result
    local = Path(p["local_dir"])
    manifest = read(local / "events/return-manifest.json")
    assert result["returned"]["files"] == len(manifest["files"])
    checked_files(local / "returned", manifest["files"])
    state = read(local / "TASK_STATE.json")
    assert state["complete"] and set(state["current_watch"]) == {
        "heartbeat",
        "event",
        "anomaly_event",
    }
    first = read(local / "returned/training/fake0/result.json")
    second = read(local / "returned/training/fake1/result.json")
    assert first["end"] <= second["start"]
    assert (local / "events/remote-heartbeat.json").is_file()
    (local / "returned/training/fake0/result.json").write_text("corrupt")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        pull(p)
    assert (local / "returned/training/fake0/result.json").read_text() == "corrupt"


def test_two_card_queue(fake_plan):
    p, _, _ = fake_plan
    p["cards"].append(dict(index=1, uuid="GPU-fake-1"))
    p["jobs"] = [dict(p["jobs"][0], name=f"fake{i}") for i in range(4)]
    launch(p)
    result = watch(p)
    assert result["status"] == "completed", result
    results = result["snapshot"]["pipeline"]["results"]
    assert len(results) == 4 and {v["card"]["index"] for v in results.values()} == {0, 1}
    for card in (0, 1):
        intervals = []
        for label, value in results.items():
            if value["card"]["index"] == card:
                intervals.append(
                    read(Path(p["local_dir"]) / f"returned/training/{label}/result.json")
                )
        intervals.sort(key=lambda x: x["start"])
        assert all(a["end"] <= b["start"] for a, b in zip(intervals, intervals[1:], strict=False))


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("busy", "pending_busy"),
        ("budget", "aborted"),
        ("nan", "requires_review"),
        ("stall", "requires_review"),
        ("disk", "aborted"),
        ("exit", "requires_review"),
    ],
)
def test_controller_terminal_paths(fake_plan, mode, expected):
    p, _, fake_bin = fake_plan
    if mode == "busy":
        (fake_bin / "gpu.json").write_text(json.dumps(dict(busy=[0])))
    if mode == "budget":
        p["gpu_hours"] = 0.0005
        p["jobs"][0]["command"] = ["{python}", "-u", "-c", "import time; time.sleep(10)"]
    if mode == "nan":
        p["jobs"][0]["command"] = ["{python}", "-u", "-c", "print('loss=NaN')"]
    if mode == "stall":
        p["stall_seconds"] = 0.2
        p["jobs"][0]["command"] = ["{python}", "-u", "-c", "import time; time.sleep(10)"]
    if mode == "disk":
        p["disk_limit_bytes"] = 1
    if mode == "exit":
        p["jobs"][0]["command"] = ["{python}", "-c", "raise RuntimeError('fake failure')"]
    launch(p)
    event = watch(p)
    assert event["status"] == expected, event
    assert event["returned"]["sha_verified"]
    assert status(p)["controller_alive"] is False


@pytest.mark.parametrize("command", ["launch", "watch", "pull", "status"])
def test_dry_run_zero_writes(fake_plan, command, monkeypatch):
    p, path, _ = fake_plan

    def no_process(*args, **kwargs):
        raise AssertionError("dry run must not launch any command")

    monkeypatch.setattr(subprocess, "run", no_process)
    assert main([command, "--plan", str(path), "--dry-run"]) == 0
    assert not Path(p["local_dir"]).exists()
    assert not Path(p["remote_dir"]).exists()


@pytest.mark.parametrize("command", ["launch", "watch", "pull", "status"])
def test_module_cli_matches_top_level(fake_plan, command):
    p, path, _ = fake_plan
    results = []
    for entry in (["-m", "policykf.remote"], ["-m", "policykf", "remote"]):
        result = subprocess.run(
            [sys.executable, *entry, command, "--plan", str(path), "--dry-run"],
            cwd=Path(__file__).resolve().parents[2],
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            check=True,
            capture_output=True,
            text=True,
        )
        results.append(json.loads(result.stdout))
    assert results[0] == results[1]
    assert results[0]["command"] == command and results[0]["writes"] is False
    assert not Path(p["local_dir"]).exists()
    assert not Path(p["remote_dir"]).exists()


def test_terminal_manifest_tampering(fake_plan):
    p, _, _ = fake_plan
    launch(p)
    assert watch(p)["status"] == "completed"
    manifest = Path(p["remote_dir"]) / "events/return-manifest.json"
    manifest.write_text(manifest.read_text() + " ")
    with pytest.raises(ValueError, match="manifest SHA256"):
        pull(p)


def test_watch_three_connection_failures(fake_plan, monkeypatch):
    p, _, _ = fake_plan
    import policykf.remote.watch as module

    calls = []

    def failed(_):
        calls.append(1)
        raise ConnectionError("fake SSH unavailable")

    monkeypatch.setattr(module, "status", failed)
    event = module.watch(p)
    assert event["status"] == "failed" and len(calls) == 3
    assert "remote state unknown" in event["reason"]


def test_watch_missing_controller(fake_plan, monkeypatch):
    p, _, _ = fake_plan
    import policykf.remote.watch as module

    monkeypatch.setattr(
        module,
        "status",
        lambda _: dict(
            heartbeat={},
            event={},
            pipeline={},
            budget={},
            disk={},
            anomaly={},
            controller_alive=False,
            observed_at=time.time(),
        ),
    )
    event = module.watch(p)
    assert event["status"] == "failed" and "two checks" in event["reason"]


def test_watch_transfer_corruption_requires_review(fake_plan):
    p, _, _ = fake_plan
    launch(p)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if status(p)["event"].get("status") == "completed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("fake controller did not finish")
    (Path(p["remote_dir"]) / "training/fake0/result.json").write_text("corrupt after manifest")
    event = watch(p)
    assert event["status"] == "requires_review" and event["remote_status"] == "completed"
    assert not (Path(p["local_dir"]) / "events/returned.json").exists()


def test_budget_stops_own_descendants(fake_plan):
    p, _, _ = fake_plan
    p["gpu_hours"] = 0.0005
    script = """import json,os,pathlib,subprocess,sys,time
p=pathlib.Path(os.environ['POLICYKF_OUTPUT_DIR']);p.mkdir(parents=True)
c=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
(p/'child.json').write_text(json.dumps(dict(pid=c.pid)))
time.sleep(30)
"""
    p["jobs"][0]["command"] = ["{python}", "-u", "-c", script]
    launch(p)
    event = watch(p)
    assert event["status"] == "aborted"
    from policykf.remote import identity

    pid = read(Path(p["local_dir"]) / "returned/training/fake0/child.json")["pid"]
    assert identity(pid) is None


def test_source_mutation_requires_review(fake_plan):
    p, _, _ = fake_plan
    p["jobs"][0]["command"] = [
        "{python}",
        "-c",
        "from pathlib import Path;Path('toy.py').write_text('mutated')",
    ]
    launch(p)
    event = watch(p)
    assert event["status"] == "requires_review"
    assert "SHA256 mismatch" in event["snapshot"]["anomaly"]["reason"]
