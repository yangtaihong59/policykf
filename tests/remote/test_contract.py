"""Contracts for leases, budgets, non-finite handling, source freezing, and return-transfer integrity."""

from __future__ import annotations

import fcntl
import json
import subprocess
import time
from pathlib import Path

import pytest

import policykf.remote.controller as lease
from policykf.remote import inside
from policykf.remote.controller import Budget, NonFinite, ResourceLimit, disk_gate, finite, scan_log
from policykf.remote.payload import build, source_files


def test_gpu_gate_threshold_and_compute_process(fake_plan, monkeypatch):
    p, _, fake_bin = fake_plan
    monkeypatch.setenv("PATH", p["controller_env"]["PATH"])
    root = Path(p["connection"]["lock_root"])
    held = lease.acquire(root, "0", "GPU-fake-0")
    assert held is not None and len(held.fds) == 3
    assert held.observation["memory_mib"] == 1024
    held.close()
    for state in [dict(memory=1025), dict(memory=0, busy=[0])]:
        (fake_bin / "gpu.json").write_text(json.dumps(state))
        start = time.monotonic()
        assert lease.acquire(root, "0", "GPU-fake-0") is None
        assert time.monotonic() - start < 2


def test_local_free_memory_gate_keeps_process_and_lease_guards(fake_plan, monkeypatch):
    p, path, fake_bin = fake_plan
    import yaml

    from policykf.remote import load
    raw = yaml.safe_load(path.read_text())
    raw["gpu_min_free_mib"] = 16384
    path.write_text(yaml.safe_dump(raw))
    assert load(path)["gpu_min_free_mib"] == 16384
    monkeypatch.setenv("PATH", p["controller_env"]["PATH"])
    root = Path(p["connection"]["lock_root"])
    for state, allowed in [(dict(memory=6796, free=25314), True),
                           (dict(memory=6796, free=16383), False),
                           (dict(memory=6796, free=25314, busy=[0]), False)]:
        (fake_bin / "gpu.json").write_text(json.dumps(state))
        held = lease.acquire(root, "0", "GPU-fake-0", min_free_mib=16384)
        assert (held is not None) == allowed
        if held is not None:
            assert held.observation["free_mib"] == 25314
            held.close()
    raw["host"] = "gpu-remote"
    raw.pop("local_host")
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="host=local"):
        load(path)


@pytest.mark.parametrize("minimum", [4096, 10240])
def test_authorized_local_external_memory_gate_preserves_lock_and_floor(fake_plan, monkeypatch,
                                                                      minimum):
    p, path, fake_bin = fake_plan
    import yaml

    from policykf.remote import load
    raw = yaml.safe_load(path.read_text())
    raw.update(gpu_min_free_mib=minimum, gpu_allow_external_compute=True)
    path.write_text(yaml.safe_dump(raw))
    assert load(path)["gpu_allow_external_compute"]
    monkeypatch.setenv("PATH", p["controller_env"]["PATH"])
    root = Path(p["connection"]["lock_root"])
    for free, allowed in [(minimum - 1, False), (minimum, True), (minimum + 5000, True)]:
        (fake_bin / "gpu.json").write_text(json.dumps(dict(memory=17000, free=free, busy=[0])))
        held = lease.acquire(root, "0", "GPU-fake-0", min_free_mib=minimum,
                             allow_external_compute=True)
        assert (held is not None) == allowed
        if held:
            try:
                assert lease.acquire(root, "0", "GPU-fake-0", min_free_mib=minimum,
                                     allow_external_compute=True) is None
            finally:
                held.close()
        assert lease.acquire(root, "0", "GPU-fake-0", min_free_mib=minimum) is None
    raw["gpu_min_free_mib"] = 4095
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="4096"):
        load(path)


@pytest.mark.parametrize("filename", ["polynav-window.lock", "gpu-exclusive.lock", "gpu0.lock"])
def test_each_lock_layer_busy_without_probe(tmp_path, filename, monkeypatch):
    def forbidden(*_):
        raise AssertionError("busy flock must not probe GPU")

    monkeypatch.setattr(lease, "probe", forbidden)
    with (tmp_path / filename).open("a+b") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        assert lease.acquire(tmp_path, "0", "GPU-fake-0") is None
        assert time.monotonic() - start < 0.5


def test_probe_failure_releases_all_locks(tmp_path, monkeypatch):
    def broken(*_):
        raise RuntimeError("GPU disappeared")

    monkeypatch.setattr(lease, "probe", broken)
    with pytest.raises(RuntimeError, match="disappeared"):
        lease.acquire(tmp_path, "0", "GPU-fake-0")
    for f in tmp_path.iterdir():
        with f.open("a+b") as h:
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_gpu_budget_sums_held_cards(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    budget = Budget(1, prior_seconds=100)
    budget.start("0")
    clock[0] += 10
    budget.start("1")
    clock[0] += 20
    assert budget.used() == 150
    budget.finish("0")
    clock[0] += 3500
    with pytest.raises(ResourceLimit, match="GPU-hour"):
        budget.check()


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), "-Infinity", {"loss": [float("nan")]}]
)
def test_nonfinite(value):
    with pytest.raises(NonFinite):
        finite(value)


def test_all_appended_log_bytes_are_checked(tmp_path):
    log = tmp_path / "log"
    log.write_text("normal progress\n")
    offset, fragment = scan_log(log, 0, "", lambda: None)
    with log.open("a") as stream:
        stream.write("loss=NaN\n" + "x" * 200000)
    with pytest.raises(NonFinite):
        scan_log(log, offset, fragment, lambda: None)


def test_disk_gate(tmp_path):
    (tmp_path / "artifact").write_bytes(b"x" * 100)
    with pytest.raises(ResourceLimit, match="disk cap"):
        disk_gate(tmp_path, 50, 1)


def test_frozen_payload_excludes_unreadable_denied_paths(fake_plan):
    p, _, _ = fake_plan
    source = Path(p["source"]["root"])
    for name in ["private", "test64", "confirm", "outputs"]:
        folder = source / name
        folder.mkdir()
        (folder / "deny.py").symlink_to("/does-not-exist")
    manifest = build(p)
    assert "source/toy.py" in manifest["files"]
    assert all("deny.py" not in x for x in manifest["files"])
    assert manifest["source_commit"] is None and manifest["source_mode"] == "frozen"
    with pytest.raises(FileExistsError):
        build(p)


@pytest.mark.parametrize("rel", ["../escape", "/etc/passwd", "x\nfile", "a/../../x"])
def test_relative_paths_fail_closed(tmp_path, rel):
    with pytest.raises(ValueError):
        inside(tmp_path, rel)


def test_symlink_chain_rejected(tmp_path):
    (tmp_path / "escape").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        inside(tmp_path, "escape/file")


def git(root, *args):
    return (
        subprocess.check_output(
            [
                "git",
                "-C",
                str(root),
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                *args,
            ]
        )
        .decode()
        .strip()
    )


def test_git_payload_reads_commit_not_dirty_tree(tmp_path):
    git(tmp_path, "init", "-q")
    file = tmp_path / "model.py"
    file.write_text("version=1\n")
    git(tmp_path, "add", "model.py")
    git(tmp_path, "commit", "-qm", "fixture")
    commit = git(tmp_path, "rev-parse", "HEAD")
    file.write_text("version=2\n")
    files = dict(source_files(dict(root=str(tmp_path), commit=commit, include=["model.py"])))
    assert files == {"model.py": b"version=1\n"}
    with pytest.raises(ValueError, match="matched no source"):
        list(source_files(dict(root=str(tmp_path), commit=commit, include=["missing.py"])))


def test_git_submodule_uses_bound_gitlink(tmp_path):
    git(tmp_path, "init", "-q")
    sub = tmp_path / "vendored"
    sub.mkdir()
    git(sub, "init", "-q")
    (sub / "src").mkdir()
    (sub / "src/kernel.py").write_text("bound=1\n")
    git(sub, "add", ".")
    git(sub, "commit", "-qm", "fixture1")
    bound = git(sub, "rev-parse", "HEAD")
    (sub / "src/kernel.py").write_text("bound=2\n")
    git(sub, "add", ".")
    git(sub, "commit", "-qm", "fixture2")
    git(tmp_path, "update-index", "--add", "--cacheinfo", f"160000,{bound},vendored")
    git(tmp_path, "commit", "-qm", "parent fixture")
    files = dict(source_files(dict(root=str(tmp_path), commit="HEAD", include=["vendored/src"])))
    assert files == {"vendored/src/kernel.py": b"bound=1\n"}


@pytest.mark.parametrize("folder", ["test64", "confirm", "oof-b", "private"])
def test_source_root_denied_before_read(tmp_path, folder):
    with pytest.raises(ValueError, match="source root"):
        list(source_files(dict(root=str(tmp_path / folder), frozen=True, include=["."])))
