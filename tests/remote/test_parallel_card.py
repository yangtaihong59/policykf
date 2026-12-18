"""Contracts for same-card concurrency leases, memory admission, and abnormal termination; no real GPU required."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
import yaml

from policykf.remote import controller as ctl
from policykf.remote import load, read, write
from policykf.remote.watch import launch, watch


@pytest.mark.parametrize("clients", [False, 0, 4, 2.5])
def test_parallel_plan_rejects_invalid_client_counts(fake_plan, clients):
    _, path, _ = fake_plan
    raw = yaml.safe_load(path.read_text())
    raw["jobs_per_card"] = clients
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="jobs_per_card"):
        load(path)


def test_parallel_plan_requires_explicit_memory_contract(fake_plan):
    _, path, _ = fake_plan
    raw = yaml.safe_load(path.read_text())
    raw.update(jobs_per_card=3, gpu_min_free_mib=4096)
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="gpu_memory_mib"):
        load(path)
    raw["jobs"][0]["gpu_memory_mib"] = 1024
    path.write_text(yaml.safe_dump(raw))
    assert load(path)["jobs_per_card"] == 3


def test_three_native_clients_overlap_and_return_verified_files(fake_plan):
    p, _, _ = fake_plan
    p.update(jobs_per_card=3, gpu_min_free_mib=4096)
    template = dict(p["jobs"][0], gpu_memory_mib=1024)
    template["command"] = [x.replace("sleep(.07)", "sleep(.15)") for x in template["command"]]
    p["jobs"] = [dict(template, name=f"client{i}") for i in range(6)]
    launch(p)
    event = watch(p)
    assert event["status"] == "completed" and event["returned"]["sha_verified"]
    root = Path(p["local_dir"]) / "returned"
    intervals = [read(root / "training" / j["name"] / "result.json") for j in p["jobs"]]
    first = sorted(intervals, key=lambda r: r["start"])[:3]
    assert max(r["start"] for r in first) < min(r["end"] for r in first)
    used = read(root / "events/budget.json")["used_gpu_seconds"]
    assert used < sum(r["end"] - r["start"] for r in intervals)


def setup_controller(tmp_path, monkeypatch, jobs, free=20000):
    plan = dict(
        remote_dir=str(tmp_path),
        jobs=jobs,
        jobs_per_card=3,
        gpu_hours=1,
        prior_gpu_seconds=0,
        gpu_min_free_mib=4096,
        gpu_allow_external_compute=True,
        poll_seconds=0.005,
        connection=dict(lock_root=str(tmp_path)),
    )
    controller = ctl.Controller(plan)
    controller.events.mkdir()
    observation = dict(status="completed", free_mib=free)
    monkeypatch.setattr(
        ctl,
        "acquire",
        lambda *a, **kw: ctl.Lease(observation=observation, acquired_at=time.monotonic()),
    )
    monkeypatch.setattr(ctl, "probe", lambda *a, **kw: observation)
    monkeypatch.setattr(ctl, "environment", lambda *a: {})
    return controller


def test_three_clients_share_one_card_clock_and_finish_exact_queue(tmp_path, monkeypatch):
    jobs = [dict(name=f"job{i}", gpu_memory_mib=1000) for i in range(6)]
    c = setup_controller(tmp_path, monkeypatch, jobs)
    mu = threading.Lock()
    active = peak = 0

    def train(controller, job, card, env, fds):
        nonlocal active, peak
        with mu:
            active += 1
            peak = max(peak, active)
        assert controller.budget.snapshot()["active_cards"] == ["0"]
        write(controller.root / "progress" / (job["name"] + ".json"), dict(updates=1))
        time.sleep(0.04)
        with mu:
            active -= 1
        with controller.mu:
            controller.results[job["name"]] = dict(status="completed")

    monkeypatch.setattr(ctl, "train", train)
    ctl.parallel_lane(c, dict(index=0, uuid="GPU-fake"))
    assert peak == 3 and len(c.results) == 6 and not c.queue
    assert not c.errors and not c.budget.active


def test_capacity_selects_fitting_work_without_running_oversized_job(tmp_path, monkeypatch):
    jobs = [dict(name="large", gpu_memory_mib=10000), dict(name="small", gpu_memory_mib=1000)]
    c = setup_controller(tmp_path, monkeypatch, jobs, free=5000)
    ran = []
    monkeypatch.setattr(ctl, "train", lambda controller, job, *a: ran.append(job["name"]))
    ctl.parallel_lane(c, dict(index=0, uuid="GPU-fake"))
    assert ran == ["small"] and [j["name"] for j in c.queue] == ["large"]
    assert c.busy == ["0"] and not c.errors and not c.budget.active


def test_client_failure_stops_peers_and_preserves_unstarted_work(tmp_path, monkeypatch):
    jobs = [dict(name=f"job{i}", gpu_memory_mib=1000) for i in range(6)]
    c = setup_controller(tmp_path, monkeypatch, jobs)

    def train(controller, job, *args):
        if job["name"] == "job0":
            raise RuntimeError("synthetic child failure")
        assert controller.stop.wait(timeout=1)

    monkeypatch.setattr(ctl, "train", train)
    ctl.parallel_lane(c, dict(index=0, uuid="GPU-fake"))
    assert c.stop.is_set() and c.failure == "requires_review"
    assert len(c.queue) >= 3 and not c.budget.active


def test_first_update_does_not_release_future_peak_reservation(tmp_path, monkeypatch):
    jobs = [dict(name=f"job{i}", gpu_memory_mib=6000) for i in range(2)]
    c = setup_controller(tmp_path, monkeypatch, jobs, free=10000)
    intervals = {}

    def train(controller, job, *args):
        intervals[job["name"]] = [time.monotonic()]
        write(controller.root / "progress" / (job["name"] + ".json"), dict(updates=4))
        # Having updates at this point does not mean subsequent full holdout / graph memory pool has reached peak.
        time.sleep(0.04)
        intervals[job["name"]].append(time.monotonic())

    monkeypatch.setattr(ctl, "train", train)
    ctl.parallel_lane(c, dict(index=0, uuid="GPU-fake"))
    assert intervals["job1"][0] >= intervals["job0"][1]
    assert not c.errors and not c.budget.active and not c.queue
