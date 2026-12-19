"""Execution boundary contracts: action intervention, real spawn, completed-shard recovery, and zero writes on dry-run."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from policykf_bench import model_adapter
from policykf_bench.arms import ARMS, get_arm, intervene
from policykf_bench.pools import get_pool
from policykf_bench.rollout import (
    available_memory_bytes,
    calculate_shard,
    code_record,
    completed,
    evaluate,
    load_batch,
    load_experiment,
    plan,
    work,
)
from tests import _assets as P


@dataclass(frozen=True)
class Action:
    """Arm tests depend only on action fields rather than binding to the current network class, so they stay valid after P4."""

    log_lam: torch.Tensor
    log_alpha: torch.Tensor
    db_tilde: torch.Tensor
    log_s: torch.Tensor
    log_gamma: torch.Tensor


def test_actions_and_feedback_contract():
    x = torch.tensor([[0.4, -0.2]], dtype=torch.float32)
    out = Action(log_lam=x, log_alpha=x, db_tilde=x, log_s=x, log_gamma=x)
    for name, field in (
        ("ko_lam", "log_lam"),
        ("ko_alpha", "log_alpha"),
        ("ko_b", "db_tilde"),
        ("ko_s", "log_s"),
    ):
        actual = intervene(out, None, get_arm(name), [], -10, 1)
        assert torch.equal(getattr(actual, field), torch.zeros_like(x))
        assert actual.log_gamma is x
    capped = intervene(out, None, get_arm("lamcap"), [], -10, 1)
    assert torch.equal(capped.log_lam, torch.tensor([[0.0, -0.2]]))
    assert ARMS["plain"].influence_cap is None
    assert all(arm.influence_cap == 100 for name, arm in ARMS.items() if name != "plain")
    assert not ARMS["static"].call_network and ARMS["gate_policy"].call_network
    with pytest.raises(KeyError):
        get_arm("typo")


def test_model_source_audit_uses_adapter(monkeypatch):
    # Simulate P4 moving legacy model files: execution layer must not hardcode legacy file lists outside the adapter.
    monkeypatch.setattr(model_adapter, "implementation_sources", lambda: [])
    sources = code_record()["sources"]
    assert "filter.py" not in sources and "net.py" not in sources
    assert "policykf_bench/model_adapter.py" in sources


def test_available_memory_counts_reclaimable_cache_and_cgroup(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemFree: 1 kB\nMemAvailable: 67108864 kB\n")
    assert available_memory_bytes(meminfo, tmp_path) == 64 * 1024**3
    (tmp_path / "memory.max").write_text(str(32 * 1024**3))
    (tmp_path / "memory.current").write_text(str(8 * 1024**3))
    assert available_memory_bytes(meminfo, tmp_path) == 24 * 1024**3
    (tmp_path / "memory.high").write_text(str(10 * 1024**3))
    assert available_memory_bytes(meminfo, tmp_path) == 2 * 1024**3
    (tmp_path / "memory.current").write_text(str(11 * 1024**3))
    assert available_memory_bytes(meminfo, tmp_path) == 0


def _spec(tmp_path, name="pilot"):
    return dict(
        name=name,
        models=["W16-L2-resln-push03-2026311101"],
        pools=["OOFA-O1b_t_nu15_proc_t3_T200"],
        arms=["c100_fb", "ko_b"],
        resources=dict(workers=2, shard_size=64, retain_steps=True),
        shard_starts={"OOFA-O1b_t_nu15_proc_t3_T200": [192]},
        output=str(tmp_path / name),
        source_sha256="test-fixture",
    )


def test_spawn_serial_resume_and_corruption(tmp_path):
    P.checkpoint("W16-L2-resln-push03-2026311101")
    P.pool_files(
        "OOFA-O1b_t_nu15_proc_t3_T200",
        "run python -m policykf_bench pools --kind oofa to generate data pools",
    )
    spec = _spec(tmp_path)
    records = evaluate(spec)
    assert len({r["pid"] for r in records}) == 2
    assert all(r["pid"] != os.getpid() for r in records)
    code = code_record()
    jobs = [
        dict(j, code_sha256=code["source_sha256"], code_commit=code["commit"]) for j in plan(spec)
    ]
    first = jobs[0]
    serial = dict(first, path=str(tmp_path / "serial.npz"))
    # The same scientific plan can execute in memory without creating the output directory, matching formal shard output byte-for-byte.
    memory_job = dict(first, path=str(tmp_path / "never-created" / "memory.npz"))
    memory, _ = calculate_shard(memory_job)
    assert not (tmp_path / "never-created").exists()
    reference = work(dict(serial, compress=False))
    with np.load(reference["path"]) as a, np.load(first["path"]) as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            assert a[key].dtype == b[key].dtype and a[key].tobytes() == b[key].tobytes()
            assert a[key].tobytes() == memory[key].tobytes()
    before = {r["path"]: Path(r["path"]).stat().st_mtime_ns for r in records}
    resumed = evaluate(spec)
    assert all(r["reused"] for r in resumed)
    assert before == {r["path"]: Path(r["path"]).stat().st_mtime_ns for r in resumed}
    ko = next(r for r in records if r["identity"]["arm"] == "ko_b")
    with np.load(ko["path"]) as a:
        assert not np.count_nonzero(a["b"])
        assert a["guard_trigger"].any()
    Path(first["path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupted"):
        completed(first)


def test_dry_run_and_config_validation(tmp_path, capsys):
    import yaml

    from policykf_bench.__main__ import main

    config = tmp_path / "spec.yaml"
    config.write_text(
        yaml.safe_dump(
            dict(
                schema_version=1,
                name="dry",
                models=["W16-L2-resln-push03-2026311101"],
                pools=["B3"],
                arms=["c100_fb"],
                resources=dict(workers=2),
                output_root=str(tmp_path / "outputs"),
            )
        )
    )
    P.pool_record("B3")
    for cmd in ("eval", "stats", "report"):
        assert main([cmd, "--exp", str(config), "--dry-run"]) == 0
        assert json.loads(capsys.readouterr().out)["shards"] == 16
        assert not (tmp_path / "outputs").exists()
    config.write_text(config.read_text() + "unknown: true\n")
    with pytest.raises(ValueError, match="Unknown experiment keys"):
        load_experiment(config)


def test_e8_pool_and_bias_pairing():
    for name in ("P0/P3", "P0/P1b", "bias-step-50"):
        P.pool_files(name, "run: python -m policykf_bench pools --kind perturb")
    p = get_pool("P0/P3")
    a = load_batch(p, 0, 64)
    b = load_batch(p, 0, 64, unperturbed=True)
    assert a["z"].tobytes() == b["z"].tobytes()
    assert a["p_scale"] == 0.01 and a["shift"].shape == (64, 2)
    c = load_batch(get_pool("P0/P1b"), 0, 64)
    assert c["truth"][:, :99].tobytes() == b["truth"][:, :99].tobytes()
    assert c["truth"][:, 99:].tobytes() != b["truth"][:, 99:].tobytes()
    bias = load_batch(get_pool("bias-step-50"), 0, 64)
    assert bias["truth"].tobytes() == b["truth"].tobytes()
    assert bias["z"][:, :99].tobytes() == b["z"][:, :99].tobytes()
