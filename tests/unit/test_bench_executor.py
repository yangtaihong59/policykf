"""Bench executor options: default torch_cpu identity unchanged; polynav rejects out-of-scope runs without fallback; GPU parity via -m polynav."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from policykf.bench import model_adapter
from policykf.bench.pools import MissingManifestError
from policykf.bench.rollout import load_experiment, plan


def _plan_or_skip(spec):
    try:
        return plan(spec)
    except MissingManifestError as exc:
        pytest.skip(str(exc))


def _spec(tmp_path, pools, arms, **resources):
    return dict(name="executor", models=["W16-L2-resln-push03-2026311101"], pools=pools, arms=arms,
                resources=dict(workers=2, shard_size=64, **resources),
                output=str(tmp_path / "out"), source_sha256="test-fixture")


def test_default_identity_has_no_executor(tmp_path):
    jobs = _plan_or_skip(_spec(tmp_path, ["B3"], ["c100_fb"]))
    assert jobs and all("executor" not in j["identity"] for j in jobs)
    pn = _plan_or_skip(_spec(tmp_path, ["B3"], ["c100_fb"], executor="polynav", device="cuda"))
    assert all(j["identity"]["executor"] == "polynav" for j in pn)
    strip = [{k: v for k, v in j["identity"].items() if k != "executor"} for j in pn]
    assert strip == [j["identity"] for j in jobs]


@pytest.mark.parametrize("pool,arm,match", [
    ("P0/P3", "c100_fb", "Pool kind 'e8'"), ("bias-step-50", "c100_fb", "bias_step"),
    ("B3", "lamcap", "action intervention"), ("B3", "ko_b", "action intervention"), ("B3", "static", "action intervention"),
])
def test_polynav_rejects_unsupported(tmp_path, pool, arm, match):
    try:
        with pytest.raises(ValueError, match=match):
            plan(_spec(tmp_path, [pool], [arm], executor="polynav", device="cuda"))
    except MissingManifestError as exc:
        pytest.skip(str(exc))


def test_executor_config_validation(tmp_path):
    base = dict(schema_version=1, name="cfg", models=["W16-L2-resln-push03-2026311101"],
                pools=["B3"], arms=["c100_fb"], output_root=str(tmp_path / "o"))
    path = tmp_path / "spec.yaml"
    for resources, match in ((dict(device="cuda"), "device must match executor"),
                             (dict(executor="polynav"), "device must match executor"),
                             (dict(executor="numba", device="cpu"), "Unknown executor")):
        path.write_text(yaml.safe_dump(dict(base, resources=resources)))
        with pytest.raises(ValueError, match=match):
            load_experiment(path)
    path.write_text(yaml.safe_dump(dict(base, resources=dict(executor="polynav", device="cuda"))))
    assert load_experiment(path)["resources"]["executor"] == "polynav"
    with pytest.raises(ValueError, match="learned baselines"):
        model_adapter.check_executor("polynav", kind="kalmannet")


@pytest.mark.polynav
@pytest.mark.cuda
def test_polynav_executor_matches_torch():
    """Same shard: polynav and torch_cpu _metrics agree within reference self-perturbation scale; discrete quantities are identical."""
    pytest.importorskip("torch")
    pytest.importorskip("polynav")
    from policykf.bench.pools import get_model, get_pool
    from policykf.bench.rollout import load_batch

    net = model_adapter.load_checkpoint(get_model("W16-L2-resln-push03-2026311101"))
    batch = load_batch(get_pool("B3"), 0, 64)
    a = model_adapter.run(net, batch, "c100_fb")
    b = model_adapter.run(net, batch, "c100_fb", executor="polynav")
    assert a.keys() == b.keys()
    for key in ("finite", "trigger_steps", "channel_hits"):
        np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_allclose(b["err2_pos"], a["err2_pos"], rtol=1e-4, atol=1e-4)


def test_stats_and_eval_share_job_identity(tmp_path, monkeypatch):
    """stats (aggregate) and eval share prepared_jobs: polynav identity includes commit hash; default identity does not."""
    pytest.importorskip("polynav")
    from policykf.bench.rollout import prepared_jobs

    monkeypatch.setenv("POLYNAV_COMMIT", "test-commit")
    jobs, _, extra = prepared_jobs(_spec(tmp_path, ["B3"], ["c100_fb"]))
    assert not extra and all("polynav_commit" not in j["identity"] for j in jobs)
    jobs, code, extra = prepared_jobs(
        _spec(tmp_path, ["B3"], ["c100_fb"], executor="polynav", device="cuda"))
    assert extra["executor_record"]["executor"] == "polynav"
    assert all(j["identity"]["polynav_commit"] == extra["executor_record"]["polynav_commit"]
               for j in jobs)
    assert any("pn_step" in k for k in code["sources"])


@pytest.mark.polynav
@pytest.mark.cuda
def test_polynav_parallel_eval_matches_in_process(tmp_path):
    """Shards written by GPU parallel workers match in-process work() byte-for-byte; at least two workers execute."""
    pytest.importorskip("torch")
    pytest.importorskip("polynav")
    from policykf.bench.rollout import evaluate, prepared_jobs, work

    spec = _spec(tmp_path, ["B3", "B8"], ["c100_fb"], executor="polynav", device="cuda",
                 consistency=True)
    spec["shard_starts"] = {"B3": [0, 64], "B8": [0]}
    records = evaluate(spec)
    assert len(records) == 3 and len({r["pid"] for r in records}) >= 2
    jobs, _, _ = prepared_jobs(spec)
    for job in jobs:
        name = f"{job['identity']['cell']}-{Path(job['path']).name}"
        again = work(dict(job, path=str(tmp_path / "serial" / name)))
        with np.load(job["path"]) as a, np.load(again["path"]) as b:
            for key in a.files:
                assert a[key].tobytes() == b[key].tobytes(), key
