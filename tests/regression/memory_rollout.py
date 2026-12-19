"""Compute, verify digests, and reduce each R2 cell inside a worker, returning only small stats and home-benchmark bootstrap inputs."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from policykf_bench.metrics import fixed_errors, position_metrics, recovery_metrics
from policykf_bench.rollout import calculate_shard
from policykf_bench.storage import array_digest, write_shard

from .digest_manifest import load_manifest, shard_key


def regression_group(item: tuple) -> dict:
    experiment, jobs, materialize, destination = item
    manifest = load_manifest(experiment)
    pieces = {}
    total, triggers = 0, 0
    materialized = []
    for job in jobs:
        arrays, _ = calculate_shard(job)
        key = shard_key(job["identity"])
        expected = manifest["shards"][key]["arrays"]
        selection = experiment + "/" + key
        if selection == materialize:
            # pytest --basetemp must live under task scratch; write only the explicitly selected shard.
            path = Path(destination)
            if path.parent.name != "scratch":
                raise ValueError("--materialize requires --basetemp=<task>/scratch/pytest")
            write_shard(path / "materialized" / "shard.npz", arrays)
            materialized.append(selection)
        for field, prior in expected.items():
            actual = array_digest(arrays[field])
            assert actual == {k: prior[k] for k in ("dtype", "shape", "sha256")}, (
                experiment,
                key,
                field,
                actual,
                prior,
            )
        total += len(arrays["err2_pos"])
        if job["pool"]["kind"] == "oof_a":
            triggers += int(arrays["trigger_steps"].sum())
        for field in ("err2_pos", "finite", "trigger_steps", "channel_hits", "recovery"):
            if field in arrays:
                pieces.setdefault(field, []).append(arrays[field])
    data = {key: np.concatenate(parts) for key, parts in pieces.items()}
    values = position_metrics(data["err2_pos"], data["finite"])
    values.update(
        trigger_steps=int(data["trigger_steps"].sum()),
        trigger_rate=int(data["trigger_steps"].sum()) / data["err2_pos"].size,
        channel_hits=int(data["channel_hits"].sum()),
    )
    if "recovery" in data:
        values.update(recovery_metrics(data["recovery"]))
    result = dict(
        identity=jobs[0]["identity"],
        values=values,
        shards=len(jobs),
        trajectories=total,
        trigger_steps_oof=triggers,
        pid=os.getpid(),
        materialized=materialized,
    )
    if jobs[0]["pool"]["kind"] == "native":
        result["errors"] = fixed_errors(data["err2_pos"], data["finite"])
    return result
