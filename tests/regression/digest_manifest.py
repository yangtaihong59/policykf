"""Explicit entry point for generating historical digests; tests read the manifest read-only and never auto-update expected values."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from policykf.bench.pools import check_forbidden, file_sha256
from policykf.bench.rollout import default_experiment, load_experiment, plan
from policykf.bench.storage import array_digest

from .archive import FOLLOWUP

DIRECTORY = Path(__file__).with_name("digests")
SOURCES = {
    "regress-seeds5": ("seeds5-push03/evaluation/shards", "c100_fb"),
    "regress-lamcap": ("lambda-cap-check/shards", "lamcap"),
    "regress-ko": ("gapfill-eval/results/ablation", ""),
    "demo-lamcap": ("lambda-cap-check/shards", ""),
}


def shard_key(identity: dict) -> str:
    return "/".join(str(identity[k]) for k in ("model", "cell", "arm", "start"))


def historical_source(archive_root: Path, experiment: str, job: dict) -> tuple[Path, dict]:
    folder, arm = SOURCES[experiment]
    ident, pool = job["identity"], job["pool"]
    cell = pool["background"] if pool["kind"] == "e8" else ident["cell"]
    path = check_forbidden(
        archive_root / FOLLOWUP / folder / ident["model"] / cell / f"{ident['start']:05d}.npz"
    )
    prefix = (arm or ident["arm"]) + "__"
    if pool["kind"] == "e8":
        prefix += pool["intervention"] + "__"
    fields = {key: prefix + key for key in ("err2_pos", "finite", "trigger_steps")}
    if pool["kind"] == "e8":
        fields["recovery"] = prefix + "recovery"
    if experiment == "demo-lamcap":
        fields["nees_pos_rep"] = prefix + "nees_pos_rep"
    return path, fields


@lru_cache(maxsize=4)
def load_manifest(experiment: str) -> dict:
    gz_path = DIRECTORY / (experiment + ".json.gz")
    if gz_path.is_file():
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = json.loads((DIRECTORY / (experiment + ".json")).read_text(encoding="utf-8"))
    if manifest["schema"] not in ("policykf.array-digests.v1", "lrkf.array-digests.v1"):
        raise ValueError("Unknown array-digest schema version")
    return manifest


@lru_cache(maxsize=4096)
def verified_source(path: Path) -> str:
    meta = json.loads(path.with_suffix(".json").read_text())
    sha = file_sha256(path)
    assert sha == meta["sha256"], path
    return sha


def digest_entry(item: tuple) -> tuple:
    experiment, key, path, fields, intervention = item
    sha = verified_source(path)
    with np.load(path, allow_pickle=False) as saved:
        channel = fields["err2_pos"].removesuffix("err2_pos") + "channel_hits"
        if channel in saved:
            fields["channel_hits"] = channel
        if intervention:
            none = fields["err2_pos"].replace("__" + intervention + "__", "__none__")
            if none in saved:
                fields["baseline_err2"] = none
        arrays = {
            key: dict(source_field=value, **array_digest(saved[value]))
            for key, value in fields.items()
        }
    return experiment, key, dict(source=str(path), source_sha256=sha, arrays=arrays), os.getpid()


def generate(archive_root: Path, workers: int = 2) -> None:
    if not 2 <= workers <= min(8, len(os.sched_getaffinity(0)) - 1):
        raise ValueError("Digest generation requires 2..8 workers and must reserve a CPU for the parent process")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    generator_sha = file_sha256(__file__)
    DIRECTORY.mkdir(exist_ok=True)
    items = []
    for experiment in SOURCES:
        for job in plan(load_experiment(default_experiment(experiment))):
            path, fields = historical_source(archive_root, experiment, job)
            items.append(
                (
                    experiment,
                    shard_key(job["identity"]),
                    path,
                    fields,
                    job["pool"].get("intervention"),
                )
            )
    entries_by_experiment = {experiment: {} for experiment in SOURCES}
    pids = set()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as executor:
        for count, (experiment, key, entry, pid) in enumerate(
            executor.map(digest_entry, items, chunksize=8), 1
        ):
            entries_by_experiment[experiment][key] = entry
            pids.add(pid)
            if count % 200 == 0 or count == len(items):
                print(json.dumps(dict(done=count, total=len(items), pids=sorted(pids))), flush=True)
    assert len(pids) >= 2
    for experiment, entries in entries_by_experiment.items():
        manifest = dict(
            schema="policykf.array-digests.v1",
            generated_commit=commit,
            generator_sha256=generator_sha,
            algorithm="sha256(json(dtype_to_descr) + NUL + json(shape) + NUL + C bytes)",
            experiment=experiment,
            shards=entries,
        )
        # One line per shard keeps the manifest easy to diff while avoiding tens of thousands of lines of whitespace.
        header = {k: v for k, v in manifest.items() if k != "shards"}
        text = json.dumps(header, ensure_ascii=False)[:-1] + ', "shards": {\n'
        text += (
            ",\n".join(
                json.dumps(k) + ": " + json.dumps(v, ensure_ascii=False) for k, v in entries.items()
            )
            + "\n}}\n"
        )
        (DIRECTORY / (experiment + ".json")).write_text(text)
        print(experiment, len(entries), len(text), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", required=True)
    parser.add_argument("--archive-root", type=Path, default=Path("$POLICYKF_DATA"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    generate(args.archive_root, args.workers)
