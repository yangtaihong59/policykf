"""Reuse P3 bench, VB, and Bayes chunked evaluation inside the task directory."""

import json
import os
import sys
import time

import yaml
from generate import CELLS, N
from preview import OUT, P3, ROOT, SCRATCH, run_batch

from policykf.bench import rollout
from policykf.bench.pools import file_sha256

sys.path[:0] = [str(P3 / "code" / name) for name in ("vb", "bayes")]
import bayes_eval  # noqa: E402  (sys.path points to P3 code first)
import vb_eval  # noqa: E402


def normalize(cell, pool):
    started = time.monotonic()
    value = vb_eval.TT.normalize(SCRATCH, cell, pool)
    return dict(cell=cell, value=value, pid=os.getpid(), seconds=time.monotonic() - started)


def init_vb(cells):
    vb_eval.P3 = ROOT
    vb_eval.init(cells)


def reference(pools, out):
    configs = [c for c in json.loads((P3 / "code/vb/configs.json").read_text()) if c["pool54"]]
    rows = run_batch("normalize", normalize, list(pools.items()), len(pools), out=out)
    cells = {r["cell"]: r["value"] for r in rows}
    jobs = []
    for cell, pool in pools.items():
        T = pool["T"]
        block = max(1, min(16, 4000 // T))
        for start in range(0, N, block):
            for cfg in configs:
                jobs.append(
                    dict(
                        config=cfg,
                        cell=cell,
                        start=start,
                        stop=min(start + block, N),
                        out=str(out / "vb"),
                    )
                )
    jobs.sort(key=lambda j: (-cells[j["cell"]]["T"], j["start"], j["config"]["id"]))
    workers, _ = rollout.worker_budget(24, len(jobs))
    run_batch("vb", vb_eval.work, [(job,) for job in jobs], workers, init_vb, (cells,), out=out)


def learned(pools, out, config):
    source = P3 / "exp/s1-pk3-base.yaml"
    spec = yaml.safe_load(source.read_text())
    spec["name"] = "oofu-push03"
    spec["models"] = [name for name in spec["models"] if "-push03-" in name]
    spec["pools"] = list(pools)
    spec["arms"] = ["c100_fb"]
    spec["output_root"] = str(out)
    config.write_text(yaml.safe_dump(spec, sort_keys=False))
    rollout.get_pool = pools.__getitem__
    started = time.monotonic()
    rollout.evaluate(rollout.load_experiment(config))
    event = json.loads((out / spec["name"] / "events/eval.json").read_text())
    timing = dict(
        items=event["total"],
        workers=event["workers"],
        pids=event["pids"],
        seconds=time.monotonic() - started,
        budget=event["budget"],
    )
    (out / "bench-timing.json").write_text(json.dumps(timing, indent=2) + "\n")


def bayes(pools, out):
    cfg = dict(id="GPB2", kind="gpb_rprior", Kp=3, Kk=3, L=1)
    jobs = [
        (
            dict(
                kind="evalset",
                cell=cell,
                path=pool["path"],
                n=N,
                ids=list(range(start, min(N, start + 50))),
                cfg=cfg,
                out=str(out / "bayes"),
            ),
        )
        for cell, pool in pools.items()
        for start in range(0, N, 50)
    ]
    workers, _ = rollout.worker_budget(8, len(jobs))
    run_batch("bayes", bayes_eval.job, jobs, workers, out=out)


def evaluate(cells, out, config):
    pools = {}
    for cell, (_, T) in cells.items():
        path = str(out / "data" / f"{cell}.npz")
        pools[cell] = dict(kind="oof", n=N, T=T, path=path, sha256=file_sha256(path))
    (SCRATCH / "tmp").mkdir(exist_ok=True)
    reference(pools, out)
    learned(pools, out, config)
    bayes(pools, out)


if __name__ == "__main__":
    evaluate(CELLS, OUT, OUT / "bench.yaml")
