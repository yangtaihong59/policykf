"""Outer scheduler for task directory and CPU work items."""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

# Task directory (parent of derived/ and scratch/) and external P3 eval code dir are supplied via env vars.
ROOT = Path(os.environ.get("POLICYKF_U18_ROOT", os.getcwd())).resolve()
P3 = Path(os.environ.get("POLICYKF_P3", ROOT / "p3"))
OUT = ROOT / "derived/preview"
FORMAL = "--formal" in sys.argv
U678 = ROOT / ("derived/formal" if FORMAL else "derived/preview-u678")
SCRATCH = ROOT / "scratch"


def run_batch(name, fn, items, workers, initializer=None, initargs=(), *, out=OUT):
    started = time.monotonic()
    rows = []
    pids = set()
    reused = 0
    total = len(items)
    print(json.dumps(dict(stage=name, total=total, workers=workers)), flush=True)
    with ProcessPoolExecutor(
        workers, mp_context=get_context("spawn"), initializer=initializer, initargs=initargs
    ) as executor:
        for future in as_completed([executor.submit(fn, *item) for item in items]):
            row = future.result()
            rows.append(row)
            if row.get("reused"):
                reused += 1
            else:
                pids.add(row["pid"])
            done = len(rows)
            if done <= 2 or done % 100 == 0 or done == total:
                elapsed = time.monotonic() - started
                new = done - reused
                print(
                    json.dumps(
                        dict(
                            stage=name,
                            done=done,
                            total=total,
                            reused=reused,
                            seconds=elapsed,
                            workers_observed=len(pids),
                            items_per_s=new / elapsed,
                            eta_s=elapsed * (total - done) / new if new else None,
                        )
                    ),
                    flush=True,
                )
    if reused == total:
        return rows
    if len(pids) < 2:
        raise RuntimeError(f"{name} used only {len(pids)} worker(s)")
    data = dict(
        items=total,
        reused=reused,
        workers=workers,
        pids=sorted(pids),
        seconds=time.monotonic() - started,
    )
    (out / f"{name}-timing.json").write_text(json.dumps(data, indent=2) + "\n")
    return rows
