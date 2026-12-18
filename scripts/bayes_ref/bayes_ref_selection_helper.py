#!/usr/bin/env python3
"""selection1000 helper runner: uses freed cores after the breadth diagnostic finishes to run work items
from the same plan in lightest-first order.

Shares plan.json and job() with the main runner (heaviest-first); job() checks for already completed
chunks by hash before running, so at most a few chunks overlap where the two meet, and results are
deterministic and atomically written. Progress is written to state-sel-helper.json.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from policykf.paths import resource_path

sys.path.insert(0, str(resource_path(__file__).resolve().parent))
import bayes_ref_selection as S  # noqa: E402
from native_home_common import read, sha, write  # noqa: E402


def main(workers: int) -> None:
    if not set(os.sched_getaffinity(0)) <= S.ALLOWED_CPUS or not 2 <= workers <= 24:
        raise SystemExit("CPU must be within allowed set and workers must be in 2..24")
    plan = read(S.SEL / "plan.json")
    for p, d in plan["sources"].items():
        if sha(p) != d:
            raise SystemExit(f"Source file changed: {p}")
    items = []
    for h, cfgs in plan["configs"].items():
        T = S.homes.HOMES[h]["T"]
        for cfg in cfgs:
            for k in range((1000 + S.CHUNK["sel"] - 1) // S.CHUNK["sel"]):
                it = dict(group="sel", key=h, cfg=cfg, chunk=k, T=T)
                d = S.SEL / "results" / h / cfg["id"] / f"c{k:02d}.json"
                if not d.exists():
                    items.append(it)

    def weight(it):
        c = it["cfg"]
        w = 4 ** c.get("L", 0) * (
            300 * c.get("Kp", 1) * c.get("Kk", 1) / 25 if c["kind"] == "gpb_rprior" else 1
        )
        if it["key"] == "YH13" and c["kind"] == "gpb_rgen":
            w = 16 ** c["L"] * 4
        if it["key"] == "YH07" and c["kind"] == "gpb_rgen":
            w = 128 ** (c["L"] + 1)
        return it["T"] * w

    items.sort(key=weight)  # Lightest first
    state = S.SEL / "state-sel-helper.json"
    start = time.monotonic()
    done, failures = 0, []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        it_iter = iter(items)
        pending = {}
        for _ in range(workers):
            it = next(it_iter, None)
            if it:
                pending[pool.submit(S.job, it)] = it
        while pending:
            ready, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for f in ready:
                it = pending.pop(f)
                try:
                    f.result()
                except Exception as e:
                    failures.append(
                        dict(
                            key=it["key"], config=it["cfg"]["id"], chunk=it["chunk"], error=repr(e)
                        )
                    )
                done += 1
                # Only submit still-incomplete chunks; skip any already finished by the main runner
                while True:
                    nxt = next(it_iter, None)
                    if nxt is None:
                        break
                    d = (
                        S.SEL
                        / "results"
                        / nxt["key"]
                        / nxt["cfg"]["id"]
                        / f"c{nxt['chunk']:02d}.json"
                    )
                    if not d.exists():
                        pending[pool.submit(S.job, nxt)] = nxt
                        break
            write(
                state,
                dict(
                    status="running",
                    done=done,
                    queued=len(items),
                    workers=workers,
                    seconds=time.monotonic() - start,
                    failures=failures,
                ),
            )
    write(
        state,
        dict(
            status="complete" if not failures else "failed",
            done=done,
            queued=len(items),
            workers=workers,
            seconds=time.monotonic() - start,
            failures=failures,
        ),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
