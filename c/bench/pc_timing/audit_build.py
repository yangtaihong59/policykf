"""Check drift between historical archived binary and current build using paired same-core pure recursion timings. Does not write official results."""

from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import measure
import numpy as np
from inputs import ANCHORS, BUILD, MAIN, OUT, TUNED, sha, trajectories


def diagnostics(cpu: int, sibling: int | None, archive_bin: Path) -> None:
    measure.CPU = cpu
    measure.SIB = measure.resolve_sibling(cpu, sibling)
    lock = (BUILD / "measure.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.sched_setaffinity(0, {cpu})
    os.nice(max(0, 10 - os.nice(0)))
    versions = {"archive": archive_bin, "current": measure.FP64}
    data = trajectories(MAIN)
    tags = ANCHORS + ["st_ghvg", "mixture_STKF"]
    with (OUT / "build_pairs.csv").open("x", newline="") as output:
        writer = None
        for i in range(0, 60, 4):
            rng = np.random.default_rng([20261214, i])
            jobs = [
                (tag, version)
                for tag in rng.permutation(tags)
                for version in rng.permutation(list(versions))
            ]
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                utc = datetime.now(timezone.utc).isoformat()
                gate = measure.sample(2)
                if not measure.pass_gate(gate):
                    continue
                pre = measure.sample(1)
                if not measure.pass_gate(pre):
                    continue
                rows = []
                before = measure.ticks()
                for tag, version in jobs:
                    exe = versions[version]
                    cmd = [
                        exe,
                        MAIN / "timing.bin",
                        tag,
                        "--traj",
                        str(i),
                        "--header",
                        "--warmup",
                        "2",
                        "--warmup-ms",
                        "300",
                        "--repeat",
                        "7",
                        "--tag",
                        tag,
                    ]
                    rec = next(
                        csv.DictReader(
                            io.StringIO(subprocess.check_output(cmd, text=True))
                        )
                    )
                    step = list(map(float, rec["runs_ns_per_step"].split(";")[2:]))
                    assert (
                        rec["traj"] == data[i][0]
                        and rec["build"] == "O2-fp64"
                        and len(step) == 7
                    )
                    rows.append(
                        dict(
                            utc=utc,
                            name=rec["traj"],
                            tag=tag,
                            version=version,
                            sha=sha(exe),
                            final=rec["x_final0"],
                            median_ns=np.median(step),
                            runs_ns=json.dumps(step),
                        )
                    )
                during = measure.load(before)
                post = measure.sample(0.5)
                ok = measure.pass_gate(during, True) and measure.pass_gate(post)
                for row in rows:
                    row.update(
                        accepted=ok, gate=gate, pre=pre, during=during, post=post
                    )
                    if writer is None:
                        writer = csv.DictWriter(output, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                output.flush()
                print(utc, i, ok, during, flush=True)
                if ok:
                    assert all(
                        len({r["final"] for r in rows if r["tag"] == t}) == 1
                        for t in tags
                    )
                    break
            else:
                raise TimeoutError(f"Diagnostic timed out waiting for clean load window at traj {i}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", type=int, default=measure.CPU, help="Pinned logical CPU ID")
    ap.add_argument("--sibling", type=int, default=measure.SIB, help="SMT sibling logical CPU ID")
    ap.add_argument(
        "--archive-bin",
        type=Path,
        default=TUNED.parent / "work/c_snapshot/build/bench_o2_fp64",
        help="Path to archived FP64 benchmark binary",
    )
    args = ap.parse_args()
    diagnostics(args.cpu, args.sibling, args.archive_bin)
