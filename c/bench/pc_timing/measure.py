"""Single-threaded batch timing runner. Persists every attempt to disk; resumption accepts only fully passed blocks."""

from __future__ import annotations

import argparse
import csv
import ctypes as ct
import fcntl
import io
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from inputs import (
    ANCHORS,
    BAYES,
    BUILD,
    MAIN,
    MB,
    MODELS,
    OTHERS,
    OUT,
    TAGS,
    sha,
    trajectories,
)

CPU = int(os.environ["PC_TIMING_CPU"]) if os.environ.get("PC_TIMING_CPU") else 0
SIB: int | None = (
    int(os.environ["PC_TIMING_SIBLING"]) if os.environ.get("PC_TIMING_SIBLING") else None
)
FP64 = BUILD / "p7/build/bench_o2_fp64"
MIXED = BUILD / "current/build/bench_o2_mixed"
LIB = BUILD / "p7/build/mb.so"


def parse_cpu_list(raw: str) -> list[int]:
    cpus: list[int] = []
    for part in raw.strip().split(","):
        if "-" in part:
            lo, hi = map(int, part.split("-", 1))
            cpus.extend(range(lo, hi + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def resolve_sibling(cpu: int, sibling: int | None) -> int:
    raw = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text()
    group = parse_cpu_list(raw)
    others = [c for c in group if c != cpu]
    if sibling is None:
        if len(others) != 1:
            raise ValueError(
                f"cpu{cpu} does not have a unique SMT sibling ({raw.strip()}); specify --sibling explicitly"
            )
        return others[0]
    if set(group) != {cpu, sibling}:
        raise ValueError(
            f"cpu{cpu} sibling topology is {raw.strip()}, which disagrees with sibling={sibling}"
        )
    return sibling


def ticks() -> np.ndarray:
    rows = {}
    for line in Path("/proc/stat").read_text().splitlines():
        k, *v = line.split()
        if k in ("cpu", f"cpu{CPU}", f"cpu{SIB}"):
            fields = list(map(int, v[:8]))
            rows[k] = [sum(fields), sum(fields[3:5])]
    return np.array([rows[k] for k in ("cpu", f"cpu{CPU}", f"cpu{SIB}")])


def load(before: np.ndarray) -> list[float]:
    total, idle = (ticks() - before).T
    return (100 * (total - idle) / total).tolist()


def sample(dt: float) -> list[float]:
    t = ticks()
    time.sleep(dt)
    return load(t)


def pass_gate(v: list[float], during: bool = False) -> bool:
    return v[0] < 30 and (during or v[1] < 5) and v[2] < 5


def adapter(tag: str, model: np.ndarray, z: np.ndarray, value: float) -> tuple:
    lib = ct.CDLL(str(LIB))
    ar = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ai = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.mb_run.argtypes = [
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ct.c_int,
        ar,
        ar,
        ct.c_int,
        ar,
        ar,
        ai,
        ai,
    ]
    lib.mb_last_ns.restype = lib.mb_init_ns.restype = ct.c_double
    n = len(z)
    args = (
        1 if tag.startswith("OIKF") else 3,
        value,
        1e-6,
        1000,
        model,
        z,
        n,
        np.empty((n, 4)),
        np.empty((n, 4, 4)),
        np.zeros(n, np.int32),
        np.zeros(n, np.int32),
    )

    def once():
        if lib.mb_run(*args):
            raise RuntimeError(tag)
        return lib.mb_last_ns() / n, lib.mb_init_ns()

    warm = 0
    start = time.monotonic()
    while warm < 2 or time.monotonic() - start < 0.300:
        once()
        warm += 1
    step, init = zip(*(once() for _ in range(7)))
    return list(step), list(init), warm, "", "O2-fp64"


def visit(folder: Path, idx: int, tag: str, data: tuple, weights: dict) -> dict:
    name, model, z = data
    value = ""
    if tag.startswith(("OIKF", "MCKF")):
        params = json.loads((MB / (name.split("-")[0] + ".json")).read_text())["info"]
        value = next(c["value"] for c in params if c["tag"].replace("AM-", "OIKF-") == tag)
        step, init, warm, final, build = adapter(tag, model, z, value)
    else:
        net = tag in weights
        cmd = [
            MIXED if net else FP64,
            folder / "timing.bin",
            "PolicyKF" if net else tag,
            "--traj",
            str(idx),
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
        if net:
            cmd += ["--weights", weights[tag]["file"]]
            if folder == MAIN:
                cmd += ["--influence-cap", "100"]
        row = next(csv.DictReader(io.StringIO(subprocess.check_output(cmd, text=True))))
        assert row["traj"] == name and int(row["T"]) == len(z) and row["real_bytes"] == "8"
        step = list(map(float, row["runs_ns_per_step"].split(";")))[2:]
        init = list(map(float, row["init_runs_ns"].split(";")))
        warm, final, build = int(row["warmup_runs_done"]), row["x_final0"], row["build"]
        assert build == ("O2-mixed" if net else "O2-fp64")
    assert len(step) == len(init) == 7 and warm >= 2
    assert np.isfinite([step, init]).all() and min(step) > 0 and min(init) >= 0
    return dict(
        tag=tag,
        name=name,
        T=len(z),
        build=build,
        value=value,
        warm=warm,
        final=final,
        step=step,
        init=init,
    )


def schedule(preview: bool):
    if preview:
        yield (
            "pilot",
            0,
            0,
            ["KF", "RSTKF_fixed", "OIKF-default", "MCKF-tuned", *MODELS[::5], "SWRKF"],
        )
        yield "pilot_bayes", 0, 0, OTHERS[::2]
        return
    for i in range(60):
        for r in range(7):
            yield (
                "main",
                i,
                r,
                list(np.random.default_rng([20261112, 4, i, r]).permutation(TAGS)),
            )
    for i in range(60):
        for r in range(2):
            yield (
                "anchor",
                i,
                r,
                list(np.random.default_rng([20261204, i, r]).permutation(ANCHORS)),
            )
    for i in range(4):
        for r, m in enumerate(OTHERS):
            yield "bayes", i, r, [m]


def run(preview: bool) -> None:
    global SIB
    out = BUILD / "pilot" if preview else OUT
    blocks = out / "blocks"
    blocks.mkdir(exist_ok=True, parents=True)
    lock = (BUILD / "measure.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    SIB = resolve_sibling(CPU, SIB)
    os.sched_setaffinity(0, {CPU})
    os.nice(max(0, 10 - os.nice(0)))
    weights = json.loads((OUT / "weights.json").read_text())
    assert set(weights) == set(MODELS + OTHERS) and len(set(TAGS)) == 40
    for w in weights.values():
        assert sha(Path(w["file"])) == w["file_sha256"]
    data = {p: trajectories(p) for p in (MAIN, BAYES)}
    fingerprint = {
        str(p): sha(p)
        for p in [
            FP64,
            MIXED,
            LIB,
            MAIN / "timing.bin",
            BAYES / "timing.bin",
            OUT / "weights.json",
            Path(__file__),
            Path(__file__).with_name("inputs.py"),
        ]
    }
    manifest = out / "timers.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == fingerprint
    else:
        manifest.write_text(json.dumps(fingerprint, indent=2))
    jobs = list(schedule(preview))
    start = time.monotonic()
    for k, (phase, i, r, order) in enumerate(jobs, 1):
        key = f"{phase}-{i:02}-{r:02}"
        if any(blocks.glob(key + "-*-ok.json")):
            continue
        folder = BAYES if phase.endswith("bayes") else MAIN
        limit = time.monotonic() + (120 if preview else 1800)
        while True:
            if time.monotonic() > limit:
                raise TimeoutError(f"Timed out waiting for a clean load window for {key}")
            ts = datetime.now(timezone.utc).isoformat()
            gate = sample(2)
            pre = sample(1) if pass_gate(gate) else None
            record = dict(key=key, utc=ts, cpu=CPU, sibling=SIB, gate=gate, pre=pre)
            if pre is None or not pass_gate(pre):
                with (out / "waiting.jsonl").open("a") as f:
                    print(json.dumps(record), file=f)
                continue
            begin = time.monotonic()
            before = ticks()
            rows = [visit(folder, i, tag, data[folder][i], weights) for tag in order]
            during = load(before)
            wall = time.monotonic() - begin
            post = sample(0.5)
            status = "ok" if pass_gate(during, True) and pass_gate(post) else "reject"
            record.update(during=during, post=post, wall=wall, status=status, rows=rows)
            path = blocks / f"{key}-{time.time_ns()}-{status}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, allow_nan=False))
            tmp.replace(path)
            print(
                ts,
                key,
                status,
                k,
                len(jobs),
                round(wall, 2),
                [round(x, 2) for x in during],
                round(time.monotonic() - start, 2),
                flush=True,
            )
            if status == "ok":
                break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument(
        "--cpu", type=int, default=CPU, help="Pinned logical CPU ID on target physical core"
    )
    ap.add_argument(
        "--sibling",
        type=int,
        default=SIB,
        help="SMT sibling logical CPU ID (auto-detected from sysfs by default)",
    )
    args = ap.parse_args()
    CPU, SIB = args.cpu, args.sibling
    run(args.preview)
