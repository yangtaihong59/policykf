"""Read-only selection1000 evaluation: independently check the quantization gate per network and family."""

from __future__ import annotations

import argparse
import csv
import ctypes as ct
import json
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import build
import inputs
import numpy as np
from numerics import WEIGHTS
from package import HERE, NN, NN_SOURCES, OUT
from policykf_c import CLib

FAMILIES = ("YH21", "YH12", "YH13", "YH10", "YH16", "YH22", "YH09", "YH07")
MODELS = tuple(
    f"W{w}-L2-resln-{seed}" for w in (16, 32, 64) for seed in (2026311101, 2026311201)
)
ACTIONS = ("lam", "alpha", "b", "s", "gamma")


def compile_host() -> None:
    c = build.C
    build.run(["make", "-C", c, f"BUILD={OUT}", OUT / "libpolicykf_mixed.so"])
    build.run(
        [
            "gcc",
            "-O2",
            "-std=c99",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffp-contract=off",
            "-DPOLICYKF_NET_FLOAT",
            "-DPOLICYKF_NET_INT8",
            "-I",
            c / "include",
            "-I",
            c / "bench",
            "-I",
            NN / "Include",
            *sorted((c / "src").glob("*.c")),
            c / "bench/policykf_dispatch.c",
            HERE / "offline.c",
            *NN_SOURCES,
            "-lm",
            "-o",
            OUT / "libint8.so",
        ]
    )


@lru_cache
def runners() -> tuple:
    lib = ct.CDLL(str(OUT / "libint8.so"))
    run = lib.offline_run
    vec = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    run.argtypes = [ct.c_char_p, ct.c_size_t, vec, vec, ct.c_int, vec]
    run.restype = ct.c_int
    return (
        CLib("mixed"),
        run,
        {m: (WEIGHTS / (m + ".pkfnet") if (WEIGHTS / (m + ".pkfnet")).is_file() else WEIGHTS / (m + ".lrkfnet")).read_bytes() for m in MODELS},
    )


def metrics(a: np.ndarray, truth: np.ndarray) -> tuple[float, bool]:
    if not np.isfinite(a).all():
        return np.inf, True
    err = np.sum((a[:, :2] - truth[:, :2]) ** 2, axis=1)
    return float(np.sqrt(err.mean())), bool(np.sqrt(err[-50:].mean()) > 100)


def batch(job: tuple[str, int, int]) -> tuple:
    family, start, stop = job
    if family not in FAMILIES or not 0 <= start < stop <= 1000:
        raise ValueError(job)
    mixed, run, weights = runners()
    rows = []
    for item in inputs.selection(family, start, stop):
        model = item.model64()
        z = np.ascontiguousarray(item.z, dtype=np.float64)
        pairs = []
        for method, blob in weights.items():
            out = mixed.policykf_run(blob, model, z, legacy_p_ref=False)
            ref = np.column_stack(
                [
                    out["x"][:, :2],
                    out["lam"],
                    out["alpha"],
                    out["b"],
                    out["s"],
                    out["log_gamma"],
                ]
            )
            if not np.isfinite(out["P"]).all() or not np.isfinite(out["x"]).all():
                ref[:] = np.inf
            quant = np.full_like(ref, np.inf)
            rc = run(blob, len(blob), model, z, item.T, quant)
            if rc < 0:
                raise ValueError((method, item.name, rc))
            if rc:
                quant[:] = np.inf
            for values in (ref, quant):
                values[:, 10:] = np.exp(values[:, 10:])
            pairs.append((method, ref, quant))
        truth = item.truth()
        for method, ref, quant in pairs:
            m, d = metrics(ref, truth)
            q, e = metrics(quant, truth)
            row = dict(
                family=family,
                method=method,
                track=item.name,
                steps=item.T,
                mixed=m,
                int8=q,
                div_mixed=int(d),
                div_int8=int(e),
                added=int(e and not d),
            )
            diff = np.abs(quant[:, 2:] - ref[:, 2:]).reshape(item.T, 5, 2)
            for k, a in enumerate(ACTIONS):
                row[a + "_mae"] = float(diff[:, k].mean())
                row[a + "_max"] = float(diff[:, k].max())
            rows.append(row)
    if len(rows) != (stop - start) * len(MODELS):
        raise ValueError(job)
    return os.getpid(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, rows


def passes(percent: float, added: int) -> bool:
    """v3b one-sided gate: lower RMSE is never rejected."""
    return percent <= 1 and added == 0


def summarize(rows: list[dict]) -> list[dict]:
    result = []
    for f in FAMILIES:
        for method in MODELS:
            group = [r for r in rows if r["family"] == f and r["method"] == method]
            if len({r["track"] for r in group}) != 1000 or len(group) != 1000:
                raise ValueError((f, method))
            m, q = [float(np.median([r[k] for r in group])) for k in ("mixed", "int8")]
            delta = 100 * (q / m - 1)
            counts = {
                k: sum(r[k] for r in group) for k in ("div_mixed", "div_int8", "added")
            }
            entry = dict(
                family=f,
                method=method,
                n=len(group),
                mixed=m,
                int8=q,
                percent=delta,
                **counts,
                passed=passes(delta, counts["added"]),
            )
            for a in ACTIONS:
                entry[a + "_mae"] = float(np.mean([r[a + "_mae"] for r in group]))
                entry[a + "_max"] = max(r[a + "_max"] for r in group)
            result.append(entry)
    return result


def save(path: Path, rows: list[dict]) -> None:
    tmp_dir = OUT / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / (path.name + ".part")
    with tmp.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error("Batch evaluation requires at least two available CPUs")
    compile_host()
    jobs = [(f, i, i + 5) for i in range(0, 1000, 5) for f in FAMILIES]
    if args.pilot:
        jobs = [(f, 0, 1) for f in FAMILIES]
    start = time.monotonic()
    pids = set()
    peak = 0
    all_rows = []
    workers = min(len(jobs), args.workers)
    with ProcessPoolExecutor(workers) as pool:
        pending = {pool.submit(batch, j): j for j in jobs}
        for count, future in enumerate(as_completed(pending), 1):
            try:
                pid, rss, rows = future.result()
            except Exception as exc:
                raise RuntimeError(pending[future]) from exc
            pids.add(pid)
            peak = max(peak, rss)
            all_rows.extend(rows)
            if count % 80 == 0 or count == len(jobs) or count == workers:
                t = time.monotonic() - start
                print(
                    f"{count}/{len(jobs)} jobs, failures=0, {len(pids)}/{workers} workers, peak={peak} KiB, {t:.2f}s, {len(all_rows) / t:.1f} pairs/s, ETA {t * (len(jobs) / count - 1):.1f}s",
                    flush=True,
                )
    if len(pids) < 2:
        raise RuntimeError("Multiprocess execution was not observed")
    print("workers", sorted(pids))
    all_rows.sort(key=lambda r: (r["family"], r["method"], r["track"]))
    if args.pilot:
        serial = [r for j in jobs for r in batch(j)[2]]
        assert (
            sorted(serial, key=lambda r: (r["family"], r["method"], r["track"]))
            == all_rows
        )
        save(OUT / "pilot.csv", all_rows)
        print("serial == parallel")
        return
    save(OUT / "paired.csv", all_rows)
    summary = summarize(all_rows)
    save(OUT / "gate.csv", summary)
    failed = [r for r in summary if not r["passed"]]
    print("FAIL" if failed else "PASS", len(failed), "/", len(summary), "failed")
    print(json.dumps(failed, indent=2))


if __name__ == "__main__":
    main()
