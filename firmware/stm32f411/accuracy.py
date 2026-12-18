"""Per-trajectory pairing for selection1000. ECONFIG has no trajectory output and is counted separately."""

from __future__ import annotations

import argparse
import csv
import ctypes as ct
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import build
import gate
import inputs
import numpy as np
from package import NN, NN_SOURCES

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("POLICYKF_F411_OUT", build.BUILD_ROOT / "f411")).resolve()
TMP = OUT / "tmp"
_VB_DEFAULT = (
    "AORKF",
    "SSMKF-S",
    "SWRKF",
    "ASTF",
    "RSTKF",
    "SSMKF",
    "MORKF",
    "IVBKF",
    "VBAKF-PR",
    "SWVAKF",
    "RSTKF-YH07",
    "st_ghsst",
    "sl_ghsst",
    "vg_ghsst",
    "st_ghvg",
    "sl_ghvg",
    "vg_ghvg",
    "RSTKF_fixed",
    "STKF",
    "mixture_STKF",
)
_P7_META = build.P7 / "events/P7-machine.json"
VB = (
    tuple(json.loads(_P7_META.read_text())["VB20"])
    if _P7_META.is_file()
    else _VB_DEFAULT
)
if len(set(VB)) != len(VB) or len(VB) != 20:
    raise ValueError(VB)
FLAGS = {
    "int8": [
        "-DPOLICYKF_REAL_FLOAT",
        "-DPOLICYKF_NET_FLOAT",
        "-DPOLICYKF_NET_INT8",
        "-isystem",
        NN / "Include",
    ],
    "mixed": ["-DPOLICYKF_NET_FLOAT"],
    "fp32": ["-DPOLICYKF_REAL_FLOAT"],
    "pack4": ["-DPOLICYKF_REAL_FLOAT", "-DPOLICYKF_NET_FLOAT", "-DPOLICYKF_DOT_PACK4"],
}


def setup(second: bool = False) -> None:
    build.require_build_env(need_qemu=False)
    build.OUT = OUT / "round2" if second else OUT
    build.OUT.mkdir(exist_ok=True)
    TMP.mkdir(exist_ok=True, parents=True)
    (OUT / "keep").mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(TMP)
    shutil.copyfile(build.B / "include/policykf_ext.h", TMP / "policykf_ext.h")


def flags(mode: str) -> list:
    return [
        "-std=c99",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wdouble-promotion",
        "-I",
        build.C / "include",
        "-I",
        TMP,
        "-I",
        build.B / "bench",
        "-I",
        build.HERE,
        *FLAGS[mode],
    ]


@lru_cache
def runner(mode: str, quant: bool):
    fn = ct.CDLL(str(TMP / (("int8-" if quant else "") + f"{mode}.so"))).evaluate
    vec = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_size_t, vec, vec, ct.c_int, vec]
    fn.restype = ct.c_int
    return fn


@lru_cache
def weights(name: str) -> bytes | None:
    if name in gate.MODELS:
        p = gate.WEIGHTS / (name + ".pkfnet")
        return (p if p.is_file() else gate.WEIGHTS / (name + ".lrkfnet")).read_bytes()
    return None


def batch(job: tuple) -> list:
    family, i, quant, modes = job
    if family not in gate.FAMILIES or not 0 <= i <= 995:
        raise ValueError(job)
    rows = []
    for item in inputs.selection(family, i, i + 5):
        model = item.model64()
        obs = np.ascontiguousarray(item.z, dtype=np.float64)
        outputs = {}
        for name in gate.MODELS if quant else (*gate.MODELS, *VB):
            blob = weights(name)
            for mode in modes:
                if mode == "pack4" and not blob:
                    continue
                a = np.zeros((item.T, 30))
                rc = runner(mode, quant)(
                    name.encode(), blob, len(blob or b""), model, obs, item.T, a
                )
                if rc not in (-1, 0, 1):
                    raise RuntimeError((job, name, mode, rc))
                if rc == 1:
                    a[:] = np.inf
                if blob:
                    a[:, 28:] = np.exp(a[:, 28:])
                outputs[name, mode] = rc, a
        truth = item.truth()
        scores = {
            k: (gate.metrics(a, truth) if rc != -1 else (None, None))
            for k, (rc, a) in outputs.items()
        }
        if quant and "fp32" in modes:
            for name in gate.MODELS:
                row = dict(family=family, method=name, track=item.name, steps=item.T)
                for mode in modes:
                    row[mode], row["div_" + mode] = scores[name, mode]
                    row["rc_" + mode] = outputs[name, mode][0]
                for ref in ("fp32", "mixed"):
                    row["added_" + ref] = int(row["div_int8"] and not row["div_" + ref])
                rows.append(row)
            continue
        for (name, mode), (q, e) in scores.items():
            if mode == "mixed":
                continue
            m, d = scores[name, "mixed"]
            rows.append(
                dict(
                    family=family,
                    method=name,
                    mode=mode,
                    track=item.name,
                    steps=item.T,
                    mixed=m,
                    fp32=q,
                    div_mixed=d,
                    div_fp32=e,
                    added=None if None in (d, e) else int(e and not d),
                    rc_mixed=outputs[name, "mixed"][0],
                    rc_fp32=outputs[name, mode][0],
                )
            )
    return rows


def summarize(rows: list, quant: bool) -> list:
    groups = {}
    for r in rows:
        groups.setdefault((r["family"], r["method"], r["mode"]), []).append(r)
    if len(groups) != 8 * (6 if quant else 12 + 20):
        raise ValueError(len(groups))
    table = []
    for (family, name, mode), group in groups.items():
        if len(group) != 1000 or len({r["track"] for r in group}) != 1000:
            raise ValueError((family, name, mode))

        def aggregate(key, op=sum):
            values = [r[key] for r in group]
            return None if None in values else op(values)

        m, f = (aggregate(k, np.median) for k in ("mixed", "fp32"))
        table.append(
            dict(
                family=family,
                method=name,
                mode=mode,
                n=len(group),
                mixed=m,
                fp32=f,
                percent=None if None in (m, f) else 100 * (f / m - 1),
                **{k: aggregate(k) for k in ("div_mixed", "div_fp32", "added")},
                **{
                    "econfig_" + k: sum(r["rc_" + k] == -1 for r in group)
                    for k in ("mixed", "fp32")
                },
            )
        )
    return table


def save(name: str, rows: list) -> None:
    with (TMP / name).open("w") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (TMP / name).replace(OUT / "keep" / name)


def compare_int8(rows: list) -> list:
    groups = {}
    for row in rows:
        groups.setdefault((row["family"], row["method"]), []).append(row)
    table = []
    for family in gate.FAMILIES:
        for name in gate.MODELS:
            group = groups[family, name]
            if len(group) != 1000 or len({r["track"] for r in group}) != 1000:
                raise ValueError((family, name))
            result = dict(family=family, method=name, n=len(group))
            for mode in ("fp32", "mixed", "int8"):
                result[mode] = np.median([r[mode] for r in group])
                result["div_" + mode] = sum(r["div_" + mode] for r in group)
            for ref in ("fp32", "mixed"):
                result["percent_" + ref] = 100 * (result["int8"] / result[ref] - 1)
                result["added_" + ref] = sum(r["added_" + ref] for r in group)
            table.append(result)
    return table


def pilot_batch(job: tuple) -> tuple:
    return os.getpid(), batch(job)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--round2", action="store_true")
    args = parser.parse_args()
    quant = args.int8 or args.round2
    setup(args.round2)
    modes = ("mixed", "int8") if quant else ("mixed", "fp32", "pack4")
    if args.round2:
        modes = ("mixed", "fp32", "int8")
    prefix = "int8-" if quant else ""
    for mode in modes:
        build.run(
            [
                "gcc",
                "-O2",
                "-shared",
                "-fPIC",
                *flags(mode),
                *build.SOURCES[:-1],
                *(NN_SOURCES if mode == "int8" else []),
                HERE / "offline.c",
                "-lm",
                "-o",
                TMP / (prefix + f"{mode}.so"),
            ]
        )
    jobs = [(f, i, quant, modes) for i in range(0, 1000, 5) for f in gate.FAMILIES]
    if args.round2:
        with ProcessPoolExecutor(2) as pool:
            pilot_rows = list(pool.map(pilot_batch, jobs[:2]))
        pids = {pid for pid, _ in pilot_rows}
        if len(pids) != 2 or [r for _, r in pilot_rows] != list(map(batch, jobs[:2])):
            raise ValueError("Two-process trial run failed")
        print("pilot PASS", pids, flush=True)
    pilot = batch(jobs[0])
    start = time.monotonic()
    rows = []
    with ProcessPoolExecutor(28) as pool:
        for n, part in enumerate(pool.map(batch, jobs), 1):
            if n == 1 and part != pilot:
                raise ValueError("Serial and parallel results differ")
            rows.extend(part)
            if n % 80 == 0 or n == 1:
                print(
                    n,
                    len(jobs),
                    len(rows),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    if args.round2:
        save("paired-f411b.csv", rows)
        save("gate-f411b.csv", compare_int8(rows))
        return
    save(prefix + "paired.csv", rows)
    save(prefix + "gate.csv", summarize(rows, quant))


if __name__ == "__main__":
    main()
