"""v3b one-sided gate and per-step numeric comparison, directly calling libint8.so used by the v3 gate."""

from __future__ import annotations

import csv
import ctypes as ct
import json
from concurrent.futures import ProcessPoolExecutor

import build
import gate
import inputs
import numpy as np
from numerics import FIELDS, RECORD, measure, records
from package import HERE, OUT

V3B = OUT / "v3b"


def check_gate() -> None:
    with (OUT / "gate.csv").open() as f:
        rows = list(csv.DictReader(f))
    groups = {(r["family"], r["method"]) for r in rows}
    if len(rows) != 48 or groups != {(f, m) for f in gate.FAMILIES for m in gate.MODELS}:
        raise ValueError("Incomplete legacy gate groups")
    for row in rows:
        row["passed"] = gate.passes(float(row["percent"]), int(row["added"]))
        if int(row["n"]) != 1000 or not row["passed"]:
            raise ValueError(row)
    gate.save(V3B / "gate.csv", rows)
    print("One-sided gate 48/48 PASS")


def compare(job: tuple[str, str, str, int, int]) -> dict:
    method, symbol, family, steps, offset = job
    item = inputs.selection(family, 0, 1)[0]
    _, run, weights = gate.runners()
    lib = ct.CDLL(str(V3B / "trace.so"))
    trace = lib.offline_trace
    trace.argtypes = [*run.argtypes, ct.c_void_p]
    trace.restype = run.restype
    net = ct.addressof(ct.c_char.in_dll(lib, symbol))
    blob = weights[method]
    z = np.ascontiguousarray(item.z, dtype=np.float64)
    args = (blob, len(blob), item.model64(), z, steps)
    original = np.empty((steps, 12))
    host = np.empty((steps, 30))
    packed = np.empty_like(host)
    if (
        item.T != steps
        or run(*args, original)
        or trace(*args, host, None)
        or trace(*args, packed, net)
    ):
        raise ValueError(job)
    if (
        host.tobytes() != packed.tobytes()
        or original.tobytes() != np.column_stack([host[:, :2], host[:, 20:]]).tobytes()
    ):
        raise ValueError(
            f"Mismatch between legacy gate library, full trace, or compact weights: {job}"
        )
    host[:, -2:] = np.exp(host[:, -2:])
    arm = records("v3b/int8-O3", offset, steps)
    mixed = records("mixed-O3", offset, steps)
    truth = item.truth()[:, :2]
    result = {}
    for tag, ref in (("host-int8", host), ("mixed-O3", mixed)):
        row = measure("int8-O3", method, family, ref, arm, truth)
        row["reference"] = tag
        result[tag] = (row, arm - ref)
    return result


def main() -> None:
    check_gate()
    build.OUT = V3B
    manifest = json.loads((V3B / "int8/manifest.json").read_text())
    build.run(
        [
            "gcc",
            "-O2",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            "-DPOLICYKF_NET_FLOAT",
            "-DPOLICYKF_NET_INT8",
            "-I",
            build.HERE,
            "-I",
            build.C / "include",
            "-I",
            build.C / "bench",
            HERE / "tests/int8_trace.c",
            *(V3B / "int8" / (m["symbol"] + ".c") for m in manifest["models"]),
            OUT / "libint8.so",
            "-o",
            V3B / "trace.so",
        ]
    )
    if manifest != json.loads((OUT / "mixed/manifest.json").read_text()):
        raise ValueError("Timing inputs or networks differ from mixed build")
    jobs = []
    offset = 0
    for model in manifest["models"]:
        for track in manifest["tracks"]:
            jobs.append(
                (
                    model["name"],
                    model["symbol"],
                    track["family"],
                    track["steps"],
                    offset,
                )
            )
            offset += 4 + RECORD.itemsize * track["steps"]
    with ProcessPoolExecutor(6) as pool:
        groups = list(pool.map(compare, jobs))
    print(
        "Host v3 gate library 12-column, full trace, and compact weight byte-exact comparison PASS"
    )
    rows = []
    labels = [f"{key}{j}" for key, n in FIELDS.items() for j in range(n)]
    for tag in ("host-int8", "mixed-O3"):
        matrix = np.concatenate([g[tag][1] for g in groups])
        np.save(V3B / f"delta-{tag}.npy", matrix)
        with (V3B / f"actions-{tag}.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["method", "family", "step", *labels[20:]])
            for group in groups:
                row, delta = group[tag]
                rows.append(row)
                for t, actions in enumerate(delta[:, 20:], 1):
                    writer.writerow([row["method"], row["family"], t, *actions])
        print(tag, matrix.shape, "max abs", np.abs(matrix).max(axis=0))
    gate.save(V3B / "numerics.csv", rows)
    with (V3B / "memory.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "flash_bytes", "dtcm_bytes"])
        for image, path in [("smoke", "smoke.size"), ("int8-O3", "int8-O3/all.size")]:
            regions = (V3B / path).read_text().splitlines()[1:]
            writer.writerow([image, *(build.region_bytes(line) for line in regions)])


if __name__ == "__main__":
    main()
