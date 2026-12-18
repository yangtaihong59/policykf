"""Compare mixed QEMU and host shared library step-by-step across the four timing inputs."""

from __future__ import annotations

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor

import build
import inputs
import numpy as np
from package import ACCEL, OUT
from policykf_c import CLib

WEIGHTS = build.WEIGHTS
FIELDS = {"x": 4, "P": 16, "lam": 2, "alpha": 2, "b": 2, "s": 2, "gamma": 2}
RECORD = np.dtype([("status", "<i4"), ("row", "<f8", (30,))])


def records(tag: str, offset: int, steps: int) -> np.ndarray:
    data = np.memmap(OUT / tag / "qemu.bin", mode="r", dtype="u1")
    block = np.frombuffer(data, RECORD, steps, offset + 4)
    if data[offset : offset + 4].any() or block["status"].any():
        raise ValueError(f"{tag} filter failed at offset {offset}")
    arr = block["row"].copy()
    arr[:, -2:] = np.exp(arr[:, -2:])
    return arr


def compare(job: tuple[str, str, int, int]) -> list[dict]:
    method, family, steps, offset = job
    item = inputs.selection(family, 0, 1)[0]
    p = WEIGHTS / f"{method}.pkfnet"
    blob = (p if p.is_file() else WEIGHTS / f"{method}.lrkfnet").read_bytes()
    lib = CLib("mixed")
    info = lib.policykf_info(blob)
    if (info["net_bytes"], info["real_bytes"], item.T) != (4, 8, steps):
        raise ValueError(info)
    result = lib.policykf_run(blob, item.model64(), item.z, legacy_p_ref=False)
    result["gamma"] = np.exp(result["log_gamma"])
    host = np.column_stack([result[k].reshape(steps, n) for k, n in FIELDS.items()])
    truth = item.truth()[:, :2]
    rows = []
    mixed = records("mixed-O3", offset, steps)
    for tag in ("mixed-O2", "mixed-O3", *ACCEL):
        ref = mixed if tag in ACCEL else host
        arm = records(tag, offset, steps)
        rows.append(measure(tag, method, family, ref, arm, truth))
    return rows


def measure(
    tag: str,
    method: str,
    family: str,
    ref: np.ndarray,
    arm: np.ndarray,
    truth: np.ndarray,
) -> dict:
    if not np.isfinite([ref, arm]).all():
        raise ValueError((method, family, tag))
    rmse = [
        np.sqrt(np.mean(np.sum((x[:, :2] - truth) ** 2, axis=1))) for x in (ref, arm)
    ]
    row = dict(
        tag=tag,
        method=method,
        family=family,
        steps=len(arm),
        reference_m=rmse[0],
        arm_m=rmse[1],
        delta_m=rmse[1] - rmse[0],
        mismatch_steps=int(np.any(arm != ref, axis=1).sum()),
        pid=os.getpid(),
    )
    start = 0
    for k, n in FIELDS.items():
        a = ref[:, start : start + n]
        diff = np.abs(arm[:, start : start + n] - a)
        rel = diff / np.maximum(np.abs(a), 1e-12)
        pos = np.unravel_index(rel.argmax(), rel.shape)
        row.update(
            {
                k + "_abs": diff.max(),
                k + "_rel": rel[pos],
                k + "_base": a[pos],
                k + "_step": pos[0] + 1,
                k + "_component": pos[1],
            }
        )
        start += n
    return row


def main() -> None:
    manifest = json.loads((OUT / "mixed/manifest.json").read_text())
    jobs = []
    offset = 0
    for model in manifest["models"]:
        for track in manifest["tracks"]:
            jobs.append((model["name"], track["family"], track["steps"], offset))
            offset += 4 + RECORD.itemsize * track["steps"]
    if len(jobs) != 24:
        raise ValueError("Expected six networks and four timing trajectories")
    with ProcessPoolExecutor(6) as pool:
        rows = [row for group in pool.map(compare, jobs) for row in group]
    pids = {r["pid"] for r in rows}
    if len(pids) < 2:
        raise RuntimeError("Parallel execution was not observed")
    with (OUT / "numerics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for tag in sorted({r["tag"] for r in rows}):
        subset = [r for r in rows if r["tag"] == tag]
        print(
            tag,
            len(subset),
            len(pids),
            {
                k: max(abs(r[k]) for r in subset)
                for k in rows[0]
                if k.endswith(("_abs", "_rel", "delta_m"))
            },
        )


if __name__ == "__main__":
    main()
