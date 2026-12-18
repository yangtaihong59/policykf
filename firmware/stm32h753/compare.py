"""Compare x, P, and network actions by raw IEEE bit patterns; first differing step is 1-based."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from build import OUT

FIELDS = (
    [f"x{i}" for i in range(4)]
    + [f"P{i}{j}" for i in range(4) for j in range(4)]
    + [
        f"{head}{i}"
        for head in ("log_lam", "log_alpha", "db_unit", "log_s", "log_gamma")
        for i in range(2)
    ]
)


def compare(folder: Path) -> list[dict]:
    precision = folder.name.split("-")[0]
    n = 8 if precision == "fp64" else 4
    manifest = json.loads((OUT / precision / "manifest.json").read_text())
    models = [model["name"] for model in manifest["models"]]
    data = [(folder / f"{platform}.bin").read_bytes() for platform in ("x86", "qemu")]
    offset = 0
    rows = []
    for method in models + manifest["vb"]:
        width = 30 if method in models else 20
        dtype = np.dtype([("status", "<i4"), ("values", f"<f{n}", (width,))])
        for tr in manifest["tracks"]:
            steps = tr["steps"]
            init = [int(np.frombuffer(d, "<i4", 1, offset)[0]) for d in data]
            offset += 4
            if any(init):
                if init != [-1, -1] or precision != "fp32" or method != "ASTF":
                    raise ValueError(f"{folder} {method} {tr} init error {init}")
                rows.append(
                    dict(
                        build=folder.name,
                        method=method,
                        track=tr["family"],
                        steps=0,
                        mismatch_steps="",
                        first_step="",
                        field="init",
                        x86=-1,
                        qemu=-1,
                        first_invalid="init",
                        x86_invalid="",
                        qemu_invalid="",
                    )
                )
                continue
            pair = [np.frombuffer(d, dtype, steps, offset) for d in data]
            offset += steps * dtype.itemsize
            x, q = [p["values"].view(f"<u{n}") for p in pair]
            invalid = [(p["status"] != 0) | ~np.isfinite(p["values"]).all(axis=1) for p in pair]
            diff = x != q
            mismatches = np.flatnonzero(diff.any(axis=1) | (pair[0]["status"] != pair[1]["status"]))
            bad = np.flatnonzero(invalid[0] | invalid[1])
            first, field, host, arm = "", "", "", ""
            if mismatches.size:
                t = int(mismatches[0])
                first = t + 1
                if pair[0]["status"][t] != pair[1]["status"][t]:
                    field = "status"
                    host, arm = [int(p["status"][t]) for p in pair]
                else:
                    j = np.flatnonzero(diff[t])[0]
                    field = FIELDS[j]
                    host, arm = [f"0x{v[t, j]:0{2 * n}x}" for v in (x, q)]
            rows.append(
                dict(
                    build=folder.name,
                    method=method,
                    track=tr["family"],
                    steps=steps,
                    mismatch_steps=mismatches.size,
                    first_step=first,
                    field=field,
                    x86=host,
                    qemu=arm,
                    first_invalid=int(bad[0]) + 1 if bad.size else "",
                    x86_invalid=int(invalid[0].sum()),
                    qemu_invalid=int(invalid[1].sum()),
                )
            )
    if any(len(d) != offset for d in data):
        raise ValueError(f"{folder} record length error")
    with (folder / "compare.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    for precision in ("fp64", "fp32"):
        for opt in ("O2", "O3"):
            folder = OUT / f"{precision}-{opt}"
            rows = compare(folder)
            print(
                folder.name,
                "bit-identical and valid",
                sum(not r["first_step"] and not r["first_invalid"] for r in rows),
                "/",
                len(rows),
            )
            for row in rows:
                if row["first_invalid"]:
                    print("INVALID", row)


if __name__ == "__main__":
    main()
