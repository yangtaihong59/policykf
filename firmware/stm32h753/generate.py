#!/usr/bin/env python3
"""Export the four PLAN-specified trajectories and six C weight blobs as Flash constants."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import struct
from pathlib import Path

TRACKS = ("YH10", "YH16", "YH21", "YH22")
STEPS = (100, 200, 5000, 200)
INPUT_SHA = "5bfb6912a9bbc351c9bb001dd2644a3b6830a5136ffeff12cbae4c5173f24427"


def literals(values: tuple[float, ...]) -> str:
    if not all(map(math.isfinite, values)):
        raise ValueError("Non-finite values in input")
    return ", ".join(v.hex() for v in values)


def inputs(path: Path, out: Path) -> list[dict[str, str | int]]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != INPUT_SHA:
        raise ValueError(f"timing.bin SHA-256 mismatch: {path}")
    magic, count = struct.unpack_from("<8sI", data)
    if magic not in (b"PKFBIN01", b"LRKFBIN1") or count != 4:
        raise ValueError("timing.bin header mismatch")
    offset = 12
    source = ['#include "data.h"\n']
    entries = []
    catalog = []
    for i, (family, expected_steps) in enumerate(zip(TRACKS, STEPS)):
        raw_name, steps = struct.unpack_from("<64sI", data, offset)
        name = raw_name.split(b"\0", 1)[0].decode("ascii")
        if not name.startswith(family) or steps != expected_steps:
            raise ValueError(f"timing.bin trajectory {i} does not match PLAN")
        offset += 68
        model = struct.unpack_from("<64d", data, offset)
        offset += 64 * 8
        end = offset + steps * 16
        source.append(f"static const real_t z{i}[][2] = {{")
        source.extend(
            f"    {{{literals(z)}}}," for z in struct.iter_unpack("<2d", data[offset:end])
        )
        source.append("};\n")
        entries.append(f"    {{{json.dumps(name)}, {steps}, {{{literals(model)}}}, z{i}}},")
        catalog.append({"family": family, "name": name, "steps": steps})
        offset = end
    if offset != len(data):
        raise ValueError("timing.bin length mismatch")
    source.extend(["const trajectory_t trajectories[4] = {", *entries, "};\n"])
    out.write_text("\n".join(source))
    return catalog


def cases_file(path: Path, entries: list[tuple[str, str | None]]) -> None:
    lines = ['#include "data.h"']
    lines.extend(f"extern const policykf_net_t {symbol};" for _, symbol in entries if symbol)
    lines.append("const bench_case_t cases[] = {")
    lines.extend(
        f'    {{"{name}", {("&" + symbol) if symbol else "0"}}},' for name, symbol in entries
    )
    lines.extend(["};", "const unsigned case_count = sizeof(cases) / sizeof(cases[0]);", ""])
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--p7", type=Path, required=True)
    parser.add_argument("--exporter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--networks-only", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    tracks = inputs(args.input, args.output / "inputs.c")
    lib = ctypes.CDLL(str(args.exporter.resolve()))
    export = lib.export_weights
    export.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    export.restype = ctypes.c_int
    entries: list[tuple[str, str | None]] = []
    models = []
    for width in (16, 32, 64):
        for seed in (2026311101, 2026311201):
            name = f"W{width}-L2-resln-{seed}"
            symbol = f"net_{width}_{seed}"
            path = args.weights / f"{name}.pkfnet"
            if not path.is_file():
                path = args.weights / f"{name}.lrkfnet"
            blob = path.read_bytes()
            if export(os.fsencode(args.output / f"{symbol}.c"), symbol.encode(), blob, len(blob)):
                raise ValueError(f"policykf_net_load export failed: {path}")
            entries.append((name, symbol))
            models.append(
                {"name": name, "symbol": symbol, "sha256": hashlib.sha256(blob).hexdigest()}
            )
    vb = [] if args.networks_only else json.loads((args.p7 / "events/P7-machine.json").read_text())["VB20"]
    if not args.networks_only and (len(vb) != 20 or len(set(vb)) != 20):
        raise ValueError("P7 method list mismatch")
    entries.extend((name, None) for name in vb)
    cases_file(args.output / "cases_all.c", entries)
    for entry in entries:
        cases_file(args.output / f"cases_{entry[0]}.c", [entry])
    (args.output / "manifest.json").write_text(
        json.dumps(
            {"input_sha256": INPUT_SHA, "tracks": tracks, "models": models, "vb": vb},
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
