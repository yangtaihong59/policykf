"""Directly audit deliverables by aligning step-by-step with round-1 O3 per method and trajectory."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import median

C_DIR = Path(__file__).resolve().parents[3] / "c"
BUILD_ROOT = Path(os.environ.get("POLICYKF_MCU_BUILD", C_DIR / "build/mcu")).resolve()
KEEP = Path(os.environ.get("POLICYKF_F411_OUT", BUILD_ROOT / "f411")).resolve() / "keep"


def accuracy() -> None:
    current = {}
    groups = defaultdict(list)
    with (KEEP / "paired-f411b.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["family"], r["method"], r["track"]
            assert key not in current
            current[key] = r
            groups[key[:2]].append(r)
    assert len(current) == 48000 and len(groups) == 48
    for mode, file in (("fp32", "paired.csv"), ("int8", "int8-paired.csv")):
        seen = set()
        with (KEEP / file).open() as f:
            for old in csv.DictReader(f):
                if old["mode"] != mode or not old["method"].startswith("W"):
                    continue
                key = old["family"], old["method"], old["track"]
                seen.add(key)
                r = current[key]
                for field in ("steps", "mixed", "div_mixed", "rc_mixed"):
                    assert r[field] == old[field]
                for prefix in ("", "rc_", "div_"):
                    assert r[prefix + mode] == old[prefix + "fp32"]
        assert seen == current.keys()
    with (KEEP / "gate-f411b.csv").open() as f:
        for row in csv.DictReader(f):
            group = groups.pop((row["family"], row["method"]))
            assert len(group) == int(row["n"]) == 1000
            for mode in ("fp32", "mixed", "int8"):
                assert median(float(r[mode]) for r in group) == float(row[mode])
                assert sum(r["div_" + mode] == "True" for r in group) == int(
                    row["div_" + mode]
                )
            for mode in ("fp32", "mixed"):
                delta = 100 * (float(row["int8"]) / float(row[mode]) - 1)
                assert delta == float(row["percent_" + mode])
                added = sum(
                    r["div_int8"] == "True" and r["div_" + mode] == "False"
                    for r in group
                )
                assert added == int(row["added_" + mode])
    assert not groups
    print("PASS selection1000 48000 triples, 48 groups")


def records(expected: str, evidence: str) -> dict:
    images = defaultdict(list)
    with (KEEP / expected).open() as f:
        for row in csv.DictReader(f):
            if "-O3-" in row["build"] and row["method"].startswith("W"):
                images[row["build"]].append(row)
    data = {}
    with tarfile.open(KEEP / evidence, "r|gz") as tar:
        for entry in tar:
            tag, _, file = entry.name.partition("/")
            if tag not in images or file not in ("trace.bin", "diag.bin"):
                continue
            raw = tar.extractfile(entry).read()
            pos = 0
            for row in images[tag]:
                steps = int(row["steps"])
                size = 4 + 124 * steps if file == "trace.bin" else 4 * steps
                key = tag, row["method"], row["track"], file
                assert key not in data
                data[key] = raw[pos : pos + size]
                pos += size
                if file == "diag.bin":
                    assert int.from_bytes(data[key][-4:], "little") == int(row["crc32"])
            assert pos == len(raw)
    return data


def firmware() -> None:
    old = records("expected.csv", "qemu-evidence.tar.gz")
    ref = {(tag.split("-")[0], *key): raw for (tag, *key), raw in old.items()}
    new = records("expected-f411b.csv", "qemu-f411b.tar.gz")
    assert len(ref) == 144 and len(new) == 256
    for (tag, *key), raw in new.items():
        assert ref[(tag.split("-")[0], *key)] == raw
    print("PASS 128 traces and cumulative CRC streams vs round one")
    with tarfile.open(KEEP / "mac-kit-f411b.tar.gz") as tar:

        def read(name):
            return tar.extractfile("mac-kit-f411b/" + name).read()

        manifest = json.loads(read("manifest.json"))
        assert manifest["round2"] and len(manifest["images"]) == 24
        assert read("expected.csv") == (KEEP / "expected-f411b.csv").read_bytes()
        assert hashlib.sha256(read("expected.csv")).hexdigest() == manifest["expected"]
        for tag, info in manifest["images"].items():
            assert (
                hashlib.sha256(read("bin/" + tag + ".bin")).hexdigest() == info["bin"]
            )
            assert sum(k[0] == tag for k in new) == info["rows"] * 2
    print("PASS 24 BIN and expected.csv")


if __name__ == "__main__":
    accuracy()
    firmware()
