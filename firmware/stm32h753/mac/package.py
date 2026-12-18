"""Run python3 -m mac.package from the h753 directory to generate a standalone on-board capture bundle."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import struct
import tarfile
import zlib
from pathlib import Path

import build

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("POLICYKF_H753_MAC_OUT", build.BUILD_ROOT / "h753-mac")).resolve()
KIT = OUT / "mac-kit"
TAGS = ["fp64-O2", "fp64-O3", "fp32-O2", "fp32-O3"]


def smoke() -> None:
    arm = OUT / "fp64-O2/arm"
    for qemu in (False, True):
        name = "smoke-qemu" if qemu else "smoke"
        obj, elf = OUT / (name + ".o"), OUT / (name + ".elf")
        flags = ["-DQEMU"] if qemu else []
        build.run(
            [
                *build.ARM,
                "-O2",
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-ffp-contract=off",
                *flags,
                "-c",
                HERE / "smoke.c",
                "-o",
                obj,
            ]
        )
        objects = [arm / "startup.o", obj]
        if not qemu:
            objects.extend([arm / "power.o", arm / "h753.o"])
        build.link_arm(elf, objects, 0 if qemu else "0x08000000")
        if qemu:
            build.run([*build.QEMU, elf], timeout=10)
            print("QEMU smoke FP64 PASS")


def expected(tag: str) -> list[list]:
    precision = tag.split("-")[0]
    source = json.loads((OUT / precision / "manifest.json").read_text())
    data = (OUT / tag / "qemu.bin").read_bytes()
    models = [m["name"] for m in source["models"]]
    size = 4 if precision == "fp32" else 8
    rows = []
    offset = 0
    for name in models + source["vb"]:
        stride = 4 + size * (30 if name in models else 20)
        for track in source["tracks"]:
            steps = track["steps"]
            start = offset
            init = struct.unpack_from("<i", data, offset)[0]
            offset += 4
            if init != (-1 if name == "ASTF" and size == 4 else 0):
                raise ValueError((tag, name, track, init))
            if not init:
                end = offset + steps * stride
                if any(
                    struct.unpack_from("<i", data, i)[0]
                    for i in range(offset, end, stride)
                ):
                    raise ValueError((tag, name, track))
                offset = end
            rows.append(
                [
                    tag,
                    name,
                    track["name"],
                    steps,
                    "ECONFIG" if init else "OK",
                    zlib.crc32(data[start:offset]),
                ]
            )
    if offset != len(data):
        raise ValueError(f"{tag} QEMU length mismatch")
    return rows


def image(name: str, tag: str, elf: Path, rows: int, seconds: int) -> dict:
    path = KIT / "bin" / (name + ".bin")
    build.run(["arm-none-eabi-objcopy", "-O", "binary", elf, path])
    data = path.read_bytes()
    sp, reset = struct.unpack_from("<II", data)
    if not (
        0x20000000 < sp <= 0x20020000
        and 0x08000000 < reset < 0x08000000 + len(data)
        and reset & 1
        and len(data) <= 2**21
    ):
        raise ValueError(path)
    return dict(
        file=str(path.relative_to(KIT)),
        build=tag,
        sha256=hashlib.sha256(data).hexdigest(),
        serial_lines=rows + 2,
        end="H753_DONE",
        estimated_seconds=seconds,
    )


def package() -> None:
    (KIT / "bin").mkdir(parents=True, exist_ok=True)
    manifest = {"smoke": image("smoke", "smoke", OUT / "smoke.elf", 1, 3)}
    with (KIT / "expected.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["build", "method", "track", "steps", "status", "crc32"])
        for tag in TAGS:
            rows = expected(tag)
            writer.writerows(rows)
            folder = OUT / tag / "h753"
            seconds = 300 if tag.startswith("fp64") else 180
            manifest[tag] = image(tag, tag, folder / "all.elf", len(rows), seconds)
            # Fast single-method retest keeping one representative each of PolicyKF and VB.
            for method, estimate in [("W16-L2-resln-2026311101", 15), ("AORKF", 10)]:
                key = f"{tag}-{method}"
                manifest[key] = image(key, tag, folder / (method + ".elf"), 4, estimate)
    (KIT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for filename in ("run.sh", "capture.py", "README-mac.md"):
        shutil.copy2(HERE / filename, KIT / filename)
    with tarfile.open(OUT / "mac-kit.tar.gz", "w:gz") as archive:
        for name in (
            "run.sh",
            "capture.py",
            "README-mac.md",
            "manifest.json",
            "expected.csv",
            *(entry["file"] for entry in manifest.values()),
        ):
            archive.add(KIT / name, arcname=f"mac-kit/{name}")


if __name__ == "__main__":
    build.OUT = OUT
    build.ARM.append("-DMAC_KIT")
    build.main()
    smoke()
    package()
