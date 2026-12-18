"""F411 round 2: link both Flash and SRAM builds from the same network object files."""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_FW = Path(__file__).resolve().parents[1]
for _p in (_FW / "stm32f411", _FW / "stm32h743", _FW / "stm32h753", _FW.parent / "c/tests/python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from accuracy import TMP, save  # noqa: E402
from firmware import KEEP, archive, configure, digest, image, prepare, run  # noqa: E402

KIT = TMP / "mac-kit-f411b"
MODES = ("fp32", "pack4", "int8")


def variant(job: tuple, location: str) -> tuple:
    root, names, opts, core, weights, tracks = job
    tag = root + "-" + location
    folder = TMP / tag
    folder.mkdir(exist_ok=True)
    objects = []
    for obj in core:
        if obj.stem in weights.values():
            dst = folder / obj.name
            # Keep all relocations so the linker resolves addresses of weight matrices, biases, and normalization parameters.
            run(
                [
                    "arm-none-eabi-objcopy",
                    "--prefix-alloc-sections",
                    "." + location + "_net",
                    obj,
                    dst,
                ]
            )
            obj = dst
        objects.append(obj)
    result = image(tag, names, opts, objects, weights, tracks, KIT)
    mem = result[2]
    symbols = subprocess.check_output(
        ["arm-none-eabi-nm", folder / "board.elf"], text=True
    )
    addresses = {
        name: int(addr, 16)
        for addr, name in re.findall(r"(?m)^(\w+) . (\w+)$", symbols)
    }
    start = addresses["_" + location + "_net"]
    stop = addresses["_edata" if location == "sram" else "_flash_net_end"]
    low = 0x20000000 if location == "sram" else 0x08000000
    high = low + mem["static_ram" if location == "sram" else "flash"]
    if not low <= start < stop <= high or any(
        not start <= addresses[weights[n]] < stop for n in names
    ):
        raise ValueError((tag, start, stop))
    mem.update(network_bytes=stop - start, network_vma=hex(start))
    return result


def build_images() -> list:
    (KIT / "bin").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        futures = [
            pool.submit(variant, job, loc)
            for mode in MODES
            for job in prepare(mode, "O3", second=True)
            for loc in ("flash", "sram")
            if loc == "flash" or mode == "int8" or "w64" not in job[0]
        ]
        return [f.result() for f in futures]


def verify_pairs(results: list) -> None:
    with (KEEP / "expected.csv").open() as src:
        first = {
            (tag.split("-")[0], name, track): fields
            for tag, name, track, *fields in list(csv.reader(src))[1:]
            if "-O3-" in tag and name.startswith("W")
        }
    covered = set()
    for tag, _, mem, rows in results:
        mode = tag.split("-")[0]
        for _, name, track, *fields in rows:
            key = mode, name, track
            if fields != first[key]:
                raise ValueError((tag, key, fields, first[key]))
            if tag.endswith("-flash"):
                covered.add(key)
        if tag.endswith("-sram"):
            ref = tag.removesuffix("-sram") + "-flash"
            for file in ("trace.bin", "diag.bin"):
                if (TMP / tag / file).read_bytes() != (TMP / ref / file).read_bytes():
                    raise ValueError((tag, ref, file))
        elif "w64" in tag and mode != "int8" and mem["network_bytes"] <= 131072:
            raise ValueError("Re-evaluate W64 SRAM capacity")
    if (
        len(results) != 24
        or len(covered) != 72
        or sum(len(r[3]) for r in results) != 128
    ):
        raise ValueError("Incomplete image or trajectory coverage")


def evidence(results: list) -> None:
    name = "qemu-f411b.tar.gz"
    with tarfile.open(TMP / name, "w:gz", compresslevel=3) as tar:
        tar.add(TMP / "gen-int8/manifest.json", arcname="inputs.json")
        for tag, *_ in results:
            for filename in (
                "trace.bin",
                "diag.bin",
                "diag.log",
                "board.map",
                "bench.su",
                "result.su",
            ):
                tar.add(TMP / tag / filename, arcname=tag + "/" + filename)
    (TMP / name).replace(KEEP / name)


def package(results: list) -> None:
    from mac.capture import intel_hex

    images = {}
    for tag, info, _, _ in results:
        binary = KIT / "bin" / (tag + ".bin")
        hexfile = TMP / tag / "kit.hex"
        hexfile.write_bytes(intel_hex(binary.read_bytes()))
        check = TMP / tag / "kit.bin"
        run(["arm-none-eabi-objcopy", "-I", "ihex", "-O", "binary", hexfile, check])
        if digest(check) != info["bin"]:
            raise ValueError(tag)
        binary.with_suffix(".hex").replace(TMP / tag / "objcopy.hex")
        images[tag] = dict(info, hex=digest(hexfile))
    expected = KIT / "expected.csv"
    with expected.open("w") as out:
        w = csv.writer(out)
        w.writerow("build method track steps status crc32".split())
        for _, _, _, rows in results:
            w.writerows(rows)
    shutil.copyfile(expected, KEEP / "expected-f411b.csv")
    manifest = dict(round2=True, images=images, expected=digest(expected))
    (KIT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    archive(KIT)


def main() -> None:
    configure(second=True)
    results = build_images()
    verify_pairs(results)
    save("memory-f411b.csv", [r[2] for r in results])
    package(results)
    evidence(results)


if __name__ == "__main__":
    main()
