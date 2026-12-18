"""H743PRO v4: reuse validated v3/v3b numeric objects and per-step traces for independent linking, verification, and packaging."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_FW = Path(__file__).resolve().parents[1]
for _p in (_FW / "stm32h743", _FW / "stm32h753", _FW.parent / "c/tests/python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build  # noqa: E402
import generate  # noqa: E402
import package as h7  # noqa: E402

OUT = Path(os.environ.get("POLICYKF_H743_V4_OUT", build.BUILD_ROOT / "h743pro-v4")).resolve()
KIT = OUT / "mac-kit-h743pro-v4"
REF = {
    "pack4": h7.OUT,
    "int8": Path(os.environ.get("POLICYKF_H743_V3B_OUT", h7.OUT / "v3b")).resolve(),
}
# All placements in a group use the same networks and order: two seeds each for W16, W32, and W64.
GROUPS = {
    "pack4": {"w16": [0, 1], "w32a": [2], "w32b": [3], "w64": [4, 5]},
    "int8": {"w16w32": [0, 1, 2, 3], "w64a": [4], "w64b": [5]},
}
REGIONS = {"flash": "FLASH", "axi": "AXI", "dtcm": "RAM"}


def inputs(mode: str) -> tuple[list, list]:
    """Independently verify legacy trace boundaries, contents, and CRCs against the legacy package expected file."""
    root = REF[mode]
    tag = mode + "-O3"
    version = "v3" if mode == "pack4" else "v3b"
    archive = root / f"mac-kit-h743pro-{version}.tar.gz"
    with tarfile.open(archive) as tar:
        path = next(n for n in tar.getnames() if n.endswith("/expected.csv"))
        rows = [
            r
            for r in csv.reader(io.StringIO(tar.extractfile(path).read().decode()))
            if r[0] == tag
        ]
    spec = json.loads((root / mode / "manifest.json").read_text())
    models = spec["models"]
    raw = (root / tag / "qemu.bin").read_bytes()
    offset = 0
    records = []
    for model in models:
        for tr in spec["tracks"]:
            n = tr["steps"]
            end = offset + 4 + n * 244
            data = raw[offset:end]
            row = [tag, model["name"], tr["name"], str(n), "OK", str(zlib.crc32(data))]
            if (
                row != rows[len(records)]
                or data[:4] != bytes(4)
                or any(data[i : i + 4] != bytes(4) for i in range(4, len(data), 244))
            ):
                raise ValueError(row)
            records.append((row, offset, end))
            offset = end
    if offset != len(raw) or len(rows) != len(records) or len(rows) != 24:
        raise ValueError(tag)
    return models, records


def link(elf: Path, objects: list, location: str, board: bool = False) -> None:
    # AN500 has no RAM at 0x24000000; borrow an isolated SSRAM window during emulation.
    alias = elf.with_suffix(".ld")
    axi = "0x24000000" if board else "0x20100000"
    alias.write_text(
        f"MEMORY {{ AXI (rw) : ORIGIN = {axi}, LENGTH = 512K }}\n"
        f'REGION_ALIAS("NET", {REGIONS[location]});\n'
    )
    with elf.with_suffix(".size").open("w") as log:
        build.run(
            [
                *build.ARM,
                "-nostartfiles",
                "-Wl,--wrap=main",
                f"-Wl,--defsym=image_base={h7.FLASH if board else 0}",
                "-T",
                build.HERE / "layout.ld",
                "-T",
                alias,
                "-T",
                h7.HERE / "weights.ld",
                f"-Wl,--gc-sections,--print-memory-usage,-Map={elf.with_suffix('.map')}",
                *objects,
                "-lm",
                "-lc",
                "-lnosys",
                "-o",
                elf,
            ],
            stdout=log,
        )


def board_image(
    folder: Path, objects: list, mode: str, location: str, nets: list
) -> dict:
    elf = folder / "all.elf"
    link(elf, objects, location, board=True)
    binary = folder / "all.bin"
    build.run(["arm-none-eabi-objcopy", "-O", "binary", elf, binary])
    h7.check_layout(elf, binary)
    with elf.with_suffix(".dis").open("w") as log:
        build.run(["arm-none-eabi-objdump", "-d", elf], stdout=log)
    h7.check_disassembly(
        elf.with_suffix(".dis").read_text(),
        "smoke" if not nets else mode + "-O3",
        "__wrap_main",
    )
    symbols = subprocess.check_output(["arm-none-eabi-nm", elf], text=True)
    sym = {
        name: int(addr, 16)
        for addr, name in re.findall(r"(?m)^(\w+) . (\w+)$", symbols)
    }
    start, end, load = (sym[k] for k in ("_weights", "_weights_end", "_load_weights"))
    raw = binary.read_bytes()
    sp = struct.unpack_from("<I", raw)[0]
    dtcm = sp + 16 - 0x20000000
    axi = 0
    if location == "dtcm":
        dtcm = end - 0x20000000
    elif location == "axi":
        axi = end - 0x24000000
    if nets and not (
        start == {"flash": load, "axi": 0x24000000, "dtcm": (sp + 47) & ~31}[location]
        and start < end
        and load % 8 == 0
        and (end - start) % 8 == 0
        and load + end - start == 0x08000000 + len(raw)
        and all(start <= sym[n] < end for n in nets)
    ):
        raise ValueError((folder.name, start, end, load))
    if dtcm > 131072 or axi > 524288 or len(raw) > 2097152:
        raise ValueError(folder.name)
    return dict(
        image=folder.name,
        flash=len(raw),
        dtcm=dtcm,
        axi=axi,
        dtcm_free=131072 - dtcm,
        network=end - start,
        vma=hex(start),
        lma=hex(load),
    )


def variant(job: tuple) -> tuple:
    h7.OUT = build.OUT = OUT
    mode, location, group, models, records, platform = job
    old = mode + "-O3"
    arm = REF[mode] / old / "arm"
    name = f"{old}-{location}-{group}"
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    opts = [
        *h7.flags(old),
        "-DPOLICYKF_FIXED_BUILD_LABEL",
        "-UBUILD_TAG",
        f'-DBUILD_TAG="{name}"',
    ]
    generate.cases_file(folder / "cases.c", [(m["name"], m["symbol"]) for m in models])
    cases = h7.compile_one(folder, folder / "cases.c", opts)
    common = [
        arm / "startup.o",
        arm / "main.o",
        arm / "inputs.o",
        *sorted(arm.glob("policykf_*.o")),
        *sorted(arm.glob("arm_*.o")),
        cases,
    ]
    nets = [m["symbol"] for m in models]
    for net in nets:
        obj = folder / (net + ".o")
        build.run(
            [
                "arm-none-eabi-objcopy",
                "--prefix-alloc-sections",
                ".net",
                arm / obj.name,
                obj,
            ]
        )
        common.append(obj)
    bench = h7.compile_one(folder, h7.HERE / "bench.c", opts)
    mem = board_image(
        folder, [*common, bench, arm / "power.o", *platform], mode, location, nets
    )
    link(
        folder / "trace.elf",
        [*common, arm / "trace.o", OUT / "trace/weights.o"],
        location,
    )
    with (folder / "qemu.bin").open("wb") as log:
        build.run([*build.QEMU, folder / "trace.elf"], stdout=log, timeout=300)
    ref = (arm.parent / "qemu.bin").read_bytes()
    if (folder / "qemu.bin").read_bytes() != b"".join(ref[a:b] for _, a, b in records):
        raise ValueError(name + " does not match original per-step trace")
    diag = folder / "diag"
    diag.mkdir(exist_ok=True)
    bench = h7.compile_one(diag, h7.HERE / "bench.c", [*opts, "-DQEMU_DIAGNOSTIC"])
    link(
        folder / "diag.elf",
        [*common, bench, OUT / "result.o", OUT / "weights.o"],
        location,
    )
    with (folder / "diag.log").open("wb") as log:
        build.run([*build.QEMU, folder / "diag.elf"], stderr=log, timeout=300)
    lines = (folder / "diag.log").read_text().splitlines()
    rows = [[name, *r[1:]] for r, _, _ in records]
    if (
        lines[-1] != "H743PRO_DONE"
        or not lines[-2].startswith("STACK_FREE,")
        or [r[:5] + r[9:] for r in csv.reader(lines[1:-2])] != rows
    ):
        raise ValueError(name + " diagnostic CRC does not match legacy package")
    mem.update(
        stack_free=int(lines[-2].split(",")[1]),
        rows=len(rows),
        steps=sum(int(r[3]) for r in rows),
    )
    return os.getpid(), mem, rows


def prepare() -> tuple:
    h7.OUT = build.OUT = OUT
    h7.setup()
    opts = [
        *h7.flags("fp64-O3"),
        "-DSTM32H743xx",
        "-isystem",
        h7.CORE,
        "-isystem",
        h7.ST / "Include",
    ]
    platform = [*h7.platform(), h7.compile_one(OUT, h7.HERE / "weights.c", opts)]
    (OUT / "trace").mkdir(exist_ok=True)
    h7.compile_one(OUT / "trace", h7.HERE / "weights.c", [*opts, "-DTRACE_ONLY"])
    h7.compile_one(OUT, h7.HERE / "result.c", [*opts, "-DQEMU_DIAGNOSTIC"])
    smoke = OUT / "smoke"
    smoke.mkdir(exist_ok=True)
    arm = REF["pack4"] / "pack4-O3/arm"
    test = h7.compile_one(smoke, h7.HERE / "smoke.c", [*opts, "-DQEMU"])
    build.link_arm(smoke / "test.elf", [arm / "startup.o", test], 0)
    build.run([*build.QEMU, smoke / "test.elf"], timeout=10)
    main = h7.compile_one(smoke, h7.HERE / "smoke.c", opts)
    bench = h7.compile_one(smoke, h7.HERE / "bench.c", opts)
    mem = board_image(
        smoke,
        [arm / "startup.o", arm / "power.o", main, bench, *platform],
        "smoke",
        "flash",
        [],
    )
    mem.update(stack_free="", rows=1, steps=0)
    jobs = []
    for mode, groups in GROUPS.items():
        models, records = inputs(mode)
        for loc in REGIONS:
            for group, ids in groups.items():
                if loc == "dtcm" and mode == "pack4" and group == "w64":
                    continue
                jobs.append(
                    (
                        mode,
                        loc,
                        group,
                        [models[i] for i in ids],
                        [records[4 * i + j] for i in ids for j in range(4)],
                        platform,
                    )
                )
    return mem, jobs


def execute(jobs: list, workers: int) -> list:
    start = time.monotonic()
    results = {}
    pids = set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(variant, job): i for i, job in enumerate(jobs)}
        for task in as_completed(tasks):
            pid, mem, rows = task.result()
            results[tasks[task]] = mem, rows
            pids.add(pid)
            n = len(results)
            elapsed = time.monotonic() - start
            print(
                f"{n}/{len(jobs)} {mem['image']} PASS pid={pid} workers={len(pids)}/{workers} "
                f"{elapsed:.1f}s {n / elapsed:.2f}/s ETA {elapsed * (len(jobs) - n) / n:.1f}s",
                flush=True,
            )
    if len(pids) < 2:
        raise RuntimeError("Multiple worker subprocesses were not observed")
    return [results[i] for i in range(len(jobs))]


def compare_images(results: list) -> None:
    """Within the same group, BIN images may differ only in equal-length labels and pointers into the network region."""
    for mem, _ in results:
        name = mem["image"]
        mode, opt, location, group = name.split("-")
        if location == "flash":
            continue
        base = f"{mode}-{opt}-flash-{group}"
        if (OUT / base / "qemu.bin").read_bytes() != (
            OUT / name / "qemu.bin"
        ).read_bytes():
            raise ValueError(f"{name} does not match Flash per-step trace")
        raw = (OUT / name / "all.bin").read_bytes()
        flash = (OUT / base / "all.bin").read_bytes()

        def label(tag: str) -> bytes:
            return (tag + ",").encode().ljust(32, b"\0")

        if len(raw) != len(flash) or raw.count(label(name)) != 1:
            raise ValueError(name)
        raw = raw.replace(label(name), label(base))
        vma, lma = int(mem["vma"], 16), int(mem["lma"], 16)
        for i, ((actual,), (expected,)) in enumerate(
            zip(struct.iter_unpack("<I", raw), struct.iter_unpack("<I", flash))
        ):
            if actual != expected and not (
                vma <= actual <= vma + mem["network"] and actual - vma == expected - lma
            ):
                raise ValueError((name, hex(i * 4), hex(actual), hex(expected)))
        print(name, "vs Flash BIN + QEMU PASS")


def package(smoke: dict, results: list) -> None:
    KIT.mkdir(exist_ok=True)
    expected = KIT / "expected.csv"
    rows = [row for _, records in results for row in records]
    if len(results) != 20 or len(rows) != 136 or sum(int(r[3]) for r in rows) != 187000:
        raise ValueError("Incomplete image or trajectory coverage")
    with expected.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("build method track steps status crc32".split())
        writer.writerows(rows)
    # Store shared code, trajectories, and weights once in fixed blocks so the capture host can reconstruct BINs using only stdlib.
    blocks = {}
    images = {}
    for mem in [smoke, *(m for m, _ in results)]:
        name = mem["image"]
        data = (OUT / name / "all.bin").read_bytes()
        indices = []
        for i in range(0, len(data), 1024):
            block = data[i : i + 1024].ljust(1024, b"\0")
            indices.append(blocks.setdefault(block, len(blocks)))
        images[name] = dict(
            build=name,
            serial_lines=mem["rows"] + 3,
            end="H743PRO_DONE",
            estimated_seconds=3 if name == "smoke" else 10 + 5 * mem["rows"],
            bin=dict(
                file=f"bin/{name}.bin",
                sha256=hashlib.sha256(data).hexdigest(),
                size=len(data),
                blocks=indices,
            ),
        )
    (KIT / "blocks.bin").write_bytes(b"".join(blocks))
    manifest = dict(
        layout="v4",
        default=list(images),
        images=images,
        expected_sha256=hashlib.sha256(expected.read_bytes()).hexdigest(),
    )
    (KIT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name in ("capture.py", "run.sh", "device.json.example"):
        shutil.copy2(h7.HERE / "mac" / name, KIT / name)
    shutil.copyfile(h7.HERE / "mac/README-mac.md", KIT / "README-mac.md")
    shutil.copyfile(
        REF["int8"] / "mac-kit-h743pro-v3b/LICENSES.txt", KIT / "LICENSES.txt"
    )
    path = KIT.with_suffix(".tar.gz")
    with tarfile.open(path, "w:gz") as tar:
        for file in (
            "run.sh",
            "capture.py",
            "device.json.example",
            "manifest.json",
            "blocks.bin",
            "expected.csv",
            "README-mac.md",
            "LICENSES.txt",
        ):
            tar.add(KIT / file, arcname=f"{KIT.name}/{file}")
    print(path, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error("Configure at least two worker processes according to CPU and memory quota")
    smoke, jobs = prepare()
    if args.pilot:
        execute([j for j in jobs if j[2] == "w32a" and j[1] != "flash"], 2)
        return
    results = execute(jobs, min(len(jobs), args.workers))
    compare_images(results)
    with (OUT / "memory.csv").open("w") as f:
        writer = csv.DictWriter(f, list(smoke))
        writer.writeheader()
        writer.writerows([smoke, *(mem for mem, _ in results)])
    package(smoke, results)


if __name__ == "__main__":
    main()
