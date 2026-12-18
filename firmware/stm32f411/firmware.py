"""Build F411 firmware and independently verify raw traces, per-step CRCs, and serial CSV output."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tarfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import build
import generate
import inputs
import numpy as np
from accuracy import HERE, OUT, TMP, VB, flags, save, setup
from package import DEPS, NN, NN_SOURCES

KEEP = OUT / "keep"
KIT = TMP / "mac-kit-f411"
TOOLS = build.TOOLS
ARM = [
    "arm-none-eabi-gcc",
    "-mcpu=cortex-m4",
    "-mthumb",
    "-mfloat-abi=hard",
    "-mfpu=fpv4-sp-d16",
    *(
        [
            "-isystem",
            TOOLS / "include/newlib",
            "-L",
            TOOLS / "lib/arm-none-eabi/newlib/thumb/v7e-m+fp/hard",
        ]
        if TOOLS
        else []
    ),
]
QEMU = [
    "qemu-system-arm",
    "-M",
    "netduinoplus2",
    "-nographic",
    "-monitor",
    "none",
    "-serial",
    "none",
    "-semihosting-config",
    "enable=on,target=native",
    "-kernel",
]
REFERENCE = Path(os.environ.get("POLICYKF_H743_OUT", build.BUILD_ROOT / "h743pro")).resolve()
run = build.run


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_one(folder: Path, src: Path, opts: list, name: str = "") -> Path:
    obj = folder / ((name or src.stem) + ".o")
    extra = []
    if src.stem == "policykf_dispatch":
        extra = ["-Dposix_memalign=bench_memalign", "-Dmalloc=bench_malloc"]
    if src.stem == "policykf_net":
        extra = ["-Wno-error=aggressive-loop-optimizations"]
    run([*ARM, *opts, *extra, "-c", src, "-o", obj])
    return obj


def link(folder: Path, name: str, objs: list) -> Path:
    elf = folder / (name + ".elf")
    run(
        [
            *ARM,
            "-nostartfiles",
            "-T",
            HERE / "layout.ld",
            f"-Wl,--gc-sections,-Map={folder / name}.map",
            *objs,
            "-lm",
            "-lc",
            "-lnosys",
            "-o",
            elf,
        ]
    )
    return elf


def simulate(elf: Path) -> bytes:
    with (
        elf.with_suffix(".bin").open("wb") as out,
        elf.with_suffix(".log").open("wb") as err,
    ):
        run([*QEMU, elf], stdout=out, stderr=err, timeout=300)
    return elf.with_suffix(".bin").read_bytes()


def verify(
    folder: Path, tag: str, names: list, tracks: list, data: bytes, crcs: bytes
) -> tuple:
    lines = (folder / "diag.log").read_text().splitlines()
    if lines[-1] != "F411_DONE" or not lines[-2].startswith("STACK_FREE,"):
        raise ValueError(lines[-2:])
    free = int(lines[-2].split(",")[1])
    if not 4096 <= free < 32768:
        raise ValueError(free)
    offset = count = 0
    rows = []
    for name in names:
        stride = 84 if name in VB else 124
        for track in tracks:
            (init,) = struct.unpack_from("<i", data, offset)
            if init != (-1 if name == "ASTF" else 0):
                raise ValueError((tag, name, init))
            crc = zlib.crc32(data[offset : offset + 4])
            offset += 4
            for step in range(0 if init else track["steps"]):
                if struct.unpack_from("<i", data, offset)[0]:
                    raise ValueError((name, track, step))
                crc = zlib.crc32(data[offset : offset + stride], crc)
                offset += stride
                if crc != struct.unpack_from("<I", crcs, count * 4)[0]:
                    raise ValueError((tag, name, track, step, crc))
                count += 1
            rows.append(
                [
                    tag,
                    name,
                    track["name"],
                    str(track["steps"]),
                    "ECONFIG" if init else "OK",
                    str(crc),
                ]
            )
    if offset != len(data) or 4 * count != len(crcs):
        raise ValueError("Record length mismatch")
    actual = list(csv.reader(lines[1:-2]))
    if [r[:5] + r[9:] for r in actual] != rows or any(len(r) != 10 for r in actual):
        raise ValueError(f"{tag} CSV mismatch")
    return rows, count, free


def image(
    tag: str,
    names: list,
    opts: list,
    core: list,
    weights: dict,
    tracks: list,
    kit: Path = KIT,
) -> tuple:
    folder = TMP / tag
    folder.mkdir(exist_ok=True)
    generate.cases_file(folder / "cases.c", [(n, weights.get(n)) for n in names])
    opts = [*opts, f'-DBUILD_TAG="{tag}"']
    common = [*core, compile_one(folder, folder / "cases.c", opts)]
    board = [
        compile_one(folder, HERE / src, opts)
        for src in ("board.c", "bench.c", "result.c")
    ]
    elf = link(folder, "board", common + board)
    binary = kit / "bin" / (tag + ".bin")
    hexfile = binary.with_suffix(".hex")
    for fmt, dst in (("binary", binary), ("ihex", hexfile)):
        run(["arm-none-eabi-objcopy", "-O", fmt, elf, dst])
    run(
        [
            "arm-none-eabi-objcopy",
            "-I",
            "ihex",
            "-O",
            "binary",
            hexfile,
            folder / "roundtrip",
        ]
    )
    raw = binary.read_bytes()
    sp, reset = struct.unpack_from("<II", raw)
    if not (
        raw == (folder / "roundtrip").read_bytes()
        and len(raw) <= 384 * 1024
        and sp == 0x20020000
        and reset & 1
        and 0x08000000 < reset < 0x08000000 + len(raw)
    ):
        raise ValueError((tag, len(raw), sp, reset))
    dis = subprocess.check_output(["arm-none-eabi-objdump", "-d", elf], text=True)
    (folder / "board.dis").write_text(dis)
    boot = dis.split("<Reset_Handler>:", 1)[1].split("<main>", 1)[0]
    if (
        re.search(r"\tv\w+", boot)
        or "isb" not in boot
        or "dsb" not in boot
        or "bkpt" in dis
    ):
        raise ValueError("Startup path or semihosting error")
    if "int8" in tag and "smlad" not in dis:
        raise ValueError("SMLAD instruction not generated")
    nm = subprocess.check_output(["arm-none-eabi-nm", elf], text=True)
    ram = int(re.search(r"(?m)^(\w+) . _ebss$", nm)[1], 16) - 0x20000000
    trace = link(
        folder, "trace", common + [compile_one(folder, build.HERE / "trace.c", opts)]
    )
    data = simulate(trace)
    if "int8" in tag:
        alt = compile_one(
            folder, NN_SOURCES[-1], [*opts, "-U__ARM_FEATURE_DSP"], "scalar"
        )
        scalar = [alt if p.stem == NN_SOURCES[-1].stem else p for p in common]
        if simulate(link(folder, "scalar", scalar + [folder / "trace.o"])) != data:
            raise ValueError("CMSIS-NN DSP and scalar results differ")
    diag = [
        compile_one(folder, HERE / src, [*opts, "-DQEMU_DIAGNOSTIC"], "diag_" + src)
        for src in ("bench.c", "result.c")
    ]
    crcs = simulate(link(folder, "diag", common + diag))
    rows, count, free = verify(folder, tag, names, tracks, data, crcs)
    info = dict(rows=len(rows), hex=digest(hexfile), bin=digest(binary))
    mem = dict(
        image=tag,
        flash=len(raw),
        static_ram=ram,
        stack=32768,
        ram_free=131072 - 32768 - ram,
        qemu_stack_free=free,
        rows=len(rows),
        steps=count,
    )
    print(mem, flush=True)
    return tag, info, mem, rows


def prepare(mode: str, opt: str, *, second: bool = False) -> list:
    gen = TMP / ("gen-" + mode)
    folder = TMP / ("obj-" + mode + opt)
    folder.mkdir(exist_ok=True)
    opts = [
        *flags(mode),
        "-Wno-stringop-overflow",
        "-ffunction-sections",
        "-fdata-sections",
        "-fstack-usage",
        "-DMAC_KIT",
        "-" + opt,
    ]
    if second or opt == "O2" or mode == "int8":
        build.generate(
            gen, [*opts, *(NN_SOURCES if mode == "int8" else [])], networks_only=True
        )
    manifest = json.loads((gen / "manifest.json").read_text())
    ref = json.loads((REFERENCE / "fp32/manifest.json").read_text())
    if manifest != dict(ref, vb=[]) or ref["vb"] != list(VB):
        raise ValueError("Trajectories or model differ from v3")
    weights = {m["name"]: m["symbol"] for m in manifest["models"]}
    groups = {
        "small": list(weights)[:4],
        "w64a": list(weights)[4:5],
        "w64b": list(weights)[5:],
    }
    if mode == "int8":
        groups = {"all": list(weights)}
    if mode == "fp32":
        groups["vb"] = list(VB)
    if second:
        names = list(weights)
        groups = {"w16": names[:2], "w64a": names[4:5], "w64b": names[5:]}
        if mode == "int8":
            groups["w32"] = names[2:4]
        else:
            groups.update(w32a=names[2:3], w32b=names[3:4])
    sources = [
        *build.SOURCES,
        HERE / "startup.S",
        gen / "inputs.c",
        *(gen / (w + ".c") for w in weights.values()),
    ]
    if mode == "int8":
        sources += NN_SOURCES
    # In network images, generic P7 dispatch still references unexecuted baselines; compact only those unused functions.
    unused = [
        p
        for p in build.SOURCES
        if p.parent.name == "src"
        and p.stem not in ("policykf_net", "policykf_learned", "policykf_mat", "policykf_model")
    ]
    with ThreadPoolExecutor(8) as pool:
        objs = list(pool.map(lambda p: compile_one(folder, p, opts), sources))
        compact = {
            p: pool.submit(compile_one, folder, p, [*opts, "-Os"], p.stem + "_unused")
            for p in unused
        }
    jobs = []
    for key, names in groups.items():
        core = [
            compact[p].result() if key != "vb" and p in compact else obj
            for p, obj in zip(sources, objs)
            if p.stem not in weights.values()
            or p.stem in [weights.get(n) for n in names]
        ]
        jobs.append(
            (f"{mode}-{opt}-{key}", names, opts, core, weights, manifest["tracks"])
        )
    return jobs


def compare_m7(raw: bytes, opt: str) -> None:
    """Different multilibs do not guarantee bit-identical floating-point ULP; preserve per-trajectory diffs and verify status and length."""
    m7 = (REFERENCE / ("fp32-" + opt) / "qemu.bin").read_bytes()
    config = json.loads((REFERENCE / "fp32/manifest.json").read_text())
    truth = {
        t["name"]: inputs.selection(t["family"], 0, 1)[0].truth()[:, :2]
        for t in config["tracks"]
    }
    offset = 0
    rows = []
    for name in [m["name"] for m in config["models"]] + config["vb"]:
        width = 21 if name in VB else 31
        for track in config["tracks"]:
            if raw[offset : offset + 4] != m7[offset : offset + 4]:
                raise ValueError("M7 initialization status mismatch")
            offset += 4
            if name == "ASTF":
                continue
            n = track["steps"]
            a, b = [
                np.frombuffer(x, "<f4", width * n, offset).reshape(n, width)
                for x in (raw, m7)
            ]
            if not np.isfinite([a, b]).all() or not np.array_equal(a[:, 0], b[:, 0]):
                raise ValueError((name, track))
            ref = truth[track["name"]]
            p, q = [
                np.sqrt(np.mean(np.sum((x[:, 1:3] - ref) ** 2, axis=1))) for x in (a, b)
            ]
            rows.append(
                dict(
                    method=name,
                    track=track["name"],
                    steps=n,
                    changed=int(np.any(a.view("u4") != b.view("u4"), axis=1).sum()),
                    m4_m=p,
                    m7_m=q,
                    delta_m=p - q,
                )
            )
            offset += width * n * 4
    if not len(raw) == offset == len(m7):
        raise ValueError("M7 record length mismatch")
    save("cross-" + opt + ".csv", rows)


def archive(kit: Path = KIT) -> None:
    docs = "README-mac.md"
    for name in ("capture.py", "run.sh", "device.json.example", docs):
        shutil.copy2(
            HERE / "mac" / name, kit / ("README-mac.md" if name == docs else name)
        )
    newlib_candidates = [
        *(
            [TOOLS / "share/doc/libnewlib-arm-none-eabi/copyright"]
            if TOOLS is not None
            else []
        ),
        Path("/usr/share/doc/libnewlib-arm-none-eabi/copyright"),
    ]
    newlib_notice = next(
        (p.read_text() for p in newlib_candidates if p.is_file()),
        "See system Newlib license notice.\n",
    )
    (kit / "LICENSES.txt").write_text(
        "CMSIS-NN 7.0.0 (Arm)\n"
        + (NN / "LICENSE").read_text()
        + "\nNewlib\n"
        + newlib_notice
    )
    name = kit.name + ".tar.gz"
    with tarfile.open(TMP / name, "w:gz") as tar:
        tar.add(kit, arcname=kit.name)
    (TMP / name).replace(KEEP / name)
    (KEEP / (name + ".sha256")).write_text(f"{digest(KEEP / name)}  {name}\n")


def configure(second: bool = False) -> None:
    setup(second)
    build.setup_tools()
    if (
        digest(DEPS / "CMSIS-NN.tgz")
        != "cc2c0eb090d38bc4d42f87a6f789aa2497039510116e8defa1d5ff95e20981c7"
    ):
        raise ValueError("CMSIS-NN SHA")


def main() -> None:
    configure()
    (KIT / "bin").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        futures = [
            pool.submit(image, *job)
            for mode in ("fp32", "pack4", "int8")
            for opt in (("O3",) if mode == "int8" else ("O2", "O3"))
            for job in prepare(mode, opt)
        ]
        results = [f.result() for f in futures]
    images = {tag: info for tag, info, _, _ in results}
    for tag in images:
        if (
            "O2" in tag
            and (TMP / tag / "trace.bin").read_bytes()
            != (TMP / tag.replace("O2", "O3") / "trace.bin").read_bytes()
        ):
            raise ValueError(f"{tag} differs from O3")
    for opt in ("O2", "O3"):
        raw = b"".join(
            (TMP / tag / "trace.bin").read_bytes()
            for tag in images
            if tag.startswith("fp32-" + opt)
        )
        compare_m7(raw, opt)
    save("memory.csv", [r[2] for r in results])
    with (KIT / "expected.csv").open("w") as out:
        w = csv.writer(out)
        w.writerow("build method track steps status crc32".split())
        for _, _, _, rows in results:
            w.writerows(rows)
    shutil.copyfile(KIT / "expected.csv", KEEP / "expected.csv")
    (KIT / "manifest.json").write_text(
        json.dumps(dict(images=images, expected=digest(KIT / "expected.csv")), indent=2)
        + "\n"
    )
    archive()


if __name__ == "__main__":
    main()
