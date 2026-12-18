"""Run with PYTHONPATH=../h753 python3 package.py to reuse benchmark and per-step trace protocols."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import struct
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import build
from mac import package as v1

HERE = Path(__file__).resolve().parent
REFERENCE = Path(os.environ.get("POLICYKF_H753_OUT", build.BUILD_ROOT / "h753")).resolve()
H753_MAC_REF = Path(
    os.environ.get("POLICYKF_H753_MAC_OUT", build.BUILD_ROOT / "h753-mac")
).resolve()
DEPS = Path(os.environ.get("POLICYKF_MCU_DEPS", build.BUILD_ROOT / "deps")).resolve()
OUT = Path(os.environ.get("POLICYKF_H743_OUT", build.BUILD_ROOT / "h743pro")).resolve()
KIT = OUT / "mac-kit-h743pro"
USB = DEPS / "tinyusb-0.18.0/src"
ST = DEPS / "cmsis-device-h7-1.10.5"
CORE = DEPS / "CMSIS_5-5.9.0/CMSIS/Core/Include"
DSP = DEPS / "CMSIS-DSP-1.16.2"
NN = DEPS / "CMSIS-NN-7.0.0"
NN_SOURCES = [
    NN / "Source/FullyConnectedFunctions/arm_fully_connected_s16.c",
    NN / "Source/NNSupportFunctions/arm_nn_vec_mat_mult_t_s16.c",
]
ACCEL = ["cmsis-O3", "pack4-O3"]
TAGS = [*v1.TAGS, "mixed-O2", "mixed-O3", *ACCEL]
METHODS = {"W16-L2-resln-2026311101": 15, "AORKF": 10}
FLASH = "0x08000000"
build.OUT = v1.OUT = OUT
v1.KIT = KIT


def setup() -> None:
    build.require_build_env()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "commands.log").write_text("")
    (OUT / "include").mkdir(exist_ok=True)
    shutil.copyfile(build.B / "include/policykf_ext.h", OUT / "include/policykf_ext.h")


def methods(tag: str) -> dict:
    if tag == "int8-O3":
        return {}
    return (
        METHODS
        if tag in v1.TAGS
        else {k: v for k, v in METHODS.items() if k.startswith("W")}
    )


def flags(tag: str) -> list:
    precision, opt = tag.split("-")
    return [
        "-std=c99",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-stringop-overflow",
        "-ffunction-sections",
        "-fdata-sections",
        "-I",
        build.C / "include",
        "-I",
        OUT / "include",
        "-I",
        build.B / "bench",
        "-I",
        build.HERE,
        "-I",
        HERE,
        *(["-DPOLICYKF_REAL_FLOAT", "-Wdouble-promotion"] if precision == "fp32" else []),
        *(["-DPOLICYKF_NET_FLOAT", "-Wdouble-promotion"] if tag not in v1.TAGS else []),
        *(
            ["-DPOLICYKF_DOT_CMSIS", "-isystem", CORE, "-isystem", DSP / "Include"]
            if precision == "cmsis"
            else []
        ),
        *(["-DPOLICYKF_DOT_PACK4"] if precision == "pack4" else []),
        *(
            ["-DPOLICYKF_NET_INT8", "-isystem", NN / "Include"]
            if precision == "int8"
            else []
        ),
        f"-{opt}",
        f'-DBUILD_TAG="{tag}"',
        "-DMAC_KIT",
    ]


def simulate(tag: str) -> None:
    folder = OUT / tag
    build.simulate(folder)
    if tag not in v1.TAGS:
        v1.expected(tag)
        print(tag, "QEMU status PASS", flush=True)
        return
    if (folder / "qemu.bin").read_bytes() != (
        REFERENCE / tag / "qemu.bin"
    ).read_bytes():
        raise ValueError(f"{tag} per-step trace differs from H753")
    print(tag, "QEMU byte comparison PASS", flush=True)


def scalar_check(objects: list[Path]) -> None:
    """Independently compare CMSIS-NN DSP and the host scalar branch under the same Arm FP environment."""
    folder = OUT / "scalar"
    folder.mkdir(exist_ok=True)
    opts = [*flags("int8-O3"), "-U__ARM_FEATURE_DSP"]
    src = NN_SOURCES[1]
    scalar = compile_one(folder, src, opts)
    build.link_arm(
        folder / "trace.elf",
        [scalar if obj.stem == src.stem else obj for obj in objects],
        0,
    )
    build.simulate(folder)
    if (folder / "qemu.bin").read_bytes() != (OUT / "int8-O3/qemu.bin").read_bytes():
        raise ValueError("CMSIS-NN scalar and DSP traces differ")
    print("QEMU CMSIS-NN scalar == DSP PASS", flush=True)


def benchmarks() -> dict:
    linked = {}
    with ThreadPoolExecutor(8) as pool:
        jobs = []
        for tag in TAGS:
            gen = OUT / tag.split("-")[0]
            if tag == "cmsis-O3":
                # Row-major layout matches mixed; host exporter does not need to link Arm CMSIS.
                build.generate(gen, flags("mixed-O3"), networks_only=True)
            elif tag == "int8-O3":
                build.generate(gen, [*flags(tag), *NN_SOURCES], networks_only=True)
            elif tag.endswith("O2") or tag == "pack4-O3":
                build.generate(gen, flags(tag), networks_only=tag not in v1.TAGS)
            models = json.loads((gen / "manifest.json").read_text())["models"]
            nets = [gen / (m["symbol"] + ".c") for m in models]
            folder = OUT / tag
            folder.mkdir(exist_ok=True)
            arm = folder / "arm"
            objects = build.compile_objects(
                arm,
                gen,
                flags(tag),
                build.ARM,
                [
                    build.HERE / "startup.S",
                    build.HERE / "trace.c",
                    HERE / "power.S",
                    *(
                        [DSP / "Source/MatrixFunctions/arm_mat_vec_mult_f32.c"]
                        if tag == "cmsis-O3"
                        else []
                    ),
                    *(NN_SOURCES if tag == "int8-O3" else []),
                    *(gen / f"cases_{key}.c" for key in ["all", *methods(tag)]),
                    *nets,
                ],
            )
            common = [
                o
                for o in objects
                if not o.stem.startswith(("net_", "cases_"))
                and o.stem not in ("trace", "power")
            ]
            linked[tag] = {}
            for key in ["all", *methods(tag)]:
                weights = [
                    arm / n.with_suffix(".o").name
                    for m, n in zip(models, nets)
                    if key in ("all", m["name"])
                ]
                linked[tag][key] = [*common, *weights, arm / f"cases_{key}.o"]
            build.link_arm(
                folder / "trace.elf", [*linked[tag]["all"], arm / "trace.o"], 0
            )
            jobs.append(pool.submit(simulate, tag))
        for job in jobs:
            job.result()
    if "int8-O3" in linked:
        scalar_check([*linked["int8-O3"]["all"], OUT / "int8-O3/arm/trace.o"])
    return linked


def compile_one(path: Path, src: Path, opts: list) -> Path:
    obj = path / (src.stem + ".o")
    build.run([*build.ARM, *opts, "-c", src, "-o", obj])
    return obj


def platform() -> list:
    directory = OUT / "platform"
    directory.mkdir(exist_ok=True)
    opts = [
        *flags("fp64-O2"),
        "-DSTM32H743xx",
        "-I",
        USB,
        "-isystem",
        CORE,
        "-isystem",
        ST / "Include",
    ]
    dwc = USB / "portable/synopsys/dwc2"
    sources = [
        HERE / "board.c",
        HERE / "descriptors.c",
        HERE / "result.c",
        USB / "tusb.c",
        USB / "device/usbd.c",
        USB / "device/usbd_control.c",
        USB / "class/cdc/cdc_device.c",
        USB / "common/tusb_fifo.c",
        dwc / "dcd_dwc2.c",
        dwc / "dwc2_common.c",
    ]
    return [compile_one(directory, src, opts) for src in sources]


def diag(tag: str, objects: list) -> None:
    folder = OUT / tag
    opts = [*flags(tag), "-DQEMU_DIAGNOSTIC"]
    bench = compile_one(folder, HERE / "bench.c", opts)
    result = compile_one(folder, HERE / "result.c", opts)
    elf = folder / "diag.elf"
    build.link_arm(elf, [*objects, bench, result], 0)
    with (folder / "diag.log").open("wb") as log:
        build.run([*build.QEMU, elf], stderr=log, timeout=300)
    if tag not in v1.TAGS:
        lines = (folder / "diag.log").read_text().splitlines()
        observed = [r[:5] + [int(r[9])] for r in csv.reader(lines[1:-1])]
        expected = [[a, b, c, str(d), e, f] for a, b, c, d, e, f in v1.expected(tag)]
        if lines[-1] != "H743PRO_DONE" or observed != expected:
            raise ValueError(f"{tag} diagnostic CRC differs from per-step trace")
        print(tag, "QEMU CSV PASS", flush=True)
        return
    original = (H753_MAC_REF / tag / "diag.log").read_bytes()
    if (folder / "diag.log").read_bytes() != original.replace(
        b"H753_DONE", b"H743PRO_DONE"
    ):
        raise ValueError(f"{tag} diagnostic pass differs from v1")
    print(tag, "QEMU CSV PASS", flush=True)


def firmware(linked: dict) -> None:
    support = platform()
    arm = OUT / TAGS[0] / "arm"
    opts = flags("fp64-O2")
    smoke = compile_one(OUT, HERE / "smoke.c", opts)
    bench = compile_one(arm, HERE / "bench.c", opts)
    build.link_arm(
        OUT / "smoke.elf",
        [arm / "startup.o", arm / "power.o", smoke, bench, *support],
        FLASH,
    )
    test = compile_one(OUT / "platform", HERE / "smoke.c", [*opts, "-DQEMU"])
    build.link_arm(OUT / "smoke-qemu.elf", [arm / "startup.o", test], 0)
    build.run([*build.QEMU, OUT / "smoke-qemu.elf"], timeout=10)
    print("QEMU smoke FP64 PASS", flush=True)
    with ThreadPoolExecutor(8) as pool:
        jobs = []
        for tag, methods in linked.items():
            arm = OUT / tag / "arm"
            bench = compile_one(arm, HERE / "bench.c", flags(tag))
            for name, objects in methods.items():
                dest = OUT / tag / (name + ".elf")
                build.link_arm(
                    dest, [*objects, bench, arm / "power.o", *support], FLASH
                )
            jobs.append(pool.submit(diag, tag, methods["all"]))
        for job in jobs:
            job.result()


def check_disassembly(dis: str, name: str, entrypoint: str = "main") -> None:
    def body(symbol: str) -> str:
        return dis.split(f"<{symbol}>:\n", 1)[1].split("\n\n", 1)[0]

    reset = body("Reset_Handler")
    early = "".join(
        body(fn)
        for fn in (
            "power_on",
            "early_boot",
            "stop_interrupts",
            "__NVIC_SystemReset",
            "boot_fault",
            "delay",
        )
    )
    if (
        re.search(r"\tv[a-z]", early + reset)
        or set(re.findall(r"\tbl\s+\w+ <(.*?)>", early))
        - {"stop_interrupts", "__NVIC_SystemReset", "delay"}
        or not re.search(rf"0xf00000.*?str.*?dsb.*?isb.*?<{entrypoint}>", reset, re.S)
        or "e000ed88" not in body("fault")
    ):
        raise ValueError(f"{name} pre-FPU call or CPACR barrier anomaly")
    # Verify startup, single IRQ-enable point, timing functions, and peripheral call sites under the pinned toolchain.
    entry = body("early_boot")
    if not (
        "cpsid" in body("Reset_Handler")
        and "<power_on>" in body("Reset_Handler")
        and "<early_boot>" in body("power_on")
        and "<boot_fault>" in body("power_on")
        and body("board_init").count("<boot_fault>") == 11
        and "<__NVIC_SystemReset>" in entry
        and dis.count("cpsie") == 1
        and "1ff09800" in entry
        and re.search(r"MSP, r1\n.*cpsie\s+i\n.*bx\s+r2", entry)
        and "PRIMASK" in body("finish")
        and "<publish>" in body("finish")
        and "<tusb_rhport_init>" in body("publish")
        and "<dcd_int_handler>" in body("publish")
    ):
        raise ValueError(f"{name} startup, ROM, or USB disassembly anomaly")
    if name == "int8-O3" and not (
        "<arm_nn_vec_mat_mult_t_s16>" in body("arm_fully_connected_s16")
        and "smlad" in body("arm_nn_vec_mat_mult_t_s16")
    ):
        raise ValueError("CMSIS-NN s16 DSP kernel not used")
    if name != "smoke":
        timing = body("once")
        if not (
            "e0001000" in timing
            and "40000000" in timing
            and "PRIMASK" in body("begin")
            and "<once>" in body("visit")
        ):
            raise ValueError(f"{name} DWT/TIM2 or interrupt mask anomaly")
        for symbol in ("once", "visit", "send", "begin"):
            if re.search(r"<(?:publish|tusb_|tud_|dcd_|uart_)", body(symbol)):
                raise ValueError(f"{name} {symbol} triggered output prematurely")


def check_layout(elf: Path, binary: Path) -> None:
    layout = elf.with_suffix(".map").read_text()
    sections = {
        key: (int(addr, 16), int(size, 16))
        for key, addr, size in re.findall(
            r"^\.(text|data|bss|stack|noinit)\s+(0x\w+)\s+(0x\w+)", layout, re.M
        )
    }
    sp, entry = struct.unpack_from("<II", binary.read_bytes())
    base, length = sections["text"]
    data, size = sections["data"]
    bss, zero = sections["bss"]
    low, stack = sections["stack"]
    if not (
        base == int(FLASH, 16)
        and base < entry < base + length
        and entry & 1
        and data == 0x20000000
        and data + size <= bss
        and bss + zero == low
        and stack == 32768
        and sp == low + stack
        and sp + 16 <= 0x20020000
        and sections["noinit"] == (sp, 16)
        and all(x % 8 == 0 for pair in sections.values() for x in pair)
    ):
        raise ValueError(f"{elf} vector table or DTCM layout anomaly {sections}")


def image(name: str, tag: str, elf: Path, rows: int, seconds: int) -> dict:
    # Reuse v1 vector table, DTCM stack, and Flash boundary checks.
    raw = v1.image(name, tag, elf, rows, seconds)
    binary = KIT / raw["file"]
    check_layout(elf, binary)
    ihex = binary.with_suffix(".hex")
    build.run(["arm-none-eabi-objcopy", "-O", "ihex", elf, ihex])
    decoded = elf.with_suffix(".roundtrip")
    build.run(["arm-none-eabi-objcopy", "-I", "ihex", "-O", "binary", ihex, decoded])
    if decoded.read_bytes() != binary.read_bytes() or not ihex.read_bytes().startswith(
        b":020000040800F2"
    ):
        raise ValueError(f"{name} HEX address or readback content anomaly")
    with elf.with_suffix(".dis").open("w") as out:
        build.run(["arm-none-eabi-objdump", "-d", elf], stdout=out)
    check_disassembly(elf.with_suffix(".dis").read_text(), name)
    return dict(
        build=tag,
        serial_lines=rows + 2,
        end="H743PRO_DONE",
        estimated_seconds=seconds,
        bin=dict(file=raw["file"], sha256=raw["sha256"]),
        hex=dict(
            file=str(ihex.relative_to(KIT)),
            sha256=hashlib.sha256(ihex.read_bytes()).hexdigest(),
        ),
    )


def package(version: str) -> None:
    (KIT / "bin").mkdir(parents=True, exist_ok=True)
    images = {"smoke": image("smoke", "smoke", OUT / "smoke.elf", 1, 3)}
    expected = KIT / "expected.csv"
    with expected.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["build", "method", "track", "steps", "status", "crc32"])
        for tag in TAGS:
            rows = v1.expected(tag)
            writer.writerows(rows)
            seconds = 300 if tag.startswith("fp64") else 180
            images[tag] = image(tag, tag, OUT / tag / "all.elf", len(rows), seconds)
            for method, estimate in methods(tag).items():
                key = f"{tag}-{method}"
                images[key] = image(
                    key, tag, OUT / tag / (method + ".elf"), 4, estimate
                )
    if "fp64-O2" in TAGS and not expected.read_bytes().startswith(
        (H753_MAC_REF / "mac-kit/expected.csv").read_bytes()
    ):
        raise ValueError("Expected values differ from H753")
    manifest = dict(
        default=["smoke", *(tag for tag in TAGS if not tag.startswith("fp32-"))],
        expected_sha256=hashlib.sha256(expected.read_bytes()).hexdigest(),
        images=images,
    )
    (KIT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    files = ["run.sh", "capture.py", "device.json.example", "README-mac.md"]
    for filename in files:
        source = HERE / "mac" / filename
        shutil.copy2(source, KIT / filename)
    notices = set()
    for subdir in [
        "common",
        "device",
        "class/cdc",
        "portable/synopsys/dwc2",
        "osal",
        ".",
    ]:
        for src in (USB / subdir).glob("*.[ch]"):
            for line in src.read_text().splitlines():
                if "Copyright (c)" in line:
                    notices.add(line[line.index("Copyright (c)") :].strip())
    (KIT / "LICENSES.txt").write_text(
        "TinyUSB 0.18.0\n"
        + "\n".join(sorted(notices))
        + "\n"
        + (USB.parent / "LICENSE").read_text()
        + "\nCMSIS Core 5.9.0 / CMSIS Device H7 1.10.5\n"
        + "Copyright (c) 2009-2021 Arm Limited. All rights reserved.\n"
        + "Copyright (c) 2019 STMicroelectronics. All rights reserved.\n"
        + (ST / "LICENSE.md").read_text()
        + (
            ""
            if "int8-O3" in TAGS
            else "\nCMSIS-DSP 1.16.2 (arm_mat_vec_mult_f32)\n"
            + "Copyright (C) 2010-2021 ARM Limited or its affiliates. All rights reserved.\n"
            + (DSP / "LICENSE").read_text()
        )
        + (
            "\nCMSIS-NN 7.0.0\n"
            if version == "v3b"
            else "\nCMSIS-NN 7.0.0 (offline gate only, not linked into firmware)\n"
        )
        + "Copyright 2010-2024 Arm Limited and/or its affiliates.\n"
        + (DEPS / "CMSIS-NN-7.0.0/LICENSE").read_text()
    )
    files += ["LICENSES.txt", "manifest.json", "expected.csv"]
    files += [spec[fmt]["file"] for spec in images.values() for fmt in ("hex", "bin")]
    with tarfile.open(OUT / f"mac-kit-h743pro-{version}.tar.gz", "w:gz") as archive:
        for name in files:
            archive.add(KIT / name, arcname=f"{KIT.name}/{name}")
    print(
        f"{len(images)} HEX/BIN pairs and {len(expected.read_text().splitlines()) - 1} expected records PASS"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3b", action="store_true", help="Build only smoke and int8-O3")
    args = parser.parse_args()
    if args.v3b:
        TAGS = ["int8-O3"]
        OUT = build.OUT = v1.OUT = Path(
            os.environ.get("POLICYKF_H743_V3B_OUT", OUT / "v3b")
        ).resolve()
        KIT = v1.KIT = OUT / "mac-kit-h743pro-v3b"
    setup()
    firmware(benchmarks())
    package("v3b" if args.v3b else "v3")
