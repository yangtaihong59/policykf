#!/usr/bin/env python3
"""Build, QEMU-verify, and package the classic-filter timing firmware.

H743PRO v5: FP64, filter code -O3, platform code -O2 (images smoke, mb, vb17, swrkf).
F411c: FP32 (-DPOLICYKF_REAL_FLOAT), -O3 (images mb, vb17, swrkf).

Every image first runs under QEMU (mps2-an500 for Cortex-M7, netduinoplus2 for Cortex-M4);
the per-step CRC32 values go to expected.csv, which the capture script checks against the board.
Environment variables: see ../README.md, part 4.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import tarfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
BASE = HERE / "baselines"
CAPTURE = HERE / "capture"
MCU_DIR = HERE.parent
REPO_C = MCU_DIR.parent / "c"
H753_DIR = MCU_DIR / "stm32h753"
H743_DIR = MCU_DIR / "stm32h743"
F411_DIR = MCU_DIR / "stm32f411"


def env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


DATA = Path(os.environ.get("POLICYKF_DATA", "data")).expanduser()
BUILD = env_path("POLICYKF_MCU_BUILD", REPO_C / "build/mcu")
WORK = env_path("POLICYKF_CLASSIC_OUT", BUILD / "classic")
# Read-only inputs: four timing trajectories, tuned VB parameters, OIKF/MCKF frozen settings.
TIMING_BIN = env_path("POLICYKF_MCU_TIMING_BIN", DATA / "timing/timing.bin")
TUNED_CSV = env_path("POLICYKF_CLASSIC_TUNED_CSV", DATA / "tuning/all-conditions.csv")
TUNED_REF = env_path("POLICYKF_CLASSIC_TUNED_REF", DATA / "tuning/tuned-timing.csv")
MB_HOME = env_path("POLICYKF_CLASSIC_MB_HOME", DATA / "modelbased/home")
# f411/board.c includes h753/data.h, which names the dispatch header of c/bench.
# The classic kit routes that name to classic_dispatch.h (same include guard) via a generated shim.
SHIM = WORK / "shim"
INPUT_SHA = "5bfb6912a9bbc351c9bb001dd2644a3b6830a5136ffeff12cbae4c5173f24427"

# Toolchain prefix (bin/arm-none-eabi-gcc, include/newlib, lib/arm-none-eabi/newlib, bin/qemu-system-arm).
# Unset: arm-none-eabi-gcc and qemu-system-arm come from PATH, with the compiler's own Newlib.
TOOLS = (
    Path(os.environ["POLICYKF_MCU_TOOLS"]).expanduser()
    if os.environ.get("POLICYKF_MCU_TOOLS")
    else None
)
DEPS = env_path("POLICYKF_MCU_DEPS", BUILD / "deps")  # filled by ../scripts/fetch_deps.sh
USB = DEPS / "tinyusb-0.18.0/src"
ST_H7 = DEPS / "cmsis-device-h7-1.10.5"
CORE = DEPS / "CMSIS_5-5.9.0/CMSIS/Core/Include"

TRACKS = ("YH10", "YH16", "YH21", "YH22")
STEPS = (100, 200, 5000, 200)

PAR_ORDER = {
    "AORKF": ["sigma", "v", "tao_P", "tao_R", "N", "epsilon", "flag"],
    "SSMKF-S": ["sigma", "v", "N", "flag"],
    "SWRKF": ["N", "L", "rou", "omega", "nu", "tao_Q", "tao_R", "epsilon"],
    "ASTF": ["v", "N", "tau", "lambda"],
    "RSTKF": ["N", "v1", "v2", "tao"],
    "SSMKF": ["sigma", "v", "N", "flag"],
    "MORKF": ["sigma", "v", "N", "flag"],
    "RSTKF-YH07": ["N", "v1", "v2", "tao"],
    "RSTKF_fixed": ["N", "v1", "v2"],
    "RSTKF_adaptive": ["N", "v1", "v2", "tao"],
    "STKF": ["N", "tao_P", "tao_R", "a", "b", "c", "d"],
    "mixture_STKF": ["N", "v1", "v2", "pik", "rou", "u0", "alpha0"],
    "st_ghsst": ["N", "w", "v", "tao1", "tao2", "beta2", "sigma2"],
    "sl_ghsst": ["N", "w", "v", "tao1", "tao2", "beta2", "sigma2"],
    "vg_ghsst": ["N", "w", "v", "tao1", "tao2", "beta2", "sigma2"],
    "st_ghvg": ["N", "w", "v", "tao1", "tao2", "beta2", "sigma2"],
    "sl_ghvg": ["N", "w", "v", "tao1", "tao2", "beta2", "sigma2"],
    "vg_ghvg": ["N", "w", "v", "tao1", "tao2", "beta2", "sigma2"],
}

EXT_SRCS = [
    BASE / f"{s}.c"
    for s in "ext ssmkf_joint multi_robust ivbkf vbakf_pr swvakf native_rstkf native_stkf mixture_stkf gsm".split()
]
CORE_SRCS = [
    *sorted((REPO_C / "src").glob("*.c")),
    *EXT_SRCS,
    SRC / "mb_baselines.c",
    BASE / "classic_dispatch.c",
    SRC / "classic_main.c",
]

ARM_M7 = [
    "arm-none-eabi-gcc",
    "-mcpu=cortex-m7",
    "-mthumb",
    "-mfloat-abi=hard",
    "-mfpu=fpv5-d16",
    *(
        [
            "-isystem",
            TOOLS / "include/newlib",
            "-L",
            TOOLS / "lib/arm-none-eabi/newlib/thumb/v7e-m+dp/hard",
        ]
        if TOOLS
        else []
    ),
]
ARM_M4 = [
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

QEMU_M7 = [
    "qemu-system-arm",
    "-M",
    "mps2-an500",
    "-cpu",
    "cortex-m7",
    "-nographic",
    "-monitor",
    "none",
    "-serial",
    "none",
    "-semihosting-config",
    "enable=on,target=native",
    "-kernel",
]
QEMU_M4 = [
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

CMD_LOG = WORK / "commands.log"


def setup_env() -> None:
    if TOOLS is None:
        return
    os.environ["PATH"] = f"{TOOLS}/bin:" + os.environ["PATH"]
    extra = f"{TOOLS}/lib/x86_64-linux-gnu:{TOOLS.parent}/lib/x86_64-linux-gnu"
    prev = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = f"{extra}:{prev}" if prev else extra


def run(args: list, **kwargs) -> subprocess.CompletedProcess:
    with CMD_LOG.open("a") as log:
        print(shlex.join(map(str, args)), file=log)
    return subprocess.run(args, check=True, **kwargs)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def literals(values: tuple[float, ...] | list[float]) -> str:
    for v in values:
        if not math.isfinite(v):
            raise ValueError(f"Non-finite literal: {v}")
    return ", ".join(float(v).hex() for v in values)


def load_catalog() -> tuple[list[dict], dict[str, list[dict]]]:
    """Load exact 4 tracks and 23 classic method specs split into mb, vb17, swrkf."""
    # 1. Tracks from timing.bin
    raw = TIMING_BIN.read_bytes()
    if hashlib.sha256(raw).hexdigest() != INPUT_SHA:
        raise ValueError("timing.bin SHA-256 mismatch")
    magic, count = struct.unpack_from("<8sI", raw)
    if magic != b"PKFBIN01" or count != 4:
        raise ValueError("timing.bin header mismatch")
    off = 12
    tracks = []
    for fam, exp_steps in zip(TRACKS, STEPS):
        raw_name, steps = struct.unpack_from("<64sI", raw, off)
        name = raw_name.split(b"\0", 1)[0].decode("ascii")
        if not name.startswith(fam) or steps != exp_steps:
            raise ValueError((name, steps, fam, exp_steps))
        off += 68
        model = struct.unpack_from("<64d", raw, off)
        off += 64 * 8
        z_end = off + steps * 16
        z = list(struct.iter_unpack("<2d", raw[off:z_end]))
        off = z_end
        tracks.append(dict(family=fam, name=name, steps=steps, model=model, z=z))
    if off != len(raw):
        raise ValueError("timing.bin trailing bytes")

    # 2. NUV-OIKF & MCKF per-trajectory frozen configs for B1/B2/B3/B5
    mb_home_vals: dict[str, list[float]] = {
        "OIKF-tuned": [],
        "MCKF-tuned": [],
        "OIKF-default": [],
        "MCKF-default": [],
    }
    for fam in TRACKS:
        info = json.loads((MB_HOME / f"{fam}.json").read_text())["info"]
        by_tag = {r["tag"].replace("AM-", "OIKF-"): float(r["value"]) for r in info}
        for key in mb_home_vals:
            mb_home_vals[key].append(by_tag[key])

    mb_cases = [
        dict(name="KF", c_method="KF", mb_kind=0, par=[], mb_vals=[0, 0, 0, 0]),
        dict(
            name="OIKF-tuned", c_method=None, mb_kind=1, par=[], mb_vals=mb_home_vals["OIKF-tuned"]
        ),
        dict(
            name="MCKF-tuned", c_method=None, mb_kind=3, par=[], mb_vals=mb_home_vals["MCKF-tuned"]
        ),
        dict(
            name="OIKF-default",
            c_method=None,
            mb_kind=1,
            par=[],
            mb_vals=mb_home_vals["OIKF-default"],
        ),
        dict(
            name="MCKF-default",
            c_method=None,
            mb_kind=3,
            par=[],
            mb_vals=mb_home_vals["MCKF-default"],
        ),
    ]

    # 3. 18 tuned VB configs from all-conditions.csv cross-checked with tuned-timing.csv
    ref_rows = {r["tag"]: r for r in csv.DictReader(TUNED_REF.open())}
    vb17_cases = []
    swrkf_cases = []
    for r in csv.DictReader(TUNED_CSV.open()):
        m = r["method"]
        if m in ("NUV-OIKF", "MCKF"):
            continue
        home = r["home"]
        tag = f"{m}@{home}"
        c_method = "RSTKF-YH07" if (home == "YH07" and m == "RSTKF") else m
        params = json.loads(r["chosen_params"])
        # Cross-check against tuned-timing.csv
        ref = ref_rows[tag]
        assert ref["c_method"] == c_method, (tag, ref["c_method"], c_method)
        assert json.loads(ref["chosen_params"]) == params, (tag, params)
        p_norm = {("lambda" if k == "lambda_" else k): float(v) for k, v in params.items()}
        order = PAR_ORDER[c_method]
        assert set(p_norm.keys()) == set(order), (tag, p_norm.keys(), order)
        par = [p_norm[k] for k in order]
        entry = dict(
            name=tag, c_method=c_method, mb_kind=0, par=par, mb_vals=[0, 0, 0, 0], params=params
        )
        if tag == "SWRKF@YH21":
            swrkf_cases.append(entry)
        else:
            vb17_cases.append(entry)

    assert len(mb_cases) == 5
    assert len(vb17_cases) == 17
    assert len(swrkf_cases) == 1
    return tracks, {"mb": mb_cases, "vb17": vb17_cases, "swrkf": swrkf_cases}


def write_generated_c(gen_dir: Path, tracks: list[dict], groups: dict[str, list[dict]]) -> None:
    gen_dir.mkdir(parents=True, exist_ok=True)
    # inputs.c
    lines = ['#include "classic_data.h"\n']
    entries = []
    for i, tr in enumerate(tracks):
        lines.append(f"static const real_t z{i}[][2] = {{")
        lines.extend(f"    {{{literals(pt)}}}," for pt in tr["z"])
        lines.append("};\n")
        entries.append(
            f"    {{{json.dumps(tr['name'])}, {tr['steps']}, {{{literals(tr['model'])}}}, z{i}}},"
        )
    lines.extend(["const trajectory_t trajectories[4] = {", *entries, "};\n"])
    (gen_dir / "inputs.c").write_text("\n".join(lines))

    # cases_<group>.c
    for gname, items in groups.items():
        clines = ['#include "classic_data.h"', "const bench_case_t cases[] = {"]
        for it in items:
            cm = json.dumps(it["c_method"]) if it["c_method"] else "0"
            par_padded = list(it["par"]) + [0.0] * (8 - len(it["par"]))
            clines.append(
                f"    {{{json.dumps(it['name'])}, {cm}, {it['mb_kind']}, {len(it['par'])}, "
                f"{{{literals(par_padded)}}}, {{{literals(it['mb_vals'])}}}}},"
            )
        clines.extend(["};", "const unsigned case_count = sizeof(cases) / sizeof(cases[0]);", ""])
        (gen_dir / f"cases_{gname}.c").write_text("\n".join(clines))

    (gen_dir / "catalog.json").write_text(
        json.dumps(
            {
                "input_sha256": INPUT_SHA,
                "tracks": [
                    {"family": t["family"], "name": t["name"], "steps": t["steps"]} for t in tracks
                ],
                "groups": groups,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


def compile_one(compiler: list, opts: list, folder: Path, src: Path, name: str = "") -> Path:
    obj = folder / ((name or src.stem) + ".o")
    extra = []
    if src.stem == "classic_dispatch":
        extra.extend(["-Dposix_memalign=bench_memalign", "-Dmalloc=bench_malloc"])
    if src.stem == "policykf_net":
        extra.append("-Wno-error=aggressive-loop-optimizations")
    run([*compiler, *opts, *extra, "-c", src, "-o", obj])
    return obj


# -------------------- H743PRO v5 (FP64 -O3) --------------------


def h743_flags(tag: str, opt: str = "O3") -> list:
    return [
        "-std=c99",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-stringop-overflow",
        "-ffunction-sections",
        "-fdata-sections",
        "-DSWRKF_LMAX=16",
        "-I",
        REPO_C / "include",
        "-I",
        BASE,
        "-I",
        MCU_DIR / "common",
        "-I",
        H753_DIR,
        "-I",
        H743_DIR,
        "-I",
        SRC,
        f"-{opt}",
        f'-DBUILD_TAG="{tag}"',
        "-DMAC_KIT",
    ]


def h743_link(elf: Path, objects: list[Path], board: bool) -> None:
    alias = elf.with_suffix(".ld")
    axi = "0x24000000" if board else "0x20100000"
    alias.write_text(
        f'MEMORY {{ AXI (rw) : ORIGIN = {axi}, LENGTH = 512K }}\nREGION_ALIAS("NET", FLASH);\n'
    )
    with elf.with_suffix(".size").open("w") as log:
        run(
            [
                *ARM_M7,
                "-nostartfiles",
                "-Wl,--wrap=main",
                f"-Wl,--defsym=image_base={'0x08000000' if board else 0}",
                "-T",
                H753_DIR / "layout.ld",
                "-T",
                alias,
                "-T",
                H743_DIR / "weights.ld",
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


def h743_check_layout(elf: Path, binary: Path) -> dict:
    layout = elf.with_suffix(".map").read_text()
    sections = {
        key: (int(addr, 16), int(size, 16))
        for key, addr, size in re.findall(
            r"^\.(text|data|bss|stack|noinit)\s+(0x\w+)\s+(0x\w+)", layout, re.M
        )
    }
    raw = binary.read_bytes()
    sp, entry = struct.unpack_from("<II", raw)
    base, length = sections["text"]
    data, size = sections["data"]
    bss, zero = sections["bss"]
    low, stack = sections["stack"]
    if not (
        base == 0x08000000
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
        and len(raw) <= 2 * 1024 * 1024
    ):
        raise ValueError(f"H743 layout error {elf}: {sections}")
    dtcm = sp + 16 - 0x20000000
    return dict(flash=len(raw), dtcm=dtcm, dtcm_free=131072 - dtcm, static_ram=low - 0x20000000)


def h743_check_disassembly(dis: str, name: str) -> None:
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
        or not re.search(r"0xf00000.*?str.*?dsb.*?isb.*?<__wrap_main>", reset, re.S)
        or "e000ed88" not in body("fault")
    ):
        raise ValueError(f"{name}: early FPU or CPACR barrier anomaly")
    entry = body("early_boot")
    if not (
        "cpsid" in reset
        and "<power_on>" in reset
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
        and "bkpt\t0x00ab" not in dis
    ):
        raise ValueError(f"{name}: boot/ROM/USB/bkpt disassembly anomaly")
    if name != "smoke":
        timing = body("once")
        if not (
            "e0001000" in timing
            and "40000000" in timing
            and "PRIMASK" in body("begin")
            and "<once>" in body("visit")
        ):
            raise ValueError(f"{name}: DWT/TIM2 or interrupt isolation anomaly")
        for sym in ("once", "visit", "send", "begin"):
            if re.search(r"<(?:publish|tusb_|tud_|dcd_|uart_)", body(sym)):
                raise ValueError(f"{name}: {sym} touches USB/UART prematurely")


def verify_trace_and_diag(
    tag: str,
    items: list[dict],
    tracks: list[dict],
    trace_bytes: bytes,
    diag_log: str,
    done_marker: str,
    real_bytes: int,
    diag_crc_stream: bytes | None = None,
) -> tuple[list[list[str]], int, int]:
    lines = diag_log.splitlines()
    if lines[-1] != done_marker or not lines[-2].startswith("STACK_FREE,"):
        raise ValueError(f"{tag}: bad diag trailer {lines[-2:]}")
    stack_free = int(lines[-2].split(",")[1])
    if not 4096 <= stack_free < 32768:
        raise ValueError(f"{tag}: bad STACK_FREE {stack_free}")

    stride = 4 + 20 * real_bytes
    offset = 0
    step_count = 0
    rows = []
    for item in items:
        for tr in tracks:
            (init_rc,) = struct.unpack_from("<i", trace_bytes, offset)
            crc = zlib.crc32(trace_bytes[offset : offset + 4])
            offset += 4
            if init_rc != 0:
                status_str = "ECONFIG"
            else:
                status_str = "OK"
                for _ in range(tr["steps"]):
                    (st_rc,) = struct.unpack_from("<i", trace_bytes, offset)
                    crc = zlib.crc32(trace_bytes[offset : offset + stride], crc)
                    offset += stride
                    if diag_crc_stream is not None:
                        (got_crc,) = struct.unpack_from("<I", diag_crc_stream, step_count * 4)
                        if got_crc != crc:
                            raise ValueError(
                                f"{tag} {item['name']} {tr['name']} step {step_count}: CRC mismatch"
                            )
                    step_count += 1
                    if st_rc != 0:
                        status_str = "NONFINITE"
                        break
            rows.append([tag, item["name"], tr["name"], str(tr["steps"]), status_str, str(crc)])

    if offset != len(trace_bytes):
        raise ValueError(f"{tag}: trace length mismatch {offset} vs {len(trace_bytes)}")
    if diag_crc_stream is not None and 4 * step_count != len(diag_crc_stream):
        raise ValueError(
            f"{tag}: diag crc stream length mismatch {4 * step_count} vs {len(diag_crc_stream)}"
        )

    actual = list(csv.reader(lines[1:-2]))
    if len(actual) != len(rows):
        raise ValueError(f"{tag}: row count mismatch {len(actual)} vs {len(rows)}")
    for act, exp in zip(actual, rows):
        if len(act) != 10 or act[:5] + act[9:] != exp:
            raise ValueError(f"{tag}: CSV mismatch actual={act} expected={exp}")
        if exp[4] in ("ECONFIG", "NONFINITE") and any(act[5:9]):
            raise ValueError(f"{tag}: non-OK row has timing columns: {act}")
    return rows, step_count, stack_free


def build_h743(gen_dir: Path, tracks: list[dict], groups: dict[str, list[dict]]) -> dict:
    out = WORK / "h743"
    out.mkdir(parents=True, exist_ok=True)
    kit = out / "kit-h743pro-v5"
    if kit.exists():
        shutil.rmtree(kit)
    kit.mkdir()

    # 1. Platform objects (TinyUSB + board.c + descriptors.c + result.c + weights.c)
    plat_dir = out / "platform"
    plat_dir.mkdir(exist_ok=True)
    plat_opts = [
        *h743_flags("fp64-O3", opt="O2"),
        "-DSTM32H743xx",
        "-I",
        USB,
        "-isystem",
        CORE,
        "-isystem",
        ST_H7 / "Include",
    ]
    dwc = USB / "portable/synopsys/dwc2"
    plat_srcs = [
        H743_DIR / "board.c",
        H743_DIR / "descriptors.c",
        H743_DIR / "result.c",
        H743_DIR / "weights.c",
        USB / "tusb.c",
        USB / "device/usbd.c",
        USB / "device/usbd_control.c",
        USB / "class/cdc/cdc_device.c",
        USB / "common/tusb_fifo.c",
        dwc / "dcd_dwc2.c",
        dwc / "dwc2_common.c",
    ]
    with ThreadPoolExecutor(8) as pool:
        platform_objs = list(
            pool.map(lambda s: compile_one(ARM_M7, plat_opts, plat_dir, s), plat_srcs)
        )

    diag_res_o = compile_one(
        ARM_M7, [*plat_opts, "-DQEMU_DIAGNOSTIC"], plat_dir, H743_DIR / "result.c", "result_diag"
    )
    trace_wt_o = compile_one(
        ARM_M7, [*plat_opts, "-DTRACE_ONLY"], plat_dir, H743_DIR / "weights.c", "weights_trace"
    )
    wt_o = plat_dir / "weights.o"

    # 2. Core classic objects compiled once at -O3 FP64 (-DSWRKF_LMAX=16)
    core_dir = out / "core"
    core_dir.mkdir(exist_ok=True)
    core_opts = h743_flags("fp64-O3", opt="O3")
    core_srcs = [
        *CORE_SRCS,
        H753_DIR / "startup.S",
        H743_DIR / "power.S",
        gen_dir / "inputs.c",
        SRC / "classic_trace.c",
    ]
    with ThreadPoolExecutor(8) as pool:
        core_objs = list(pool.map(lambda s: compile_one(ARM_M7, core_opts, core_dir, s), core_srcs))
    common_objs = [o for o in core_objs if o.stem not in ("classic_trace", "power")]
    startup_o = core_dir / "startup.o"
    power_o = core_dir / "power.o"
    trace_o = core_dir / "classic_trace.o"

    # 3. Smoke image
    smoke_dir = out / "smoke"
    smoke_dir.mkdir(exist_ok=True)
    smoke_opts = [
        *h743_flags("smoke", opt="O2"),
        "-DSTM32H743xx",
        "-isystem",
        CORE,
        "-isystem",
        ST_H7 / "Include",
    ]
    smoke_qemu_o = compile_one(
        ARM_M7, [*smoke_opts, "-DQEMU"], smoke_dir, H743_DIR / "smoke.c", "smoke_qemu"
    )
    with (smoke_dir / "test.size").open("w") as log:
        run(
            [
                *ARM_M7,
                "-nostartfiles",
                "-Wl,--defsym=image_base=0",
                "-T",
                H753_DIR / "layout.ld",
                "-Wl,--gc-sections,--print-memory-usage",
                startup_o,
                smoke_qemu_o,
                "-lm",
                "-lc",
                "-lnosys",
                "-o",
                smoke_dir / "test.elf",
            ],
            stdout=log,
        )
    run([*QEMU_M7, smoke_dir / "test.elf"], timeout=15)
    print("[H743] QEMU smoke FP64 PASS", flush=True)

    smoke_main_o = compile_one(ARM_M7, smoke_opts, smoke_dir, H743_DIR / "smoke.c", "smoke")
    smoke_bench_o = compile_one(ARM_M7, smoke_opts, smoke_dir, SRC / "h743_bench.c", "smoke_bench")
    h743_link(
        smoke_dir / "all.elf",
        [startup_o, power_o, smoke_main_o, smoke_bench_o, *platform_objs],
        board=True,
    )
    run(["arm-none-eabi-objcopy", "-O", "binary", smoke_dir / "all.elf", smoke_dir / "all.bin"])
    smoke_mem = h743_check_layout(smoke_dir / "all.elf", smoke_dir / "all.bin")
    with (smoke_dir / "all.dis").open("w") as log:
        run(["arm-none-eabi-objdump", "-d", smoke_dir / "all.elf"], stdout=log)
    h743_check_disassembly((smoke_dir / "all.dis").read_text(), "smoke")
    smoke_mem.update(image="smoke", rows=1, steps=0, stack_free="", ok=1, econfig=0, nonfinite=0)

    # 4. Three benchmark images: fp64-O3-mb, fp64-O3-vb17, fp64-O3-swrkf
    est_secs = {"mb": 30, "vb17": 240, "swrkf": 300}
    mem_rows = [smoke_mem]
    expected_rows = []
    image_order = [("smoke", smoke_dir / "all.bin", 1, 3)]

    for gname in ("mb", "vb17", "swrkf"):
        tag = f"fp64-O3-{gname}"
        folder = out / tag
        folder.mkdir(exist_ok=True)
        opts = h743_flags(tag, opt="O3")
        cases_o = compile_one(ARM_M7, opts, folder, gen_dir / f"cases_{gname}.c", "cases")
        bench_o = compile_one(ARM_M7, opts, folder, SRC / "h743_bench.c", "bench")
        diag_bench_o = compile_one(
            ARM_M7, [*opts, "-DQEMU_DIAGNOSTIC"], folder, SRC / "h743_bench.c", "bench_diag"
        )

        # Board ELF + BIN + layout + disassembly
        h743_link(
            folder / "all.elf",
            [*common_objs, cases_o, bench_o, power_o, *platform_objs],
            board=True,
        )
        run(["arm-none-eabi-objcopy", "-O", "binary", folder / "all.elf", folder / "all.bin"])
        mem = h743_check_layout(folder / "all.elf", folder / "all.bin")
        with (folder / "all.dis").open("w") as log:
            run(["arm-none-eabi-objdump", "-d", folder / "all.elf"], stdout=log)
        h743_check_disassembly((folder / "all.dis").read_text(), tag)

        # QEMU trace + diag
        h743_link(folder / "trace.elf", [*common_objs, cases_o, trace_o, trace_wt_o], board=False)
        with (folder / "qemu.bin").open("wb") as log:
            run([*QEMU_M7, folder / "trace.elf"], stdout=log, timeout=300)

        h743_link(
            folder / "diag.elf",
            [*common_objs, cases_o, diag_bench_o, diag_res_o, wt_o],
            board=False,
        )
        with (folder / "diag.log").open("wb") as log:
            run([*QEMU_M7, folder / "diag.elf"], stderr=log, timeout=300)

        rows, steps, stack_free = verify_trace_and_diag(
            tag,
            groups[gname],
            tracks,
            (folder / "qemu.bin").read_bytes(),
            (folder / "diag.log").read_text(),
            "H743PRO_DONE",
            real_bytes=8,
        )
        ok_n = sum(r[4] == "OK" for r in rows)
        ec_n = sum(r[4] == "ECONFIG" for r in rows)
        nf_n = sum(r[4] == "NONFINITE" for r in rows)
        mem.update(
            image=tag,
            rows=len(rows),
            steps=steps,
            stack_free=stack_free,
            ok=ok_n,
            econfig=ec_n,
            nonfinite=nf_n,
        )
        mem_rows.append(mem)
        expected_rows.extend(rows)
        image_order.append((tag, folder / "all.bin", len(rows), est_secs[gname]))
        print(
            f"[H743] {tag:15s}: Flash={mem['flash']:7d} DTCM={mem['dtcm']:6d} stack_free={stack_free:5d} rows={len(rows)} (OK={ok_n} EC={ec_n} NF={nf_n}) steps={steps} PASS",
            flush=True,
        )

    # 5. Package kit-h743pro-v5.tar.gz (deduplicated 1 KiB blocks, same layout as v4/v4b)
    expected_path = kit / "expected.csv"
    with expected_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["build", "method", "track", "steps", "status", "crc32"])
        w.writerows(expected_rows)

    blocks: dict[bytes, int] = {}
    images_meta = {}
    for name, bin_path, n_rows, est in image_order:
        data = bin_path.read_bytes()
        indices = []
        for i in range(0, len(data), 1024):
            blk = data[i : i + 1024].ljust(1024, b"\0")
            indices.append(blocks.setdefault(blk, len(blocks)))
        images_meta[name] = dict(
            build=name,
            serial_lines=n_rows + 3,
            end="H743PRO_DONE",
            estimated_seconds=est,
            bin=dict(
                file=f"bin/{name}.bin",
                sha256=hashlib.sha256(data).hexdigest(),
                size=len(data),
                blocks=indices,
            ),
        )
    (kit / "blocks.bin").write_bytes(b"".join(blocks))
    manifest = dict(
        default=list(images_meta),
        images=images_meta,
        expected_sha256=sha256(expected_path),
    )
    (kit / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for fn in ("capture.py", "run.sh", "README.md", "device.json.example"):
        shutil.copy2(CAPTURE / "h743pro" / fn, kit / fn)

    # LICENSES.txt
    notices = set()
    for sub in ("common", "device", "class/cdc", "portable/synopsys/dwc2", "osal", "."):
        for p in (USB / sub).glob("*.[ch]"):
            for line in p.read_text().splitlines():
                if "Copyright (c)" in line:
                    notices.add(line[line.index("Copyright (c)") :].strip())
    (kit / "LICENSES.txt").write_text(
        "TinyUSB 0.18.0\n"
        + "\n".join(sorted(notices))
        + "\n"
        + (USB.parent / "LICENSE").read_text()
        + "\nCMSIS Core 5.9.0 / CMSIS Device H7 1.10.5\n"
        + "Copyright (c) 2009-2021 Arm Limited. All rights reserved.\n"
        + "Copyright (c) 2019 STMicroelectronics. All rights reserved.\n"
        + (ST_H7 / "LICENSE.md").read_text()
    )

    tgz_name = "kit-h743pro-v5.tar.gz"
    tgz_dst = out / tgz_name
    with tarfile.open(tgz_dst, "w:gz") as tar:
        for fn in (
            "run.sh",
            "capture.py",
            "manifest.json",
            "blocks.bin",
            "expected.csv",
            "README.md",
            "device.json.example",
            "LICENSES.txt",
        ):
            tar.add(kit / fn, arcname=f"{kit.name}/{fn}")
    h743_sha = sha256(tgz_dst)
    (out / (tgz_name + ".sha256")).write_text(f"{h743_sha}  {tgz_name}\n")

    with (out / "memory.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mem_rows[0].keys()))
        w.writeheader()
        w.writerows(mem_rows)

    print(f"[H743] Packaged {tgz_dst} ({tgz_dst.stat().st_size} B, SHA-256 {h743_sha})", flush=True)
    return dict(
        tarball=str(tgz_dst),
        size=tgz_dst.stat().st_size,
        sha256=h743_sha,
        expected_sha256=manifest["expected_sha256"],
        memory=mem_rows,
        expected_rows=len(expected_rows),
    )


# -------------------- F411c (FP32 -O3) --------------------


def f411_flags(tag: str) -> list:
    return [
        "-std=c99",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-stringop-overflow",
        "-Wdouble-promotion",
        "-DPOLICYKF_REAL_FLOAT",
        "-DSWRKF_LMAX=16",
        "-ffunction-sections",
        "-fdata-sections",
        "-fstack-usage",
        "-I",
        REPO_C / "include",
        "-I",
        BASE,
        "-I",
        SHIM,
        "-I",
        MCU_DIR / "common",
        "-I",
        H753_DIR,
        "-I",
        F411_DIR,
        "-I",
        SRC,
        "-O3",
        f'-DBUILD_TAG="{tag}"',
        "-DMAC_KIT",
    ]


def f411_link(folder: Path, name: str, objs: list[Path]) -> Path:
    elf = folder / (name + ".elf")
    with (folder / (name + ".size")).open("w") as log:
        run(
            [
                *ARM_M4,
                "-nostartfiles",
                "-T",
                F411_DIR / "layout.ld",
                f"-Wl,--gc-sections,--print-memory-usage,-Map={folder / name}.map",
                *objs,
                "-lm",
                "-lc",
                "-lnosys",
                "-o",
                elf,
            ],
            stdout=log,
        )
    return elf


def build_f411(gen_dir: Path, tracks: list[dict], groups: dict[str, list[dict]]) -> dict:
    out = WORK / "f411"
    out.mkdir(parents=True, exist_ok=True)
    SHIM.mkdir(parents=True, exist_ok=True)
    (SHIM / "policykf_dispatch.h").write_text('#include "classic_dispatch.h"\n')
    kit = out / "kit-f411c"
    if kit.exists():
        shutil.rmtree(kit)
    (kit / "bin").mkdir(parents=True)

    # 1. Core classic objects compiled once at -O3 FP32 (-DPOLICYKF_REAL_FLOAT -DSWRKF_LMAX=16)
    core_dir = out / "core"
    core_dir.mkdir(exist_ok=True)
    core_opts = f411_flags("fp32-O3")
    core_srcs = [*CORE_SRCS, F411_DIR / "startup.S", gen_dir / "inputs.c", SRC / "classic_trace.c"]
    with ThreadPoolExecutor(8) as pool:
        core_objs = list(pool.map(lambda s: compile_one(ARM_M4, core_opts, core_dir, s), core_srcs))
    common_objs = [o for o in core_objs if o.stem != "classic_trace"]
    trace_o = core_dir / "classic_trace.o"

    mem_rows = []
    expected_rows = []
    images_meta = {}

    for gname in ("mb", "vb17", "swrkf"):
        tag = f"fp32-O3-{gname}"
        folder = out / tag
        folder.mkdir(exist_ok=True)
        opts = f411_flags(tag)
        cases_o = compile_one(ARM_M4, opts, folder, gen_dir / f"cases_{gname}.c", "cases")
        board_objs = [
            compile_one(ARM_M4, opts, folder, F411_DIR / "board.c", "board"),
            compile_one(ARM_M4, opts, folder, SRC / "f411_bench.c", "bench"),
            compile_one(ARM_M4, opts, folder, F411_DIR / "result.c", "result"),
        ]
        elf = f411_link(folder, "board", [*common_objs, cases_o, *board_objs])

        binary = kit / "bin" / f"{tag}.bin"
        hexfile = kit / "bin" / f"{tag}.hex"
        run(["arm-none-eabi-objcopy", "-O", "binary", elf, binary])
        run(["arm-none-eabi-objcopy", "-O", "ihex", elf, hexfile])
        run(["arm-none-eabi-objcopy", "-I", "ihex", "-O", "binary", hexfile, folder / "roundtrip"])
        raw = binary.read_bytes()
        sp, reset = struct.unpack_from("<II", raw)
        if not (
            raw == (folder / "roundtrip").read_bytes()
            and len(raw) <= 384 * 1024
            and sp == 0x20020000
            and reset & 1
            and 0x08000000 < reset < 0x08000000 + len(raw)
        ):
            raise ValueError(
                f"F411 layout/roundtrip error {tag}: len={len(raw)} sp={hex(sp)} reset={hex(reset)}"
            )

        dis = subprocess.check_output(["arm-none-eabi-objdump", "-d", elf], text=True)
        (folder / "board.dis").write_text(dis)
        boot = dis.split("<Reset_Handler>:", 1)[1].split("<main>", 1)[0]
        if re.search(r"\tv\w+", boot) or "isb" not in boot or "dsb" not in boot or "bkpt" in dis:
            raise ValueError(f"F411 boot/bkpt disassembly error: {tag}")

        nm = subprocess.check_output(["arm-none-eabi-nm", elf], text=True)
        static_ram = int(re.search(r"(?m)^(\w+) . _ebss$", nm)[1], 16) - 0x20000000

        # QEMU trace + diag
        trace_elf = f411_link(folder, "trace", [*common_objs, cases_o, trace_o])
        with (folder / "trace.bin").open("wb") as bout, (folder / "trace.log").open("wb") as berr:
            run([*QEMU_M4, trace_elf], stdout=bout, stderr=berr, timeout=300)

        diag_objs = [
            compile_one(
                ARM_M4, [*opts, "-DQEMU_DIAGNOSTIC"], folder, SRC / "f411_bench.c", "diag_bench"
            ),
            compile_one(
                ARM_M4, [*opts, "-DQEMU_DIAGNOSTIC"], folder, F411_DIR / "result.c", "diag_result"
            ),
        ]
        diag_elf = f411_link(folder, "diag", [*common_objs, cases_o, *diag_objs])
        with (folder / "diag.bin").open("wb") as bout, (folder / "diag.log").open("wb") as berr:
            run([*QEMU_M4, diag_elf], stdout=bout, stderr=berr, timeout=300)

        rows, steps, stack_free = verify_trace_and_diag(
            tag,
            groups[gname],
            tracks,
            (folder / "trace.bin").read_bytes(),
            (folder / "diag.log").read_text(),
            "F411_DONE",
            real_bytes=4,
            diag_crc_stream=(folder / "diag.bin").read_bytes(),
        )
        ok_n = sum(r[4] == "OK" for r in rows)
        ec_n = sum(r[4] == "ECONFIG" for r in rows)
        nf_n = sum(r[4] == "NONFINITE" for r in rows)
        mem = dict(
            image=tag,
            flash=len(raw),
            static_ram=static_ram,
            stack=32768,
            ram_free=131072 - 32768 - static_ram,
            qemu_stack_free=stack_free,
            rows=len(rows),
            steps=steps,
            ok=ok_n,
            econfig=ec_n,
            nonfinite=nf_n,
        )
        mem_rows.append(mem)
        expected_rows.extend(rows)
        images_meta[tag] = dict(rows=len(rows), hex=sha256(hexfile), bin=sha256(binary))
        print(
            f"[F411] {tag:15s}: Flash={len(raw):7d} RAM={static_ram:6d} free={mem['ram_free']:6d} stack_free={stack_free:5d} rows={len(rows)} (OK={ok_n} EC={ec_n} NF={nf_n}) steps={steps} PASS",
            flush=True,
        )

    # Package kit-f411c.tar.gz
    expected_path = kit / "expected.csv"
    with expected_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["build", "method", "track", "steps", "status", "crc32"])
        w.writerows(expected_rows)

    manifest = dict(images=images_meta, expected=sha256(expected_path))
    (kit / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for fn in ("capture.py", "run.sh", "README.md", "device.json.example"):
        shutil.copy2(CAPTURE / "f411" / fn, kit / fn)

    newlib_candidates = [
        *([TOOLS / "share/doc/libnewlib-arm-none-eabi/copyright"] if TOOLS else []),
        Path("/usr/share/doc/libnewlib-arm-none-eabi/copyright"),
    ]
    newlib_notice = next(
        (p.read_text() for p in newlib_candidates if p.is_file()),
        "See system Newlib license notice.\n",
    )
    (kit / "LICENSES.txt").write_text("Newlib\n" + newlib_notice)

    tgz_name = "kit-f411c.tar.gz"
    tgz_dst = out / tgz_name
    with tarfile.open(tgz_dst, "w:gz") as tar:
        tar.add(kit, arcname=kit.name)
    f411_sha = sha256(tgz_dst)
    (out / (tgz_name + ".sha256")).write_text(f"{f411_sha}  {tgz_name}\n")

    with (out / "memory.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mem_rows[0].keys()))
        w.writeheader()
        w.writerows(mem_rows)

    print(f"[F411] Packaged {tgz_dst} ({tgz_dst.stat().st_size} B, SHA-256 {f411_sha})", flush=True)
    return dict(
        tarball=str(tgz_dst),
        size=tgz_dst.stat().st_size,
        sha256=f411_sha,
        expected_sha256=manifest["expected"],
        memory=mem_rows,
        expected_rows=len(expected_rows),
    )


def main() -> None:
    setup_env()
    missing = [t for t in ("arm-none-eabi-gcc", "qemu-system-arm") if shutil.which(t) is None]
    if missing:
        raise SystemExit(
            f"error: missing required MCU toolchain executable(s): {', '.join(missing)}. "
            "Install GNU Arm Embedded GCC / QEMU or set POLICYKF_MCU_TOOLS (see firmware/README.md)."
        )
    if not TIMING_BIN.is_file():
        raise SystemExit(
            f"error: timing input binary not found: {TIMING_BIN}. "
            "Set POLICYKF_DATA=/path/to/policykf-data (or POLICYKF_MCU_TIMING_BIN); see firmware/README.md."
        )
    WORK.mkdir(parents=True, exist_ok=True)
    CMD_LOG.write_text("")
    tracks, groups = load_catalog()
    gen_dir = WORK / "gen"
    write_generated_c(gen_dir, tracks, groups)

    h743_res = build_h743(gen_dir, tracks, groups)
    f411_res = build_f411(gen_dir, tracks, groups)

    summary = dict(h743=h743_res, f411=f411_res)
    (WORK / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("ALL BUILDS AND QEMU VERIFICATIONS PASSED!", flush=True)


if __name__ == "__main__":
    main()
