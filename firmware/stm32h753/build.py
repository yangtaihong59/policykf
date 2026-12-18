"""Generate the four image groups, per-step traces, and link reports in the specified output directory."""

from __future__ import annotations

import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
C = HERE.parents[1] / "c"
BUILD_ROOT = Path(os.environ.get("POLICYKF_MCU_BUILD", C / "build/mcu")).resolve()
DATA = (
    Path(os.environ["POLICYKF_DATA"]).resolve()
    if os.environ.get("POLICYKF_DATA")
    else None
)
OUT = Path(os.environ.get("POLICYKF_H753_OUT", BUILD_ROOT / "h753")).resolve()
P7 = (
    Path(os.environ["POLICYKF_P7_DIR"]).resolve()
    if os.environ.get("POLICYKF_P7_DIR")
    else (
        DATA / "p7"
        if DATA
        else Path("$POLICYKF_DATA/p7")
    )
)
B = P7 / "c_snapshot"
TIMING_BIN = (
    Path(os.environ["POLICYKF_MCU_TIMING_BIN"]).resolve()
    if os.environ.get("POLICYKF_MCU_TIMING_BIN")
    else (
        DATA / "timing/timing.bin"
        if DATA
        else Path("$POLICYKF_DATA/timing/timing.bin")
    )
)
WEIGHTS = (
    Path(os.environ["POLICYKF_C_WEIGHTS"]).resolve()
    if os.environ.get("POLICYKF_C_WEIGHTS")
    else (
        DATA / "weights-v2"
        if DATA
        else Path("$POLICYKF_DATA/weights-v2")
    )
)
TOOLS = (
    Path(os.environ["POLICYKF_MCU_TOOLS"]).resolve()
    if os.environ.get("POLICYKF_MCU_TOOLS")
    else None
)
ARM = [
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


def setup_tools() -> None:
    if TOOLS is None:
        return
    os.environ["PATH"] = f"{TOOLS}/bin:" + os.environ["PATH"]
    extra_lib = f"{TOOLS}/lib/x86_64-linux-gnu:{TOOLS.parent}/lib/x86_64-linux-gnu"
    prev = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = f"{extra_lib}:{prev}" if prev else extra_lib


def require_build_env(*, need_qemu: bool = True) -> None:
    setup_tools()
    needed = ["arm-none-eabi-gcc", *(["qemu-system-arm"] if need_qemu else [])]
    missing = [tool for tool in needed if shutil.which(tool) is None]
    if missing:
        raise SystemExit(
            f"error: missing required MCU toolchain executable(s): {', '.join(missing)}. "
            "Install GNU Arm Embedded GCC / QEMU or set POLICYKF_MCU_TOOLS (see firmware/README.md)."
        )
    ext_hdr = B / "include/policykf_ext.h"
    if not ext_hdr.is_file():
        raise SystemExit(
            f"error: external C baseline snapshot header not found: {ext_hdr}. "
            "Set POLICYKF_DATA=/path/to/policykf-data (or POLICYKF_P7_DIR); see firmware/README.md."
        )
EXT = "ext ssmkf_joint multi_robust ivbkf vbakf_pr swvakf native_rstkf native_stkf mixture_stkf gsm"
SOURCES = [
    *sorted((C / "src").glob("*.c")),
    *(B / f"src/policykf_{s}.c" for s in EXT.split()),
    B / "bench/policykf_dispatch.c",
    HERE / "main.c",
]
QEMU = [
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


Args = list[str | Path]


def run(args: Args, **kwargs: Any) -> None:
    with (OUT / "commands.log").open("a") as log:
        print(shlex.join(map(str, args)), file=log)
    subprocess.run(args, check=True, **kwargs)


def generate(gen: Path, flags: Args, *, networks_only: bool = False) -> None:
    gen.mkdir(exist_ok=True)
    exporter = gen / "export.so"
    run(
        [
            "gcc",
            *flags,
            "-shared",
            "-fPIC",
            HERE / "export_weights.c",
            C / "src/policykf_net.c",
            "-lm",
            "-o",
            exporter,
        ]
    )
    run(
        [
            sys.executable,
            HERE / "generate.py",
            *(["--networks-only"] if networks_only else []),
            "--exporter",
            exporter,
            "--output",
            gen,
            "--p7",
            P7,
            "--input",
            TIMING_BIN,
            "--weights",
            WEIGHTS,
        ]
    )


def compile_objects(
    folder: Path, gen: Path, flags: Args, compiler: Args, sources: list[Path]
) -> list[Path]:
    folder.mkdir(exist_ok=True)

    def compile_one(source: Path) -> Path:
        obj = folder / (source.stem + ".o")
        extra = (
            ["-Dposix_memalign=bench_memalign", "-Dmalloc=bench_malloc"]
            if source.stem == "policykf_dispatch"
            else []
        )
        # GCC 10.3 -O3 emits a spurious 9th-iteration out-of-bounds warning on the dot tail loop.
        # The main loop processes chunks of 8, leaving 0..7 elements; keep diagnostics and verify both optimization levels bit-for-bit.
        if source.stem == "policykf_net" and compiler == ARM:
            extra.append("-Wno-error=aggressive-loop-optimizations")
        run([*compiler, *flags, *extra, "-c", source, "-o", obj])
        return obj

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(compile_one, [*SOURCES, gen / "inputs.c", *sources]))


def link_arm(path: Path, objects: list[Path], address: str | int) -> None:
    with path.with_suffix(".size").open("w") as size:
        run(
            [
                *ARM,
                "-nostartfiles",
                f"-Wl,--defsym=image_base={address}",
                "-T",
                HERE / "layout.ld",
                f"-Wl,--gc-sections,--print-memory-usage,-Map={path.with_suffix('.map')}",
                *objects,
                "-lm",
                "-lc",
                "-lnosys",
                "-o",
                path,
            ],
            stdout=size,
        )


def trace(folder: Path, gen: Path, flags: Args, objects: list[Path], weights: list[Path]) -> None:
    host = compile_objects(
        folder / "host", gen, flags, ["gcc"], [HERE / "trace.c", gen / "cases_all.c", *weights]
    )
    run(["gcc", "-Wl,--gc-sections", *host, "-lm", "-o", folder / "host_trace"])
    with (folder / "x86.bin").open("wb") as f:
        run([folder / "host_trace"], stdout=f)
    elf = folder / "trace.elf"
    link_arm(elf, [*objects, folder / "arm/trace.o", folder / "arm/cases_all.o"], 0)


def simulate(folder: Path) -> None:
    elf = folder / "trace.elf"
    with (folder / "qemu.bin").open("wb") as f:
        run([*QEMU, elf], stdout=f)


def region_bytes(line: str) -> int:
    _, amount, unit, *_ = line.split()
    return int(amount) * {"B": 1, "KB": 1024, "MB": 1024**2}[unit]


def board(folder: Path, gen: Path, objects: list[Path], weights: list[Path]) -> None:
    manifest = json.loads((gen / "manifest.json").read_text())
    models = dict(zip([m["name"] for m in manifest["models"]], weights))
    images = folder / "h753"
    images.mkdir(exist_ok=True)

    def image(name: str) -> list[str | int]:
        path = images / (name + ".elf")
        nets = weights if name == "all" else ([models[name]] if name in models else [])
        link_arm(
            path,
            [
                *objects,
                folder / "arm/h753.o",
                folder / "arm/power.o",
                folder / f"arm/cases_{name}.o",
                *nets,
            ],
            "0x08000000",
        )
        size = path.with_suffix(".size").read_text().splitlines()
        return [name, *[region_bytes(line) for line in size[1:]]]

    with ThreadPoolExecutor(8) as pool, (folder / "memory.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(["method", "flash_bytes", "ram_bytes"])
        writer.writerows(pool.map(image, ["all", *models, *manifest["vb"]]))


def main() -> None:
    require_build_env()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "commands.log").write_text("")
    inc = OUT / "include"
    inc.mkdir(exist_ok=True)
    shutil.copyfile(B / "include/policykf_ext.h", inc / "policykf_ext.h")
    simulations = []
    with ThreadPoolExecutor(4) as pool:
        build(simulations, pool, inc)
        for result in simulations:
            result.result()


def build(simulations: list[Future[None]], pool: ThreadPoolExecutor, inc: Path) -> None:
    for precision in ("fp32", "fp64"):
        flags = [
            "-std=c99",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-stringop-overflow",
            "-ffunction-sections",
            "-fdata-sections",
            "-I",
            C / "include",
            "-I",
            inc,
            "-I",
            B / "bench",
            "-I",
            HERE,
        ]
        if precision == "fp32":
            flags += ["-DPOLICYKF_REAL_FLOAT", "-Wdouble-promotion"]
        gen = OUT / precision
        generate(gen, flags + ["-O2"])
        manifest = json.loads((gen / "manifest.json").read_text())
        weights = [gen / (model["symbol"] + ".c") for model in manifest["models"]]
        names = ["all", *manifest["vb"], *(model["name"] for model in manifest["models"])]
        case_files = sorted(gen / f"cases_{name}.c" for name in names)
        for opt in ("O2", "O3"):
            tag = f"{precision}-{opt}"
            print(tag, flush=True)
            folder = OUT / tag
            folder.mkdir(exist_ok=True)
            opts = flags + [f"-{opt}", f'-DBUILD_TAG="{tag}"']
            arm = compile_objects(
                folder / "arm",
                gen,
                opts,
                ARM,
                [
                    HERE / "startup.S",
                    HERE / "trace.c",
                    HERE / "h753.c",
                    HERE / "power.S",
                    *case_files,
                    *weights,
                ],
            )
            common = [
                o
                for o in arm
                if not o.stem.startswith(("net_", "cases_"))
                and o.stem not in ("trace", "h753", "power")
            ]
            nets = [folder / "arm" / (w.stem + ".o") for w in weights]
            board(folder, gen, common, nets)
            trace(folder, gen, opts, common + nets, weights)
            simulations.append(pool.submit(simulate, folder))


if __name__ == "__main__":
    main()
