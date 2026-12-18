"""Local single-board capture for H743PRO. Working directory is fixed to the unpacked bundle by run.sh."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import BinaryIO

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    sys.exit("Please install pyserial and retry: python3 -m pip install pyserial")

# STM32CubeProgrammer CLI: macOS bundle location if present, otherwise the executable on PATH.
_MAC_CLI = (
    Path.home()
    / "Library/Application Support/stm32cube/bundles/programmer/2.24.0+st.1/bin/STM32_Programmer_CLI"
)
DEFAULT_CLI = _MAC_CLI if _MAC_CLI.exists() else Path(shutil.which("STM32_Programmer_CLI") or "STM32_Programmer_CLI")
CLI = Path(os.environ.get("STM32_PROGRAMMER_CLI", DEFAULT_CLI))
EXCLUDE_STLINK_SNS: set[str] = set()
STLINK_PIDS = {0x374B, 0x374E, 0x3752}
BASE = "0x08000000"
SIZE = 2 * 1024 * 1024
SMOKE = (
    "DBGMCU_IDCODE,dev_id,rev_id,dwt_hz_tim2,tim2_us,icache,dcache,dwt,isolated,fp64"
)
BENCH = "build,method,track,steps,status,warmup,repeat,cycles_per_step_median,us_per_step_median,crc32"
KEYS = "hold K_BOOT, press and release K_RST, then release K_BOOT"
RESULTS = Path("results")
GO_TIMEOUT = 15
DFU_TIMEOUT = 30
CDC_MARGIN = 45


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def warn(log: BinaryIO, message: str) -> None:
    print(f"  {message}", flush=True)
    log.write(f"\n{message}\n".encode())


def cube(log: BinaryIO, *args: str, timeout: int = 180) -> str:
    log.write(("\n" + repr(args) + "\n").encode())
    proc = subprocess.run(
        [CLI, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    log.write(proc.stdout)
    output = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", proc.stdout.decode(errors="replace"))
    if (
        args[0] == "-l"
        and "No STM32 device in DFU mode" in output
        and "Device Index" not in output
    ):
        return output
    if proc.returncode or re.search(r"(?im)^\s*(?:error\b|.*\bfailed\b)", output):
        raise ValueError(f"CubeProgrammer error; see {log.name}")
    return output


def parse_dfu(output: str) -> tuple[str, str] | None:
    ports = re.findall(r"(?im)^\s*Device Index\s*:\s*(\S+)", output)
    counts = re.findall(r"(?i)DFU mode\s*:\s*(\d+)", output)
    if not ports and (counts == ["0"] or "No STM32 device in DFU mode" in output):
        return None
    if len(ports) != 1 or counts and counts != ["1"]:
        raise ValueError("Did not detect a unique DFU device; connect only one board and check CLI list")
    serials = re.findall(r"(?im)^\s*Serial number\s*:\s*(\S+)", output)
    ids = re.findall(r"(?im)^\s*Device ID\s*:\s*(\S+)", output)
    if not (
        re.fullmatch(r"USB\d+", ports[0])
        and len(serials) == 1
        and re.fullmatch(r"[0-9a-fA-F]+", serials[0])
        and len(ids) == 1
        and int(ids[0], 16) == 0x450
    ):
        raise ValueError("DFU USBn, serial number, or Device ID 0x450 mismatch")
    return ports[0], serials[0]


def discover(log: BinaryIO, previous: str | None = None) -> tuple[str, str]:
    deadline = time.monotonic() + DFU_TIMEOUT
    while True:
        dev = parse_dfu(cube(log, "-l", "usb", timeout=10))
        if dev:
            if previous and dev[1] != previous:
                raise ValueError("Returned DFU serial number changed")
            print(f"  DFU {dev[0]} sn={dev[1]}", flush=True)
            return dev
        if not previous:
            raise ValueError("DFU device not found")
        if time.monotonic() >= deadline:
            raise ValueError(f"DFU device not found; {KEYS}")
        time.sleep(0.5)


def connect(dev: tuple[str, str]) -> list[str]:
    return ["-c", f"port={dev[0]}", f"sn={dev[1]}"]


def backup(log: BinaryIO, dev: tuple[str, str]) -> None:
    folder = Path("backups")
    folder.mkdir(exist_ok=True)
    path = folder / f"{dev[1]}-{stamp()}.bin"
    if path.exists():
        raise ValueError(f"Backup already exists: {path}")
    cube(log, *connect(dev), "-u", BASE, str(SIZE), str(path))
    if path.stat().st_size != SIZE:
        raise ValueError("Full-chip backup is not 2 MiB; flashing aborted")
    sha = digest(path)
    path.with_suffix(".sha256").write_text(f"{sha}  {path.name}\n")
    print(f"  Backed up {path}  SHA-256 {sha}", flush=True)


def unpack_bins(images: dict, names: list[str]) -> None:
    data = Path("blocks.bin").read_bytes()
    Path("bin").mkdir(exist_ok=True)
    for name in names:
        spec = images[name]["bin"]
        binary = b"".join(data[i * 1024 : (i + 1) * 1024] for i in spec["blocks"])
        Path(spec["file"]).write_bytes(binary[: spec["size"]])


def verify(info: dict) -> None:
    for key in ("hex", "bin") if "hex" in info else ("bin",):
        path = Path(info[key]["file"])
        if digest(path) != info[key]["sha256"]:
            raise ValueError(f"{path} SHA-256 mismatch")


def h743_ports(log: BinaryIO, phase: str, seen: set[str]) -> list[str]:
    """Match per descriptors.c. CDC has iSerialNumber=0; only ROM DFU exposes the board serial."""
    matches = []
    for port in list_ports.comports():
        vid, pid = port.vid, port.pid
        sn = port.serial_number or ""
        if sn.upper() in EXCLUDE_STLINK_SNS or (
            vid == 0x0483
            and (
                pid in STLINK_PIDS
                or "STLINK" in (port.product or "").upper().replace("-", "")
            )
        ):
            status = "excluded ST-Link"
        elif (vid, pid) == (0xCAFE, 0x4001) and port.product == "H743PRO CDC":
            status = "matched H743 CDC"
            matches.append(port.device)
        else:
            status = "ignored other serial"
        usb_id = f"{vid:04X}:{pid:04X}" if None not in (vid, pid) else "unknown"
        line = (
            f"{phase} {status} {port.device} VID:PID={usb_id} SN={sn or '-'} "
            f"manufacturer={port.manufacturer!r} product={port.product!r}"
        )
        # Polls every 200 ms while waiting for enumeration; log each unique port entry once per phase.
        if line not in seen:
            log.write(f"\n{line}\n".encode())
            seen.add(line)
    return matches


def flash(log: BinaryIO, dev: tuple[str, str], info: dict) -> None:
    verify(info)
    if h743_ports(log, "pre-flash", set()):
        raise ValueError("H743 CDC still present before flashing; ensure previous firmware has exited")
    target = [info["hex"]["file"]] if "hex" in info else [info["bin"]["file"], BASE]
    output = cube(log, *connect(dev), "-w", *target, "-v")
    if not re.search(
        r"(?i)\b(?:verified successfully|verification successful)\b", output
    ):
        raise ValueError("Flash verification success not seen; aborting boot")
    # Connection may drop before CLI returns when ROM exits DFU; tolerate GO failure only after verification.
    try:
        cube(log, *connect(dev), "-g", BASE, timeout=GO_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        log.write(exc.stdout or b"")
        warn(log, f"GO timed out after {GO_TIMEOUT} s; continuing to wait for CDC")
    except (OSError, ValueError) as exc:
        warn(log, f"GO failed ({exc}); continuing to wait for CDC")


def open_port(seconds: int, log: BinaryIO) -> serial.Serial:
    window = CDC_MARGIN + 4 * seconds
    seen = set()
    for attempt in range(2):
        if attempt:
            warn(
                log,
                f"CDC not detected; press K_RST once only (do not press K_BOOT), waiting another {window} s",
            )
        deadline = time.monotonic() + window
        while time.monotonic() < deadline:
            paths = h743_ports(log, "capture", seen)
            if len(paths) > 1:
                raise ValueError("Multiple H743 CDC ports detected; stopping capture")
            if paths:
                return serial.Serial(
                    paths[0], 115200, timeout=0.2, write_timeout=3, exclusive=True
                )
            time.sleep(0.2)
    raise ValueError(
        "H743 CDC still not enumerated; stopping capture. Record the D2 blink count per group and check chip, clock, USB wiring, and power"
    )


def capture(port: serial.Serial, log: BinaryIO, info: dict) -> list[str]:
    port.write(b"READ\n")
    deadline = time.monotonic() + CDC_MARGIN
    lines = []
    pending = bytearray()
    header = SMOKE if info["build"] == "smoke" else BENCH
    while time.monotonic() < deadline:
        part = port.read_until(size=512)
        log.write(part)
        pending.extend(part)
        if len(pending) > 512:
            raise ValueError("Serial line too long")
        if not pending.endswith(b"\n"):
            continue
        line = pending.decode("ascii").rstrip("\r\n")
        pending.clear()
        if line == "ERROR":
            raise ValueError("Firmware reported an error")
        if line == info["end"]:
            if len(lines) + 1 != info["serial_lines"]:
                raise ValueError("Serial line count mismatch")
            return lines
        if (line == header) != (not lines):
            raise ValueError("Serial header invalid or duplicated")
        if len(lines) + 1 >= info["serial_lines"]:
            raise ValueError("End marker mismatch")
        lines.append(line)
    raise ValueError(f"Serial timeout after {len(lines)} lines; missing {info['end']}")


def check_smoke(row: list[str]) -> str:
    raw, dev, rev, hz, us, ic, dc, dwt, isolated, fp = row
    if not (
        int(raw, 16) & 0xFFF == int(dev, 16) == 0x450
        and int(raw, 16) >> 16 == int(rev, 16) == 0x2003
    ):
        raise ValueError(f"Chip/revision mismatch {raw}; expected 0x450 Rev V")
    if [ic, dc, dwt, isolated, fp] != ["1", "1", "1", "1", "1.125"]:
        raise ValueError(f"I/D cache, DWT, timing isolation, or FP64 error: {row}")
    if abs(int(hz) - 480000000) > 480000 or abs(int(us) - 125000) > 125:
        raise ValueError(
            f"Clock measurement error: DWT {hz} Hz, TIM2 {us} us; check PLL and TIM2 prescaler"
        )
    return f"Rev V  TIM2-derived {int(hz) / 1e6:.3f} MHz  TIM2 {us} us  I/D cache, DWT, FP64 OK"


def check_bench(name: str, tag: str, rows: list[list[str]]) -> str:
    with open("expected.csv", newline="") as f:
        expected = [
            r
            for r in list(csv.reader(f))[1:]
            if r[0] == tag and name in (tag, tag + "-" + r[1])
        ]
    if len(expected) != len(rows):
        raise ValueError("QEMU expected row count mismatch")
    for row, ref in zip(rows, expected):
        if len(row) != 10 or row[:5] + row[9:] != ref:
            raise ValueError(f"QEMU mismatch: expected {ref}, got {row}")
        warm, repeat, cycles, us = row[5:9]
        if ref[4] in ("ECONFIG", "NONFINITE"):
            if any(row[5:9]):
                raise ValueError(f"{ref[4]} row contains timing values: {row}")
        elif (
            ref[4] != "OK"
            or not Decimal(cycles).is_finite()
            or not Decimal(us).is_finite()
            or int(warm) < 2
            or repeat != "7"
            or Decimal(cycles) <= 0
            or Decimal(us) <= 0
            or abs(Decimal(cycles) / 480 - Decimal(us)) > Decimal("0.000001")
        ):
            raise ValueError(f"Timing error: {row}")
    econfig = sum(r[4] == "ECONFIG" for r in rows)
    nonfinite = sum(r[4] == "NONFINITE" for r in rows)
    return f"{len(rows)} rows match QEMU, including {econfig} expected ECONFIG and {nonfinite} expected NONFINITE"


def load_device_config(args: argparse.Namespace) -> tuple[str, set[str], Path]:
    cfg: dict = {}
    cfg_path = args.config
    if cfg_path is not None:
        cfg = json.loads(cfg_path.read_text())
    elif Path("device.json").is_file():
        cfg = json.loads(Path("device.json").read_text())
    dfu_serial = args.dfu_serial or cfg.get("dfu_serial") or ""
    if not isinstance(dfu_serial, str) or not re.fullmatch(
        r"[0-9a-fA-F]+", dfu_serial.strip()
    ):
        raise ValueError(
            "Missing valid H743 DFU serial number: provide via --dfu-serial or local device.json (see device.json.example)"
        )
    raw_exclude = cfg.get("exclude_stlink_sn") or []
    if isinstance(raw_exclude, str):
        raw_exclude = [raw_exclude]
    exclude = {s.strip().upper() for s in [*raw_exclude, *(args.exclude_stlink_sn or [])] if s.strip()}
    cli_val = args.cli or cfg.get("cli") or os.environ.get("STM32_PROGRAMMER_CLI")
    cli_path = Path(cli_val).expanduser() if cli_val else DEFAULT_CLI
    return dfu_serial.strip().upper(), exclude, cli_path


def main() -> None:
    global CLI, EXCLUDE_STLINK_SNS
    manifest = json.loads(Path("manifest.json").read_text())
    images = manifest["images"]
    parser = argparse.ArgumentParser(prog="./run.sh")
    parser.add_argument("image", choices=[*images, "all"])
    parser.add_argument("--dfu-serial", help="Target H743 ROM DFU serial number (hex; required or set in device.json)")
    parser.add_argument(
        "--exclude-stlink-sn",
        action="append",
        help="Local ST-Link serial numbers to exclude (repeatable or set in device.json)",
    )
    parser.add_argument("--config", type=Path, help="Local device config JSON (defaults to ./device.json)")
    parser.add_argument("--cli", help="Path to STM32_Programmer_CLI")
    args = parser.parse_args()
    dfu_serial, EXCLUDE_STLINK_SNS, CLI = load_device_config(args)
    names = manifest["default"] if args.image == "all" else [args.image]
    if digest(Path("expected.csv")) != manifest["expected_sha256"]:
        raise ValueError("expected.csv SHA-256 mismatch")
    v4 = manifest.get("layout") == "v4" or Path("blocks.bin").exists()
    if v4:
        unpack_bins(images, names)
    for name in names:
        verify(images[name])

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / f"cube-{stamp()}.log").open("xb", buffering=0) as cli_log:
        try:
            dev = discover(cli_log)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{exc}. To enter DFU for the first time, {KEYS}") from exc
        if dev[1].upper() != dfu_serial:
            raise ValueError("Target DFU serial number mismatch")
        backup(cli_log, dev)
        for i, name in enumerate(names, 1):
            info = images[name]
            print(
                f"[{i}/{len(names)}] Flashing {name}; CDC expected in ~{info['estimated_seconds']} s",
                flush=True,
            )
            path = RESULTS / f"{name}-{stamp()}"
            flash(cli_log, dev, info)
            with (
                path.with_suffix(".log").open("xb", buffering=0) as log,
                open_port(info["estimated_seconds"], cli_log) as port,
            ):
                lines = capture(port, log, info)
                if v4:
                    label, free = lines.pop().split(",")
                    if label != "STACK_FREE" or not 4096 <= int(free) <= 32768:
                        raise ValueError("Stack headroom anomaly")
                    print(f"  Stack headroom: {free} B", flush=True)
                rows = list(csv.reader(lines[1:]))
                detail = (
                    check_smoke(rows[0])
                    if name == "smoke"
                    else check_bench(name, info["build"], rows)
                )
                port.write(b"DFU\n")
                port.flush()
            dev = discover(cli_log, dev[1])
            path.with_suffix(".csv").write_text("\n".join(lines) + "\n")
            print(f"  {detail}  {path}.csv", flush=True)
    print(f"PASS  {len(names)}/{len(names)} images passed self-check and returned to DFU")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        KeyError,
        InvalidOperation,
        subprocess.SubprocessError,
        csv.Error,
    ) as exc:
        sys.exit(f"FAIL  {exc}; check raw logs under results/")
