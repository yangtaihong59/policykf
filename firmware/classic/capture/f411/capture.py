"""Capture F411 only via the specified ST-Link and USART1, restoring all touched sectors verbatim before exit."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from statistics import median

import serial
from serial.tools import list_ports

# STM32CubeProgrammer CLI: macOS bundle location if present, otherwise the executable on PATH.
_MAC_CLI = (
    Path.home()
    / "Library/Application Support/stm32cube/bundles/programmer/2.24.0+st.1/bin/STM32_Programmer_CLI"
)
DEFAULT_CLI = _MAC_CLI if _MAC_CLI.exists() else Path(shutil.which("STM32_Programmer_CLI") or "STM32_Programmer_CLI")
CLI = Path(os.environ.get("STM32_PROGRAMMER_CLI", DEFAULT_CLI))
SN = ""
UID: tuple[str, str, str] = ("", "", "")
SIZE = 0x80000
BASE = 0x08000000
HEADER = "build,method,track,steps,status,warmup,repeat,cycles_per_step_median,us_per_step_median,crc32"
TIMEOUT = 4 * 3600
READ_INTERVAL = 15
ECHO_TIMEOUT = 5


class IdentityError(ValueError):
    """Even restoration writes must stop on a device identity error."""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cube(log, *args: str) -> None:
    probe = args == ("-r32", "0x1FFF7A10", "12")
    mode = "HOTPLUG" if probe else "NORMAL"
    command = [
        str(CLI),
        "-c",
        "port=SWD",
        "sn=" + SN,
        "mode=" + mode,
        "freq=1000",
        *args,
    ]
    log.write(("\n" + repr(command) + "\n").encode())
    proc = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180
    )
    log.write(proc.stdout)
    text = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", proc.stdout.decode(errors="replace"))
    sns = re.findall(r"(?im)^\s*ST-LINK\s+SN\s*:\s*(\S+)", text)
    ids = re.findall(r"(?im)^\s*Device ID\s*:\s*(\S+)", text)
    if (
        [s.upper() for s in sns] != [SN]
        or len(ids) != 1
        or not re.fullmatch(r"(?i)0x0*431", ids[0])
    ):
        raise IdentityError("ST-Link SN or Device ID missing, duplicated, or mismatched; stopping immediately")
    if probe:
        found = re.findall(r"(?im)^[ \t]*(?:0x)?1FFF7A10[ \t]*:([^\r\n]*)", text)
        if (
            len(found) != 1
            or tuple(re.sub(r"(?i)0x", "", found[0]).upper().split()) != UID
        ):
            raise IdentityError("UID mismatch or incomplete readback; stopping immediately")
    if proc.returncode or re.search(r"(?im)^\s*(?:error\b|.*\bfailed\b)", text):
        raise ValueError("CubeProgrammer failed; see cube.log")
    if args[0] == "-w" and not re.search(
        r"(?i)\b(?:verified successfully|verification successful)\b", text
    ):
        raise ValueError("Verification success not seen after flashing")


def identify(log) -> None:
    cube(log, "-r32", "0x1FFF7A10", "12")


def parse_uid(raw: str | list[str] | tuple[str, ...] | None) -> tuple[str, str, str]:
    if isinstance(raw, str):
        parts = raw.replace(",", " ").split()
    elif isinstance(raw, (list, tuple)):
        parts = [str(x).strip() for x in raw]
    else:
        parts = []
    cleaned = tuple(re.sub(r"(?i)^0x", "", p).upper() for p in parts)
    if (
        len(cleaned) != 3
        or any(not re.fullmatch(r"[0-9A-F]{8}", p) for p in cleaned)
        or cleaned == ("00000000", "00000000", "00000000")
    ):
        raise ValueError(
            "Missing valid F411 96-bit UID (three 8-hex-digit words): provide via --uid or local device.json (see device.json.example)"
        )
    return cleaned  # type: ignore[return-value]


def load_device_config(args: argparse.Namespace) -> tuple[str, tuple[str, str, str], str, Path]:
    cfg: dict = {}
    if args.config is not None:
        cfg = json.loads(args.config.read_text())
    elif Path("device.json").is_file():
        cfg = json.loads(Path("device.json").read_text())
    sn = args.stlink_sn or cfg.get("stlink_sn") or ""
    if not isinstance(sn, str) or not re.fullmatch(r"[0-9a-fA-F]+", sn.strip()):
        raise ValueError(
            "Missing valid ST-Link serial number: provide via --stlink-sn or local device.json (see device.json.example)"
        )
    uid = parse_uid(args.uid if args.uid is not None else cfg.get("uid"))
    port = args.port or cfg.get("port") or ""
    if not isinstance(port, str) or not port.strip() or "XXXX" in port:
        raise ValueError(
            "Missing valid serial port path: provide via --port or local device.json (see device.json.example)"
        )
    cli_val = args.cli or cfg.get("cli") or os.environ.get("STM32_PROGRAMMER_CLI")
    cli_path = Path(cli_val).expanduser() if cli_val else DEFAULT_CLI
    return sn.strip().upper(), uid, port.strip(), cli_path


def open_port(requested: str):
    if not requested:
        raise ValueError("Missing serial port path; specify via --port or device.json")
    ports = [
        p
        for p in list_ports.comports()
        if p.device == requested and (p.serial_number or "").upper() == SN
    ]
    if len(ports) != 1:
        raise ValueError(f"Did not match a unique serial port for this ST-Link serial number: {requested}")
    return serial.Serial(
        ports[0].device, 115200, timeout=0.2, write_timeout=3, exclusive=True
    )


def reset(log, port) -> None:
    identify(log)
    port.reset_input_buffer()
    cube(log, "-rst")


def echo(log, requested: str | None) -> None:
    with open_port(requested) as port:
        reset(log, port)
        time.sleep(0.35)
        port.reset_input_buffer()
        token = secrets.token_hex(8).encode()
        port.write(token + b"\r\n")
        received = bytearray()
        end = time.monotonic() + ECHO_TIMEOUT
        while time.monotonic() < end and len(received) < 4096:
            received.extend(port.read(128))
            if token in received:
                log.write(b"\nECHO OK " + bytes(received))
                return
        raise ValueError("USART1 echo self-test failed")


def upload(log, path: Path) -> bytes:
    if path.exists() or path.is_symlink():
        raise ValueError(f"Refusing to overwrite {path}")
    identify(log)
    cube(log, "-u", "0x08000000", "0x80000", str(path))
    data = path.read_bytes()
    if len(data) != SIZE:
        raise ValueError("Backup or readback length is not 512 KiB")
    return data


def echo_hex(data: bytes, limit: int) -> bytes:
    """Restore only the full sectors touched in this run, preserving the original echo firmware and other data in those sectors."""
    sp, pc = struct.unpack_from("<II", data)
    if (
        len(data) != SIZE
        or limit not in (0x40000, 0x60000)
        or not (
            0x20000000 < sp <= 0x20020000
            and sp % 4 == 0
            and pc & 1
            and BASE < pc < BASE + SIZE
        )
    ):
        raise ValueError("Invalid backup vector table or address range")
    return intel_hex(data[:limit])


def intel_hex(data: bytes) -> bytes:
    lines = []

    def record(kind: int, offset: int, payload: bytes) -> None:
        raw = struct.pack(">BHB", len(payload), offset, kind) + payload
        lines.append(":" + (raw + bytes([-sum(raw) & 255])).hex().upper())

    for i in range(0, len(data), 32):
        if i % 65536 == 0:
            record(4, 0, struct.pack(">H", (BASE + i) >> 16))
        record(0, i % 65536, data[i : i + 32])
    record(1, 0, b"")
    return ("\n".join(lines) + "\n").encode()


def flash(log, path: Path, sha: str) -> None:
    identify(log)
    if digest(path) != sha:
        raise ValueError(f"{path} SHA-256 mismatch")
    cube(log, "-w", str(path), "-v")


def restore(log, folder: Path, source: Path, requested: str | None) -> None:
    meta = json.loads((source / "backup.json").read_text())
    backup = source / "before.bin"
    if (
        meta["sn"] != SN
        or tuple(meta["uid"]) != UID
        or digest(backup) != meta["sha256"]
    ):
        raise ValueError("Original backup identity or SHA mismatch")
    data = backup.read_bytes()
    path = source / "echo.hex"
    if echo_hex(data, meta["limit"]) != path.read_bytes():
        raise ValueError("echo.hex does not match backup")
    flash(log, path, meta["echo_sha256"])
    if upload(log, folder / "after.bin") != data:
        raise ValueError("Full-chip readback differs after restore")
    echo(log, requested)
    (folder / "RESTORED").write_text(meta["sha256"] + "\n")
    print("Restore succeeded: all 512 KiB match and echo check passed", flush=True)


def validate(row: list[str], ref: list[str]) -> None:
    if len(row) != 10 or row[:5] + row[9:] != ref:
        raise ValueError(f"QEMU mismatch: {row} vs {ref}")
    warm, repeat, cycles, us = row[5:9]
    if ref[4] in ("ECONFIG", "NONFINITE"):
        if any(row[5:9]):
            raise ValueError(f"{ref[4]} contains timing values")
        return
    if (
        ref[4] != "OK"
        or not warm.isdigit()
        or int(warm) < 2
        or repeat != "7"
        or not all(
            re.fullmatch(r"[0-9]+\.[0-9]{6}", v) and Decimal(v) > 0
            for v in (cycles, us)
        )
        or abs(Decimal(cycles) / 100 - Decimal(us)) > Decimal("0.000001")
    ):
        raise ValueError(f"Timing error: {row}")


def capture(port, raw, refs: list) -> list[str]:
    lines = []
    buf = bytearray()
    start = time.monotonic()
    deadline = start + TIMEOUT
    notice = start + 60
    retry = time.monotonic() + READ_INTERVAL
    while time.monotonic() < deadline:
        part = port.read_until(size=512)
        if part:
            # Results are assembled in RAM and flushed at once; wait the full timing window only before the first byte.
            deadline = min(deadline, time.monotonic() + 5)
            raw.write(part)
            buf.extend(part)
            if len(buf) > 512:
                raise ValueError("Serial line too long")
        if not buf.endswith(b"\n"):
            if not buf and not lines and time.monotonic() >= retry:
                if time.monotonic() >= notice:
                    print(
                        f"Waiting for first line ({int(time.monotonic() - start)} s elapsed)", flush=True
                    )
                    notice = time.monotonic() + 60
                port.write(b"READ\n")
                retry = time.monotonic() + READ_INTERVAL
            continue
        line = buf.decode("ascii").rstrip("\r\n")
        buf.clear()
        i = len(lines)
        if line == "ERROR":
            raise ValueError("Firmware reported an error")
        if i == 0:
            name, src, hz, us = line.split(",")
            if (
                name != "CLOCK"
                or src not in ("HSE", "HSI")
                or abs(int(hz) - 100000000) > 100000
                or abs(int(us) - 125000) > 125
            ):
                raise ValueError(f"Clock error: {line}")
            print(line, flush=True)
        elif i == 1:
            if line != HEADER:
                raise ValueError("Header mismatch")
        elif i < len(refs) + 2:
            validate(line.split(","), refs[i - 2])
        elif i == len(refs) + 2:
            name, value = line.split(",")
            if name != "STACK_FREE" or not 4096 <= int(value) < 32768:
                raise ValueError("Stack headroom anomaly")
            print(line, flush=True)
        elif line == "F411_DONE":
            return lines[1:-1]
        else:
            raise ValueError("End marker mismatch")
        lines.append(line)
    raise ValueError("Serial timeout: missing F411_DONE")


def followups(folder: Path, images: dict, measurements: dict) -> list[str]:
    """For each dot-product mode, select placement by equal-weight median cycles/step over both W32 seeds and four trajectories."""
    selected = []
    decisions = {}
    for mode in ("fp32", "pack4", "int8"):
        scores = {}
        for loc in ("flash", "sram"):
            values = [
                Decimal(row[7])
                for tag, lines in measurements.items()
                if tag.startswith(mode + "-O3-w32") and tag.endswith("-" + loc)
                for row in csv.reader(lines[1:])
            ]
            if len(values) != 8:
                raise ValueError(f"Missing W32 measurement for {mode} {loc}")
            scores[loc] = median(values)
        best = "sram" if scores["sram"] < scores["flash"] else "flash"
        w64 = best if mode == "int8" else "flash"
        chosen = [
            f"{mode}-O3-w16-{best}",
            f"{mode}-O3-w64a-{w64}",
            f"{mode}-O3-w64b-{w64}",
        ]
        if not all(tag in images for tag in chosen):
            raise ValueError(f"Missing candidate image {chosen}")
        selected.extend(chosen)
        decisions[mode] = dict(
            cycles_per_step={k: str(v) for k, v in scores.items()},
            w16=best,
            w64=w64,
            images=chosen,
        )
        print(
            f"{mode} W32 Flash {scores['flash']} SRAM {scores['sram']} cycles/step"
            f" → W16 {best}, W64 {w64}",
            flush=True,
        )
    (folder / "selection.json").write_text(json.dumps(decisions, indent=2) + "\n")
    return selected


def schedule(folder: Path, images: dict, names: list[str], adaptive: bool):
    if not adaptive:
        yield from names
        return
    measurements = {}
    for tag in names:
        if "-O3-w32" in tag:
            yield tag
            measurements[tag] = (folder / (tag + ".csv")).read_text().splitlines()
    yield from followups(folder, images, measurements)


def collect(args, folder: Path, log, manifest: dict) -> None:
    identify(log)
    if args.restore:
        restore(log, folder, args.restore, args.port)
        return
    images = manifest["images"]
    names = list(images) if args.image == "all" else [args.image]
    expected = Path("expected.csv")
    if digest(expected) != manifest["expected"]:
        raise ValueError("expected.csv has changed")
    with expected.open(newline="") as src:
        rows = list(csv.reader(src))[1:]
    refs = {}
    second = manifest.get("round2", False)
    hex_dir = folder / "images" if second else Path("bin")
    if second:
        hex_dir.mkdir()
    top = 0
    for tag in names:
        refs[tag] = [r for r in rows if r[0] == tag]
        if len(refs[tag]) != images[tag]["rows"] or not refs[tag]:
            raise ValueError("Expected row count mismatch")
        binary = Path("bin") / (tag + ".bin")
        path = hex_dir / (tag + ".hex")
        if digest(binary) != images[tag]["bin"]:
            raise ValueError(f"{binary} SHA-256 mismatch")
        if second:
            # Only BIN is shipped; verify locally generated HEX matches the HEX round-trip verified on the build host.
            path.write_bytes(intel_hex(binary.read_bytes()))
        if digest(path) != images[tag]["hex"]:
            raise ValueError(f"{path} SHA-256 mismatch")
        top = max(top, binary.stat().st_size)
    if top > 0x60000:
        raise ValueError("Image exceeds restorable flash range")
    backup = folder / "before.bin"
    data = upload(log, backup)
    echo(log, args.port)
    limit = 0x40000 if top <= 0x40000 else 0x60000
    original = folder / "echo.hex"
    original.write_bytes(echo_hex(data, limit))
    meta = dict(
        sn=SN, uid=UID, sha256=digest(backup), echo_sha256=digest(original), limit=limit
    )
    (folder / "backup.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Backed up {backup}  SHA-256 {meta['sha256']}", flush=True)
    dirty = False
    try:
        for tag in schedule(folder, images, names, second and args.image == "all"):
            print(f"Starting {tag}", flush=True)
            dirty = True
            flash(log, hex_dir / (tag + ".hex"), images[tag]["hex"])
            raw_path = folder / (tag + ".log")
            with open_port(args.port) as port, raw_path.open("xb", buffering=0) as raw:
                reset(log, port)
                lines = capture(port, raw, refs[tag])
            (folder / (tag + ".csv")).write_text("\n".join(lines) + "\n")
            print(f"{tag} verified ({len(lines) - 1} rows)", flush=True)
    except IdentityError:
        # Device changed; do not write backup back to it.
        dirty = False
        raise
    finally:
        if dirty:
            restore(log, folder, folder, args.port)


def main() -> None:
    global CLI, SN, UID
    manifest = json.loads(Path("manifest.json").read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "image", nargs="?", choices=["all", *manifest["images"]], default="all"
    )
    parser.add_argument("--stlink-sn", help="ST-Link serial number (hex; required or set in device.json)")
    parser.add_argument("--uid", help="F411 96-bit chip UID as 3 space-separated 8-hex-digit words (required or set in device.json)")
    parser.add_argument("--port", help="ST-Link VCP serial port path (required or set in device.json)")
    parser.add_argument("--config", type=Path, help="Local device config JSON (defaults to ./device.json)")
    parser.add_argument("--cli", help="Path to STM32_Programmer_CLI")
    parser.add_argument("--restore", type=Path, metavar="RUN")
    args = parser.parse_args()
    SN, UID, args.port, CLI = load_device_config(args)
    os.umask(0o077)
    with Path(".capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = Path("results") / datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S%fZ"
        )
        folder.mkdir(parents=True)
        print(f"Run directory: {folder}", flush=True)
        with (folder / "cube.log").open("xb", buffering=0) as log:
            collect(args, folder, log, manifest)
        print("PASS", folder)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        sys.exit(f"FAIL {exc}; check cube.log and RESTORED in this run directory")
