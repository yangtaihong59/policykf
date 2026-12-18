"""Host-side flashing, serial capture, and QEMU verification. Invoked by run.sh in the unpacked bundle directory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import BinaryIO

try:
    import serial
except ImportError:
    sys.exit("Please install pyserial and retry: python3 -m pip install pyserial")

VOLUMES = Path("/Volumes")
DEV = Path("/dev")
SMOKE = "DBGMCU_IDCODE,dev_id,rev_id,sysclk_hz,tim2_us,icache,dcache,dwt,fp64"
BENCH = "build,method,track,steps,status,warmup,repeat,cycles_per_step_median,us_per_step_median,crc32"


def unique(root: Path, pattern: str) -> Path:
    paths = sorted(root.glob(pattern))
    if len(paths) != 1:
        raise ValueError(
            f"Found {len(paths)} matches for {root}/{pattern}; connect only one H753ZI and check CN1 and USB cable"
        )
    return paths[0]


def open_port(requested: str | None = None) -> serial.Serial:
    device = requested or str(unique(DEV, "cu.usbmodem*" if sys.platform == "darwin" else "ttyACM*"))
    return serial.Serial(device, 115200, timeout=0.2, exclusive=True)


def flash(binary: Path, flasher: str) -> Path | None:
    if flasher == "disk":
        volume = unique(VOLUMES, "NOD*_H753*")
        # Use short filenames to avoid extra LFN and AppleDouble entries on the virtual FAT volume.
        subprocess.run(
            ["cp", binary, volume / "FLASH.BIN"],
            check=True,
            timeout=120,
            env=dict(os.environ, COPYFILE_DISABLE="1"),
        )
        subprocess.run(["sync"], check=True, timeout=30)
        return volume
    if flasher == "cube":
        cmd = [
            "STM32_Programmer_CLI",
            "-c",
            "port=SWD",
            "-w",
            binary,
            "0x08000000",
            "-v",
            "-rst",
        ]
    else:
        cmd = ["st-flash", "--reset", "write", binary, "0x08000000"]
    subprocess.run(cmd, check=True, timeout=120)
    return None


def capture(info: dict, flasher: str, log: BinaryIO, port_path: str | None = None) -> list[str]:
    binary = Path(info["file"])
    if hashlib.sha256(binary.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError(f"{binary} SHA-256 mismatch; flashing aborted")
    port = open_port(port_path)
    try:
        port.reset_input_buffer()
        volume = flash(binary, flasher)
        start = time.monotonic()
        lines = []
        pending = bytearray()
        header = SMOKE if info["build"] == "smoke" else BENCH
        while True:
            elapsed = time.monotonic() - start
            if elapsed > (45 if not lines else 45 + 4 * info["estimated_seconds"]):
                raise ValueError(
                    f"Serial timeout after {len(lines)} lines; missing header or {info['end']}"
                )
            if volume and not lines and (volume / "FAIL.TXT").exists():
                raise ValueError((volume / "FAIL.TXT").read_text(errors="replace"))
            try:
                part = port.read_until()
            except (serial.SerialException, OSError):
                # Device path may change when STLINK re-enumerates; disconnect after header means incomplete data.
                if lines:
                    raise
                port.close()
                while time.monotonic() - start < 45:
                    time.sleep(0.2)
                    try:
                        port = open_port(port_path)
                        break
                    except (ValueError, OSError):
                        continue
                else:
                    raise ValueError("VCP did not recover after reset")
                pending.clear()
                continue
            if not part:
                continue
            log.write(part)
            pending.extend(part)
            if not pending.endswith(b"\n"):
                continue
            raw = bytes(pending).rstrip(b"\r\n")
            pending.clear()
            if not lines and raw != b"ERROR":
                # Reset may truncate old firmware output; bytes before header stay only in the raw log.
                if not raw.endswith(header.encode()):
                    continue
                raw = header.encode()
            line = raw.decode("ascii")
            if line.endswith("ERROR"):
                raise ValueError(f"Firmware reported an error: {line}")
            if line == info["end"]:
                break
            if lines and line == header:
                raise ValueError("Board reset mid-capture")
            if len(lines) + 1 == info["serial_lines"]:
                raise ValueError(f"Expected end marker {info['end']}, got {line}")
            lines.append(line)
            if len(lines) % 20 == 1:
                print(
                    f"  Received {len(lines) - 1}/{info['serial_lines'] - 2} rows", flush=True
                )
        if volume:
            deadline = time.monotonic() + 30
            while not volume.is_dir():
                if time.monotonic() >= deadline:
                    raise ValueError(f"{volume} did not remount")
                time.sleep(0.2)
            if (volume / "FAIL.TXT").exists():
                raise ValueError((volume / "FAIL.TXT").read_text(errors="replace"))
        if len(lines) + 1 != info["serial_lines"]:
            raise ValueError(
                f"Got {len(lines) + 1} lines including end marker; expected {info['serial_lines']}"
            )
        return lines
    finally:
        port.close()


def check_smoke(row: list[str]) -> str:
    raw, dev, rev, hz, us, ic, dc, dwt, fp = row
    if not (
        int(raw, 16) & 0xFFF == int(dev, 16) == 0x450
        and int(raw, 16) >> 16 == int(rev, 16) == 0x2003
    ):
        raise ValueError(f"Chip/revision mismatch {raw}; expected 0x450 Rev V")
    if [ic, dc, dwt, fp] != ["1", "1", "1", "1.125"]:
        raise ValueError(f"I/D cache, DWT, or FP64 error: {row}")
    if abs(int(hz) - 480000000) > 480000 or abs(int(us) - 125000) > 125:
        raise ValueError(f"Clock measurement error: DWT {hz} Hz, TIM2 {us} us; check X2 and 8 MHz MCO")
    return f"Rev V  {int(hz) / 1e6:.3f} MHz  TIM2 {us} us  I/D cache, DWT, FP64 OK"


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
        if ref[4] == "ECONFIG":
            if any(row[5:9]):
                raise ValueError(f"ECONFIG row contains timing values: {row}")
        elif (
            int(warm) < 2
            or repeat != "7"
            or Decimal(cycles) <= 0
            or Decimal(us) <= 0
            or abs(Decimal(cycles) / 480 - Decimal(us)) > Decimal("0.000001")
        ):
            raise ValueError(f"Timing error: {row}")
    return f"{len(rows)} rows match QEMU, including {sum(r[4] == 'ECONFIG' for r in rows)} expected ECONFIG"


def main() -> None:
    manifest = json.loads(Path("manifest.json").read_text())
    parser = argparse.ArgumentParser(prog="./run.sh")
    parser.add_argument("image", choices=[*manifest, "all"])
    parser.add_argument(
        "--flasher", choices=["disk", "cube", "st-flash"], default="disk"
    )
    parser.add_argument("--port", help="Explicit VCP serial port path (e.g. /dev/cu.usbmodem* or /dev/ttyACM*)")
    args = parser.parse_args()
    names = (
        [key for key, entry in manifest.items() if key == entry["build"]]
        if args.image == "all"
        else [args.image]
    )
    Path("results").mkdir(exist_ok=True)
    for i, name in enumerate(names, 1):
        info = manifest[name]
        print(
            f"[{i}/{len(names)}] Flashing {name}; estimated runtime {info['estimated_seconds']} s",
            flush=True,
        )
        utc = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = Path("results") / f"{name}-{utc}"
        with path.with_suffix(".log").open("xb", buffering=0) as log:
            lines = capture(info, args.flasher, log, args.port)
        rows = list(csv.reader(lines[1:]))
        detail = (
            check_smoke(rows[0])
            if name == "smoke"
            else check_bench(name, info["build"], rows)
        )
        path.with_suffix(".csv").write_text("\n".join(lines) + "\n")
        print(f"  {detail}  {path}.csv", flush=True)
    print(f"PASS  {len(names)}/{len(names)} images passed self-check")
    print("Results saved under results/*.csv and results/*.log")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        InvalidOperation,
        subprocess.SubprocessError,
        csv.Error,
    ) as exc:
        sys.exit(f"FAIL  {exc}; check raw logs under results/")
