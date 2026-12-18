"""Read STLINK VCP on Linux. Start this script first, then reset the target board."""

from __future__ import annotations

import csv
import sys
import termios
import tty
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path

HEADER = "build,method,track,steps,status,warmup,repeat,cycles_per_step_median,us_per_step_median"


def capture(lines: Iterator[bytes]) -> None:
    seen = set()
    tag = None
    for raw in lines:
        line = raw.decode("ascii").strip()
        if line == "ERROR":
            raise RuntimeError("Firmware counter or execution error")
        if line == HEADER:
            if tag is not None:
                raise RuntimeError("Board reset mid-capture")
            print(line, flush=True)
            tag = ""
            continue
        if tag is None:
            continue
        build, method, track, steps, status, warm, repeat, cycles, us = next(csv.reader([line]))
        if tag and build != tag or (method, track) in seen:
            raise ValueError(f"Batch changed or duplicate line: {line}")
        tag = build
        if status == "OK":
            if int(steps) <= 0 or int(warm) < 2 or repeat != "7":
                raise ValueError(line)
            if Decimal(cycles) <= 0 or abs(Decimal(cycles) / 480 - Decimal(us)) > Decimal(
                "0.000001"
            ):
                raise ValueError(line)
        elif status not in ("ECONFIG", "NONFINITE") or any((warm, repeat, cycles, us)):
            raise ValueError(line)
        print(line, flush=True)
        seen.add((method, track))
        if len(seen) == 104:
            return
    raise EOFError(f"Only read {len(seen)}/104 lines")


def main() -> None:
    port = Path(sys.argv[1])
    with port.open("rb", buffering=0) as stream:
        fd = stream.fileno()
        saved = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            attrs = termios.tcgetattr(fd)
            attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
            attrs[4] = attrs[5] = termios.B115200
            termios.tcsetattr(fd, termios.TCSAFLUSH, attrs)
            print("Serial port ready; please reset the board", file=sys.stderr, flush=True)
            capture(iter(stream))
        finally:
            termios.tcsetattr(fd, termios.TCSANOW, saved)


if __name__ == "__main__":
    main()
