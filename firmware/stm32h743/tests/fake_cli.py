#!/usr/bin/env python3
"""Accept only specified CubeProgrammer arguments; communicate with the PTY driver via a temporary directory."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

home = Path.home()
case = os.environ["TEST_CASE"]
n = len(list(home.glob("return-*")))
v4 = os.environ.get("KIT_VERSION") in ("v4", "v4b")
sn = os.environ.get("TEST_DFU_SERIAL", "DEADBEEF0001")
if case == "wrong_sn":
    sn = "1234ABCD0123"
args = sys.argv[1:]
with (home / "calls").open("a") as f:
    print(*args, file=f)
if args == ["-l", "usb"]:
    if case == "none" or (home / f"go-{n}").exists() or (case == "lost" and n):
        print("No STM32 device in DFU mode connected")
        sys.exit(1)
    count = 2 if case == "many" else 1
    print(f"Total number of available STM32 device in DFU mode: {count}")
    for i in range(count):
        print(f"Device Index           : USB{n + i + 1}")
        print("Product ID             : DFU in FS Mode")
        if case != "nosn":
            print("Serial number          :", "BAD1" if n and case == "swap" else sn)
        print("Device ID              :", "0x0413" if case == "id" else "0x0450")
    sys.exit(0)

assert args[:3] == ["-c", f"port=USB{n + 1}", f"sn={sn}"]
if args[3] == "-u":
    assert args[4:6] == ["0x08000000", "2097152"] and len(args) == 7
    assert n == 0 and not (home / "backup").exists()
    Path(args[6]).write_bytes(b"x" * (37 if case == "short" else 2097152))
    (home / "backup").touch()
elif args[3] == "-w":
    assert (home / "backup").exists() and Path(args[4]).is_file()
    if v4:
        assert args[5:] == ["0x08000000", "-v"] and Path(args[4]).suffix == ".bin"
    else:
        assert args[5:] == ["-v"] and Path(args[4]).suffix == ".hex"
    assert not (home / "current").exists()
    if case == "error":
        print("Error: flash failed")
    elif case != "unverified":
        print("\033[32mDownload verified successfully\033[0m")
        (home / "current").write_text(Path(args[4]).stem)
else:
    assert args[3:] == ["-g", "0x08000000"]
    (home / "current").rename(home / f"go-{n}")
    if case in ("go_timeout", "k_rst"):
        print("GO pending", flush=True)
        time.sleep(30)
    if case == "go_error":
        print("Error: GO failed")
    if case == "go_exit":
        sys.exit(2)
