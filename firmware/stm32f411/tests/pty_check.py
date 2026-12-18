"""Load the real collector from the delivery package, stubbing only the Cube process, serial port enumeration, and wait timers."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import pty
import select
import struct
import subprocess
import tarfile
import tempfile
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

import serial

C_DIR = Path(__file__).resolve().parents[3] / "c"
BUILD_ROOT = Path(os.environ.get("POLICYKF_MCU_BUILD", C_DIR / "build/mcu")).resolve()
ROOT = Path(os.environ.get("POLICYKF_F411_OUT", BUILD_ROOT / "f411")).resolve()
SN = "00112233445566778899AABB"
UID = "11223344 55667788 99AABBCC"
ORIGINAL = (
    struct.pack("<II", 0x20020000, 0x08001001) + bytes(range(256)) * 2047 + bytes(248)
)
REAL_SERIAL = serial.Serial
VCP = "/dev/cu.usbmodemTEST01"


def load_hex(path: Path) -> bytes:
    out = bytearray()
    base = 0
    for line in path.read_text().splitlines():
        b = bytes.fromhex(line[1:])
        assert line[0] == ":" and sum(b) % 256 == 0 and len(b) == 5 + b[0]
        if b[3] == 4:
            base = int.from_bytes(b[4:-1], "big") << 16
        elif b[3] == 0:
            assert base + int.from_bytes(b[1:3], "big") == 0x08000000 + len(out)
            out.extend(b[4:-1])
        else:
            assert b[3] in (1, 5)
    return bytes(out)


class Board:
    def __init__(self, app, case):
        self.app = app
        self.case = case
        self.data = ORIGINAL
        self.calls = []
        self.writes = []
        self.pair = pty.openpty()
        self.thread = None
        self.port = None
        self.did_read = False

    def connect(self, device, speed, **kwargs):
        assert device == VCP and speed == 115200
        if self.thread:
            self.thread.join(2)
            assert not self.thread.is_alive()
        if self.port:
            assert not self.port.is_open
        self.port = REAL_SERIAL(os.ttyname(self.pair[1]), speed, **kwargs)
        return self.port

    def respond(self):
        master = self.pair[0]
        case = self.case
        if self.data == ORIGINAL:
            if select.select([master], [], [], 2)[0]:
                token = os.read(master, 200)
                if case == "no_echo" or (self.writes and case == "post_echo"):
                    token = b"oops"
                os.write(master, token)
            return
        tag = self.writes[-1]
        if case == "read":
            if (
                not select.select([master], [], [], 2)[0]
                or os.read(master, 100) != b"READ\n"
            ):
                return
            self.did_read = True
        with Path("expected.csv").open() as f:
            rows = [r for r in csv.reader(f) if r[0] == tag]
        text = "CLOCK,HSE,100000000,125000\r\n" + self.app.HEADER + "\r\n"
        for r in rows:
            values = ["2", "7", "250.000000", "2.500000"] if r[4] == "OK" else [""] * 4
            if case == "all" and tag.endswith("-sram"):
                if tag.startswith(("fp32-", "int8-")):
                    values[2:] = ["200.000000", "2.000000"]
                elif tag.startswith("pack4-"):
                    values[2:] = ["300.000000", "3.000000"]
            text += ",".join(r[:5] + values + r[5:]) + "\r\n"
        text += "STACK_FREE,29856\r\nF411_DONE\r\n"
        if case == "crc" or (case == "w32_crc" and tag == "int8-O3-w32-sram"):
            text = text.replace(rows[0][-1] + "\r\n", "1\r\n", 1)
        if case == "missing":
            text = text.split("F411_DONE")[0]
        for key, src, repl in [
            ("hsi", "HSE", "HSI"),
            ("clock", "100000000", "99000000"),
            ("src", "HSE", "LSE"),
            ("stack", "29856", "12"),
            ("header", "build,", "invalid,"),
            ("end", "F411_DONE", "OTHER"),
            ("time", "2.500000", "2.600000"),
            ("repeat", ",2,7,", ",2,6,"),
            ("warm", ",2,7,", ",0,7,"),
            ("nan", "2.500000", "NaN"),
            ("astf", "ECONFIG,,,,", "ECONFIG,2,,,"),
            ("duplicate", self.app.HEADER, self.app.HEADER + "\r\n" + self.app.HEADER),
            ("firmware", "CLOCK", "ERROR\r\nCLOCK"),
            ("long", "CLOCK", "a" * 520),
        ]:
            if case == key:
                text = text.replace(src, repl, 1)
        if case == "incomplete":
            text = text[:80]
        os.write(master, text[:9].encode())
        os.write(master, text[9:].encode())

    def cli(self, cmd, **kwargs):
        p = cmd[6:]
        self.calls.append(p)
        assert cmd[1:6] == [
            "-c",
            "port=SWD",
            "sn=" + SN,
            "mode=" + ("HOTPLUG" if p[0] == "-r32" else "NORMAL"),
            "freq=1000",
        ]
        case = self.case
        text = f"ST-LINK SN  : {SN}\nDevice ID : 0x431\n"
        if p[0] == "-r32":
            assert p == ["-r32", "0x1FFF7A10", "12"]
            text += "0x1FFF7A10 : " + UID + "\n"
            if case == "sn":
                text = text.replace(SN, "ABCDE")
            if case == "id":
                text = text.replace("0x431", "0x450")
            if case == "dup_id":
                text += "Device ID : 0x431\n"
            if case == "uid" or (case == "swap" and self.writes):
                text = text.replace(UID, "11223344 55667788 99AABBCD")
            if case == "truncated":
                text = text.replace(UID, UID[:17])
        else:
            assert self.calls[-2][0] == "-r32"
            if p[0] == "-u":
                assert p[:3] == ["-u", "0x08000000", "0x80000"] and len(p) == 4
                target = Path(p[3])
                assert not target.exists() and target.name in (
                    "before.bin",
                    "after.bin",
                )
                data = self.data
                if case == "short":
                    data = data[:-1]
                if case == "invalid":
                    data = bytes(len(data))
                if case == "readback" and self.writes:
                    data = data[:-1] + b"X"
                target.write_bytes(data)
            elif p[0] == "-w":
                assert len(p) == 3 and p[-1] == "-v"
                path = Path(p[1])
                assert path.suffix == ".hex"
                self.writes.append(path.stem)
                data = load_hex(path)
                if path.stem != "echo":
                    assert data == (Path("bin") / (path.stem + ".bin")).read_bytes()
                assert len(data) <= 0x60000
                self.data = data + self.data[len(data) :]
                if case == "unverified" and path.stem != "echo":
                    pass
                elif case == "error" and path.stem != "echo":
                    text += "Error: write\n"
                else:
                    text += "Download verified successfully\n"
            else:
                assert p == ["-rst"] and self.port and self.port.is_open
                self.thread = Thread(target=self.respond)
                self.thread.start()
        return subprocess.CompletedProcess(
            cmd, 0, ("\x1b[32m" + text + "\x1b[0m").encode()
        )


def run(app, manifest, case, source=None):
    board = Board(app, case)
    ports = [
        SimpleNamespace(device=VCP, serial_number=SN),
        SimpleNamespace(device=VCP + "9", serial_number="other"),
    ]
    if case == "no_port":
        ports = ports[1:]
    if case == "multi":
        ports += ports[:1]
    tag = "fp32-O2-vb" if case == "astf" else "pack4-O3-w64a"
    second = manifest.get("round2", False)
    if second:
        tag = "int8-O3-w64a-sram"
    if case in ("all", "tie", "w32_crc"):
        tag = "all"
    args = argparse.Namespace(
        image=tag, restore=source, port=VCP
    )
    folder = Path("results") / case
    folder.mkdir(parents=True)
    target = (
        Path("expected.csv") if case == "expected" else Path("bin") / (tag + "." + case)
    )
    corrupt_hex = second and case == "hex"
    if corrupt_hex:
        manifest["images"][tag]["hex"], saved_hex = (
            "bad",
            manifest["images"][tag]["hex"],
        )
    elif case in ("hex", "bin", "expected"):
        saved = target.read_bytes()
        target.write_bytes(b"bad")
    error = None
    try:
        with (
            patch.object(app.subprocess, "run", board.cli),
            patch.object(app.list_ports, "comports", lambda: ports),
            patch.object(app.serial, "Serial", board.connect),
            (folder / "cube.log").open("xb") as log,
        ):
            app.collect(args, folder, log, manifest)
    except ValueError as exc:
        error = exc
    finally:
        if board.thread:
            board.thread.join(2)
        for fd in board.pair:
            os.close(fd)
        if corrupt_hex:
            manifest["images"][tag]["hex"] = saved_hex
        elif case in ("hex", "bin", "expected"):
            target.write_bytes(saved)
    assert (error is None) == (case in ("all", "tie", "hsi", "read", "restore")), (
        case,
        error,
    )
    assert Path("backup/before.bin").read_bytes() == b"old"
    if case in (
        "sn",
        "id",
        "dup_id",
        "uid",
        "truncated",
        "hex",
        "bin",
        "expected",
        "bad_backup",
        "bad_hex",
    ):
        assert len(board.calls) == 1 and not board.writes
    elif case in ("short", "invalid", "no_echo", "no_port", "multi"):
        assert not board.writes
    elif case == "w32_crc":
        assert board.writes == [t for t in manifest["images"] if "-w32" in t] + ["echo"]
        assert board.data == ORIGINAL and (folder / "RESTORED").exists()
        assert not (folder / "selection.json").exists()
    elif case == "swap":
        assert board.writes == [tag] and isinstance(error, app.IdentityError)
    else:
        plan = list(manifest["images"]) if tag == "all" else [tag]
        if second and tag == "all":
            plan = [t for t in plan if "-w32" in t]
            decisions = json.loads((folder / "selection.json").read_text())
            for mode in ("fp32", "pack4", "int8"):
                loc = "sram" if case == "all" and mode != "pack4" else "flash"
                loc64 = loc if mode == "int8" else "flash"
                assert decisions[mode]["w16"] == loc and decisions[mode]["w64"] == loc64
                plan.extend(
                    [
                        f"{mode}-O3-w16-{loc}",
                        f"{mode}-O3-w64a-{loc64}",
                        f"{mode}-O3-w64b-{loc64}",
                    ]
                )
            assert len(plan) == 19
            assert sum(manifest["images"][t]["rows"] for t in plan) == 96
        assert board.writes == ([] if source else plan) + ["echo"]
        assert board.data == ORIGINAL
        assert (folder / "RESTORED").exists() == (case not in ("readback", "post_echo"))
        if case == "read":
            assert board.did_read
        if not source:
            assert (folder / "before.bin").read_bytes() == ORIGINAL
            assert len(list(folder.glob("*.csv"))) == (
                len(plan)
                if tag == "all"
                else int(case in ("read", "hsi", "post_echo", "readback"))
            )
    print("PASS", case, flush=True)
    return folder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round2", action="store_true")
    second = parser.parse_args().round2
    kit = "mac-kit-f411b" if second else "mac-kit-f411"
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="Mac folder ") as tmp:
        with tarfile.open(ROOT / "keep" / (kit + ".tar.gz")) as tar:
            tar.extractall(tmp, filter="data")
        os.chdir(Path(tmp) / kit)
        Path("backup").mkdir()
        Path("backup/before.bin").write_bytes(b"old")
        spec = importlib.util.spec_from_file_location("capture", "capture.py")
        app = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(app)
        # Verify exit with error when required identity arguments are missing (no defaults)
        for missing in (
            dict(stlink_sn=None, uid=UID, port=VCP),
            dict(stlink_sn=SN, uid=None, port=VCP),
            dict(stlink_sn=SN, uid=UID, port=None),
        ):
            bad_args = argparse.Namespace(config=None, cli=None, **missing)
            try:
                app.load_device_config(bad_args)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Missing identity argument did not raise an error: {missing}")
        good_args = argparse.Namespace(
            config=None, cli=None, stlink_sn=SN, uid=UID, port=VCP
        )
        app.SN, app.UID, _, _ = app.load_device_config(good_args)
        app.ECHO_TIMEOUT = 0.6
        app.TIMEOUT = 1
        app.READ_INTERVAL = 0.1
        orig_sleep = app.time.sleep
        app.time.sleep = lambda t: orig_sleep(0.01)
        manifest = json.loads(Path("manifest.json").read_text())
        for case in "all hsi read sn id uid truncated dup_id hex bin expected short invalid no_port multi no_echo swap unverified error clock src stack header end time repeat warm nan astf duplicate firmware long missing incomplete readback post_echo".split():
            run(app, manifest, "tie" if second and case == "astf" else case)
        if second:
            run(app, manifest, "w32_crc")
        source = Path("results/all")
        run(app, manifest, "restore", source)
        for case, name in [("bad_backup", "before.bin"), ("bad_hex", "echo.hex")]:
            target = source / name
            data = target.read_bytes()
            target.write_bytes(data[:-1])
            run(app, manifest, case, source)
            target.write_bytes(data)


if __name__ == "__main__":
    main()
