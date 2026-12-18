"""Unpack and test the real delivery bundle (Linux only); the test copy stubs serial enumeration and timeouts."""

from __future__ import annotations

import hashlib
import json
import os
import select
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

C_DIR = Path(__file__).resolve().parents[3] / "c"
BUILD_ROOT = Path(os.environ.get("POLICYKF_MCU_BUILD", C_DIR / "build/mcu")).resolve()
D = Path(os.environ.get("POLICYKF_H743_OUT", BUILD_ROOT / "h743pro")).resolve()
TEST_DFU_SERIAL = "DEADBEEF0001"
TEST_STLINK_SN = "CAFEBABE0000000000000001"
DEFAULT = [
    "smoke",
    "fp64-O2",
    "fp64-O3",
    "mixed-O2",
    "mixed-O3",
    "cmsis-O3",
    "pack4-O3",
]
NAME = "mac-kit-h743pro"
V3B = os.environ.get("KIT_VERSION") == "v3b"
V4B = os.environ.get("KIT_VERSION") == "v4b"
V4 = V4B or os.environ.get("KIT_VERSION") == "v4"
TMP = Path(tempfile.gettempdir())
if V4:
    D = Path(os.environ.get("POLICYKF_H743_V4_OUT", BUILD_ROOT / "h743pro-v4")).resolve()
    NAME += "-v4b" if V4B else "-v4"
    DEFAULT = ["smoke"] + [
        f"{mode}-O3-{location}-{group}"
        for mode, groups in (
            ("pack4", ("w16", "w32a", "w32b", "w64")),
            ("int8", ("w16w32", "w64a", "w64b")),
        )
        for location in ("flash", "axi", "dtcm")
        for group in groups
        if (location, group) != ("dtcm", "w64")
    ]
if V3B:
    D = Path(os.environ.get("POLICYKF_H743_V3B_OUT", D / "v3b")).resolve()
    DEFAULT = ["smoke", "int8-O3"]
    NAME += "-v3b"
SUCCESS = {"ok", "go_timeout", "go_error", "go_exit", "k_rst", "stlink", "other"}
SMOKE = (
    b"DBGMCU_IDCODE,dev_id,rev_id,dwt_hz_tim2,tim2_us,icache,dcache,dwt,isolated,fp64\r\n"
    b"0x20036450,0x00000450,0x00002003,479999728,125000,1,1,1,1,1.125\r\nH743PRO_DONE\r\n"
)


def payload(name: str, tag: str, case: str) -> bytes:
    data = SMOKE
    if name != "smoke":
        data = (D / tag / "diag.log").read_bytes()
        if name != tag:
            lines = data.splitlines(keepends=True)
            data = b"".join(
                [
                    lines[0],
                    *(
                        r
                        for r in lines[1:-1]
                        if r.split(b",")[1].decode() == name[len(tag) + 1 :]
                    ),
                    lines[-1],
                ]
            )
    if V4 and name == "smoke":
        data = data.replace(b"H743PRO_DONE", b"STACK_FREE,31744\r\nH743PRO_DONE")
    if case == "stack":
        return data.replace(b"STACK_FREE,31744", b"STACK_FREE,4092")
    if case == "incomplete":
        return data.split(b"H743PRO_DONE")[0]
    if case == "missing":
        return data.splitlines(keepends=True)[0] + b"H743PRO_DONE\r\n"
    if case == "reset":
        return data.splitlines(keepends=True)[0] + data
    if case == "firmware":
        return b"ERROR\r\n"
    if case == "crc":
        lines = data.splitlines(keepends=True)
        lines[1] = lines[1].rsplit(b",", 1)[0] + b",4294967296\r\n"
        return b"".join(lines)
    if case == "astf":
        return data.replace(b",ECONFIG,", b",OK,", 1)
    if case == "time":
        return data.replace(b"4800.000000", b"4700.000000", 1)
    if case == "isolation":
        return data.replace(b"1,1.125", b"0,1.125")
    if case == "clock":
        return data.replace(b"479999728", b"400000000")
    if case == "end":
        return data.replace(b"H743PRO_DONE", b"H753_DONE")
    return data


def receive(master: int) -> bytes:
    data = b""
    while not data.endswith(b"\n"):
        assert select.select([master], [], [], 4)[0], data
        data += os.read(master, 256)
    return data


def run(kit: Path, images: dict, arg: str, case: str = "ok") -> None:
    names = DEFAULT if arg == "all" else [arg]
    home = Path(tempfile.mkdtemp(dir=kit.parent))
    cli = (
        home
        / "Library/Application Support/stm32cube/bundles/programmer/2.24.0+st.1/bin/STM32_Programmer_CLI"
    )
    cli.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).with_name("fake_cli.py"), cli)
    cli.chmod(0o755)
    if case in ("hex", "bin", "blocks", "expected"):
        target = kit / (
            {"expected": "expected.csv", "blocks": "blocks.bin"}[case]
            if case in ("expected", "blocks")
            else images[names[-1]][case]["file"]
        )
        saved = target.read_bytes()
        target.write_bytes(bytes([saved[0] ^ 1]) + saved[1:])
    before = set((kit / "results").glob("*"))
    old = set((kit / "backups").glob("*.bin"))
    env = dict(
        os.environ,
        HOME=str(home),
        TEST_CASE=case,
        TEST_DFU_SERIAL=TEST_DFU_SERIAL,
        TEST_STLINK_SN=TEST_STLINK_SN,
    )
    cmd = [kit / "run.sh", arg]
    if case != "missing_serial":
        cmd += ["--dfu-serial", TEST_DFU_SERIAL, "--exclude-stlink-sn", TEST_STLINK_SN]
    with subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as proc:
        for i, name in enumerate(names):
            go = home / f"go-{i}"
            deadline = time.monotonic() + 6
            while not go.exists() and proc.poll() is None:
                assert time.monotonic() < deadline, (name, case)
                time.sleep(0.01)
            if not go.exists():
                break
            assert go.read_text() == name
            if case == "no_cdc":
                break
            if case == "k_rst":
                # Wait for the prompt before simulating CDC after button press rather than sleeping a fixed time.
                (log,) = set((kit / "results").glob("cube-*")) - before
                while "press K_RST once only" not in log.read_text():
                    assert time.monotonic() < deadline and proc.poll() is None
                    time.sleep(0.01)
            master, slave = os.openpty()
            link = home / f"cu.usbmodem{i}"
            try:
                if case == "multi_cdc":
                    (home / "cu.usbmodemA").symlink_to(os.ttyname(slave))
                    (home / "cu.usbmodemB").symlink_to(os.ttyname(slave))
                    break
                link.symlink_to(os.ttyname(slave))
                assert receive(master) == b"READ\n"
                data = payload(name, images[name]["build"], case)
                os.write(master, data[:7])
                if i == 0 and arg == "all":
                    time.sleep(0.25)
                for pos in range(7, len(data), 237):
                    os.write(master, data[pos : pos + 237])
                if case not in SUCCESS | {"swap", "lost"}:
                    proc.wait(timeout=4)
                    assert not select.select([master], [], [], 0)[0]
                    break
                assert receive(master) == b"DFU\n"
                # Wait for the capture process to flush and close the slave side before simulating CDC disconnect;
                # closing the master too early can cause intermittent EIO in tcdrain.
                os.close(slave)
                slave = None
                poller = select.poll()
                poller.register(master, select.POLLHUP)
                assert poller.poll(2000) == [(master, select.POLLHUP)]
                link.unlink()
                if i == 0 and arg == "all":
                    time.sleep(0.15)
                (home / f"return-{i}").touch()
            finally:
                os.close(master)
                if slave is not None:
                    os.close(slave)
        output = proc.communicate(timeout=5)[0]
    if case in ("hex", "bin", "blocks", "expected"):
        target.write_bytes(saved)
        assert not (home / "calls").exists()
    results = set((kit / "results").glob("*")) - before
    csvs = [p for p in results if p.suffix == ".csv"]
    calls = (home / "calls").read_text() if (home / "calls").exists() else ""
    if V4B and case in ("stlink", "other", "stale", "multi_cdc", "no_cdc"):
        (cli_log,) = [p for p in results if p.name.startswith("cube-")]
        log = cli_log.read_text()
        if case == "stlink":
            assert "pre-flash excluded ST-Link" in log and "capture excluded ST-Link" in log
            assert (
                f"cu.usbmodemTEST01 VID:PID=0483:374B SN={TEST_STLINK_SN}" in log
            )
            assert "VID:PID=CAFE:4001 SN=-" in log
        if case == "other":
            assert log.count("pre-flash excluded ST-Link") == 2
            assert log.count("pre-flash ignored other serial") == 2
        if case == "stale":
            assert "H743 CDC still present before flashing" in output and " -w " not in calls
        if case == "multi_cdc":
            assert "Multiple H743 CDC" in output and log.count("capture matched H743 CDC") == 2
        if case == "no_cdc":
            assert "H743 CDC still not enumerated" in output and "excluded ST-Link" in log
    assert output.count("press K_RST once only") == int(case in ("k_rst", "no_cdc")), output
    if case in ("go_timeout", "go_error", "go_exit", "k_rst"):
        (cli_log,) = [p for p in results if p.name.startswith("cube-")]
        warning = "GO failed" if case in ("go_error", "go_exit") else "GO timed out after 1 s"
        assert warning in output and warning in cli_log.read_text(), output
        if case in ("go_timeout", "k_rst"):
            assert "GO pending" in cli_log.read_text()
    if case in SUCCESS:
        assert proc.returncode == 0 and "PASS" in output, output
        assert len(csvs) == len(names)
        assert calls.count(" -w ") == calls.count(" -g ") == len(names)
        assert calls.count(" -u ") == 1
        (backup,) = set((kit / "backups").glob("*.bin")) - old
        assert backup.read_bytes() == b"x" * 2097152
        assert (
            backup.with_suffix(".sha256").read_text().split()[0]
            == hashlib.sha256(backup.read_bytes()).hexdigest()
        )
        for name in names:
            (path,) = [p for p in csvs if p.name.startswith(name + "-")]
            data = payload(name, images[name]["build"], case)
            assert path.with_suffix(".log").read_bytes() == data
            assert (
                path.read_text().splitlines()
                == data.decode().splitlines()[: (-2 if V4 else -1)]
            )
    else:
        assert proc.returncode and "FAIL" in output and not csvs, output
        if case == "missing_serial":
            assert "Missing valid H743 DFU serial number" in output and not calls
        if case == "wrong_sn":
            assert " -u " not in calls and "serial number mismatch" in output
        if case in ("none", "many", "id", "nosn", "short", "wrong_sn", "missing_serial"):
            assert " -w " not in calls
        if case in ("unverified", "error"):
            assert " -g " not in calls
        if case == "none":
            assert "K_BOOT" in output
        if case in ("swap", "lost"):
            assert calls.count(" -w ") == 1
    print("PASS", arg, case, flush=True)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="Mac tests ", dir=TMP) as tmp:
        archive = Path(os.environ["POLICYKF_H743_ARCHIVE"]) if os.environ.get("POLICYKF_H743_ARCHIVE") else D / f"{NAME if V3B or V4 else NAME + '-v3'}.tar.gz"
        with tarfile.open(archive) as f:
            f.extractall(tmp, filter="data")
        kit = Path(tmp) / NAME
        shutil.copyfile(
            Path(__file__).with_name("fake_ports.py"), kit / "fake_ports.py"
        )
        script = kit / "capture.py"
        script.write_text(
            script.read_text()
            .replace(
                "from serial.tools import list_ports", "import fake_ports as list_ports"
            )
            .replace('Path("/dev")', "Path.home()")
            .replace("CDC_MARGIN = 45", "CDC_MARGIN = 2")
            .replace("4 * seconds", "0 * seconds")
            .replace("GO_TIMEOUT = 15", "GO_TIMEOUT = 1")
            .replace("DFU_TIMEOUT = 30", "DFU_TIMEOUT = 1")
        )
        manifest = json.loads((kit / "manifest.json").read_text())
        images = manifest["images"]
        assert manifest["default"] == DEFAULT
        if V4:
            assert manifest.get("layout") == "v4"
            assert (
                len(images) == 21
                and sum(i["serial_lines"] - 3 for i in images.values()) == 137
            )
            assert len((kit / "expected.csv").read_text().splitlines()) == 137
            assert [p.name for p in kit.glob("**/*.bin")] == ["blocks.bin"]
            assert not list(kit.glob("**/*.hex"))
        else:
            assert len(images) == (2 if V3B else 21)
            assert sum(images[k]["serial_lines"] - 2 for k in DEFAULT) == (
                25 if V3B else 305
            )
            assert len((kit / "expected.csv").read_text().splitlines()) == (
                25 if V3B else 513
            )
        run(kit, images, "smoke", "missing_serial")
        run(kit, images, "all")
        if V4B:
            for case in ("stlink", "other", "stale"):
                run(kit, images, "smoke", case)
        for name, info in images.items():
            for fmt in ("bin",) if V4 else ("hex", "bin"):
                data = (kit / info[fmt]["file"]).read_bytes()
                assert hashlib.sha256(data).hexdigest() == info[fmt]["sha256"]
                if V4:
                    assert data == (D / name / "all.bin").read_bytes()
        if V4:
            run(kit, images, "smoke", "wrong_sn")
            run(kit, images, "smoke", "stack")
            run(kit, images, DEFAULT[-1])
        for name, info in images.items():
            if V3B or name != info["build"] or name == "smoke":
                run(kit, images, name)
        for case in ("go_timeout", "go_error", "go_exit", "k_rst"):
            run(kit, images, "smoke", case)
        for case in "none many id nosn short error unverified no_cdc multi_cdc clock isolation end missing reset firmware incomplete".split():
            run(kit, images, "smoke", case)
        for case in (
            "swap lost blocks expected" if V4 else "swap lost hex bin expected"
        ).split():
            run(kit, images, "all", case)
        for case in ["crc", "time"]:
            run(kit, images, DEFAULT[1], case)
        for tag in DEFAULT[3:]:
            run(kit, images, tag, "crc")
        if not V3B and not V4:
            run(kit, images, "fp32-O2", "astf")


if __name__ == "__main__":
    main()
