"""Run real entry points of smoke, mixed, and accelerated images in Unicorn; peripherals are memory-stubbed without hardware timing."""

from __future__ import annotations

import csv
import os
import re
import struct
from pathlib import Path

from unicorn import (
    UC_ARCH_ARM,
    UC_HOOK_CODE,
    UC_HOOK_MEM_READ,
    UC_HOOK_MEM_WRITE,
    UC_MODE_MCLASS,
    UC_MODE_THUMB,
    Uc,
)
from unicorn.arm_const import UC_ARM_REG_MSP, UC_ARM_REG_PC, UC_ARM_REG_PRIMASK

C_DIR = Path(__file__).resolve().parents[3] / "c"
BUILD_ROOT = Path(os.environ.get("POLICYKF_MCU_BUILD", C_DIR / "build/mcu")).resolve()
OUT = Path(os.environ.get("POLICYKF_H743_OUT", BUILD_ROOT / "h743pro")).resolve()
TAG = os.environ.get("BOOT_TEST_IMAGE", "smoke")
V4 = os.environ.get("KIT_VERSION") == "v4"
if V4:
    OUT = Path(os.environ.get("POLICYKF_H743_V4_OUT", BUILD_ROOT / "h743pro-v4")).resolve()
    with (OUT / "memory.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["image"] == TAG)
    IMAGE = (OUT / TAG / "all.bin").read_bytes()
    DIS = (OUT / TAG / "all.dis").read_text()
elif os.environ.get("KIT_VERSION") == "v3b":
    assert TAG in ("smoke", "int8-O3")
    OUT = Path(os.environ.get("POLICYKF_H743_V3B_OUT", OUT / "v3b")).resolve()
    kit = "mac-kit-h743pro-v3b"
else:
    assert TAG in ("smoke", "mixed-O2", "mixed-O3", "pack4-O3", "cmsis-O3")
    kit = "mac-kit-h743pro"
if not V4:
    IMAGE = (OUT / kit / f"bin/{TAG}.bin").read_bytes()
    DIS = (OUT / ("smoke.dis" if TAG == "smoke" else f"{TAG}/all.dis")).read_text()
STACK, RESET = struct.unpack_from("<II", IMAGE)
BOARD = int(re.search(r"([0-9a-f]+) <board_init>:", DIS)[1], 16)
DELAY = int(re.search(r"([0-9a-f]+) <delay>:", DIS)[1], 16)
FLASH, ROM, RCC, PWR = 0x08000000, 0x1FF09800, 0x58024400, 0x58024800
VTOR, AIRCR, SYSTICK = 0xE000ED08, 0xE000ED0C, 0xE000E010
RSR, USB, BSRR = RCC + 0xD0, RCC + 0xD8, 0x58020818
PIN, POR, SOFT = 1 << 22, 1 << 23, 1 << 24


def word(n: int) -> bytes:
    return struct.pack("<I", n)


def read(cpu: Uc, addr: int) -> int:
    return int.from_bytes(cpu.mem_read(addr, 4), "little")


def machine(image: bytes = IMAGE) -> Uc:
    cpu = Uc(UC_ARCH_ARM, UC_MODE_MCLASS | UC_MODE_THUMB)
    for addr, size in [
        (FLASH, 0x200000),
        (0x20000000, 0x20000),
        (0x24000000, 0x80000),
        (0x1FF09000, 0x1000),
        (0xE000E000, 0x2000),
        (0x58000000, 0x30000),
        (0x52002000, 0x1000),
        (0x5C001000, 0x1000),
    ]:
        cpu.mem_map(addr, size)
    if V4:
        cpu.mem_write(0xE000ED94, word(1))  # Residual MPU enable
        cpu.mem_write(0x24000000, b"\xa5" * 0x80000)
        cpu.mem_write(0x20000000, b"\xa5" * 0x20000)
    cpu.mem_write(FLASH, image)
    cpu.mem_write(ROM, word(0x20001000) + word(ROM + 9))
    cpu.mem_write(PWR + 4, word(1 << 13))
    cpu.mem_write(VTOR, word(FLASH))
    cpu.mem_write(RSR, word(PIN))
    cpu.reg_write(UC_ARM_REG_MSP, STACK)
    return cpu


def enter(expected: str, regs: dict[int, int], markers: bytes = bytes(16)) -> bytes:
    cpu = machine()
    # layout.ld places .noinit immediately above the top of stack.
    cpu.mem_write(STACK, markers)
    for addr, value in regs.items():
        cpu.mem_write(addr, word(value))

    def reset(
        uc: Uc, access: int, addr: int, size: int, value: int, data: None
    ) -> None:
        assert value & 0xFFFF0004 == 0x05FA0004
        uc.emu_stop()

    cpu.hook_add(UC_HOOK_MEM_WRITE, reset, begin=AIRCR, end=AIRCR)
    cpu.emu_start(RESET, ROM + 8 if expected == "rom" else BOARD, count=500000)
    state = bytes(cpu.mem_read(STACK, 16))
    pc = cpu.reg_read(UC_ARM_REG_PC)
    assert read(cpu, SYSTICK) == 0 and read(cpu, RSR) & (1 << 16)
    assert read(cpu, 0xE000E180) == read(cpu, 0xE000E280) == 0xFFFFFFFF
    assert cpu.reg_read(UC_ARM_REG_PRIMASK) == (expected != "rom")
    if expected == "reset":
        assert read(cpu, AIRCR) & 4 and read(cpu, RCC + 0x80) & (1 << 27)
        assert not read(cpu, USB) & (1 << 27)
        assert state[:8] == bytes(8) and state[8:] == word(0x474F5253) + word(
            0xB8B0ADAC
        )
    else:
        assert state == bytes(16)
        if expected == "rom":
            assert pc == ROM + 8 and read(cpu, VTOR) == ROM
            assert cpu.reg_read(UC_ARM_REG_MSP) == 0x20001000
        else:
            assert pc == BOARD and read(cpu, VTOR) == FLASH
            assert read(cpu, 0xE000ED88) & 0xF00000 == 0xF00000
            if V4:
                assert not read(cpu, 0xE000ED94) & 1
                assert not read(cpu, 0xE000ED14) & (1 << 16)
                length = int(row["network"])
                if length:
                    src = int(row["lma"], 16) - FLASH
                    dest = int(row["vma"], 16)
                    assert cpu.mem_read(dest, length) == IMAGE[src : src + length]
                    if dest >= 0x20000000:
                        assert read(cpu, dest + length) == 0xA5A5A5A5
    return state


def check_boot() -> None:
    request = word(0x44465537) + word(0xBBB9AAC8) + bytes(8)
    enter("app", {RSR: POR | SOFT}, request)
    enter("app", {RSR: PIN}, request)
    enter("rom", {RSR: SOFT}, request)
    enter("app", {RSR: SOFT}, request[:4] + bytes(12))
    for dirty in [
        {VTOR: ROM},
        {0xE000ED14: 1 << 16},
        {RCC + 16: 0x18},
        {RCC: 1 << 24},
        {USB: 1 << 27},
        {SYSTICK: 1},
        {RSR: 0},
        {RSR: POR, VTOR: ROM},
    ]:
        guard = enter("reset", dirty)
        enter("app", {RSR: SOFT}, guard)
        enter("app", {RSR: SOFT, VTOR: ROM}, guard)
        enter("app", {RSR: 0}, guard)
        enter("reset", {RSR: SOFT, VTOR: ROM}, guard[:12] + bytes(4))
    print("GO / SYSRESETREQ / Flash / ROM markers PASS")


def check_fault(code: int) -> None:
    # Shorten only wait and LED-blink counts in the emulated copy, preserving all branches and GPIO writes.
    image = IMAGE.replace(word(16000000), word(4)).replace(word(8000000), word(3))
    cpu = machine(image)
    cpu.mem_write(0x5C001000, word(0 if code == 6 else 0x20036450))
    if code == 12:
        cpu.mem_write(PWR + 4, word(0))
        start = RESET
    else:
        # Inject clock fault only at board_init so earlier GO detection does not treat it as ROM residue.
        cpu.emu_start(RESET, BOARD, count=500000)
        assert cpu.reg_read(UC_ARM_REG_PC) == BOARD
        start = BOARD | 1
    pulses = []
    delays = 0

    def delay(uc: Uc, addr: int, size: int, data: None) -> None:
        nonlocal delays
        delays += 1

    def ready(
        uc: Uc, access: int, addr: int, size: int, value: int, data: None
    ) -> None:
        v = read(uc, addr)
        if addr == RCC:
            if code != 1:
                v |= 4
            if code == 8 or (v & (1 << 24) and code != 4):
                v |= 1 << 25
            if code == 9 or (v & (1 << 16) and code != 3):
                v |= 1 << 17
        elif addr == RCC + 16 and code == 7:
            v |= 0x18
        elif addr == PWR + 24:
            v &= ~(1 << 13)
            if code != 2 and not (code == 10 and read(uc, 0x5800042C) & 1):
                v |= 1 << 13
        elif addr == 0x52002000 and code == 11:
            v = 0
        uc.mem_write(addr, word(v))

    def led(uc: Uc, access: int, addr: int, size: int, value: int, data: None) -> None:
        nonlocal delays
        pulses.append((value, delays))
        delays = 0
        if len(pulses) == 2 * code + 2:
            uc.emu_stop()

    for addr in (RCC, RCC + 16, PWR + 24, 0x52002000):
        cpu.hook_add(UC_HOOK_MEM_READ, ready, begin=addr, end=addr)
    cpu.hook_add(UC_HOOK_CODE, delay, begin=DELAY, end=DELAY)
    cpu.hook_add(UC_HOOK_MEM_WRITE, led, begin=BSRR, end=BSRR)
    cpu.emu_start(start, 0, count=100000)
    assert read(cpu, 0x580244E0) & 4 and read(cpu, 0x58020800) & 3 == 1
    # One delay between toggles within a group; five delays off between groups.
    expected = [(1, 0), (65536, 0), (1, 1)] + [(65536, 1), (1, 1)] * (code - 1)
    assert pulses == expected + [(65536, 5)], (code, pulses)
    assert cpu.reg_read(UC_ARM_REG_PRIMASK) == 1
    print("D2", code, "PASS")


if __name__ == "__main__":
    print(TAG)
    check_boot()
    for number in range(1, 13):
        check_fault(number)
