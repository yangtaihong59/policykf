"""Execute real BIN from Reset to first visit; register stubs validate only configuration and control-flow branches."""

from __future__ import annotations

import argparse
import os
import re
import struct
from pathlib import Path

from unicorn import (
    UC_ARCH_ARM,
    UC_HOOK_MEM_READ,
    UC_HOOK_MEM_WRITE,
    UC_MODE_MCLASS,
    UC_MODE_THUMB,
    Uc,
)
from unicorn.arm_const import (
    UC_ARM_REG_MSP,
    UC_ARM_REG_PC,
    UC_ARM_REG_PRIMASK,
    UC_ARM_REG_R0,
)

C_DIR = Path(__file__).resolve().parents[3] / "c"
BUILD_ROOT = Path(os.environ.get("POLICYKF_MCU_BUILD", C_DIR / "build/mcu")).resolve()
TMP = Path(os.environ.get("POLICYKF_F411_OUT", BUILD_ROOT / "f411")).resolve() / "tmp"
RCC, PWR, TIM, USART = 0x40023800, 0x40007000, 0x40000000, 0x40011000
DWT = 0xE0001004


def check(path: Path, hse: bool) -> None:
    fw = path.read_bytes()
    sp, reset = struct.unpack_from("<II", fw)
    dis = (TMP / path.stem / "board.dis").read_text()
    visit = int(re.search(r"([0-9a-f]+) <visit>:", dis)[1], 16)
    finish = int(re.search(r"([0-9a-f]+) <finish>:", dis)[1], 16)
    cpu = Uc(UC_ARCH_ARM, UC_MODE_MCLASS | UC_MODE_THUMB)
    for addr, size in [
        (0x08000000, 0x80000),
        (0x20000000, 0x20000),
        (0x40000000, 0x30000),
        (0xE0000000, 0x10000),
    ]:
        cpu.mem_map(addr, size)
    cpu.mem_write(0x08000000, fw)
    cpu.reg_write(UC_ARM_REG_MSP, sp)

    def get(addr):
        return int.from_bytes(cpu.mem_read(addr, 4), "little")

    def put(addr, n):
        cpu.mem_write(addr, n.to_bytes(4, "little"))

    put(RCC, 3)
    put(RCC + 4, 0x24003010)
    put(PWR, 2 << 14)
    tx = bytearray()
    rx = list(b"READ")

    def read(uc, access, addr, size, value, user):
        v = get(addr)
        if addr == RCC:
            if hse and v & 1 << 16:
                v |= 1 << 17
            if v & 1 << 24:
                assert get(PWR) >> 14 == 3 and get(0x40023C00) == 0x703
                v |= 1 << 25
        elif addr == PWR + 4:
            v = 1 << 14
        elif addr == RCC + 8:
            v |= (v & 3) << 2
        elif addr == TIM + 0x24:
            v = min(v + 1, 125002)
        elif addr == DWT:
            v += 12500000
        elif addr == USART:
            v = 0xA0 if rx else 0x80
        elif addr == USART + 4:
            v = rx.pop(0)
        put(addr, v)

    def write(uc, access, addr, size, value, user):
        tx.append(value)
        if tx.count(b"F411_DONE\r\n") == 2:
            uc.emu_stop()

    for a in (RCC, RCC + 8, PWR + 4, USART, USART + 4, TIM + 0x24, DWT):
        cpu.hook_add(UC_HOOK_MEM_READ, read, begin=a, end=a)
    cpu.hook_add(UC_HOOK_MEM_WRITE, write, begin=USART + 4, end=USART + 4)
    cpu.emu_start(reset, visit, count=9000000)
    assert cpu.reg_read(UC_ARM_REG_PC) == visit, hex(cpu.reg_read(UC_ARM_REG_PC))
    if path.stem.endswith("-sram"):
        layout = (TMP / path.stem / "board.map").read_text()

        def symbol(name):
            return int(re.search(r" (0x[0-9a-f]+) +" + name + r" = ", layout)[1], 16)

        start, end = symbol("_sram_net"), symbol("_edata")
        offset = symbol("_load_data") - 0x08000000 + start - symbol("_data")
        assert 0x20000000 <= start < end <= 0x20018000
        assert cpu.mem_read(start, end - start) == fw[offset : offset + end - start]
    assert cpu.reg_read(UC_ARM_REG_PRIMASK) == 1
    assert get(0xE000ED88) == 0xF00000 and get(0xE000ED08) == 0x08000000
    assert get(RCC + 4) == 0x25003200 + (0x400019 if hse else 16)
    assert get(RCC + 8) == 0x100A and get(TIM + 0x28) == 99 and get(TIM) == 1
    assert get(0x40020420) == 0x77000000 and get(0x40020400) & 0xF000 == 0xA000
    assert get(USART + 8) == 868 and get(USART + 12) == 0x200C
    # Skip time-consuming filtering; simulate READ at the serial write hook to verify full retransmission.
    cpu.reg_write(UC_ARM_REG_R0, 0)
    cpu.emu_start(finish | 1, 0, count=500000)
    n = len(tx) // 2
    assert tx[:n] == tx[n:] and tx.endswith(b"F411_DONE\r\n")
    assert tx.startswith(b"CLOCK,HSE," if hse else b"CLOCK,HSI,")
    print("PASS", path.stem, tx.splitlines()[0], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--round2", action="store_true")
    second = parser.parse_args().round2
    folder = TMP / ("mac-kit-f411b" if second else "mac-kit-f411") / "bin"
    paths = sorted(folder.glob("*.bin"))
    assert len(paths) == (24 if second else 15)
    for p in paths:
        check(p, True)
    fallback = (
        ("int8-O3-w64a-sram", "fp32-O3-w32a-flash")
        if second
        else ("pack4-O2-small", "fp32-O3-vb")
    )
    for name in fallback:
        check(folder / (name + ".bin"), False)
