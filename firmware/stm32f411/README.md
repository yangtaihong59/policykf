# STM32F411 Single-Precision Timing Firmware

All-FP32 and int8 bare-metal firmware, host accuracy gates, QEMU CRC checks, and capture-kit packaging for STM32F411xE (Cortex-M4F, 100 MHz, FPv4-SP-D16, 128 KiB SRAM). Default output directory is `c/build/mcu/f411` (override via `POLICYKF_F411_OUT`).

## Round 1: Baseline FP32, Pack4, and Int8

Run from `firmware/stm32f411/` with `PYTHONPATH` including `firmware/stm32h753`, `firmware/stm32h743`, `c/tests/python`, and `src`:

```bash
export POLICYKF_DATA=/path/to/policykf-data
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/../stm32h753:$PWD/../stm32h743:$PWD/../../c/tests/python:$PWD/../../src"

python3 accuracy.py
python3 accuracy.py --int8
python3 firmware.py
python3 tests/boot_check.py
python3 tests/pty_check.py
```

- `accuracy.py`: Runs host FP32 and int8 accuracy gates (`gate.csv`, `int8-gate.csv`, `paired.csv`).
- `firmware.py`: Links board, raw-trace, and diagnostic ELF/BIN images per optimization tag (`-O2`/`-O3`) and cross-checks cumulative step CRCs under QEMU (`netduinoplus2`).
- `tests/boot_check.py` / `tests/pty_check.py`: Unicorn boot-path simulation and PTY capture-script verification.
- On-board flashing and capture instructions: [`mac/README-mac.md`](mac/README-mac.md).

## Flash vs. SRAM Weight Placement

With Round 1 outputs preserved, link and verify Flash vs. SRAM weight-placement images (W64 FP32 weights occupy 183,280 B and stay in Flash; 32 KiB stack is reserved):

```bash
python3 accuracy.py --round2
python3 ../host/collect_f411.py
python3 tests/boot_check.py --round2
python3 tests/pty_check.py --round2
python3 tests/placement_check.py
```
