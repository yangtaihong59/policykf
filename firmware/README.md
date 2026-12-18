# PolicyKF Microcontroller Firmware (STM32H743 & STM32F411)

Bare-metal C99 firmware, QEMU numerical/CRC verification, host emulation tests, and on-board hardware capture scripts for STM32H743 (Cortex-M7, 480 MHz) and STM32F411 (Cortex-M4F, 100 MHz).

## Directory Layout

| Path | Description |
|---|---|
| `common/` | Shared DWT + TIM2 cycle-timing harness (`benchmark.inc`) and fixed-point CSV formatter (`format.inc`) |
| `stm32h743/` | STM32H743VIT6 PRO (Cortex-M7, 480 MHz, FPv5-D16, USB CDC + ROM DFU) firmware: FP64, design-precision mixed, CMSIS-DSP, pack4, and CMSIS-NN int8 ([README](stm32h743/README.md)) |
| `stm32f411/` | STM32F411xE (Cortex-M4F, 100 MHz, FPv4-SP-D16, SWD + USART1) all-FP32 and int8 firmware, accuracy gate, and capture kit ([README](stm32f411/README.md)) |
| `stm32h753/` | Shared Cortex-M7 startup, weight exporter (`export_weights.c`, `generate.py`), step tracer (`trace.c`, `build.py`, `compare.py`), and NUCLEO-H753ZI reference target |
| `classic/` | Classical/VB baseline timing firmware (nominal KF, NUV-OIKF, MCKF, tuned VB) for H743 (FP64) and F411 (FP32), with `build.py`, `capture/`, and `summarize.py` |
| `host/` | Host-side multi-placement build and kit packaging scripts (`collect_h743.py`, `collect_f411.py`) |
| `scripts/fetch_deps.sh` | Downloads pinned TinyUSB, CMSIS-Core/DSP/NN, and ST headers with SHA-256 verification |

## Prerequisites and Third-Party SDKs

- **Build host (Linux)**: `gcc`, `arm-none-eabi-gcc` (paper measurements used GNU Arm Embedded 10.3.1), `qemu-system-arm` (`mps2-an500`, `mps2-an386`, `netduinoplus2`), Python 3.10+, `numpy`, `pyserial`, `unicorn`.
- **Capture host (macOS / Linux)**: `STM32CubeProgrammer` (`STM32_Programmer_CLI`), Python 3.10+, `pyserial`.
- **Third-party headers** (not vendored; licenses and SHA-256 digests in [`../THIRD_PARTY.md`](../THIRD_PARTY.md)):

```bash
firmware/scripts/fetch_deps.sh "${POLICYKF_MCU_DEPS:-c/build/mcu/deps}"
```

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `POLICYKF_DATA` | Required for external timing data | Root containing timing inputs (`timing.bin`), exported weights, and evaluation pools |
| `POLICYKF_MCU_BUILD` | `c/build/mcu` | Root directory for firmware build outputs |
| `POLICYKF_MCU_DEPS` | `$POLICYKF_MCU_BUILD/deps` | Downloaded third-party MCU SDK directory |
| `POLICYKF_MCU_TOOLS` | Unset (use system `PATH`) | Optional prefix containing `bin/arm-none-eabi-gcc` and `bin/qemu-system-arm` |
| `POLICYKF_P7_DIR` | `$POLICYKF_DATA/p7` | Optional override for external baseline C snapshot |
| `POLICYKF_MCU_TIMING_BIN` | `$POLICYKF_DATA/timing/timing.bin` | Optional override for 4-track timing binary (`PKFBIN01` / legacy `LRKFBIN1`) |
| `POLICYKF_C_WEIGHTS` | `$POLICYKF_DATA/weights-v2` | Optional override for exported `.pkfnet` (or legacy `.lrkfnet`) weights |
| `POLICYKF_H753_OUT` / `POLICYKF_H753_MAC_OUT` | `$POLICYKF_MCU_BUILD/h753` / `h753-mac` | STM32H753 reference build outputs |
| `POLICYKF_H743_OUT` / `POLICYKF_H743_V3B_OUT` / `POLICYKF_H743_V4_OUT` | `$POLICYKF_MCU_BUILD/h743pro*` | STM32H743 standard, int8, and memory-placement build outputs |
| `POLICYKF_F411_OUT` | `$POLICYKF_MCU_BUILD/f411` | STM32F411 build and capture-kit outputs |
| `POLICYKF_CLASSIC_OUT` | `$POLICYKF_MCU_BUILD/classic` | Classical/VB baseline firmware outputs |
| `POLICYKF_CLASSIC_TUNED_CSV` / `POLICYKF_CLASSIC_TUNED_REF` / `POLICYKF_CLASSIC_MB_HOME` | Under `$POLICYKF_DATA` | Frozen tuned VB and NUV-OIKF/MCKF parameter tables |

## Build and Verification Workflows

### 1. STM32H743 (Cortex-M7, 480 MHz)

```bash
export POLICYKF_DATA=/path/to/policykf-data
export POLICYKF_MCU_BUILD="$(pwd)/c/build/mcu"
export POLICYKF_MCU_DEPS="$POLICYKF_MCU_BUILD/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# Fetch pinned third-party headers
firmware/scripts/fetch_deps.sh "$POLICYKF_MCU_DEPS"

# Build H753 shared reference
(cd firmware/stm32h753 && python3 build.py && python3 compare.py && python3 -m mac.package)

# Build H743 mixed/CMSIS-DSP/pack4 images + QEMU parity + host tests
(
  cd firmware/stm32h743
  export PYTHONPATH="$PWD/../stm32h753:$PWD/../../c/tests/python:$PWD/../../src"
  export POLICYKF_C_BUILD="$POLICYKF_MCU_BUILD/h743pro"
  make -C ../../c BUILD="$POLICYKF_C_BUILD" "$POLICYKF_C_BUILD/libpolicykf_mixed.so"
  python3 package.py
  python3 numerics.py
  python3 tests/pty_check.py
)

# Optional int8 build & multi-placement (Flash / AXI SRAM / DTCM) packaging
(cd firmware/stm32h743 && PYTHONPATH="$PWD/../stm32h753:$PWD/../../c/tests/python:$PWD/../../src" python3 package.py --v3b)
python3 firmware/host/collect_h743.py --workers 8
```

### 2. STM32F411 (Cortex-M4F, 100 MHz, All-FP32)

```bash
export POLICYKF_DATA=/path/to/policykf-data
export POLICYKF_MCU_BUILD="$(pwd)/c/build/mcu"
export PYTHONPATH="$(pwd)/firmware/stm32h753:$(pwd)/firmware/stm32h743:$(pwd)/c/tests/python:$(pwd)/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

(
  cd firmware/stm32f411
  python3 accuracy.py
  python3 accuracy.py --int8
  python3 firmware.py
  python3 tests/boot_check.py
  python3 tests/pty_check.py
)

# Flash vs SRAM weight-placement build and verification
(cd firmware/stm32f411 && python3 accuracy.py --round2)
python3 firmware/host/collect_f411.py
(cd firmware/stm32f411 && python3 tests/boot_check.py --round2 && python3 tests/pty_check.py --round2 && python3 tests/placement_check.py)
```

### 3. Classical & Tuned VB Baselines

```bash
python3 firmware/classic/build.py
python3 firmware/classic/summarize.py --h743 <H743_RESULTS_DIR> --f411 <F411_RESULTS_DIR>
```

## Summary of Measured Per-Step Runtimes (µs/step)

| Method | STM32H743 (480 MHz) | STM32F411 (100 MHz, FP32) | Notes |
|---|---|---|---|
| PolicyKF W16-L2 | 108 | 650 | `pack4 -O3`, weights in DTCM (H743) / SRAM (F411) |
| PolicyKF W32-L2 | 195 | 1,289 | `pack4 -O3`, weights in DTCM (H743) / SRAM (F411) |
| PolicyKF W64-L2 | 553 | 3,615 | `pack4 -O3`, weights in AXI SRAM (H743) / Flash (F411) |
| Default VB (20 / 19 runnable) | 96–1,405 | 268–3,750 | FP64 on H743, FP32 on F411 |

See [`../docs/hardware.md`](../docs/hardware.md) for the full stage-by-stage tables.
