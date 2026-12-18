# STM32H743PRO Firmware

Bare-metal firmware, QEMU step-by-step CRC verification, host quantization gate, and capture-kit packaging for STM32H743VIT6 PRO (Rev V, Cortex-M7, 480 MHz, FPv5-D16, internal LDO, 25 MHz crystal, bus-powered USB2 FS CDC + ROM DFU). On-board flashing and capture instructions are in [`mac/README-mac.md`](mac/README-mac.md).

## Linux Build and Verification

Run from `firmware/stm32h743/` (after fetching third-party headers with `../scripts/fetch_deps.sh`):

```bash
export POLICYKF_MCU_BUILD="$(pwd)/../../c/build/mcu"
export POLICYKF_MCU_DEPS="$POLICYKF_MCU_BUILD/deps"
export POLICYKF_H743_OUT="$POLICYKF_MCU_BUILD/h743pro"
export POLICYKF_DATA=/path/to/policykf-data
mkdir -p "$POLICYKF_H743_OUT/tmp"
export POLICYKF_C_BUILD="$POLICYKF_H743_OUT"
export PYTHONPATH="$PWD/../stm32h753:$PWD/../../c/tests/python:$PWD/../../src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

../scripts/fetch_deps.sh "$POLICYKF_MCU_DEPS"
make -C ../../c BUILD="$POLICYKF_H743_OUT" "$POLICYKF_H743_OUT/libpolicykf_mixed.so"
python3 package.py >"$POLICYKF_H743_OUT/build.log" 2>&1
python3 numerics.py >"$POLICYKF_H743_OUT/numerics.log"

gcc -I. -std=c99 -Wall -Wextra -Werror tests/protocol.c -o "$POLICYKF_H743_OUT/test-protocol"
"$POLICYKF_H743_OUT/test-protocol"
gcc -I. -I"$POLICYKF_MCU_DEPS/tinyusb-0.18.0/src" -Wall -Wextra -Werror \
    tests/descriptors.c descriptors.c -o "$POLICYKF_H743_OUT/test-descriptors"
"$POLICYKF_H743_OUT/test-descriptors"

for image in smoke mixed-O2 mixed-O3 cmsis-O3 pack4-O3; do
  BOOT_TEST_IMAGE="$image" python3 tests/boot_check.py
done
python3 tests/pty_check.py
```

## Numerical Variants

- `fp64-O2` / `fp64-O3`: Full double precision (PolicyKF + 20 default VB baselines).
- `mixed-O2` / `mixed-O3`: Design precision (FP64 KF recursion + FP32 policy network).
- `cmsis-O3` (`POLICYKF_DOT_CMSIS`): CMSIS-DSP 1.16.2 `arm_mat_vec_mult_f32` per linear layer.
- `pack4-O3` (`POLICYKF_DOT_PACK4`): 4-row column-interleaved FP32 weights.
- `int8-O3` (`POLICYKF_NET_FLOAT` + `POLICYKF_NET_INT8`): Per-output-channel symmetric int8 weights + dynamic int16 activations via CMSIS-NN 7.0.0 (`arm_fully_connected_s16`), verified by the host quantization gate (`gate.py`) and built with `python3 package.py --v3b` + `python3 int8_check.py`.

### Offline Quantization Gate

```bash
NN="$POLICYKF_MCU_DEPS/CMSIS-NN-7.0.0"
gcc -std=c99 -O2 -ffp-contract=off -Wall -Wextra -Werror -DPOLICYKF_NET_FLOAT -DPOLICYKF_NET_INT8 \
    -I../../c/include -I../../c/src -I"$NN/Include" tests/quantization.c \
    "$NN/Source/FullyConnectedFunctions/arm_fully_connected_s16.c" \
    "$NN/Source/NNSupportFunctions/arm_nn_vec_mat_mult_t_s16.c" -lm \
    -o "$POLICYKF_H743_OUT/test-quantization"
"$POLICYKF_H743_OUT/test-quantization"
python3 gate.py --workers 4 --pilot
python3 gate.py --workers 8 >"$POLICYKF_H743_OUT/gate.log" 2>&1
```

## Weight Memory Placement (Flash / AXI SRAM / DTCM)

To build and verify separate Flash, AXI SRAM, and DTCM placement kits reusing the verified `pack4-O3` and `int8-O3` objects:

```bash
export POLICYKF_H743_V4_OUT="$POLICYKF_MCU_BUILD/h743pro-v4"
mkdir -p "$POLICYKF_H743_V4_OUT"
python3 ../host/collect_h743.py --workers 2 --pilot
python3 ../host/collect_h743.py --workers 8 >"$POLICYKF_H743_V4_OUT/build.log" 2>&1
```

Each placement image reserves 32 KiB of DTCM stack (checked against a 4 KiB minimum free-stack watermark on-board). `pack4` W64 weights (183,312 B per seed) exceed DTCM and are placed in Flash or AXI SRAM.
