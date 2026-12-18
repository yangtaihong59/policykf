# Hardware Timing and Microcontroller Deployment

This document summarizes the per-step computational cost, PC timing protocol, multiply–accumulate (MAC) counts, and STM32 microcontroller deployment results reported in the paper.

## Per-Step Computational Cost

Paper: Results, section "Computation", subsection "Coverage and per-step cost".

| Method | MAC/step | Time/step (µs), 7970X | Time/step (µs), H743 | Time/step (µs), F411 |
|---|---|---|---|---|
| Nominal KF | 345 | 0.139 | 10.2 | 28.1 |
| NUV-OIKF/MCKF, tuned | 353 / 937 | 0.147 / 0.604 | 10.6 / 41.6 | 30.5 / 110 |
| NUV-OIKF/MCKF, default | 2,025 / 1,218 | 0.792 / 0.880 | 58.7 / 34.8 | 180 / 92.6 |
| Default VB (20 distinct defaults of 18 filters), faster 6 | 3,181–7,504 | 1.51–3.79 | 96–268 | 268–670 |
| Default VB, remaining 14 | 5,345–23,232 | 4.49–16.23 | 259–1,405 | 380–3,750ᵃ |
| Tuned VB (18) | 1,156–103,859 | 0.84–59.75 | 53–3,706 | 148–8,950ᵇ |
| PolicyKF W16-L2 | 5,213 | 3.95 | 108 | 650 |
| PolicyKF W32-L2 | 13,901 | 8.77 | 195 | 1,289 |
| PolicyKF W64-L2 | 45,101 | 23.91 | 553 | 3,615 |
| GPB2 | 2.46×10⁴–2.01×10⁵ | 11.09–89.58 | – | – |
| R-prior | 1.02×10⁷–9.79×10⁷ | 4,810–47,800 | – | – |

Notes:
- PolicyKF W16/W32/W64 are faster than 14/4/0 of the 20 default VB filters on PC, 19/17/3 of 20 on STM32H743, and 11/4/1 of 19 runnable filters on STM32F411.
- ᵃ On F411, 13 of 14: ASTF produces nonfinite values in FP32.
- ᵇ On F411, 16 of 18: tuned ASTF lacks an FP32 build, and tuned mixture STKF overflows its first-step weight.

## Multiply–Accumulate Count

For an $L$-layer GRU of width $H$, PolicyKF MACs per step are:

```text
3H(23 + H) + 6(L - 1)H^2 + 8H + 32(H + 25) + 333
```

Add $LH$ when layer normalization is enabled. The terms correspond to the first GRU layer, remaining GRU layers, four control heads, calibration head, and KF recursion plus input features. Build with `-DPOLICYKF_MAC_COUNT` (`make -C c`) and inspect with `python c/bench/macs.py --bin <timing.bin> --out <DIR>`.

## PC Timing Protocol (Threadripper 7970X)

- **Compiler & precision**: `gcc 11.4`, `-O2 -std=c99` (no `-ffast-math`), single-threaded. PolicyKF uses design precision (`O2-mixed`: FP64 KF recursion + FP32 network); baselines use FP64.
- **Parity**: `O2-mixed` matches the PyTorch CPU reference to 3 decimal places across all 273 seed × family/scenario ARMSE entries (max $|\Delta| = 4.2 \times 10^{-6}\,\text{m}$, relative $1.4 \times 10^{-7}$). Pure FP64 C matches PyTorch FP64 within $10^{-10}$ relative error.
- **Schedule**: Interleaved main batch over the first 4 trajectories of each of the 15 families (7 rounds × 7 repetitions; median per trajectory → median over trajectories and families → 5-seed mean). Tuned batch: 18 tuned configs (2 rounds × 7 repetitions).
- **Workflow**: See [`c/bench/pc_timing/README.md`](../c/bench/pc_timing/README.md) and [`c/README.md`](../c/README.md). Export C weights with `python c/tools/export_weights.py`.

## Microcontroller Deployment (STM32H743 & STM32F411)

![Per-step runtime on STM32H743 and STM32F411](figures/fig_mcu.png)

*Per-step runtime by implementation stage on (a) STM32H743 (480 MHz, Cortex-M7) and (b) STM32F411 (100 MHz, Cortex-M4F). Circled points correspond to the cost table above.*

### Implementation Stages

1. **Stage 1**: Design precision (H743) or all-FP32 (F411) at `arm-none-eabi-gcc -O3` (10.3.1).
2. **Stage 2** (H743 only): CMSIS-DSP FP32 matrix–vector products.
3. **Stage 3**: Interleaved weights, 4 rows per pass (matches Stage 1 within FP32 rounding).
4. **Stage 4**: Explicit memory placement (Flash, AXI SRAM, or DTCM on H743; Flash or SRAM on F411). W64 exceeds DTCM (H743) and 128 KB SRAM (F411).
5. **Stage 5**: Per-output-channel int8 weights + int16 activations via CMSIS-NN (biases, nonlinearities, and actions stay FP32; median RMSE change $-1.33\%$ to $+0.65\%$ with zero added divergences).

### STM32H743 Per-Step Runtime (480 MHz, µs)

| Implementation | Opt. | W16 | W32 | W64 | VB, 20 default |
|---|---|---|---|---|---|
| Double precision | -O2 | 469 | 1,071 | 3,010 | 142–1,669 |
| Double precision | -O3 | 336 | 728 | 1,943 | 96–1,405 |
| Design precision | -O2 | 260 | 563 | 1,470 | – |
| (1) Design precision | -O3 | 170 | 339 | 789 | – |
| (2) (1) + CMSIS-DSP | -O3 | 124 | 261 | 666 | – |
| (3) (1) + interleaved weights, 4 rows/pass | -O3 | 119 | 246 | 639 | – |
| (4) (3), weights in Flash | -O3 | 120 | 247 | 624 | – |
| (4) (3), weights in AXI SRAM | -O3 | 116 | 226 | 553† | – |
| (4) (3), weights in DTCM | -O3 | **108**† | **195**† | – | – |
| (5) Network int8 (CMSIS-NN), Flash | -O3 | 154 | 272 | 600 | – |
| (5) Network int8, AXI SRAM | -O3 | 154 | 270 | 580 | – |
| (5) Network int8, DTCM | -O3 | 154 | 265 | **550** | – |

### STM32F411 Per-Step Runtime (100 MHz, µs)

| Implementation | Opt. | W16 | W32 | W64 | VB, 19 runnable |
|---|---|---|---|---|---|
| Single precision | -O2 | 1,683 | 3,680 | 9,857 | 545–5,388 |
| (1) Single precision | -O3 | 1,142 | 2,273 | 5,432 | 268–3,750 |
| (3) (1) + interleaved weights, 4 rows/pass, Flash | -O3 | 695 | 1,406 | **3,615**† | – |
| (4) (3), weights in SRAM | -O3 | **650**† | **1,289**† | – | – |
| (5) Network int8, Flash | -O3 | 1,362 | 2,404 | 4,902 | – |
| (5) Network int8, SRAM | -O3 | 1,339 | 2,350 | 4,742 | – |

Bold marks the fastest build per width; † marks the entries in the main per-step cost table. Complete build, QEMU CRC verification, and capture instructions live in [`firmware/README.md`](../firmware/README.md).
