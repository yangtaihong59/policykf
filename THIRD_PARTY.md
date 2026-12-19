# Third-Party Code and Provenance

This document records the provenance and licenses of third-party algorithms, ports, vendored frontend assets, and build-time firmware dependencies used by PolicyKF. All original PolicyKF code is released under the MIT License (see [LICENSE](LICENSE)).

## Python and C99 Ports of Published MATLAB Baseline Demos

The following baseline implementations under `src/policykf_bench/baselines/` and `c/src/` are faithful ports of publicly released MATLAB demo code accompanying the papers below (Yulong Huang's research group). Original `.m` files are not redistributed in this repository; please cite the corresponding papers when referencing these baselines.

| Repository Files | Original Demo Script | Paper |
|---|---|---|
| `src/policykf_bench/baselines/kf.py`, `c/src/policykf_kf.c` | `kf.m` | Standard Kalman filter reference |
| `src/policykf_bench/baselines/stkf.py`, `c/src/policykf_astf.c`, `c/src/policykf_rstkf.c` | `new_stkf.m`, `match_1.m`, `apivbkf_1.m` | Y. Huang, Y. Zhang, Y. Zhao, J. Chambers et al., "A Novel Kullback–Leibler Divergence Minimization-Based Adaptive Student's t-Filter" |
| `src/policykf_bench/baselines/ivbkf.py` | `ivbkf.m` | Y. Huang et al., "A New Robust Kalman Filter with Adaptive Estimate of Time-Varying Measurement Bias" |
| `src/policykf_bench/baselines/ssmkf.py`, `c/src/policykf_ssmkf.c` | `ssmkf_1.m`, `new_ssmkf_1.m` | Y. Huang, Y. Zhang, Y. Zhao, J. Chambers, "A Novel Outlier-Robust Kalman Filtering Framework Based on Statistical Similarity Measure" |
| `src/policykf_bench/baselines/ssmkf_multi.py` | `ssmkf_2.m`, `fun_pu_i.m` | "A novel multiple-outlier-robust Kalman filter" |
| `src/policykf_bench/baselines/aorkf.py`, `src/policykf_bench/baselines/huber.py`, `c/src/policykf_aorkf.c` | `aorkf.m`, `fun_ap.m` (author: Mingming Bai) | M. Bai, Y. Huang, Y. Zhang, J. Chambers, "Statistical Similarity Measure-based Adaptive Outlier-Robust State Estimator With Applications", IEEE TAC |
| `src/policykf_bench/baselines/swrkf.py`, `c/src/policykf_swrkf.c` | `swrkf.m` | "A Sliding Window Variational Outlier-Robust Kalman Filter based on Student's t Noise Modelling" |

Each ported file notes its source script in its header (`Corresponds to:`). Reference fixtures under `tests/matlab_compare/fixtures/` were generated from the original public MATLAB scripts (run under GNU Octave).

## Independent Python Re-implementations

- **B1–B8 data generators** (`src/policykf/datagen/{matlab_benches,octave_benches,matlab_v5,octave_rng}.py`): Independently rewritten in Python using only NumPy and SciPy, following the published benchmark papers and RNG algorithms (C. Moler, *Numerical Computing with MATLAB*, ch. 9; Matsumoto & Nishimura 1998; Marsaglia & Tsang 2000). No author MATLAB code or GPL code is copied. See [docs/datagen.md](docs/datagen.md).
- **MA-UKF** (`src/policykf_bench/baselines/learned/ma_ukf.py`): Original implementation from Majewski et al., arXiv:2603.04360v1 (Algorithm 1).
- **Bayesian references** (`src/policykf_bench/baselines/bayes_ref/`): Original implementations of GPB2 (named `GPB1` in code for lookback $\ell=1$, $3\times 3$ grid) and R-prior.
- **KalmanNet family** (`src/policykf_bench/baselines/learned/{kalmannet,adaptive_kalmannet,rkn}.py`, `kn_train.py`, `rkn_train.py`): Original batched re-implementations from Revach et al. (2022), Ni et al. (2024), and Mortada et al. (2025). Parameter names align with upstream checkpoint conventions for loading released evaluation checkpoints (`--groups kn-v2`); no upstream source code is copied.
- **WoLF-EKF** (`src/policykf_bench/baselines/wolf.py`): Original NumPy implementation of Duran-Martin et al., ICML 2024 (PMLR 235, Eqs. 16–18, 23, §4.3). External comparison reference: `gerdm/weighted-likelihood-filter` and `gerdm/rebayes-mini`.
- **Extended C firmware baselines** (`firmware/classic/baselines/`): Original C99 implementations of multi-robust KF, IVBKF, VBAKF-PR, SWVAKF, native RSTKF/STKF, mixture STKF, and GSM from the corresponding paper equations.

## Vendored Frontend Assets

- **uPlot v1.6.31** (`web/vendor/`): Copyright (c) Leon Sorokin, MIT License (license text included in `web/vendor/uPlot-LICENSE`).

## Build-Time Firmware Dependencies (Downloaded, Not Vendored)

No third-party MCU SDK source code is committed to this repository. [`firmware/scripts/fetch_deps.sh`](firmware/scripts/fetch_deps.sh) downloads pinned GitHub release archives into `$POLICYKF_MCU_DEPS` (default `c/build/mcu/deps`) and verifies their SHA-256 digests before building firmware:

| Component | Version / Tag | Upstream Repository | Archive SHA-256 | License | Role |
|---|---|---|---|---|---|
| TinyUSB | `0.18.0` | https://github.com/hathach/tinyusb | `e7fa1bd723213749a0362c79eaccc99e84c8adea8f0a63588c4e4812608b7aa9` | MIT | STM32H743 USB CDC device stack (DWC2) |
| cmsis-device-h7 | `v1.10.5` | https://github.com/STMicroelectronics/cmsis-device-h7 | `05d2302fad784c4df593714bc172e65f5a9a4d5095efd92de85879b55680bfee` | Apache-2.0 / BSD-3-Clause | STM32H7 device headers |
| CMSIS 5 (`CMSIS/Core/Include`) | `5.9.0` | https://github.com/ARM-software/CMSIS_5 | `9ce693dd15c41f02506adda79323c077912b3211303ca0d9b28b8ebe735a7031` | Apache-2.0 | Cortex-M core headers |
| CMSIS-DSP | `v1.16.2` | https://github.com/ARM-software/CMSIS-DSP | `725c006d9120a71c462124c3becdae2600fa318d0a86b07150e236a6fc757fa6` | Apache-2.0 | STM32H743 `cmsis` FP32 dot-product build |
| CMSIS-NN | `v7.0.0` | https://github.com/ARM-software/CMSIS-NN | `cc2c0eb090d38bc4d42f87a6f789aa2497039510116e8defa1d5ff95e20981c7` | Apache-2.0 | Int8 quantized kernels and host quantization gate |

## External Toolchains and Optional Libraries (User-Installed)

- **NUV-OIKF / MCKF**: Invoked via ctypes in `src/policykf_bench/tune/modelbased.py`; external compiled C libraries are not redistributed.
- **Arm GNU Toolchain** (`arm-none-eabi-gcc` 10.3.1, Newlib BSD-like license), **QEMU** (`qemu-system-arm`, GPL-2.0, CRC verification only), and **STM32CubeProgrammer** (`STM32_Programmer_CLI`, ST proprietary license, flashing only) are installed separately for microcontroller reproduction.
- **Python optional runtime packages**: `pyserial` (BSD-3-Clause) for board capture, `unicorn` (GPL-2.0) for firmware boot tests, `optuna`, `matplotlib`, `numba`, and `threadpoolctl` (`[bench]`).
