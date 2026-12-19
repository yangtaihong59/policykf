# Changelog

All notable changes to PolicyKF are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- Split the Python code into two top-level packages shipped from one `pyproject.toml`: `policykf` (filter core, training, GPU acceleration, 15-family training data) and `policykf_bench` (B1–B8 data and pools, baselines, evaluation/statistics/reports, tuning, fixed-pool fine-tuning, Lorenz-96). `policykf` never imports `policykf_bench`.
- Benchmark commands moved to `python -m policykf_bench <cmd>` (console script `policykf-bench`); `python -m policykf <cmd>` for those commands now exits with a pointer to the new command. Fixed-pool fine-tuning runs as `python -m policykf_bench finetune`.
- Replaced the `tune` and `bayes` extras with a single `bench` extra; `threadpoolctl` moved from the core dependencies into it.
- Merged `scripts/` into `tools/` (`tools/bayes_ref`, `tools/pools`, `tools/tuning`).
- Renamed `baselines/stkf_yh12.py` to `policykf_bench/baselines/student_t_vb.py` (`stkf_yh12_run` is now `stkf_run`).

### Removed
- The `policykf.remote` deployment package and `configs/hosts.example.yaml`; the CUDA smoke check now lives in `policykf.accel.smoke`.

## [0.1.0] - 2026-12-18

### Added
- Initial public release of PolicyKF (`src/policykf/`), including the 6-stage reference Kalman filter step, GRU policy network, optional inference-time influence guard, supervised amortized training recipes, fixed-denominator evaluation/statistics/reporting CLI, and baseline hyperparameter tuning harness.
- Pure-Python B1–B8 and 15-family data pool generators (`python -m policykf datagen`, `python -m policykf pools`) with deterministic SHA-256 verification.
- Standalone portable C99 library (`c/`) with `.pkfnet` (`PKFNET01`) weight export, PC timing suite, and Python ctypes parity tests.
- Bare-metal STM32H743 (Cortex-M7) and STM32F411 (Cortex-M4F) microcontroller firmware (`firmware/`), QEMU CRC verification, and capture kits.
- Static browser-side Float64 interactive demo (`web/`) with golden parity tests and GitHub Pages workflow.
- Release asset downloader (`tools/fetch_assets.py`) and confirmation-pool verification helper (`tools/confirm_check.py`).
