# Changelog

All notable changes to PolicyKF are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-18

### Added
- Initial public release of PolicyKF (`src/policykf/`), including the 6-stage reference Kalman filter step, GRU policy network, optional inference-time influence guard, supervised amortized training recipes, fixed-denominator evaluation/statistics/reporting CLI, and baseline hyperparameter tuning harness.
- Pure-Python B1–B8 and 15-family data pool generators (`python -m policykf datagen`, `python -m policykf pools`) with deterministic SHA-256 verification.
- Standalone portable C99 library (`c/`) with `.pkfnet` (`PKFNET01`) weight export, backward-compatible reading of legacy `LRKFNET1`/`LRKFBIN1` and `lrkf.*.v1` schemas, PC timing suite, and Python ctypes parity tests.
- Bare-metal STM32H743 (Cortex-M7) and STM32F411 (Cortex-M4F) microcontroller firmware (`firmware/`), QEMU CRC verification, and capture kits.
- Static browser-side Float64 interactive demo (`web/`) with golden parity tests and GitHub Pages workflow.
- Release asset downloader (`tools/fetch_assets.py`) and confirmation-pool verification helper (`tools/confirm_check.py`).
