**English** | [Chinese (zh-CN)](README.zh-CN.md)

# PolicyKF

Python >= 3.10 · Paper under review at IEEE TNNLS · [Interactive web demo](https://yangtaihong59.github.io/policykf/) · [MIT License](LICENSE)

A small GRU policy that steers an unchanged analytic Kalman filter from innovation evidence: one parameter set, fixed per-step cost, and it runs on a microcontroller.

| Key number | Value | Source |
|---|---|---|
| Parameters, `W16-L2` | **5,146** | Released checkpoint; manuscript, Method section |
| STM32H743 time per step, `W16-L2` (480 MHz, design precision) | **108 µs** | [`docs/hardware.md`](docs/hardware.md) |
| `W16-L2` FP32 weight blob for the C library (`.pkfnet`) | **20,904 B (20.4 KiB)** | `python c/tools/export_weights.py` (320 B header + 5,146 × 4 B) |
| B1–B8 scenarios where PolicyKF beats the per-scenario tuned VB filter | **6 / 8** (`W64-L2`), **3 / 8** (`W16-L2`) | B1–B8 table in [`docs/results.md`](docs/results.md) |
| B1–B8 scenarios where PolicyKF beats the median of 54 baseline configs | **8 / 8** (all sizes) | B1–B8 table in [`docs/results.md`](docs/results.md) |

<p align="center">
  <a href="docs/figures/pareto.svg"><img src="docs/figures/pareto.png" alt="Accuracy versus per-step cost on B1-B8" width="720"></a>
</p>

*Mean position ARMSE over B1–B8 against multiply-accumulates per step (log axes). Bars show the MAC range of a method family, not single filters; VB are the filters published with each scenario, and grey dashed lines average the per-scenario best and median of the 54 baseline configurations. GPB2 uses a mismatched reference on B6–B8; R-prior (no B6–B8 values) and the learned baselines (no B1–B8 values in this repository) are not plotted. Regenerate with `python tools/figures/pareto.py`.*

## Installation

Python `>= 3.10` is required. Run all commands from the **repository root**:

```bash
python -m venv .venv && . .venv/bin/activate
# Optionally install a specific PyTorch build first (CPU-only or matching your CUDA driver, e.g. cu128):
# pip install torch --index-url https://download.pytorch.org/whl/cpu
# pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[bench,dev]"
```

`pip install .` alone installs the method package `policykf` (training and inference; PyTorch, NumPy, SciPy, PyYAML). The `[bench]` extra adds what only `policykf_bench` needs: `optuna` and `matplotlib` (tuning, Lorenz-96 comparison, plots), `numba` (Bayesian reference kernels), and `threadpoolctl` (statistics). `[plot]` adds only `matplotlib`, for training-curve plots (`policykf plot-train`). `[dev]` adds `pytest`, `pytest-xdist`, and `ruff`.

## Quick Start

Training uses `policykf train` (or `python -m policykf train`); evaluation, statistics, reports, tuning, pools, data generation, baselines, and fixed-pool fine-tuning use `policykf-bench <cmd>` (or `python -m policykf_bench <cmd>`). Run from the repository root; all commands support zero-write `--dry-run`:

```bash
# 1. Inspect the main training recipe without writing files
python -m policykf train \
  --recipe configs/recipes/push03.yaml \
  --seed 2026311101 \
  --out outputs/train-demo \
  --override net.hidden=32 \
  --dry-run

# 2. Short training run (8 epochs / 256 updates); remove --max-updates for full 6,400-update paper training
#    (on CUDA add --override compile=fused-kf, which is CUDA-only; select GPU via CUDA_VISIBLE_DEVICES=<id>; W32 takes ~51 min on an RTX 4090)
python -m policykf train \
  --recipe configs/recipes/push03.yaml \
  --seed 2026311101 \
  --out outputs/train-demo \
  --override net.hidden=32 \
  --max-updates 256

# 3. Evaluation, statistics, and reporting (requires $POLICYKF_ASSETS populated via fetch_assets + pools;
#    pass --extra-ckpt NAME=PATH --only-extra-ckpts to evaluate your own checkpoint directly)
python -m policykf_bench eval   --exp configs/experiments/paper/demo-lamcap.yaml --dry-run
python -m policykf_bench eval   --exp configs/experiments/paper/demo-lamcap.yaml
python -m policykf_bench stats  --exp configs/experiments/paper/demo-lamcap.yaml
python -m policykf_bench report --exp configs/experiments/paper/demo-lamcap.yaml
```

**Watching training.** Each epoch prints one line such as `epoch 5/200 | train 9686 | val 9667 | val pos RMSE 15.2 m | 15.1 s/epoch | ETA 49 min`; the full per-epoch record (loss terms, gradient norms, per-family validation RMSE and ANEES) goes to `OUT/train_log.jsonl`. Plot loss and validation RMSE curves with `python -m policykf plot-train OUT [OUT2 ...] [--ref-ckpt CKPT] [--out PNG]` (needs `pip install "policykf[plot]"`); field list and an example figure are in [`docs/reproduce.md`](docs/reproduce.md#monitoring-training-terminal-output-train_logjsonl-and-curves).

Minimal Python inference API (see [`docs/architecture.md`](docs/architecture.md)):

```python
from policykf.core import RunConfig, load_checkpoint, run

net, payload = load_checkpoint(ckpt_path)
net.eval()
out = run(net, model, z, x0_hat, RunConfig(influence_cap=100.0))  # out.x [B, T, 4], out.P, out.lam, ...
```

Build the portable C99 library and static archives (see [`c/README.md`](c/README.md)):

```bash
make -C c       # shared ctypes libraries (fp64/fp32/mixed/o3n/macs) and timing binaries
make -C c lib   # static archives c/build/fp64/libpolicykf.a and c/build/fp32/libpolicykf.a
```

## Overview

Research code accompanying the paper *"PolicyKF: Learning to Control a Kalman Filter"*. **PolicyKF** (Policy-Steered Kalman Filter) uses a small recurrent neural network to control an unchanged analytic Kalman filter from dimensionless innovation evidence — outputting bounded actions to scale measurement and process noise covariances and compensate measurement bias — trained via supervised, amortized backpropagation through the filter without reinforcement learning.

<p align="center">
  <img src="docs/assets/policykf-concept.png" alt="PolicyKF concept overview" width="760">
</p>

*PolicyKF frames robust filtering as closed-loop control: dimensionless innovation statistics act as sensors, a small GRU policy outputs bounded actions (`λ`, `α`, `b`, `s`, `γ`) to steer an unchanged analytic Kalman filter, and filter error dynamics serve as the plant.*

## Interactive Web Demo

Try PolicyKF directly in your browser (client-side Float64, no backend required):
**[https://yangtaihong59.github.io/policykf/](https://yangtaihong59.github.io/policykf/)**

Or serve [`web/`](web/) locally from the repository root:

```bash
python -m http.server -d web 8000
```

## Highlights

- **Unchanged analytic KF/EKF with bounded actions**: A small GRU policy outputs bounded controls (`λ`, `α >= 1`, `b`, `s`, `γ`) over an unchanged analytic KF/EKF ([`src/policykf/core/step.py`](src/policykf/core/step.py)), matching the nominal filter bitwise at zero initialization with an optional inference-time influence guard ([`docs/influence-guard.md`](docs/influence-guard.md)).
- **Single parameter set across 15 training noise families**: Supervised, amortized training ([`configs/recipes/push03.yaml`](configs/recipes/push03.yaml)) covers 15 noise families (`F1`–`F14`, `F10m`), evaluated across eight published benchmarks (`B1`–`B8`), out-of-family (`OOF-A`), and temporal pools.
- **Nonlinear and high-dimensional extensions**: Embeds the same policy framework into an EKF for 7-D coordinated-turn radar tracking ([`configs/recipes/push03-ct7.yaml`](configs/recipes/push03-ct7.yaml)) and 40-D Lorenz-96 assimilation ([`src/policykf_bench/l96/`](src/policykf_bench/l96/)).
- **Fixed per-step compute from PC to microcontrollers**: At design precision (FP32 network, FP64 recursion), `W16-L2` / `W32-L2` / `W64-L2` run in **3.95 / 8.77 / 23.91 µs/step** on Threadripper 7970X (C99 `gcc -O2`, single-threaded; [`c/`](c/)), **108 / 195 / 553 µs/step** on STM32H743 (480 MHz, Cortex-M7), and **650 / 1,289 / 3,615 µs/step** on STM32F411 (100 MHz, Cortex-M4F, all-FP32; [`firmware/`](firmware/)).
- **Pure-Python data generators & companion materials**: Reproduces B1–B8 and 15-family pools locally with NumPy and SciPy ([`docs/datagen.md`](docs/datagen.md)), alongside aligned classical/VB/Bayesian/learned baselines and the companion [extended results PDF](docs/paper/extended_results.pdf).

## Repository Layout

| Path | Description |
|---|---|
| [`src/policykf/`](src/policykf/) | Method package: policy filter (`core`), training (`train`, 15-family training data in `datagen`), GPU acceleration (`accel`); needs only PyTorch, NumPy, SciPy, PyYAML |
| [`src/policykf_bench/`](src/policykf_bench/) | Benchmark package built on `policykf`: B1–B8 generators and pools (`datagen`), baselines, evaluation/statistics/reports, tuning, fixed-pool fine-tuning (`finetune`), Lorenz-96 (`l96`) |
| [`configs/`](configs/) | Model/pool/baseline registries, training recipes, paper & tuning experiment YAMLs ([`configs/README.md`](configs/README.md)) |
| [`tools/`](tools/) | Release asset downloader (`fetch_assets.py`, `release-assets.json`), confirmation-pool checker (`confirm_check.py`), 15-family table builder (`prior15_table.py`); out-of-family / temporal pool scripts (`pools/`), Bayesian-reference helpers (`bayes_ref/`), tuning transfer (`tuning/`) |
| [`tests/`](tests/) | Unified pytest suite (`unit`, `parity`, `regression`, `matlab_compare`, `datagen`, `gpu`, `fixtures`) |
| [`c/`](c/) | Portable standalone C99 library, `.pkfnet` weight exporter, ctypes parity tests, and PC timing suite ([`c/README.md`](c/README.md)) |
| [`firmware/`](firmware/) | Bare-metal STM32H743 & STM32F411 firmware, QEMU verification, host checks, and capture kits ([`firmware/README.md`](firmware/README.md)) |
| [`web/`](web/) | Static client-side Float64 interactive web demo (GitHub Pages source) and Node.js golden tests |
| [`docs/`](docs/) | Architecture, influence guard, tuning, data/assets, reproduction guide, full results, hardware timing, and extended results PDF |

## Release Assets and Data Pools

Checkpoints, stored results, and the full pool manifest (`pools.manifest.json`) are distributed as six GitHub Release `.tar.zst` volumes (each under 2 GiB, with the 15-family `prior54` baseline archives split across `vol05`/`vol06` under `--groups results` / `prior54`) indexed in [`tools/release-assets.json`](tools/release-assets.json); data pools are generated locally in pure Python (`NumPy` + `SciPy`). See [`docs/data.md`](docs/data.md) and [`docs/datagen.md`](docs/datagen.md) for details, environment variables (`POLICYKF_ASSETS`, `POLICYKF_DATA`, `POLICYKF_REPO`), and benchmark naming (`B1`–`B8` and push pools `P0`–`P2`).

```bash
export POLICYKF_ASSETS=/path/to/policykf-assets

# Download checkpoints, stored results, and pools.manifest.json
python tools/fetch_assets.py --list
python tools/fetch_assets.py --dest "$POLICYKF_ASSETS" --groups models results manifests

# Generate all data pools locally and verify against manifests (whole-file SHA-256, falling back to per-array content checks when CPU round-off changes the archive hash)
python -m policykf_bench pools --kind all   --out "$POLICYKF_ASSETS" --check
python -m policykf_bench pools --kind bench --out "$POLICYKF_ASSETS" --check
python -m policykf_bench datagen --bench B5 --split confirm --check
```

## Tests

Run all suites from the repository root:

```bash
pip install -e ".[bench,dev]"

# Full test suite including CUDA tests (skips CUDA automatically on CPU-only hosts, plus Octave/missing assets)
pytest -q
# CPU-only subset
pytest -m "not cuda" -q

# Lint check
ruff check .

# C99 library build & Python ctypes parity tests (runs standalone with synthetic inputs if assets are absent)
make -C c test

# Static web demo golden parity & scenario statistics (Node.js 18+)
node web/tests/check_golden.mjs
node web/tests/check_scenario_stats.mjs
```

## Reproducing the Paper

See [`docs/reproduce.md`](docs/reproduce.md) for the complete section-by-section reproduction guide (training, five-seed `paper-seeds5.yaml` evaluation, computing baselines locally in pure Python, recomputing the 24 B1–B8 confirmation-pool numbers with [`tools/confirm_check.py`](tools/confirm_check.py), 7-D radar, 40-D Lorenz-96, baseline tuning in [`docs/tuning.md`](docs/tuning.md), and external dependencies).

## Pure-Python Baselines, Alignment, and Original Code Provenance

The baseline numbers reported in the paper were computed using the **original authors' MATLAB code under GNU Octave (10.3.0)** for classical and variational-Bayesian (VB) filters, together with our **C99 reference library** for `NUV-OIKF` and `MCKF`. Those precomputed reference results remain distributed in the GitHub Release assets (`--groups results`).

In addition, this repository provides **independent, aligned pure-Python (vectorized NumPy/FP64) implementations** of all 26 algorithm keys covering all 54 frozen baseline configurations in [`configs/pool54.yaml`](configs/pool54.yaml), alongside in-repo Bayesian references (`GPB1`/`GPB2`/`R-prior`/`R-gen`), learned baselines, and nonlinear baselines. Combined with `python -m policykf_bench pools` / `datagen`, all data pools and baseline results can be generated from scratch without MATLAB, Octave, or external C shared libraries.

### Computing Baselines from Scratch (`policykf-bench baselines`)

Three presets (`--profile`) separate fast checks from expensive exact-Bayesian bounds (`R-prior` and `R-gen` account for ~75% of full-table CPU time):

```bash
# 1. quick (~1 core-h; ~5-10 min on 8 cores; measured 38.3 s on 24 cores for B1/B2 + 15-family 54 configs)
#    Deterministic n=64 prefix per pool; classic/VB/model-based + GPB1 (skips R-gen/R-prior & bench54)
python -m policykf_bench baselines --suite bench prior54 --profile quick --workers 16

# 2. paper-core (default; ~25 core-h; ~45-60 min on 32 cores / ~3 h on 8 cores)
#    Full pools (B1-B8 n=1000, 15 families n=1024, temporal/OOF-A n=256); all classic/VB/model-based + GPB1
#    Measured: prior54 (54x15x1024) = 3.85 core-h (8.6 min on 30 cores, 25.1x faster than Octave);
#              bench54 confirm (54xB1-B8) = 4.26 core-h (10.1 min on 30 cores)
python -m policykf_bench baselines --suite all --profile paper-core --workers 16

# 3. paper-full (~125 core-h; ~4-4.5 h on 32 cores / ~15-17 h on 8 cores)
#    Adds expensive Bayesian references R-gen (B1-B8) and R-prior (B1-B5) plus bench54
python -m policykf_bench baselines --suite all --profile paper-full --workers 16

# Targeted runs: compute only the compare.baselines keys needed by an experiment YAML
python -m policykf_bench baselines --exp configs/experiments/paper/paper-seeds5.yaml --profile paper-core --workers 16
```

`eval`, `stats`, `report`, and `tools/prior15_table.py` support `--baselines-dir DIR` and `--baseline-source {auto,local,release}` (`auto` is default and prefers verified local `.npz` outputs before falling back to Release assets; pass `--vb-tuned-variant legacy` when matching historical dev `VB_tuned` `.npy` archives instead of the paper main-table `:new` configs).

### Numerical Alignment with Octave / C Reference Results

All **26 / 26** `pool54` algorithms are tested in CI against static GNU Octave / C reference fixtures ([`tests/matlab_compare/`](tests/matlab_compare/)):

- **Bitwise (`KF-nominal`)**: Matches Octave bit-for-bit (`max_rel_err2 = 0.00e+00`).
- **Tight tolerance (`rtol=1e-6, atol=1e-9`)**: All contractive VB and model-based filters pass full-trajectory checks on static fixtures. Across the full 15-family pool (`54 x 15 x 1,024 = 810` cells, 331.8M trajectory-steps), **763 / 765 (99.74%)** Tier 1/2 cells match Octave/C to two decimal places in ARMSE and **764 / 765 (99.87%)** match divergence counts exactly (`Δ = 0`). On `15-fam. tuned` (`10 x 15 x 1,024`), all 9 non-ASTF algorithms match **135 / 135** cells to two decimals with zero divergence differences (`armse_rel <= 2.11e-10`), and all **15 / 15** reported table values match. On `OOF-A` (24 pools), **24 / 24** cells match to two decimals.
- **Un-symmetrized / rounding-amplified filters**: In the original MATLAB formulations of `ASTF@YH10` (`new_stkf`) and `SWVAKF` (`new_aprivbkf`), covariance updates are not symmetrized; over long horizons (`T = 200..5000`), 1-ULP BLAS/LAPACK rounding differences can amplify into slightly different blow-up timings. A few heavy-tailed trajectories of `RSTKF_fixed@YH09:new` and `SSMKF-S@YH22:new` exhibit similar 1-ULP chaotic sensitivity (verified by running the exact same `.m` files under GNU Octave 6.4.0 vs. 10.3.0, which produces equal or larger trajectory shifts). Teacher-forced single-step checks (`rtol=1e-6, atol=1e-9`) confirm zero porting error.
- **Intentional numerical robustness improvements**:
  1. `mixture_STKF@YH12` ([`student_t_vb.py`](src/policykf_bench/baselines/student_t_vb.py)) uses `slogdet` and shifted log-sum-exp (`softmax`) for the 12 process-noise mixture weights, avoiding `exp(>709.78)` overflow at extreme `pik >= 50` while matching Octave across all paper configs (`pik ∈ {0.18, 5.0, 11.67}`, 30/30 cells `max_rel_err2 <= 5.80e-8`, `armse_rel <= 4.03e-14`, 0 divergence diff).
  2. The six `YH07` GSM filters ([`gsm.py`](src/policykf_bench/baselines/gsm.py)) use mathematically equivalent rationalized quadratic roots to avoid catastrophic cancellation in large-dof limits (`w, v -> 1e12`), passing 180/180 cells at Tier 2 (`max_rel_err2 <= 1.07e-9`, `armse_rel <= 3.45e-15`).
  3. Batched LAPACK solves (`np.linalg.solve` / Cholesky) replace explicit `inv` and hand-written LU (introducing 1–2 ULP rounding-order differences).
  4. Invalid hyperparameters raise explicit `ValueError`, and per-trajectory failures in `NUV-OIKF` / `MCKF` are isolated via `NaN` propagation (matching the C reference failure masks 100%).

Across **235** baseline table entries spanning the B1–B8 main table (56), the 15-family table (90 + minimum single-baseline divergence total `177`), the temporal table (40), and `OOF-A` (48), **227 / 235 (96.6%)** pure-Python values match the paper to two decimal places. Every best-baseline identity, all PolicyKF win counts, the minimum divergence total (`177`), B1–B8 `KF` / `VB def.` / `VB tun.` / `O/M` (including B1 `ASTF` `20.18 / 13.83`), `15-fam. tuned` (15/15), and `OOF-A` (24/24) are unchanged. The **8** two-decimal differences are:

| # | Table / Scenario | Column | Paper (Octave 10.3) | Pure Python | Diff | Verified Root Cause |
|---|---|---|---:|---:|---:|---|
| 1 | B1–B8 / B3 (`T=200`) | `54 configs, Min.` | `17.09 m` | `16.93 m` | `-0.16 m` | `ASTF@YH10:new` un-symmetrized covariance rounding amplification (PolicyKF W16/W32/W64 `15.21/14.34/13.70` still lead) |
| 2 | B1–B8 / B5 (`T=5000`) | `54 configs, Med.` | `25.99 m` | `25.94 m` | `-0.05 m` | `ASTF@YH10:new` has 26/1000 nonfinite runs in Python, shifting eligible configs `53 -> 52` and median index by 0.5 |
| 3 | 15-family / F4 (`T=400`) | `Med54` | `84.43 m` | `81.36 m` | `-3.07 m` | `ASTF@YH10:new` has 1/1024 nonfinite vs. 0/1024 in Octave (`53 -> 52` eligible, median index shifts 0.5; neighbors match 14–15 digits) |
| 4 | 15-family / F6 (`T=400`) | `Med54` | `103.12 m` | `101.19 m` | `-1.93 m` | Same (`ASTF@YH10:new` 1/1024 nonfinite; `52 -> 51` eligible) |
| 5 | 15-family / F10m (`T=400`) | `Med54` | `94.89 m` | `93.99 m` | `-0.90 m` | Same (`ASTF@YH10:new` 1/1024 nonfinite; `53 -> 52` eligible) |
| 6 | 15-family / F12 (`T=400`) | `Div. med.` | `3.27 %` | `3.37 %` | `+0.10 pp` | 27th-ranked `RSTKF_fixed@YH09:new` diverges `35` vs. `33` (1-ULP chaotic sensitivity confirmed across Octave 6.4 vs. 10.3) |
| 7 | 15-family / F13 (`T=400`) | `Div. med.` | `11.28 %` | `11.23 %` | `-0.05 pp` | 27th-ranked `SWVAKF:default` (un-symmetrized smoother) diverges `109` vs. `110` |
| 8 | Temporal / `C3b_async_step_T1000` | `best_VB` | `20.31 m` | `20.26 m` | `-0.05 m` | `SWVAKF-temporal` un-symmetrized smoother rounding amplification over `T=1000` (winner identity & `0/0` divergences unchanged) |

### Exact Paper Reproduction and Method Citations

To reproduce every baseline number in the paper identically (including the 8 rounding-sensitive entries above), use the released reference results (`--groups results`) or run the **original authors' MATLAB code under GNU Octave 10.3.0** (and the C99 reference implementation for `NUV-OIKF` / `MCKF`). Original author `.m` files are not redistributed in this repository; each baseline method corresponds to the published paper below (see also [`THIRD_PARTY.md`](THIRD_PARTY.md) and [`docs/datagen.md`](docs/datagen.md)):

| Method(s) (`pool54` / Baselines) | Python Module | Original Paper / Reference |
|---|---|---|
| `KF-nominal` | [`kf.py`](src/policykf_bench/baselines/kf.py) | Standard Kalman filter reference |
| `Huber-KF` | [`huber.py`](src/policykf_bench/baselines/huber.py) | Regression-form Huber-KF (Karlgaard, 2007); Huber weight from M. Bai, Y. Huang, Y. Zhang, J. Chambers, IEEE TAC 2022 (`doi:10.1109/TAC.2022.3176837`) |
| `ASTF@YH10`, `RSTKF@YH10` (B1) | [`stkf.py`](src/policykf_bench/baselines/stkf.py) | Y. Huang, Y. Zhang, Y. Zhao, J. Chambers et al., *"A Novel Kullback–Leibler Divergence Minimization-Based Adaptive Student's t-Filter"*, IEEE TSP 2019 (`doi:10.1109/TSP.2019.2939079`) |
| `SSMKF@YH22`, `SSMKF-S@YH22` (B2) | [`ssmkf.py`](src/policykf_bench/baselines/ssmkf.py) | Y. Huang, Y. Zhang, Y. Zhao, J. Chambers, *"A Novel Outlier-Robust Kalman Filtering Framework Based on Statistical Similarity Measure"*, IEEE TAC 2020 (`doi:10.1109/TAC.2020.3011443`) |
| `AORKF@YH16` (B3) | [`aorkf.py`](src/policykf_bench/baselines/aorkf.py) | M. Bai, Y. Huang, Y. Zhang, J. Chambers, *"Statistical Similarity Measure-based Adaptive Outlier-Robust State Estimator With Applications"*, IEEE TAC 2022 (`doi:10.1109/TAC.2022.3176837`) |
| `RSTKF_adaptive@YH09`, `RSTKF_fixed@YH09` (B4), `RSTKF@YH07` | [`rstkf.py`](src/policykf_bench/baselines/rstkf.py) | Y. Huang et al., robust Student's t Kalman filter, IEEE TAES 2017 (ResearchGate publication 312299203) |
| `SWRKF@YH21` (B5) | [`swrkf.py`](src/policykf_bench/baselines/swrkf.py) | Y. Huang et al., *"A Sliding Window Variational Outlier-Robust Kalman Filter based on Student's t Noise Modelling"*, IEEE TAES 2022 (`doi:10.1109/TAES.2022.3164012`) |
| `MORKF@YH13` (B6) | [`ssmkf_multi.py`](src/policykf_bench/baselines/ssmkf_multi.py) | Y. Huang et al., *"A novel multiple-outlier-robust Kalman filter"*, FITEE 2020 (`doi:10.1631/FITEE.2000642`) |
| `STKF@YH12` (B7 companion) | [`student_t_vb.py`](src/policykf_bench/baselines/student_t_vb.py) | Y. Huang et al., adaptive Gamma-dof Student's t VB filter, IEEE/ASME Trans. Mechatronics 2017 (companion baseline in B7) |
| `mixture_STKF@YH12` (B7) | [`student_t_vb.py`](src/policykf_bench/baselines/student_t_vb.py) | M. Bai, Y. Huang, Y. Zhang, B. Chen, heavy-tailed mixture robust KF for cooperative localization, IEEE TII, vol. 17, no. 5, pp. 3671–3681, May 2021 (`doi:10.1109/TII.2020.3015001`) |
| `{sl,st,vg}_{ghsst,ghvg}@YH07` (B8, 6 GSM filters) | [`gsm.py`](src/policykf_bench/baselines/gsm.py) | Y. Huang et al., Gaussian scale mixture robust Kalman filters, IEEE TSMC: Systems 2021 (ResearchGate publication 321841282) |
| `IVBKF` | [`ivbkf.py`](src/policykf_bench/baselines/ivbkf.py) | Y. Huang et al., *"A New Robust Kalman Filter with Adaptive Estimate of Time-Varying Measurement Bias"* |
| `VBAKF-PR` | [`vakf.py`](src/policykf_bench/baselines/vakf.py) | Y. Huang et al., inverse-Wishart variational Bayesian adaptive Kalman filter for jointly inaccurate predicted error and measurement noise covariances, IEEE TAC 2018 |
| `SWVAKF` | [`vakf.py`](src/policykf_bench/baselines/vakf.py) | Y. Huang et al., sliding-window variational adaptive Kalman filter, IEEE TSP 2020 |
| `NUV-OIKF` (AM / EM) | [`modelbased.py`](src/policykf_bench/baselines/modelbased.py) | Truzman et al., NUV-OIKF (Alternating Minimization / Expectation-Maximization outlier-insensitive Kalman filter) |
| `MCKF` | [`modelbased.py`](src/policykf_bench/baselines/modelbased.py) | Chen et al., Maximum Correntropy Kalman Filter, Automatica 2017 |
| Learned & nonlinear baselines (`KalmanNet`, `AKNet`, `RKN`, `MA-UKF`, `WoLF-EKF`) | [`learned/`](src/policykf_bench/baselines/learned/), [`wolf.py`](src/policykf_bench/baselines/wolf.py) | Revach et al. (2022), Ni et al. (2024), Mortada et al. (2025), Majewski et al. (`arXiv:2603.04360v1`), Duran-Martin et al. (ICML 2024, PMLR 235) |

## Results Summary

All numbers match the manuscript unchanged. Full tables (including the 15-family breakdown, state-dimension scaling, and STM32H743/STM32F411 stage-by-stage tables) are in [`docs/results.md`](docs/results.md) and [`docs/hardware.md`](docs/hardware.md).

### Benchmark Scenarios B1–B8 (Position ARMSE in m, Confirmation Pools, $n = 1000$)

| Scenario | 54 configs, Min. | 54 configs, Med. | KF | VB def. | VB tun. | PolicyKF W16 | PolicyKF W32 | PolicyKF W64 | GPB2 | R-pr. | R-gen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 13.83 | 72.45 | 60.78 | 20.18 | **13.83** | 16.48 | 15.48 | 14.66 | 12.60 | 12.05 | 11.63 |
| B2 | 11.33 | 37.62 | 40.29 | 15.00 | 13.20 | 11.21† | 10.97 | **10.80** | 10.67 | 10.52 | 10.41 |
| B3 | 17.09 | 100.52 | 75.99 | 44.34 | 28.94 | 15.21 | 14.34 | **13.70** | 12.99 | 12.32 | 12.10 |
| B4 | 12.70 | 26.59 | 27.19 | 13.95 | 12.70 | 13.08 | 12.79† | **12.49** | 12.23 | 12.10 | 11.64 |
| B5 | 11.95 | 25.99 | 26.14 | 14.09 | 11.95 | 12.26 | 11.66 | **11.40** | 11.17 | 11.05 | 11.01 |
| B6 | 15.36 | 38.48 | 37.01 | 19.20 | 19.12 | 13.72 | 13.18 | **12.85** | 12.87* | – | 11.78 |
| B7 | 16.37 | 50.50 | 31.78 | 24.07 | 16.37 | 16.56† | 15.17 | **14.76** | 18.86* | – | 13.69 |
| B8 | 2.52 | 4.61 | 5.00 | 2.63 | **2.52** | 3.90 | 3.83 | 3.80 | 3.80* | – | 2.37 |
| Wins vs. best (scen.) | | | | | | 3 | 5 | 6 | | | |
| Wins vs. median | | | | | | 8 | 8 | 8 | | | |

### 15 Training-Prior Families (Seed `2026121601`, 1,024 Runs/Family, $T = 400$)

| Metric | W16 | W32 | W64 |
|---|---|---|---|
| Wins vs. per-family best (of 54 configs) | 13 / 15 | 14 / 15 | 14 / 15 |
| Wins vs. median (of 54 configs) | 15 / 15 | 15 / 15 | 15 / 15 |
| Total divergences across 15 families (lowest single baseline: 177) | 8–13 | 3–6 | 3–4 |

### Per-Step Computational Cost (Design Precision on PC/H743, FP32 on F411)

| Method | MAC/step | 7970X (µs) | STM32H743 (µs) | STM32F411 (µs) |
|---|---|---|---|---|
| Nominal KF | 345 | 0.139 | 10.2 | 28.1 |
| Default VB (20 distinct defaults) | 3,181–23,232 | 1.51–16.23 | 96–1,405 | 268–3,750 |
| Tuned VB (18 configs) | 1,156–103,859 | 0.84–59.75 | 53–3,706 | 148–8,950 |
| **PolicyKF W16-L2** | **5,213** | **3.95** | **108** | **650** |
| **PolicyKF W32-L2** | **13,901** | **8.77** | **195** | **1,289** |
| **PolicyKF W64-L2** | **45,101** | **23.91** | **553** | **3,615** |
| GPB2 / R-prior | 2.46×10⁴–9.79×10⁷ | 11.09–47,800 | – | – |

## File Format Compatibility

PolicyKF artifacts use `.pkfnet` (`PKFNET01`), `PKFBIN01`, and `policykf.*.v1` schema IDs (Python checkpoint and recipe loaders also accept `lrkf.checkpoint.v1` / `lrkf.recipe.v1` used inside the published `assets-v1` checkpoints); see [`docs/data.md`](docs/data.md) and [`tests/parity/test_format_compat.py`](tests/parity/test_format_compat.py).

## Citation

If you find this work useful, please cite the paper (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{policykf,
  title   = {PolicyKF: Learning to Control a Kalman Filter},
  author  = {Yang, Taihong and others},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  note    = {Under review}
}
```

## Third-Party Code and License

PolicyKF is released under the MIT License; see [`LICENSE`](LICENSE). Full attribution and licenses for baseline ports, vendored frontend assets (`uPlot`), and build-time MCU dependencies are documented in [`THIRD_PARTY.md`](THIRD_PARTY.md).
