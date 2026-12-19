# Data, Release Assets, and Naming Conventions

## Release Assets vs. Locally Generated Data Pools

Trained checkpoints, stored reference results, and the full per-file pool SHA-256 manifest (`pools.manifest.json`, ~39 MB) are distributed as GitHub Release `.tar.zst` archives indexed in [`tools/release-assets.json`](../tools/release-assets.json). Data pools themselves are **not** bundled as release archives; they are generated locally with `python -m policykf_bench datagen` and `python -m policykf_bench pools` using only NumPy and SciPy (see [datagen.md](datagen.md)).

### Fetching Release Assets

```bash
python tools/fetch_assets.py --list                                              # inspect volume plan
python tools/fetch_assets.py --dest /path/to/policykf-assets                     # download all volumes
python tools/fetch_assets.py --dest /path/to/policykf-assets --groups models results manifests
python tools/fetch_assets.py --dest /path/to/policykf-assets --groups kn-v2 l96  # KalmanNet v2 & Lorenz-96
export POLICYKF_ASSETS=/path/to/policykf-assets
```

`tools/fetch_assets.py` requires only the Python standard library and `zstd`; pass `--from-dir DIR` to unpack manually downloaded archives.

| Volume | Groups | Contents |
|---|---|---|
| `policykf-assets-vol01-models+results.tar.zst` | `models`, `results` | 42 PolicyKF checkpoints (15 main W16/W32/W64 × 5 seeds, 6 no-push, 15 B1 fine-tuned, 6 knob ablations) and stored evaluation outputs (excluding the 15-family `prior54` archives) |
| `policykf-assets-vol02-p3-tables+p3-gpb2-YH.tar.zst` | `p3-tables`, `p3-gpb2-YH` | Summary CSV tables (`tab_main.csv`) and GPB2 per-run results on B1–B8 |
| `policykf-assets-vol03-p3-gpb2-temporal+p3-gpb2-OOFC+rprior+kn-v2+l96.tar.zst` | `p3-gpb2-temporal`, `p3-gpb2-OOFC`, `rprior`, `kn-v2`, `l96` | GPB2 temporal/OOF-C results, R-prior F10m results, 21 KalmanNet-family checkpoints, Lorenz-96 model & results |
| `policykf-assets-vol04-manifests.tar.zst` | `manifests` | Full per-file pool digest manifest (`pools.manifest.json`, 39.4 MB uncompressed) |
| `policykf-assets-vol05-prior54-F1-F8.tar.zst` | `results`, `prior54` | 15-family 54-config baseline per-trajectory results (`result-prior54-F1`–`F8`) |
| `policykf-assets-vol06-prior54-F9-F14-F10m.tar.zst` | `results`, `prior54` | 15-family 54-config baseline per-trajectory results (`result-prior54-F9`–`F14`, `F10m`) |

### Generating Data Pools

```bash
export POLICYKF_ASSETS=/path/to/policykf-assets
python -m policykf_bench pools --kind all   --out "$POLICYKF_ASSETS" --check
python -m policykf_bench pools --kind bench --out "$POLICYKF_ASSETS" --check
python -m policykf_bench datagen --bench B5 --split confirm --check
```

Pool kinds: `bench` (B1–B8 development, confirmation, tuning, and reserve pools), `prior` (15 training-prior families, sealed paper pool with seed `2026121601`), `long`, `perturb` (push pools `P0`–`P2`), `temporal`, `oofa` (out-of-family A, dev), `l96c`, and `l96d` (40-D Lorenz-96).

> **15-family baseline results (`result-prior54-*`) and local pure-Python recomputation:** Per-trajectory squared position errors (`err2_pos` and all-step `finite`) for all 54 baseline configurations on the 15-family sealed pool (seed `2026121601`, computed with the original authors' MATLAB code under GNU Octave 10.3.0 and our C99 reference library) remain packaged by family as 15 archives (`result-prior54-F1.tar.zst` through `result-prior54-F14.tar.zst` and `result-prior54-F10m.tar.zst`) across `vol05` (`F1`–`F8`) and `vol06` (`F9`–`F14`, `F10m`), fetched automatically with `--groups results` (or `--groups prior54`), indexed in [`tools/release-assets.json`](../tools/release-assets.json) and registered under `prior54/<family>/<config>` in [`configs/baselines.yaml`](../configs/baselines.yaml) and [`configs/manifests/baselines.manifest.json`](../configs/manifests/baselines.manifest.json). Alternatively, any baseline suite (`bench`, `bench54`, `prior54`, `temporal`, `oofa`, `all`) can be recomputed locally in pure Python from generated pools using [`configs/pool54.yaml`](../configs/pool54.yaml) and `python -m policykf_bench baselines` (see [reproduce.md](reproduce.md)).

## Environment Variables

Repository path resolution is implemented in [`src/policykf/paths.py`](../src/policykf/paths.py).

| Variable | Purpose |
|---|---|
| `POLICYKF_ASSETS` | Directory holding unpacked release assets (checkpoints, stored results, `pools.manifest.json`) and locally generated pools |
| `POLICYKF_DATA` | Optional writable root for experiment outputs, local baselines (`$POLICYKF_DATA/baselines`), C weight exports, or local datasets |
| `POLICYKF_BASELINES_DIR` | Optional directory for locally computed pure-Python baseline `.npz` files (overrides `$POLICYKF_DATA/baselines` and `<repo>/outputs/baselines`) |
| `POLICYKF_BASELINE_SOURCE` | Baseline lookup policy: `auto` (default, prefer verified local `.npz` and fall back to Release assets), `local` (local `.npz` only, fail if missing), or `release` (Release assets only) |
| `POLICYKF_REPO` | Optional override for repository root (automatically detected by walking upwards for `pyproject.toml` when unset) |
| `POLICYKF_OUTPUT_ROOT` | Optional output root for `python -m policykf_bench eval` and `tune` (overrides `$POLICYKF_DATA/experiments` and the default `<repo>/outputs/experiments`) |

CLI flags `--baselines-dir` and `--baseline-source` (and experiment YAML `compare.baselines_dir` / `compare.baseline_source`) override `POLICYKF_BASELINES_DIR` and `POLICYKF_BASELINE_SOURCE`. Firmware-specific environment variables are documented in [`firmware/README.md`](../firmware/README.md).

## Path Verification and Forbidden-Path Guard

At read time, `policykf.paths.resource_path` expands only leading root variables (`$POLICYKF_ASSETS`, `$POLICYKF_DATA`, `$POLICYKF_REPO`) and never searches fallback locations. Registered SHA-256 digests are verified on load; for single-file `.npz` data pools, `verify_file` checks the whole-file SHA-256 first and falls back to per-array content verification against [`configs/manifests/pools.content.json`](../configs/manifests/pools.content.json) when CPU-dependent round-off in NumPy's SIMD `exp`/`log` or a different zlib build alters the compressed archive hash (checkpoints, baselines, and shared libraries remain strict SHA-256 only). Missing files fail loudly in CLI commands and skip with the exact retrieval command in pytest.

The `forbidden` rules in [`configs/pools.yaml`](../configs/pools.yaml) block accidental reads from held-out or sealed directory names (`OOF-B`, `test64`, `/confirm/`, `/confirm_sealed/`, `/confirmation/`) across all I/O entry points.

## Benchmark Naming (B1–B8) and Push-Pool Naming (P0–P2)

All public filenames, configs, and registry keys use the paper benchmark names **B1–B8**. Historical internal benchmark IDs (`YH07`–`YH22`) appear only in provenance metadata and map to the paper benchmarks as follows:

| Paper Benchmark | Internal ID | Description / Origin |
|---|---|---|
| **B1** | `YH10` | Heavy-tailed measurement/process outliers (Huang et al., IEEE TSP 2019) |
| **B2** | `YH22` | Outlier-robust SSMKF benchmark (Huang et al., IEEE TAC 2020) |
| **B3** | `YH16` | Adaptive outlier-robust estimator benchmark (Bai et al., IEEE TAC 2022) |
| **B4** | `YH09` | Student's t robust KF benchmark (Huang et al.) |
| **B5** | `YH21` | Sliding-window variational outlier-robust KF (IEEE TAES 2022) |
| **B6** | `YH13` | Multiple-outlier-robust KF (FITEE 2020) |
| **B7** | `YH12` | Heavy-tailed mixture cooperative localization (IEEE TII 2020) |
| **B8** | `YH07` | Gaussian scale mixture robust KF (Huang et al.) |

### Push Pools (`P0`, `P1`, `P2`)

The perturbation / push-recovery pools previously labeled `B0`/`B1`/`B2` (which collided with benchmark names `B1`/`B2`) are renamed to **`P0`**, **`P1`**, and **`P2`** (`pool-perturb-P0.npz`, `pool-perturb-P1.npz`, `pool-perturb-P2.npz`, and registry keys `perturb-P0`, `perturb-P1`, `perturb-P2`).

## File Formats

| Artifact | Standard Format | Notes |
|---|---|---|
| C weight blob | `.pkfnet`, magic `PKFNET01` | Version 2 header (320 bytes + FP32 weights) |
| C timing input binary | magic `PKFBIN01` | Little-endian track binary |
| PyTorch checkpoint schema | `policykf.checkpoint.v1` | Also reads `lrkf.checkpoint.v1` used in `assets-v1` checkpoints |
| Training recipe schema | `policykf.recipe.v1` | Also reads `lrkf.recipe.v1` used in `assets-v1` checkpoint configs |
| Group / digest / stream schemas | `policykf.{train_group,array-digests,device_stream}.v1` | Current schema only |

Format loading and C-vs-Python parity are verified by [`tests/parity/test_format_compat.py`](../tests/parity/test_format_compat.py).

### Legacy `assets-v1` Config Files

The `.config.json` sidecar files shipped with `assets-v1` checkpoints were saved by the pre-refactor training script (`schema: lrkf.recipe.v1`) and retain several inactive historical CLI fields—such as `cal_lr`, `lag_gate`, and `gpu_gen_impl`—that were removed from [`configs/recipes/push03.yaml`](../configs/recipes/push03.yaml):

- All 15 released main-table checkpoints (`W16`/`W32`/`W64` × 5 seeds) were trained from scratch in a single pass (`init_from: null`, `resume_from: null`, `cal_only: false`) with a single optimizer parameter group at `lr = 0.001` (`cal_lr` was only active when `cal_only: true`).
- `lag_gate` and `gpu_gen_impl` are not read by the current training code.
- Running `python -m policykf train --recipe configs/recipes/push03.yaml --seed <SEED> --override net.hidden=<W> --override compile=fused-kf` matches the active training configuration of the released checkpoints.
- The `.gate.pkl` files linked via `gate_policy` in [`configs/models.yaml`](../configs/models.yaml) are used only by the `static`/`gate_policy` ablation arms and are not used by the main paper arm (`c100_fb`).
