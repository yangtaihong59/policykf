# Reproducing the Paper

All commands below are executed from the **repository root** with `POLICYKF_ASSETS` pointing to the directory containing the unpacked release assets and generated pools.

## Paper Section to Code & Config Map

| Paper Section / Table | Entry Point & Config | Asset Groups Needed |
|---|---|---|
| Method: 6-stage filter control & network | [`src/policykf/core/`](../src/policykf/core/) ([architecture.md](architecture.md)) | — |
| Method: Supervised amortized training | `python -m policykf train --recipe configs/recipes/push03.yaml --seed 2026311101 --out outputs/run` | — |
| Method: Influence guard | [`docs/influence-guard.md`](influence-guard.md), `RunConfig(influence_cap=100.0)` | — |
| Data: Native B1–B8 & 15-family pools | `python -m policykf_bench pools --kind all --out "$POLICYKF_ASSETS" --check` ([datagen.md](datagen.md)) | `manifests` (for `--check` on tune/reserve pools) |
| Pure-Python baselines (54 frozen configs + GPB1/R-gen/R-prior) | `python -m policykf_bench baselines --suite ... --profile {quick,paper-core,paper-full}` ([`configs/pool54.yaml`](../configs/pool54.yaml)) | `manifests` + local pools (no `results` required) |
| Main table: B1–B8 (dev) & 15 families (5 seeds) | `python -m policykf_bench eval\|stats\|report --exp configs/experiments/paper/paper-seeds5.yaml` | `models`, `manifests` + `results` (or local `baselines`) + `pools --kind bench prior perturb` |
| 15 training-prior families (PolicyKF + 54 baselines) | `python -m policykf_bench eval --exp configs/experiments/paper/paper-prior15.yaml` & [`tools/prior15_table.py`](../tools/prior15_table.py) | `models`, `manifests` + `results` (or local `baselines --suite prior54`) + `pools --kind prior` |
| Main table: B1–B8 confirmation pools (24 PolicyKF numbers) | [`tools/confirm_check.py`](../tools/confirm_check.py) (workflow below) | `models`, `manifests` + `datagen --split confirm` |
| Regression subsets (faster sanity checks) | `configs/experiments/paper/{demo-lamcap,regress-seeds5,regress-lamcap,regress-ko}.yaml` | `models`, `manifests` + pools |
| Baseline hyperparameter tuning | `python -m policykf_bench tune --exp configs/experiments/tuning/smoke-huber-b1.yaml` ([tuning.md](tuning.md)) | `manifests` + `pools --kind bench` |
| Nonlinear: 7-D coordinated-turn radar (EKF) | `configs/recipes/push03-ct7.yaml`, `src/policykf_bench/radar.py`, `src/policykf_bench/tune/radar.py` | — |
| High-dimensional: 40-D Lorenz-96 | `src/policykf_bench/l96/`, `python -m policykf_bench.l96.report_holdout` | `l96` + `pools --kind l96c l96d` |
| Learned baselines (KalmanNet / AKNet / RKN / MA-UKF) | `src/policykf_bench/baselines/learned/` | `kn-v2` |
| Bayesian references (GPB2 & R-prior) | `src/policykf_bench/baselines/bayes_ref/`, `tools/bayes_ref/` | `p3-tables`, `p3-gpb2-*`, `rprior` |
| Compute cost: PC C99 & MAC counts | `make -C c`, `c/bench/run_bench.py`, `c/bench/macs.py`, `c/bench/pc_timing/` ([hardware.md](hardware.md)) | External timing inputs (see below) |
| Compute cost: STM32H743 & STM32F411 | [`firmware/`](../firmware/) ([hardware.md](hardware.md), [`firmware/README.md`](../firmware/README.md)) | External MCU SDKs & toolchain |
| Extended results companion PDF | [`docs/paper/extended_results.pdf`](paper/extended_results.pdf) | In repo |

## 1. Training

Inspect the main training recipe without writing files:

```bash
python -m policykf train \
  --recipe configs/recipes/push03.yaml \
  --seed 2026311101 \
  --out outputs/train-dry \
  --override net.hidden=32 \
  --dry-run
```

Run a full paper training run from scratch (200 epochs × 32 steps = **6,400 updates**; `configs/recipes/push03.yaml` defaults to `net.hidden=64` and `compile=eager`, so pass `--override net.hidden={16,32,64}`, and on CUDA also `--override compile=fused-kf` (CUDA-only; drop it on CPU); ~51 min for `W32` on an RTX 4090):

```bash
CUDA_VISIBLE_DEVICES=0 python -m policykf train \
  --recipe configs/recipes/push03.yaml \
  --seed 2026311101 \
  --out outputs/train-w32 \
  --override net.hidden=32 \
  --override compile=fused-kf
```

For a quick smoke test (8 epochs / 256 updates), append `--max-updates 256`.

Notes:
- **Multi-GPU hosts**: `device: auto` resolves to `cuda:0` when CUDA is available; select another GPU with `CUDA_VISIBLE_DEVICES=<id>` (or `--override device=cuda:<id>`).
- **Single-stage from-scratch training**: `push03.yaml` trains the model end-to-end with no pretraining, pool fine-tuning, or post-training calibration. The `.gate.pkl` files referenced by `gate_policy` in [`configs/models.yaml`](../configs/models.yaml) are used only by the `static`/`gate_policy` ablation arms and are not read by the main paper arm (`c100_fb`).
- **Compiler warnings**: With `compile=fused-kf`, PyTorch's Inductor decompositions call the deprecated `torch._prims_common.check`; the training loop filters exactly that `FutureWarning` (it is benign and does not affect numerical outputs). Other warnings are still shown.
- **Equivalence with released `.config.json` files**: See [data.md](data.md#legacy-assets-v1-config-files) for the mapping between historical `assets-v1` `.config.json` fields and `configs/recipes/push03.yaml`.

### Monitoring Training: Terminal Output, `train_log.jsonl`, and Curves

The terminal shows one line per epoch:

```text
epoch 5/200 | train 9686 | val 9667 | val pos RMSE 15.2 m | 15.1 s/epoch | ETA 49 min
```

`train` and `val` are the epoch-mean training loss and the validation loss (`train_loss.total` and `val.loss.total` below), `val pos RMSE` is the mean over validation families of the per-family median position RMSE, and `ETA` extrapolates the average epoch time so far.

The full record is `OUT/train_log.jsonl`, one JSON object per epoch:

| Field | Meaning |
|---|---|
| `epoch`, `updates`, `lr` | Epoch index (1-based), cumulative optimizer updates, learning rate at the end of the epoch |
| `train_loss.{total,nll,mse,label,reg,scale,cal}` | Training loss and its terms, averaged over the epoch's updates |
| `grad_norm_mean`, `grad_norm_cal_mean` | Epoch-mean gradient norm before clipping, for the policy-filter parameters and for the calibration parameters |
| `val.loss.{total,nll,mse,label,reg,scale,cal}` | Validation loss on the fixed validation set |
| `val.per_family.<F>.{n, rmse_pos_median_m, rmse_pos_mean_m, rmse_vel_median_mps, rmse_vel_mean_mps, anees, anees_rep}` | Per-family validation metrics (runs, position/velocity RMSE median and mean, ANEES) |
| `sec_per_update` | Wall-clock seconds of the epoch (including validation) divided by its updates |
| `checkpoint.{path,sha256}` | Present on epochs that saved a checkpoint (every 5th epoch and the last) |

Plot the curves with `plot-train` (needs matplotlib: `pip install "policykf[plot]"`, also included in `[bench]`):

```bash
# One or more run directories are overlaid; the default output is RUN_DIR/train_curves.png
python -m policykf plot-train outputs/train-w32 [outputs/train-w32-seed2 ...] \
  [--ref-ckpt $POLICYKF_ASSETS/model-W32-L2-resln-push03-2026311101.pt] \
  [--out curves.png]
```

The figure has three panels: total training and validation loss (log scale), the validation loss zoomed to the last 90% of epochs, and the validation position RMSE. `--ref-ckpt` (repeatable) overlays the per-epoch validation loss stored in a released checkpoint (`val_history`), so a retrain can be compared with the published run. Example for a from-scratch `W32` retrain (seed `2026311101`) against the released checkpoint:

![Training curves of a W32 retrain](figures/train-curves-w32.png)

## 2. Evaluation, Statistics, and Reporting (Dev & 15 Families)

```bash
export POLICYKF_ASSETS=/path/to/policykf-assets
python tools/fetch_assets.py --dest "$POLICYKF_ASSETS" --groups models results manifests
python -m policykf_bench pools --kind bench prior perturb --out "$POLICYKF_ASSETS" --check

# Quick single-model demo
python -m policykf_bench eval   --exp configs/experiments/paper/demo-lamcap.yaml --dry-run
python -m policykf_bench eval   --exp configs/experiments/paper/demo-lamcap.yaml
python -m policykf_bench stats  --exp configs/experiments/paper/demo-lamcap.yaml
python -m policykf_bench report --exp configs/experiments/paper/demo-lamcap.yaml

# Full five-seed paper evaluation (B1-B8 dev + 15 training-prior families)
python -m policykf_bench eval   --exp configs/experiments/paper/paper-seeds5.yaml
python -m policykf_bench stats  --exp configs/experiments/paper/paper-seeds5.yaml
python -m policykf_bench report --exp configs/experiments/paper/paper-seeds5.yaml
```

> **Cross-CPU pool verification:** On a different CPU instruction set (e.g., AVX2-only x86), NumPy's SIMD `exp`/`log` can change a few float arrays in the `prior`, `long` (F13) and `l96d` pools by round-off, which changes the compressed `.npz` SHA-256. Both `pools --check` and `eval` verify whole-file SHA-256 first (fast path) and automatically fall back to per-array content verification against [`configs/manifests/pools.content.json`](../configs/manifests/pools.content.json) (bit-exact hashes for unaffected arrays, `rtol=1e-12` sketches for registered ULP-sensitive arrays); see [datagen.md](datagen.md#cross-cpu-pool-verification).

### Evaluating Your Own Trained Checkpoint

Pass `--extra-ckpt NAME=PATH` (repeatable) to `eval`, `stats`, or `report` to evaluate a locally trained checkpoint without editing `configs/models.yaml`. Combine with `--only-extra-ckpts` and `--out-name` to run only your checkpoint into a dedicated output folder (e.g., on the 15-family prior pool):

```bash
python -m policykf_bench eval \
  --exp configs/experiments/paper/paper-prior15.yaml \
  --extra-ckpt my-w32=outputs/train-w32/epoch_200.pt \
  --only-extra-ckpts \
  --out-name my-w32-prior15
```

(`policykf-bench eval` runs shard evaluation, `stats`, and `report` in one pass, writing `csv/cells.csv`, `seed-summary.json`, and `REPORT.md` under `$POLICYKF_OUTPUT_ROOT/my-w32-prior15`.) To evaluate your checkpoint on the B1–B8 confirmation pools, pass `--extra-ckpt` to `tools/confirm_check.py` as shown in Section 4 below, or register it in a scratch worktree's `configs/models.yaml` with `status: local`.

## 3. Computing Baselines Locally in Pure Python

Released reference baseline arrays (`--groups results`, computed with the original authors' MATLAB code under GNU Octave 10.3.0 and our C99 reference library for `NUV-OIKF`/`MCKF`) remain distributed in GitHub Releases. To recompute baselines from scratch without MATLAB, Octave, or external C libraries, use `python -m policykf_bench baselines` with the frozen 54-configuration specification in [`configs/pool54.yaml`](../configs/pool54.yaml):

```bash
# Quick end-to-end verification (n=64 prefix per pool; classic/VB/model-based + GPB1; ~1 core-h)
python -m policykf_bench baselines --suite bench prior54 --profile quick --workers 16

# Paper core tables (default profile; full pools without R-gen/R-prior; ~25 core-h)
python -m policykf_bench baselines --suite all --profile paper-core --workers 16
python -m policykf_bench baselines --suite prior54 --profile paper-core --workers 16
python -m policykf_bench baselines --suite bench54 --split confirm --profile paper-core --workers 16

# Full paper baseline reproduction including R-gen (B1-B8) and R-prior (B1-B5) (~125 core-h)
python -m policykf_bench baselines --suite all --profile paper-full --workers 16

# Or compute only the compare.baselines keys required by a specific experiment YAML
python -m policykf_bench baselines --exp configs/experiments/paper/paper-seeds5.yaml --profile paper-core --workers 16
```

Options and dual-source loading:

- `--out DIR` sets the output directory (default: `$POLICYKF_BASELINES_DIR`, `$POLICYKF_DATA/baselines`, or `outputs/baselines`). Re-running the same command resumes automatically and skips verified `.npz` + `.json` artifacts (pass `--force` to overwrite, `--dry-run` to inspect planned jobs without writing).
- `--vb-tuned-variant {new,legacy}` selects the paper main-table tuned configurations (`new`, default) or the historical dev `.npy` archive configurations (`legacy`) for `B1`–`B8` `VB_tuned`.
- `eval`, `stats`, `report`, `tools/prior15_table.py`, and `tools/confirm_check.py` accept `--baselines-dir DIR` and `--baseline-source {auto,local,release}` (default `auto` reads verified local `.npz` files first and falls back to Release assets; `local` forbids fallback; `release` forces Release assets).
- `tools/prior15_table.py --run-missing --baseline-source local --profile paper-core --workers 16` computes any missing local `prior54` entries on the fly before printing the 15-family table.
- See the *"Pure-Python Baselines, Alignment, and Original Code Provenance"* section of [`README.md`](../README.md) for the exact alignment report (227/235 table entries match to two decimals; all 8 rounding-sensitive entries are documented individually).

## 4. Recomputing the 24 Confirmation-Pool Numbers (B1–B8 Main Table)

The main table in [results.md](results.md) reports B1–B8 on the $n = 1000$ confirmation pools (`confirm` column of `tables/tab_main.csv` in `result-p3-tables`). Because `configs/pools.yaml` registers development pools by default, [`tools/confirm_check.py`](../tools/confirm_check.py) rewrites a scratch `git worktree` checkout to point B1–B8 at the locally generated confirmation pools. Use `--detach` so repeated runs do not collide on branch names, and pass `--no-baselines` if you downloaded only `--groups models manifests` (without `--groups results` or locally computed baselines; alternatively pass `--baselines-dir` / `--baseline-source`):

```bash
export POLICYKF_ASSETS=/path/to/policykf-assets
for b in B1 B2 B3 B4 B5 B6 B7 B8; do
  python -m policykf_bench datagen --bench "$b" --split confirm --check
done
git worktree add --detach ../policykf-confirm-check
python tools/confirm_check.py --repo ../policykf-confirm-check
# If you only unpacked `--groups models manifests` (no baseline results), add `--no-baselines`.
(
  cd ../policykf-confirm-check
  python -m policykf_bench eval   --exp configs/experiments/paper/confirm-check.yaml
  python -m policykf_bench stats  --exp configs/experiments/paper/confirm-check.yaml
  python -m policykf_bench report --exp configs/experiments/paper/confirm-check.yaml
)
```

To evaluate a freshly trained checkpoint on B1–B8 confirmation pools, pass `--extra-ckpt` (and optionally `--only-extra-ckpts` to skip the 15 released models):

```bash
python tools/confirm_check.py \
  --repo ../policykf-confirm-check \
  --no-baselines \
  --extra-ckpt my-w32=outputs/train-w32/epoch_200.pt \
  --only-extra-ckpts
(
  cd ../policykf-confirm-check
  python -m policykf_bench eval --exp configs/experiments/paper/confirm-check.yaml
)
```

Rounded to two decimal places, all 24 PolicyKF values (`W16`, `W32`, `W64` × `B1`–`B8`) match the paper table.

### README Accuracy-versus-Cost Figure

The figure at the top of the README is drawn only from the B1–B8 table in [`results.md`](results.md) and the per-step cost table in [`hardware.md`](hardware.md); it needs matplotlib but no assets:

```bash
python tools/figures/pareto.py   # writes docs/figures/pareto.png and docs/figures/pareto.svg
```

The x-axis uses multiply-accumulates per step; the repository has only family-level MAC ranges for the baselines, so they are drawn as ranges rather than single points.

## 5. Rebuilding the 40-D Lorenz-96 15-Family Table

```bash
export POLICYKF_ASSETS=/path/to/policykf-assets
python tools/fetch_assets.py --dest "$POLICYKF_ASSETS" --groups l96
python -m policykf_bench pools --kind l96c l96d --out "$POLICYKF_ASSETS" --check

mkdir -p outputs/l96
cp -rL "$POLICYKF_ASSETS/result-l96-40c" outputs/l96/l96-40c
cp -rL "$POLICYKF_ASSETS/result-l96-40d" outputs/l96/l96-40d
for d in eval tune clean; do
  ln -sfn "$POLICYKF_ASSETS/data-l96-40c-pools/$d" "outputs/l96/l96-40c/$d"
done
ln -sfn "$POLICYKF_ASSETS/model-l96-40-policykf-u1440.pt" outputs/l96/l96-40c/fit/best.pt
ln -sfn "$POLICYKF_ASSETS/data-l96-40d-test.npz" outputs/l96/l96-40d/test.npz
ln -sfn "$POLICYKF_ASSETS/data-l96-40d-tune.npz" outputs/l96/l96-40d/tune.npz
python -m policykf_bench.l96.report_holdout outputs/l96/l96-40d
```

## 6. Code and Data Not Included in This Repository

- **External C build of all 20 default VB filters and NUV-OIKF/MCKF shared libraries**: `c/src/` contains the core portable baselines, and `src/policykf_bench/baselines/modelbased.py` provides aligned pure-Python implementations of `NUV-OIKF` (AM/EM) and `MCKF`; the external compiled C shared libraries for the full 20-filter PC/MCU timing comparison are not redistributed.
- **Archived PC/MCU timing inputs and historical tuned-batch CSVs**: Required by `c/bench/pc_timing/`, `c/bench/macs.py`, and microcontroller capture runs; not part of the release assets.
- **Third-party MCU headers**: Downloaded at build time by [`firmware/scripts/fetch_deps.sh`](../firmware/scripts/fetch_deps.sh).
- **Four-state GPU timing / profiler scripts and manuscript figure scripts**: Maintained alongside the manuscript materials.
- **Temporal / OOF-A / OOF-C confirmation pools and GPB2 batch-run logs**: The CLI generates the $n = 256$ development pools (`temporal`, `oofa`) and all B1–B8 confirmation pools; stored GPB2 summary tables and per-run results are distributed in the `p3-*` release groups.
- **Original authors' MATLAB baseline & demo scripts**: Not redistributed (no license); the Python generators in `src/policykf/datagen/` reproduce B1–B8 independently, and `src/policykf_bench/baselines/` provides aligned pure-Python implementations of all 54 frozen baseline configurations (`configs/pool54.yaml`).
- **Ablation-only checkpoints not in the 42 released models**: See `tools/release-assets.json` for the complete list of 42 PolicyKF checkpoints, 21 KalmanNet-family checkpoints, and 1 Lorenz-96 checkpoint.
