# PC Design-Precision Timing Suite

This directory reproduces the single-threaded PC per-step timing results (AMD Threadripper 7970X) and verifies trajectory-level numerical parity between the C99 `O2-mixed` build and the PyTorch CPU reference.

## Dependencies and External Inputs

- Toolchain & packages: `gcc` (C99, `-O2`), Python 3.10+, `numpy`, `pandas`, `torch` (CPU), `pytest`. Do not run with `python -O` (assertions must stay enabled).
- External inputs: compiled baseline snapshot (`timing.bin`, `timing-inputs.json`, extended VB C snapshot), exported PolicyKF weights (`c/tools/export_weights.py`), and archived reference CSVs. See `inputs.py` for directory layout.

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `POLICYKF_DATA` / `PC_TIMING_DATA` | Required for full timing | Root directory of external timing inputs and archives |
| `PC_TIMING_ROOT` | `c/build/pc_timing` | Output root (`scratch/` and `derived/`) |
| `PC_TIMING_CPU` | `0` | Logical CPU core for single-thread pinning (or `--cpu`) |
| `PC_TIMING_SIBLING` | Auto-detected via sysfs | SMT sibling CPU for load gating (or `--sibling`) |
| `PC_TIMING_P7` / `PC_TIMING_MB` / `PC_TIMING_CT` / `PC_TIMING_SL` / `PC_TIMING_TUNED` | Derived from `PC_TIMING_DATA` | Optional per-input directory overrides |

## Protocol

- **Builds**: 20 default VB filters and nominal KF use `O2-fp64`; NUV-OIKF/MCKF use the external `mb.so` adapter; PolicyKF uses this repository's `O2-mixed` build (FP64 recursion, FP32 network).
- **Batches**:
  - `main`: 15 families × 4 trajectories × 7 randomized rounds = 420 blocks (40 labels: 20 default VB, 3 PolicyKF widths × 5 seeds with `influence_cap=100`, default/tuned NUV-OIKF & MCKF, nominal KF).
  - `anchor`: 60 trajectories × 2 rounds = 120 blocks over 3 anchor methods (`RSTKF_fixed`, `SSMKF-S`, `SWRKF`).
  - `bayes`: 4 benchmark trajectories (B1, B2, B3, B5) × 6 ladder PolicyKF sizes × 2 seeds = 48 blocks (for the ladder figure only).
- **Warm-up & timing**: At least 2 warm-up passes totaling ≥ 300 ms, followed by 7 timed passes recording `step_ns + init_ns / T` (and recursion-only `step_ns`).
- **Load gating**: Total system load < 30%, pinned CPU < 5%, SMT sibling < 5%; disturbed blocks are rejected and retried.
- **Aggregation**: Median over repetitions → median over trajectories → median over families → 5-seed mean.

## Running

From `c/bench/pc_timing/`:

```bash
export POLICYKF_DATA=/path/to/policykf-data
export PC_TIMING_ROOT=/path/to/new-run
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$PC_TIMING_ROOT"/{scratch,derived}

python3 prepare.py
python3 measure.py --preview --cpu 0
python3 parity.py --preview
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q check_archive.py

python3 measure.py --cpu 0
python3 parity.py
python3 summarize.py
python3 followup.py --preview --cpu <CPU_ID>
python3 followup.py --cpu <CPU_ID>
python3 audit_build.py --cpu <CPU_ID>
```

Without external data, `check_archive.py` still runs its threshold and scheduling unit tests and skips archive-dependent cases.
