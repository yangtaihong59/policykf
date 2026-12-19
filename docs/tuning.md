# Baseline Hyperparameter Tuning

PolicyKF includes a reproducible hyperparameter-tuning harness (`python -m policykf_bench tune`) used to tune classical and variational-Bayes (VB) baselines on independent tuning pools (`kind: tune`) before evaluating on development/confirmation pools.

## Quick Start (Dry Run)

Install the optional tuning dependencies (`optuna`, `matplotlib`) and inspect a tuning config without writing files:

```bash
pip install -e ".[bench,dev]"
python -m policykf_bench tune --exp configs/experiments/tuning/smoke-huber-b1.yaml --dry-run
```

## Search Spaces and Evaluators

Search spaces are declared in [`configs/experiments/tuning/spaces.yaml`](../configs/experiments/tuning/spaces.yaml). Each method entry specifies parameter types (`float`/`int` with `linear` or `log` scale, or `ordinal` choices), inequality constraints, and optional warm-start points.

The single evaluation entry point `policykf_bench.tune.evaluators.evaluate(method, params, pool_cell, traj_index)` returns `[n, T]` squared position errors ($\text{m}^2$) via three static adapters:

- `python_baseline`: Python baseline ports registered in `policykf_bench.baselines.BASELINES`.
- `policykf_arm`: PolicyKF model adapter (for tuning inference-time parameters such as the influence guard `c`).
- `modelbased_c`: External C shared libraries for NUV-OIKF (AM updates) and MCKF (`sigma`) verified by SHA-256.

All filter trajectories use fixed-denominator metrics: nonfinite or failed trajectories receive `inf` rather than being dropped.

## Scheduling and Final Selection

- **Search**: Optuna TPE proposes candidates in deterministic order; multi-fidelity screening uses either ASHA (`SuccessiveHalvingPruner`) or `cohort_v2` (20-candidate cohorts screened at low fidelity before promoting the top 20% to full fidelity $n = 1000$, followed by a local coordinate refinement around the best point).
- **Stopping**: Stops when `max_trials` is exhausted or when full-fidelity best-so-far relative improvement over the trailing window falls below `epsilon = 0.005`.
- **Final selection**: Among the top-5 full-fidelity candidates, paired bootstrap (`policykf_bench.stats.paired_bootstrap`, 95% confidence interval) compares each candidate against the best; among candidates statistically indistinguishable from the best (interval contains 0), the one closest to the authors' published default is selected.
- **No leakage**: Final selection never reads evaluation/confirmation pools. Evaluation pools are scored only after parameters are frozen.

## Tuning Configurations

All tuning experiment YAML files live in [`configs/experiments/tuning/`](../configs/experiments/tuning/):

- `smoke-huber-b1.yaml`: Lightweight Huber-KF smoke test on B1.
- `tune-b{1..8}-{mckf,nuv-oikf}.yaml`: Per-benchmark tuning specs for MCKF and NUV-OIKF across B1–B8.
- `cost-speed-{mckf,nuvoikf}-b{1..8}.yaml` and `full-speed.yaml`: Timing/cost-benchmark configs (`--benchmark` flag).
- Cross-scenario transfer evaluation: `scripts/tuning/tune_transfer.py` evaluates frozen source hyperparameters on target pools using `policykf_bench.tune.evaluators.evaluate`.

## 7-D Coordinated-Turn Radar Tuning

For the 7-D nonlinear coordinated-turn radar experiment, classical baselines are tuned with `policykf_bench.tune.radar` and summarized with `policykf_bench.tune.radar_report`:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
python -m policykf_bench.tune.radar pilot --workers 4 --out "$OUT/r3-pilot"
python -m policykf_bench.tune.radar tune  --workers 16 --out "$OUT/r3-tune"
python -m policykf_bench.tune.radar_report evaluate --workers 12 --keep "$OUT"
python -m policykf_bench.tune.radar_report summary  --workers 8  --keep "$OUT"
```

The radar tuning pipeline uses independent seeds (`2026121390` for pilot, `2026121391` for formal 15-family tuning with 64 trajectories/family of length $T=105$), minimizing the geometric mean of ARMSE ratios to the nominal EKF, followed by paired-bootstrap selection among the top-5 candidates before evaluating on the independent evaluation (`2026121313`) and clean (`2026121314`) seeds.
