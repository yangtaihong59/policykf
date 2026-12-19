# Paper Results

All numbers below are copied unchanged from the manuscript *"PolicyKF: Learning to Control a Kalman Filter"*. PolicyKF sizes are written as `W<H>-L<L>` (GRU width $H$, $L$ layers). "Design precision" denotes an FP32 policy network driving an FP64 Kalman filter recursion. See [reproduce.md](reproduce.md) for commands and [hardware.md](hardware.md) for PC/MCU timing details.

## Accuracy on Benchmark Scenarios B1–B8

Paper: Supplementary Material, section "Benchmark Scenarios and Gap to the Bayes References", table "Position ARMSE on the eight benchmark scenarios".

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

Notes:
- Values are in m. PolicyKF entries are five-seed means ($L = 2$) evaluated on the $n = 1000$ confirmation pools.
- "54 configs" is the pool of 54 baseline configurations; VB columns compare only the filters published with each scenario.
- †: 95% interval of the ratio to the per-scenario best includes 1. *: mismatched reference; –: undefined reference. Bold: best entry among methods without noise-family knowledge.
- The better of NUV-OIKF and MCKF equals KF except on B2 (27.22). Nominal KF diverges on 32, 1, and 103 runs on B1–B3. The guardrail never triggers on B1–B8.
- Baseline values in the paper were computed using the original authors' MATLAB code under GNU Octave 10.3.0 (and our C99 reference library for NUV-OIKF/MCKF). Pure-Python recomputation via `python -m policykf_bench baselines --suite bench54 --split confirm --profile paper-core` reproduces 54/56 B1–B8 baseline entries to two decimal places (the only two differences are `54 configs, Min.` on B3 `16.93` vs. `17.09 m` and `54 configs, Med.` on B5 `25.94` vs. `25.99 m`, both caused by `ASTF@YH10:new` un-symmetrized covariance rounding amplification; see [`README.md`](../README.md)).

Three-decimal verification from Python-generated confirmation pools (`tools/confirm_check.py`):

| Scenario | W16 | W32 | W64 |
|---|---|---|---|
| B1 | 16.482 | 15.478 | 14.656 |
| B2 | 11.213 | 10.972 | 10.803 |
| B3 | 15.206 | 14.336 | 13.705 |
| B4 | 13.085 | 12.789 | 12.495 |
| B5 | 12.265 | 11.657 | 11.402 |
| B6 | 13.715 | 13.183 | 12.855 |
| B7 | 16.555 | 15.175 | 14.757 |
| B8 | 3.896 | 3.831 | 3.804 |

## Accuracy on the 15 Training-Prior Families

Paper: Supplementary Material, section "Results Under the Training Prior and Per-Step Timing", table "Position ARMSE and divergence rate on the 15 training-prior families".

Data: newly generated evaluation data for the 15 training-prior families (seed 2026121601), 1024 runs per family, $T = 400$. The comparator is the post-hoc per-family best of the 54 baseline configurations.

| Metric | W16 | W32 | W64 |
|---|---|---|---|
| Wins vs. best (fam.) | 13 | 14 | 14 |
| Wins vs. median | 15 | 15 | 15 |
| Divergences over 15 families | 8–13 | 3–6 | 3–4 |

The smallest divergence total of any single one of the 54 baselines is 177.

| Fam. | Best baseline | ARMSE | W16 | W32 | W64 | Div. best | Div. med. | Div. PolicyKF | 15-fam. tuned |
|---|---|---|---|---|---|---|---|---|---|
| F1 | SWRKF‡ | 9.25 | 9.15 | 8.95 | **8.88** | 0 | 1.71 | 0 | 9.37 |
| F2 | GHVG‡ | 11.51 | 10.86 | 10.64 | **10.51** | 0 | 0 | 0 | 13.16 |
| F3 | RSTKF-a‡ | 11.04 | 10.54 | 10.05 | **9.78** | 0 | 1.61 | 0 | 10.87 |
| F4 | SWRKF‡ | 21.95 | 18.26 | 17.08 | **16.39** | 0 | 7.62 | 0.04 | 19.79 |
| F5 | SSMKF-S‡ | 34.17 | 34.15 | 34.12 | **30.82** | 0 | 0 | 0 | 34.15 |
| F6 | RSTKF-a‡ | 42.46 | 22.55 | 19.72 | **18.19** | 2.73 | 20.41 | 0.06 | 50.79 |
| F7 | SWRKF | 11.16 | 10.92 | 10.66 | **10.51** | 0 | 0 | 0 | 11.24 |
| F8 | RSTKF-f | 9.73 | 9.80 | 9.53 | **9.41** | 0 | 0 | 0 | 9.91 |
| F9 | Nominal KF | **7.98** | 8.03 | 8.02 | 8.07 | 0 | 0 | 0 | **7.98** |
| F10 | RSTKF‡ | 56.69 | 31.84 | 29.74 | **28.59** | 4.69 | 17.09 | 0.23 | 52.24 |
| F10m | mixSTKF‡ | 19.85 | 15.38 | 14.70 | **14.16** | 0.20 | 9.52 | 0 | 17.62 |
| F11 | AORSE‡ | 12.37 | 9.69 | 9.45 | **9.32** | 0.10 | 1.22 | 0 | 10.65 |
| F12 | SWRKF‡ | 26.18 | 24.02 | 23.26 | **22.68** | 0 | 3.27 | 0 | 24.75 |
| F13 | MCKF‡ | 50.92 | 21.92 | 19.88 | **19.16** | 5.57 | 11.28 | 0.61 | 38.48 |
| F14 | SWRKF‡ | 16.00 | 14.92 | 14.71 | **14.56** | 0 | 0 | 0 | 15.82 |

Notes: ARMSE in m (five-seed means for PolicyKF); ‡ marks a filter tuned on a benchmark; bold marks the per-family minimum; divergence columns give rate (%) for the best baseline, median over 54 configs, and maximum across PolicyKF sizes.

### Reproducing the 15-Family Table (Released Assets or Pure-Python Recomputation)

With `POLICYKF_ASSETS` containing the unpacked `models` and `manifests` groups and the locally generated `prior` pools (seed `2026121601`), you can build the 15-family table either from the released Octave/C reference results (`--groups results`) or by recomputing all 54 baselines locally in pure Python:

```bash
export POLICYKF_ASSETS=/path/to/policykf-assets
python tools/fetch_assets.py --dest "$POLICYKF_ASSETS" --groups models results manifests
python -m policykf_bench pools --kind prior --out "$POLICYKF_ASSETS" --check

# Option A: Verify the 54-baseline columns from released Octave/C results (exact match)
python tools/prior15_table.py --baseline-source release

# Option B: Recompute all 54 baselines locally in pure Python (3.85 core-h; ~8.6 min on 30 cores)
python -m policykf_bench baselines --suite prior54 --profile paper-core --workers 16
python tools/prior15_table.py --baseline-source local
# (or in one step: python tools/prior15_table.py --run-missing --baseline-source local --workers 16)

# Run PolicyKF W16/W32/W64 five-seed evaluation on the 15 sealed prior pools and rebuild the full table
python -m policykf_bench eval --exp configs/experiments/paper/paper-prior15.yaml
python tools/prior15_table.py --eval-dir outputs/experiments/paper-prior15 --baseline-source release
```

Option A reproduces every published entry identically. Option B reproduces all 15/15 per-family best baseline identities, all 15/15 best ARMSEs and `Div. best` rates, all PolicyKF five-seed ARMSE means and win counts (`13/14/14` vs. best, `15/15/15` vs. median, `12/14/14` all-5-seed median RMSE), PolicyKF divergence ranges (`8--13`, `3--6`, `3--4`), and the minimum 54-baseline divergence total (`177`); the 5 two-decimal differences in `Med54` (`F4`, `F6`, `F10m`) and `Div. med.` (`F12`, `F13`) due to un-symmetrized/1-ULP rounding amplification are itemized in [`README.md`](../README.md). The optional `15-fam. tuned` column is not bundled in the `prior54` release volumes (`vol05`/`vol06`).

## Lorenz-96 (40-Dimensional)

Paper: Results, section "Nonlinear high-dimensional system", table "Median RMSE and divergence count on 40-dimensional Lorenz-96".

| Method | WoLF outlier (200), Median | WoLF outlier (200), Div. | 15 families (960), Median | 15 families (960), Div. |
|---|---|---|---|---|
| Nominal EKF | 1.262 | 0 | 1.748 | 273 |
| Huber-EKF | **0.271** | 0 | 0.897 | 172 |
| $\chi^2$ gating | 0.275 | 0 | 2.522 | 405 |
| Student-t VB | 0.276 | 0 | 0.689 | 230 |
| WoLF (IMQ weights) | 0.277 | 0 | 0.779 | 224 |
| PolicyKF | 0.282 | 0 | **0.577** | **80** |

On the 15-family holdout set, PolicyKF's median RMSE is 16.2% below Student-t VB (537 wins, 404 losses, 19 ties).

## Scaling with State Dimension

Paper: Results, section "Computation". Measured on one RTX 5090 (PyTorch eager, FP64 recursion + FP32 network, 200 parallel trajectories, 100 timed steps after 20 warm-up steps, median of 3 runs; values in µs per trajectory per step, ratio to nominal filter in parentheses):

| Method | Four-state | 40-dim Lorenz-96 |
|---|---|---|
| Nominal KF/EKF | 1.17 (1.0) | 6.06 (1.0) |
| PolicyKF W32-L2 | 7.39 (6.3) | 8.63 (1.4) |
| VB, default (RSTKF, cap 50) | 134.9 (115) | 343.1 (57) |
| VB, 40-dim tuned | 129.9 (111) | 237.7 (39) |
| VB mean iter./traj. (def./tuned) | 38.8 / 14.0 | 50.0 / 26.9 |
| Train step: rec.+feat. / network | 38% / 54% | 87% / 5% |
