# PolicyKF Architecture

The complete reference mathematics of PolicyKF lives in [`src/policykf/core/step.py`](../src/policykf/core/step.py) inside a single top-to-bottom function `step(state, z, net, consts, cfg) -> (state, out)`. The Kalman filter recursion runs in FP64 while the recurrent policy network runs in FP32 ("design precision").

## Core Module Map

| File | Responsibility |
|---|---|
| `src/policykf/core/state.py` | `State` (`x`, `P`, `h`, `log_s`, `b`, `evidence`, `prev_out`, `z_prev`), `Consts`, `RunConfig` (influence guard `c`, `P_ref` scaling, TBPTT), and `Out` |
| `src/policykf/core/step.py` | Six-stage reference step `step()` |
| `src/policykf/core/net.py` | `PolicyKFNet`: $L$-layer GRU (pre-LN residual for $L \ge 2$), four control heads ($\lambda, \alpha, \Delta b, s$), and calibration head $\gamma$ |
| `src/policykf/core/features.py` | 23-dimensional dimensionless innovation features and four evidence accumulators |
| `src/policykf/core/kf_primitives.py` | Analytic KF predict/update and small-matrix primitives (FP64) |
| `src/policykf/core/run.py` | Full-sequence rollout, TBPTT, training push (`TrainPush`), and evaluation push (`EvalPush`) |
| `src/policykf/core/checkpoint.py` | Checkpoint serialization (`policykf.checkpoint.v1`, plus `lrkf.checkpoint.v1` for `assets-v1`) with SHA-256 verification |
| `src/policykf/accel/` | Fused and CUDA-graph executors over the same `core.step` math |

## Minimal Inference API

```python
from policykf.core import RunConfig, load_checkpoint, run

net, payload = load_checkpoint(checkpoint_path)
net.eval()
out = run(net, model, z, x0_hat, RunConfig(influence_cap=100.0))
# out.x: [B, T, 4], out.P: [B, T, 4, 4], out.lam, out.alpha, out.b, out.s, out.P_rep
```

## Six-Stage Reference Step

Starting from $(\hat{x}^+_{k-1}, P^+_{k-1})$, step $k$ predicts and then updates with measurement $z_k$:

1. **Prediction**: Compute $s = \exp(\log s)$ from the previous EMA state, set $Q_{\text{used}} = s_Q Q_0$, and run `kfpredict` to obtain $\hat{x}^- = F \hat{x}^+$ and $P^- = F P^+ F^\top + Q_{\text{used}}$.
2. **Innovation and features**: Compute $\nu = z - H \hat{x}^-$ and $S = H P^- H^\top + s_R R_0$ (using un-inflated $P^-$). Compute the compensated difference $\Delta z = \nu_k - r_{k-1}$ where $r_{k-1} = z_{k-1} - H \hat{x}^+_{k-1}$ ($0$ on step 0). Whiten $\nu$ to compute residual energy $d = \tilde{\nu}^\top \tilde{\nu}$, update the four evidence statistics $[m_{50}, m_{200}, \text{rate}, c]$, and assemble the 23-D dimensionless feature vector: $\operatorname{asinh}(\tilde{\nu})$, $\log(1 + d)$, $\log(\operatorname{diag}(S)/R_0)$, $\log(\operatorname{diag}(P^-)/P_{\text{ref}})$, previous actions (8-D), $\Delta z / \sigma_R$, and the four evidence statistics.
3. **Policy network**: Cast features to FP32 and evaluate the GRU and five bounded heads:
   - $\log \lambda = \log(10^{-3}) \cdot u(a_\lambda)$
   - $\log \alpha = \log(10^{3}) \cdot u(a_\alpha)$
   - $\Delta b / \sigma_R = \tanh(a_b)$
   - $\log s = 3 \tanh(a_s)$
   - $\log \gamma = 3 \tanh(\operatorname{MLP}(\operatorname{sg}(r), \operatorname{sg}(x)))$
   where $u(a) = -\operatorname{expm1}(-a)\,\sigma(a - 5)$ satisfies $u(0) = 0$.
4. **Action application and optional guard**: Clamp $\alpha \leftarrow \max(\alpha, 1)$, update $\log s \leftarrow \log s + (\log s_{\text{net}} - \log s)/20$, update $b \leftarrow \operatorname{clip}(b + \Delta b \cdot \sigma_R, \pm 50\sigma_R)$, inflate $P_{\text{infl}} = A^{1/2} P^- A^{1/2}$, form $R_{\text{eff}} = D^{-1/2} (s_R R_0) D^{-1/2}$ ($D = \operatorname{diag}\lambda$), and compensate $z_{\text{eff}} = z - b$. When the inference-time influence guard $c$ is enabled (see [influence-guard.md](influence-guard.md)), extreme per-channel standardized innovations are capped and the actual $\log \lambda_{\text{act}}$ is fed back into `prev_out`.
5. **Analytic KF update**: Run `kfupdate` with $K = P_{\text{infl}} H^\top (H P_{\text{infl}} H^\top + R_{\text{eff}})^{-1}$, $\hat{x}^+ = \hat{x}^- + K(z_{\text{eff}} - H \hat{x}^-)$, and $P^+ = P_{\text{infl}} - K S K^\top$.
6. **Reporting**: Store feedback `prev_out = [log_lam_act, log_alpha, b / sigma_R, log_s]`. The calibrated covariance $P_{\text{rep}} = \Gamma^{1/2} P^+ \Gamma^{1/2}$ is emitted for reporting only and does not enter the recursion.

### Nominal Identity and Amplitude Equivariance

- At zero initialization, $\lambda = \alpha = s = \gamma = 1$ and $b = 0$, so `step()` reproduces the nominal Kalman filter bitwise (`tests/parity/test_core_parity.py::test_zero_init_equals_nominal_kf`).
- Linear models always scale the reference covariance $P_{\text{ref,eff}} = P_{\text{ref}} \cdot r_{\text{scen}} / r_{\text{train}}$, preserving amplitude equivariance across measurement noise scales (`tests/parity/test_core_equivariance.py`). At nominal training $R_0$, $r_{\text{scen}} / r_{\text{train}} = 1$.

## Module Dependencies

The repository ships two Python packages. `policykf` is the method (`core/`, `accel/`, `train/`, and the training-prior `datagen/`) and depends only on NumPy, SciPy, PyTorch, and PyYAML. `policykf_bench` is the benchmark suite (evaluation, statistics, reports, B1–B8 data and pools, baselines, tuning, fixed-pool fine-tuning, Lorenz-96). `policykf_bench` imports `policykf`; the reverse is forbidden and enforced by `tests/unit/test_import_direction.py`.

- `core/` depends only on `datagen/measurement.py` and `datagen/turn.py` (for nonlinear measurement charts).
- `accel/` wraps `core/` without duplicating filter math.
- Online training (`policykf/train/loop.py`) depends on `core/` and `datagen/`.
- Fixed-pool fine-tuning (`policykf_bench/finetune/`) reuses the method's training step but needs the benchmark's SHA-verified pool registry, forbidden-split anti-leakage gate, batch loader, and holdout ARMSE metric, so it lives in `policykf_bench` and runs as `python -m policykf_bench finetune`.

## Nonlinear and High-Dimensional Extensions

- **7-D coordinated-turn radar (EKF)**: Implemented in `src/policykf/datagen/{turn,measurement}.py`, `src/policykf_bench/{radar,polar_preview}.py`, and recipe `configs/recipes/push03-ct7.yaml`.
- **40-D Lorenz-96**: Implemented under `src/policykf_bench/l96/`, sharing the same bounded-action control principle in an EKF setting.
