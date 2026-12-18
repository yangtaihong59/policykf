# Inference-Time Per-Channel Influence Guard

The influence guard is an optional inference-time safeguard for axis-independent constant-velocity (CV) models. It is disabled by default (`influence_cap=None`); the recommended threshold used in the paper and web demo is `c = 100`. Network weights, checkpoint format, and training objectives are completely unchanged.

## Definition and Feedback

After computing the network actions, scale EMA, bias update, and covariance inflation at step $k$, define for each measurement channel $i$:

- $a_i = (H P_{\text{infl}} H^\top)_{ii}$
- $r_i = (s_R R_0)_{ii}$
- $u_i = z_i - b_i - (H \hat{x}^-)_i$
- $R_{\text{net}, i} = r_i / \lambda_{\text{net}, i}$

If $u_i^2 / (a_i + r_i) > c^2$, replace the effective measurement variance on channel $i$ with:

$$R_{\text{guard}, i} = \max\!\left(R_{\text{net}, i},\; \frac{u_i^2}{c^2} - a_i\right)$$

Otherwise keep $R_{\text{net}, i}$ unchanged. Only modified channels recompute $\log \lambda_{\text{act}, i} = \log(r_i / R_{\text{guard}, i})$ and write the actual action back into `prev_out` for the next step's feedback. Unmodified channels keep the exact original $\log \lambda$ and matrix arithmetic without exp/log round-trips.

This bounds the standardized per-channel innovation in axis-independent updates to at most $c$, attenuating extreme outliers while leaving nominal and moderate steps bitwise unchanged. It is not equivalent to a standard Huber filter and does not guarantee global stability or push-fault recovery by itself.

## Python Usage

```python
import torch
from policykf.core import RunConfig, load_checkpoint, run

net, payload = load_checkpoint(checkpoint_path)
net.eval()
with torch.inference_mode():
    out = run(net, model, z, x0_hat, RunConfig(influence_cap=100.0))
# out.lam / out.log_lam reflect the actual applied actions;
# out.guard_changed is a [B, T, 2] boolean tensor (None when disabled).
```

Requirements and error checks:
- The network must be in `eval()` mode; requesting `influence_cap` during training raises an error.
- Supported in eager inference; compiled/CUDA-graph paths and correlated measurements or coupled $x/y$ priors explicitly reject `influence_cap`.
- Passing `influence_cap=None` (default) produces bitwise identical outputs to unguarded inference.

## C99 Usage

The standalone C99 library preserves `policykf_step(st, z, work)` and provides the guarded entry point:

```c
int rc = policykf_step_guard(&state, z, work, (real_t)100);
```

- `cap == 0` disables the guard (bitwise identical to `policykf_step`).
- Positive finite `cap` with representable `cap * cap` enables the guard; invalid caps or unsupported coupled models return `POLICYKF_ECONFIG` without advancing state.
- `state.log_lam` and action feedback reflect the actual guarded action, with zero dynamic memory allocation or layout changes.

## Verification

Run the Python and C99 guard contract tests from the repository root:

```bash
pytest -q tests/unit/test_influence_guard.py
make -C c test
```
