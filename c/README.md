# PolicyKF Portable C99 Library

Standalone C99 implementation of PolicyKF inference (`src/policykf_learned.c`, `src/policykf_net.c`) and classical/variational-Bayes baseline filters (`src/policykf_{kf,aorkf,astf,rstkf,ssmkf,swrkf,gpb}.c`), with zero dynamic memory allocation in the core filter step. Microcontroller firmware lives separately under [`../firmware/`](../firmware/).

## Directory Layout

| Path | Description |
|---|---|
| `include/` | Public C99 headers (`policykf.h`, `policykf_net.h`, `policykf_learned.h`, `policykf_model.h`, `policykf_gpb.h`, `policykf_macs.h`) |
| `src/` | Portable C99 sources (zero board-specific code) |
| `tools/export_weights.py` | Export PyTorch checkpoints (`.pt`) to `.pkfnet` binary blobs (`PKFNET01` magic; C loader also reads legacy `LRKFNET1`) |
| `tests/` | C ctypes harness (`policykf_harness.c`) and Python parity test suite (`tests/python/`) |
| `bench/` | Timing driver (`bench.c`, `run_bench.py`), MAC counter (`macs.py`), and PC design-precision timing suite (`bench/pc_timing/`) |

## Build and Test

All commands run from the repository root:

```bash
make -C c         # Build shared ctypes libraries (fp64/fp32/mixed/o3n/macs) and timing binaries
make -C c lib     # Build static libraries c/build/fp64/libpolicykf.a and c/build/fp32/libpolicykf.a
make -C c test    # Run Python ctypes parity tests against Python/PyTorch references
make -C c stack   # Emit per-function -fstack-usage and worst-case call-graph stack depth
make -C c clean   # Remove c/build/
```

Notes:
- Primary build uses `gcc -O2 -std=c99` without `-ffast-math`.
- Mixed precision (`-DPOLICYKF_NET_FLOAT`) runs the Kalman recursion in FP64 and the policy network in FP32, matching PyTorch design precision.
- Without external data or exported weights, `make -C c test` automatically builds deterministic synthetic inputs and temporary `.pkfnet` weights to verify C–Python parity, amplitude equivariance, and influence-guard behavior.

## Exporting Weights (`.pkfnet`)

```bash
python c/tools/export_weights.py \
  --out "$POLICYKF_DATA/weights" \
  --checkpoint "$POLICYKF_ASSETS/model-W32-L2-resln-push03-2026311101.pt" \
  --name W32-L2-resln-2026311101
```

Binary format (little-endian, 320-byte header + FP32 parameter payload):
- Magic (bytes 0–7): `"PKFNET01"` (loader also accepts legacy `"LRKFNET1"` for backward compatibility).
- Version (bytes 8–11): `u32 = 2` (includes `r_train` at bytes 312–319; version 1 blobs return `POLICYKF_BLOB_VERSION_ERROR`).
- Architecture fields, bounds, reference covariance `p_ref[4]`, model name, and checkpoint/state-dict SHA-256 metadata occupy bytes 12–319.

## Minimal C API

```c
#include "policykf_learned.h"

policykf_net_t net;
policykf_net_load(&net, blob, nbytes, wbuf, wbuf_len);

policykf_learned_state_t st;
policykf_learned_init(&st, &net, &model, x0_hat, P0, /*legacy_p_ref=*/0);

/* Unguarded step, or guarded step with influence cap c = 100: */
int rc = policykf_step_guard(&st, z_k, work, (real_t)100);
```

- `cap == 0` disables the guard (bitwise identical to `policykf_step`).
- Setting `legacy_p_ref = 0` (default) scales $P_{\text{ref}}$ by $r_{\text{scen}} / r_{\text{train}}$ for amplitude equivariance.

## Parity and Timing

- **FP64 parity**: C `libpolicykf_fp64.so` agrees with PyTorch FP64 within $10^{-10}$ relative error across trajectories.
- **Design precision (`O2-mixed`)**: Matches PyTorch CPU reference to 3 decimal places across all 273 seed × family/scenario ARMSE entries (max $|\Delta| = 4.2 \times 10^{-6}\,\text{m}$, relative $1.4 \times 10^{-7}$).
- **PC timing protocol**: See [`bench/pc_timing/README.md`](bench/pc_timing/README.md) and [`../docs/hardware.md`](../docs/hardware.md).
- **MAC counting**: Build with `-DPOLICYKF_MAC_COUNT` (`make -C c`) and run `python c/bench/macs.py --bin <timing.bin> --out <DIR>`.
