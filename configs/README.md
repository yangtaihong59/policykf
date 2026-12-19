# Configuration Registries and Experiments

All commands are run from the repository root and reference paths under `configs/`.

| Path | Role |
|---|---|
| `models.yaml` | Checkpoint registry (paths resolve under `$POLICYKF_ASSETS`) |
| `pools.yaml` | Data pool summary registry and forbidden-path guard rules |
| `baselines.yaml` | Baseline reference registry (summaries and stored error arrays) |
| `pool54.yaml` | Frozen hyperparameter specification for the 54 classic/VB/model-based baselines, B1–B8 home comparators, and temporal/OOF-A grids (`policykf-bench baselines`) |
| `manifests/baselines.manifest.json` | Detailed per-baseline digests and asset paths |
| `manifests/pools.content.json` | Array-level content digests and round-off-tolerant sketches for cross-CPU `.npz` pool verification |
| `l96-pools.sha256` | SHA-256 reference digests for Lorenz-96 40D pools |
| `recipes/*.yaml` | Training recipes (`policykf train --recipe ...`); fixed-pool fine-tuning recipes `finetune-pool*.yaml` run with `policykf-bench finetune --recipe ...` |
| `experiments/paper/*.yaml` | Paper evaluation and regression experiment specs |
| `experiments/tuning/*.yaml` | Baseline tuning search spaces and experiment specs |

The full per-file pool manifest (`pools.manifest.json`, ~39 MB) is distributed as
a release asset (`python tools/fetch_assets.py --dest $POLICYKF_ASSETS --groups manifests`).
