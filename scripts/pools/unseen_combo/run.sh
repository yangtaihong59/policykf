#!/usr/bin/env bash
# U1-U5 preview: generate, evaluate, and summarize.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
root=${POLICYKF_U18_ROOT:?Set POLICYKF_U18_ROOT to the working directory}
export POLICYKF_U18_ROOT=$root POLICYKF_P3=${POLICYKF_P3:-$root/p3}
cd "$root"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export XDG_CACHE_HOME="$root/scratch/cache" NUMBA_CACHE_DIR="$root/scratch/numba"
export MPLCONFIGDIR="$root/scratch/matplotlib" TMPDIR="$root/scratch/tmp"
export PYTHONPATH="$repo/src:$repo/scripts/pools:$here"
PY=${PYTHON:-python}
mkdir -p "$TMPDIR" derived/preview
"$PY" "$here/generate.py"
"$PY" "$here/evaluate.py"
"$PY" "$here/report.py"
find "$root/scratch" -mindepth 1 -delete
