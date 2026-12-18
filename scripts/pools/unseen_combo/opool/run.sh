#!/usr/bin/env bash
# O-pool evaluation (conditions 11-13): preview or formal (formal requires run_formal.sh first).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
uc=$(cd "$here/.." && pwd)
repo=$(cd "$uc/../../.." && pwd)
R=${POLICYKF_U18_ROOT:?Set POLICYKF_U18_ROOT to the working directory}
cd "$R"
case "$1" in
  preview) dest=o-pool-preview; args=() ;;
  formal) [[ -s derived/formal/DONE && $(cat derived/formal/DONE) == 0 ]] || exit 75
          dest=o-pool; args=(--formal) ;;
  *) exit 64 ;;
esac
out=$R/derived/$dest
mkdir -p "$out/scratch/tmp"
exec >> "$out/run.log" 2>&1
trap 'status=$?; echo "$status" > "$out/DONE.tmp"; mv "$out/DONE.tmp" "$out/DONE"' EXIT
date -u +%FT%TZ
export POLICYKF_U18_ROOT=$R POLICYKF_P3=${POLICYKF_P3:-$R/p3}
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export XDG_CACHE_HOME="$out/scratch/cache" NUMBA_CACHE_DIR="$out/scratch/numba"
export MPLCONFIGDIR="$out/scratch/matplotlib" TMPDIR="$out/scratch/tmp"
export PYTHONPATH="$uc:$here:$repo/src:$repo/scripts/pools"
PY=${PYTHON:-python}
"$PY" "$here/pool_o.py" "${args[@]}"
"$PY" "$here/eval_o.py" "${args[@]}"
"$PY" "$here/report_o.py" "${args[@]}"
date -u +%FT%TZ
