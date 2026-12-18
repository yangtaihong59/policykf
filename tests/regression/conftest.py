"""Common setup for regression helpers (archive / digest_manifest / memory_rollout): single-threaded BLAS for bitwise reproducibility."""

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
