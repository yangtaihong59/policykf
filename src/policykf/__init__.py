"""Fixed framework for learned noise-adaptive Kalman filtering.

core: canonical reference math and active network; train: full recipe and optimization loop;
accel: fused/captured implementations of the same reference step.
bench: fixed-denominator evaluation, statistics, and numerical ledger;
remote: deployment, GPU execution, and artifact retrieval.
datagen: tracking models and NumPy/CUDA prior generation;
baselines: classical and Bayesian reference methods.
tune: TPE+ASHA hyperparameter tuning, paired final selection, and trajectory regression.
Active public package for PolicyKF.
Entry point: python -m policykf; resource resolution is provided by the sibling policykf_resources package.
"""

from __future__ import annotations

from policykf.datagen.model import TrackModel, trackset
from policykf.datagen.noise import (
    FAMILY_IDS,
    NoiseRealization,
    NoiseSpec,
    noisegen,
    noiseset,
    paper_specs,
)
from policykf.datagen.sim import TrajBatch, trajsim

__all__ = [
    "FAMILY_IDS",
    "NoiseRealization",
    "NoiseSpec",
    "TrackModel",
    "TrajBatch",
    "noisegen",
    "noiseset",
    "paper_specs",
    "trackset",
    "trajsim",
]
