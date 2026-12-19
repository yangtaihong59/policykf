"""PolicyKF: learned noise-adaptive Kalman filtering.

core: reference math and policy network; train: recipe and optimization loop;
accel: fused/captured implementations of the same reference step;
datagen: tracking models and the 15-family training prior (NumPy and CUDA).
Entry point: python -m policykf train. Benchmarks live in the separate policykf_bench package.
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
