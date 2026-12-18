"""High-accuracy mechanism-matched Bayesian reference filters (bayes-reference-contract.md).

Module layout:
    inputs   Allowlist filter-input loader (reads only F/H/Q0/R0/P0/x0_hat/z) and separate truth loader.
    homes    Line-verified generative models per benchmark home (R-gen component tables) and data pool paths.
    prior    Hyper-prior and analytical p-marginalization tables for the i.i.d. Gaussian scale-mixture sub-prior (R-prior).
    skew     1D Gaussian mixture approximation and error analysis for YH07 skewed scale-mixture measurement noise.
    kernels  Numba Gaussian-sum filter (pruning / GPB-L) and Rao-Blackwellized particle filter kernels.
    api      Trajectory-level runner wrappers.

This package never imports torch and never reads ground truth, realized noise, or contamination labels as filter input.
"""

from __future__ import annotations
