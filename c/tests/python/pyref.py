"""Python reference runners with per-step iteration count instrumentation (without modifying repo files).

Huang et al. methods: *_run in policykf_bench.baselines (NumPy ports verified against Octave, author defaults).
GPB1 / R-prior: policykf_bench.baselines.bayes_ref.kernels.gpb_bank (numba, same call as api.run gpb_rprior),
additionally returning per-step surviving label counts. Nominal KF: baselines.kf_run (kf.m port), plus bayes_ref kf_nominal.

Iteration counting: wraps module-level functions in-process only -- each iteration calls norm twice
(AORKF, SWRKF, ASTF, RSTKF check td = norm(dx)/norm(x)); SSMKF-S calls fun_lamda once per iteration,
distinguishing measurement phase (n=2) and process phase (n=4). Wrappers only count and alter no values.
"""

from __future__ import annotations

import numpy as np

from policykf.datagen.model import TrackModel
from policykf_bench.baselines import BASELINES
from policykf_bench.baselines import aorkf as _aorkf
from policykf_bench.baselines import ssmkf as _ssmkf
from policykf_bench.baselines import stkf as _stkf
from policykf_bench.baselines import swrkf as _swrkf
from policykf_bench.baselines.bayes_ref import api, kernels, prior
from policykf_bench.baselines.bayes_ref.inputs import FilterInput

PY_NAME = {
    "KF": "KF-nominal",
    "AORKF": "AORKF",
    "SSMKF-S": "SSMKF-S",
    "SWRKF": "SWRKF",
    "ASTF": "new_stkf",
    "RSTKF": "RSTKF",
}
GPB_CFG = {"GPB1": (3, 3, 1), "R-prior": (5, 5, 4)}
PRUNE = 1e-16

_count = {"norm": 0, "lam2": 0, "lam4": 0}
_steps: list = []


def _install() -> None:
    if getattr(_install, "done", False):
        return
    for mod in (_aorkf, _swrkf, _stkf):
        orig = mod.norm

        def wrapped(x, _orig=orig):
            _count["norm"] += 1
            return _orig(x)

        mod.norm = wrapped
    orig_fl = _ssmkf.fun_lamda

    def fl(gama, n, sigma, v, flag, _orig=orig_fl):
        _count["lam2" if n == 2 else "lam4"] += 1
        return _orig(gama, n, sigma, v, flag)

    _ssmkf.fun_lamda = fl
    # Per-step entrypoints: record counts for the current step
    for mod, name in (
        (_aorkf, "aorkf"),
        (_ssmkf, "new_ssmkf_1"),
        (_swrkf, "swrkf"),
        (_stkf, "new_stkf"),
        (_stkf, "apivbkf_1"),
    ):
        orig = getattr(mod, name)

        def step(*a, _orig=orig, **k):
            for key in _count:
                _count[key] = 0
            out = _orig(*a, **k)
            _steps.append((_count["norm"], _count["lam2"], _count["lam4"]))
            return out

        setattr(mod, name, step)
    _install.done = True


def track_model(it) -> TrackModel:
    return TrackModel(
        F=it.F, H=it.H, Q0=it.Q0, R0=it.R0, P0=it.P0, x0=np.zeros(4), T=1.0, nx=4, nz=2
    )


def run_baseline(method: str, it, x0_hat: np.ndarray | None = None):
    """Return x [T,4], P [T,4,4], and per-step iteration counts [T,2] (two phases for SSMKF-S, col 1 is 0 otherwise)."""
    _install()
    _steps.clear()
    fun = BASELINES[PY_NAME[method]]
    x0 = it.x0_hat if x0_hat is None else x0_hat
    with np.errstate(all="ignore"):
        r = fun(track_model(it), it.z[None], np.asarray(x0, dtype=np.float64)[None])
    st = np.asarray(_steps, dtype=np.int64).reshape(-1, 3)
    if method == "SSMKF-S":
        iters = st[:, 1:3]
    elif method == "KF":
        iters = np.zeros((it.T, 2), dtype=np.int64)
    else:
        iters = np.stack([st[:, 0] // 2, np.zeros(len(st), dtype=np.int64)], 1)
    return r.x[0], r.P[0], iters


def run_gpb(method: str, it, bank: dict | None = None):
    """Run numba gpb_bank (matching api.run gpb_rprior); returns x, P, per-step alive label count, and logZ."""
    Kp, Kk, L = GPB_CFG[method]
    bank = prior.build_bank(Kp, Kk) if bank is None else bank
    T = it.T
    x = np.empty((T, 4))
    P = np.empty((T, 4, 4))
    nl = np.zeros(T, dtype=np.int64)
    logZ = kernels.gpb_bank(
        it.z,
        it.x0_hat,
        it.P0,
        it.F,
        it.Q0,
        it.R0,
        bank["sq"],
        bank["sr"],
        bank["lp"],
        bank["lw0"],
        L,
        PRUNE,
        x,
        P,
        nl,
    )
    return x, P, nl, float(logZ)


def run_kf_nominal_numba(it):
    inp = FilterInput(
        F=it.F, H=it.H, Q0=it.Q0, R0=it.R0, P0=it.P0, x0_hat=it.x0_hat, z=it.z, source=it.source
    )
    x, P, _ = api.run("GENERIC", inp, {"kind": "kf_nominal"})
    return x, P
