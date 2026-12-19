"""Quick parity test suite (make test, ~1 min): FP64 vs Python/numba with 1e-10 tolerance.

For full parity (73 inputs x 8 methods, teacher forcing, self-perturbation, FP32) see parity.py;
for direct Octave fixture comparison see octave_direct.py.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import inputs as I  # noqa: E402
import numpy as np  # noqa: E402
import pyref  # noqa: E402
import pytest  # noqa: E402
from policykf_c import GPB1, RPRIOR, CLib, bank_from_python  # noqa: E402

TOL = 1e-10


def l2(a, b):
    return np.linalg.norm((a - b).ravel()) / np.linalg.norm(b.ravel())


@pytest.fixture(scope="module")
def lib():
    return CLib("fp64")


@pytest.fixture(scope="module")
def items():
    if I.SEL_MANIFEST.is_file():
        return I.selection("YH16", 0, 1) + I.selection("YH10", 0, 1) + I.selection("YH22", 0, 1)
    return I.synthetic_items(3, T=50)


@pytest.mark.parametrize("method", ["KF", "AORKF", "SSMKF-S", "SWRKF", "RSTKF"])
def test_huang_and_kf(lib, items, method):
    for it in items:
        xr, Pr, _ = pyref.run_baseline(method, it)
        x, P, _ = lib.run(method, it.model64(), it.z)
        assert l2(x, xr) <= TOL and l2(P, Pr) <= TOL, it.name


def test_astf_teacher_forced(lib, items):
    """Original ASTF covariance recursion is unstable and diverges in free-run; step-wise teacher forcing must hold within 1e-10."""
    for it in items:
        xr, Pr, _ = pyref.run_baseline("ASTF", it)
        x_in = np.concatenate([it.x0_hat[None], xr[:-1]])
        P_in = np.concatenate([it.P0[None], Pr[:-1]])
        for k in range(it.T):
            xo, Po, _ = lib.step_from("ASTF", it.model64(), x_in[k], P_in[k], it.z[k])
            assert np.linalg.norm(xo - xr[k]) / np.linalg.norm(xr[k]) <= TOL
            assert np.linalg.norm(Po - Pr[k]) / np.linalg.norm(Pr[k]) <= TOL


def test_gpb1(lib, items):
    from policykf_bench.baselines.bayes_ref import prior

    bank = prior.build_bank(3, 3)
    for it in items:
        xr, Pr, alive, _ = pyref.run_gpb("GPB1", it, bank)
        x, P, d = lib.run("GPB", it.model64(), it.z, par=GPB1)
        assert l2(x, xr) <= TOL and l2(P, Pr) <= TOL
        assert np.array_equal(d[:, 0].astype(int), alive)
        xb, Pb, _ = lib.run("GPB", it.model64(), it.z, par=GPB1, bank=bank_from_python(bank))
        assert np.array_equal(xb, xr) and np.array_equal(
            Pb, Pr
        )  # Bit-identical with identical label bank


def test_rprior_short(lib, items):
    it = I.selection("YH10", 0, 1)[0] if I.SEL_MANIFEST.is_file() else items[0]
    xr, Pr, alive, _ = pyref.run_gpb("R-prior", it)
    x, P, d = lib.run("GPB", it.model64(), it.z, par=RPRIOR)
    assert l2(x, xr) <= TOL and l2(P, Pr) <= TOL
    assert np.array_equal(d[:, 0].astype(int), alive)


def test_bank(lib):
    from policykf_bench.baselines.bayes_ref import prior

    for Kp, Kk in ((3, 3), (5, 5)):
        pb = bank_from_python(prior.build_bank(Kp, Kk))
        cb = lib.gpb_bank(Kp, Kk)
        fin = np.isfinite(pb)
        assert np.array_equal(np.isfinite(cb), fin)
        assert np.max(np.abs(cb[fin] - pb[fin]) / np.maximum(np.abs(pb[fin]), 1e-300)) <= 1e-15


def test_fp32_runs(items):
    lib32 = CLib("fp32")
    assert lib32.real_bytes == 4
    for it in items:
        x, P, _ = lib32.run("KF", it.model64(), it.z)
        xr, Pr, _ = pyref.run_baseline("KF", it)
        assert np.isfinite(x).all() and l2(x, xr) < 1e-5
