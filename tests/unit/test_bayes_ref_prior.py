"""Item-by-item check of R-prior hyperprior against Fast training code and numerical correctness of analytical p-marginalization tables."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
from scipy import integrate

from policykf_bench.baselines.bayes_ref import prior

ROOT = Path(__file__).resolve().parents[2]


def test_class_shares_match_train_mix():
    from policykf.datagen.data import train_mix

    mix = train_mix("balanced_persistence")
    assert abs(sum(mix.values()) - 1.0) < 1e-12
    for fam, share in zip(prior.CLASS_NAMES, prior.CLASS_SHARE, strict=True):
        assert abs(mix[fam] - share) < 1e-12, fam
    represented = sum(mix[f] for f in prior.CLASS_NAMES)
    assert (
        abs(represented - 0.35) < 1e-12
    )  # Remaining 65% lie outside i.i.d. subclasses (itemized in contract docs)


def test_mixture_ranges_match_noise_code():
    from policykf.datagen import noise
    from policykf.datagen.model import trackset

    src = inspect.getsource(noise._draw_mix)
    assert "_u(rng, 0.01, 0.20)" in src and "_logu(rng, 50.0, 2000.0)" in src
    assert prior.P_RANGE == (0.01, 0.20) and prior.KAPPA_RANGE == (50.0, 2000.0)
    rng = np.random.default_rng(0)
    model = trackset()
    for fam, proc, meas in (("F1", False, True), ("F2", True, False), ("F10", True, True)):
        specs = [noise.noiseset(fam, rng, model, 400) for _ in range(64)]
        for s in specs:
            for side in ("proc", "meas") if fam == "F10" else (None,):
                p = s.params if side is None else s.params[side]
                assert 0.01 <= p["p"] <= 0.20 and 50.0 <= p["kappa"] <= 2000.0
        nr = noise.noisegen(specs, model, 400, 64, rng)
        assert nr.proc_contam.any() == proc
        assert nr.meas_contam.any() == meas
        # All channels on the same side share one draw (whole-block scaling) and multipliers take only 1 or kappa.
        assert np.array_equal(nr.meas_contam[..., 0], nr.meas_contam[..., 1])
        assert np.all(nr.q_scale == nr.q_scale[..., :1])


def _quad(a, b):
    """Independent numerical quadrature: adaptive integration over [lo, hi] with log-shift anchored at the integrand peak."""
    lo, hi = prior.P_RANGE
    mode = min(max(a / (a + b), lo), hi) if (a + b) else lo

    def logf(p):
        return (a * np.log(p) if a else 0.0) + (b * np.log1p(-p) if b else 0.0)

    c = logf(mode)
    v = integrate.quad(
        lambda p: np.exp(logf(p) - c), lo, hi, points=[mode], epsabs=0, epsrel=1e-12, limit=500
    )[0]
    return np.log(v) + c - np.log(hi - lo)


def test_log_beta_integral_against_quadrature():
    for a, b in [
        (0, 0),
        (0, 10),
        (3, 50),
        (0, 5000),
        (1, 4999),
        (500, 4500),
        (40, 60),
        (100, 100),
        (5, 0),
    ]:
        got = float(prior.log_beta_integral(np.array([a]), np.array([b]))[0])
        np.testing.assert_allclose(got, _quad(a, b), rtol=1e-9, atol=1e-9)


def test_ltab_layout_and_kappa_nodes():
    L = prior.ltab(40, amax=30)
    assert L.shape == (31, 41) and L[0, 0] == 0.0 and np.isneginf(L[5, 3])
    np.testing.assert_allclose(L[7, 20], prior.log_beta_integral(np.array([7]), np.array([13]))[0])
    for K in (1, 3, 5, 9):
        k, lw = prior.kappa_nodes(K)
        assert np.all((k > 50) & (k < 2000))
        np.testing.assert_allclose(np.exp(lw).sum(), 1.0, rtol=1e-12)
    # 9-point quadrature is accurate to 1e-8 for the mean of logU[50, 2000] (smooth integrand).
    k, lw = prior.kappa_nodes(9)
    exact = (2000 - 50) / np.log(2000 / 50)
    np.testing.assert_allclose((np.exp(lw) * k).sum(), exact, rtol=1e-8)
