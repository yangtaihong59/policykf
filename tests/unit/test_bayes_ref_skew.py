"""YH07 skewed scale-mixture noise: exact density, sampling mechanism, and GMM approximation error."""

from __future__ import annotations

import numpy as np

from policykf_bench.baselines.bayes_ref import skew


def test_exact_density_normalized_and_moments():
    x = np.linspace(*skew.GRID)
    p = skew.exact_density(x)
    dx = x[1] - x[0]
    assert abs(p.sum() * dx - 1.0) < 1e-6
    m, v = skew.exact_moments()
    assert abs((p * x).sum() * dx - m) < 1e-4
    rng = np.random.default_rng(0)
    s = skew.sample(rng, 2_000_000)
    assert abs(s.mean() - m) < 0.01 and abs(s.var() / v - 1) < 0.02
    # If the scale parameter were mistakenly set to 2/nu, the mean would be ~4.74, far from the sample (Octave gamrnd's 2nd arg is scale).
    assert abs(s.mean() - 4.74) > 1.0


def test_gmm_error_decreases():
    e1, e4 = skew.gmm_error(1), skew.gmm_error(4)
    assert e4["tv"] < e1["tv"] / 10 and e4["hellinger"] < 0.01
    w, mu, var = skew.yh07_gmm(4)
    np.testing.assert_allclose(w.sum(), 1.0, rtol=1e-12)
    assert np.all(var > 0)
