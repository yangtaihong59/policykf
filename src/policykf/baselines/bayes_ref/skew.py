"""YH07 skewed scale-mixture measurement noise: exact 1D density and finite GMM approximation.

Original generator (skew_noise.m 1-17, Delta=diag(5,5), R0=10*I, nu=5) is independent per channel:
    lambda ~ Gamma(shape=nu/2=2.5, scale=nu/2=2.5) (second arg of Octave statistics 1.7.7 ``gamrnd(a,b)`` is scale),
    v = lambda^{-1/2} * (delta * |n| + sigma * n'), delta=5, sigma^2=10, n, n' ~ N(0,1) independent.
Given lambda, v is skew-normal SN(0, omega^2=(delta^2+sigma^2)/lambda, alpha=delta/sigma). The exact
density integrates out lambda via high-order generalized Gauss-Laguerre quadrature; K-component GMMs
for GSF are fit via grid-weighted EM with reported TV/Hellinger/KL errors.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from scipy.special import gamma as gamma_fn
from scipy.special import gammaln, log_ndtr, roots_genlaguerre

DELTA = 5.0
SIGMA2 = 10.0
SHAPE = 2.5
SCALE = 2.5
GRID = (-60.0, 160.0, 44001)


def _lambda_nodes(n: int = 240) -> tuple[np.ndarray, np.ndarray]:
    x, w = roots_genlaguerre(n, SHAPE - 1.0)
    return SCALE * x, w / gamma_fn(SHAPE)


def exact_density(v: np.ndarray, n: int = 240) -> np.ndarray:
    """Exact density p(v) via n-point generalized Gauss-Laguerre quadrature over lambda."""
    v = np.asarray(v, dtype=np.float64)
    lam, w = _lambda_nodes(n)
    omega = np.sqrt((DELTA**2 + SIGMA2) / lam)[:, None]
    alpha = DELTA / np.sqrt(SIGMA2)
    u = v[None, :] / omega
    logf = np.log(2.0) - np.log(omega) - 0.5 * u**2 - 0.5 * np.log(2 * np.pi) + log_ndtr(alpha * u)
    return (w[:, None] * np.exp(logf)).sum(0)


def exact_moments() -> tuple[float, float]:
    """Analytical mean and variance: E[s] = Gamma(k-1/2)/Gamma(k) * theta^{-1/2}, E[s^2] = 1/((k-1)*theta)."""
    es = np.exp(gammaln(SHAPE - 0.5) - gammaln(SHAPE)) / np.sqrt(SCALE)
    es2 = 1.0 / ((SHAPE - 1.0) * SCALE)
    m1 = DELTA * np.sqrt(2 / np.pi)
    m2 = DELTA**2 + SIGMA2
    mean = es * m1
    return float(mean), float(es2 * m2 - mean**2)


def sample(rng: np.random.Generator, size) -> np.ndarray:
    """Draw samples from the original skew_noise.m mechanism (for unit tests only; unused by reference filters)."""
    lam = rng.gamma(SHAPE, SCALE, size=size)
    return (
        DELTA * np.abs(rng.standard_normal(size)) + np.sqrt(SIGMA2) * rng.standard_normal(size)
    ) / np.sqrt(lam)


def _grid():
    x = np.linspace(*GRID)
    p = exact_density(x)
    dx = x[1] - x[0]
    return x, p, dx


def gmm_density(x, w, mu, var):
    return (
        w[None]
        * np.exp(-0.5 * (x[:, None] - mu[None]) ** 2 / var[None])
        / np.sqrt(2 * np.pi * var[None])
    ).sum(1)


@cache
def yh07_gmm(K: int, iters: int = 3000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """K-component 1D GMM (w, mu, var). K=1 is exact moment matching; K >= 2 uses grid-weighted EM (deterministic init)."""
    if K == 1:
        m, v = exact_moments()
        return np.ones(1), np.array([m]), np.array([v])
    x, p, dx = _grid()
    pw = p * dx
    pw = pw / pw.sum()
    cdf = np.cumsum(pw)
    mu = np.interp((np.arange(K) + 0.5) / K, cdf, x)
    m_all = float((pw * x).sum())
    var = np.full(K, float((pw * (x - m_all) ** 2).sum()) / K)
    w = np.full(K, 1.0 / K)
    prev = -np.inf
    for _ in range(iters):
        logr = (
            np.log(w)[None]
            - 0.5 * (x[:, None] - mu[None]) ** 2 / var[None]
            - 0.5 * np.log(2 * np.pi * var[None])
        )
        mx = logr.max(1, keepdims=True)
        r = np.exp(logr - mx)
        s = r.sum(1, keepdims=True)
        ll = float((pw * (np.log(s[:, 0]) + mx[:, 0])).sum())
        r = r / s * pw[:, None]
        nk = r.sum(0)
        w = nk / nk.sum()
        mu = (r * x[:, None]).sum(0) / nk
        var = np.maximum((r * (x[:, None] - mu[None]) ** 2).sum(0) / nk, 1e-6)
        if ll - prev < 1e-13:
            break
        prev = ll
    order = np.argsort(mu)
    return w[order], mu[order], var[order]


def gmm_error(K: int) -> dict:
    """Approximation error of the K-component GMM vs exact density (grid quadrature): TV, Hellinger, KL(p||q), mean/var diffs."""
    x, p, dx = _grid()
    w, mu, var = yh07_gmm(K)
    q = gmm_density(x, w, mu, var)
    mass = float(p.sum() * dx)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = float(np.nansum(np.where(p > 0, p * (np.log(p) - np.log(q)), 0.0)) * dx)
    m, v = exact_moments()
    gm = float((w * mu).sum())
    gv = float((w * (var + mu**2)).sum() - gm**2)
    return dict(
        K=K,
        grid_mass=mass,
        tv=float(0.5 * np.abs(p - q).sum() * dx),
        hellinger=float(np.sqrt(max(0.0, 1 - (np.sqrt(p * q)).sum() * dx))),
        kl=kl,
        mean_err=gm - m,
        var_err=gv - v,
    )


__all__ = ["exact_density", "exact_moments", "gmm_density", "gmm_error", "sample", "yh07_gmm"]
