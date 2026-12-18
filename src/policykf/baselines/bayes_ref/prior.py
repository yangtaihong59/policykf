"""R-prior: the exactly expressible i.i.d. Gaussian scale-mixture sub-prior of Fast's training prior and hyperparameter marginalization.

Provenance (verified against training code in ``tests/test_bayes_ref_prior.py``):
    * Fast 1.0 / 1.1 / Shared 1.1 all use training mix ``balanced_persistence``
      (training.mix in configs/series-1.0.json, series-1.1.json, series-1.0-shared.json).
    * ``policykf.datagen.data.train_mix("balanced_persistence")``: F9 0.20, F1 0.05, F2 0.05, F10 0.05,
      F3/F4/F5/F6/F8 0.05 each, F7 0.025, F12 0.025, F11 0.15, F13 0.15, F14 0.05.
    * ``policykf.datagen.noise._draw_mix``: p ~ U[0.01, 0.20], kappa ~ logU[50, 2000]; F1 contaminates
      measurements only, F2 process only, F10 draws both independently; ``_stationary`` shares one draw
      across channels on each side (block scaling).

R-prior takes {F9, F1, F2, F10 (mixture-only)} normalized by their training weights (0.2:0.05:0.05:0.05).
Two implementations: primary GSF (build_bank + kernels.gpb_bank) discretizes both p and kappa into static
Gauss-Legendre quadrature labels; RBPF cross-check (ltab + kernels.rbpf_prior) marginalizes p analytically
(incomplete Beta function via sufficient count statistics) with the same kappa quadrature. The extra bias,
AR, and cosine parts of F10 plus F3-F8 and F11-F14 (65% of training mass) lie outside this sub-prior; as
noted in the contract, R-prior knows that noise is a stationary i.i.d. block scale mixture, which gives it
more structural knowledge than Fast.
"""

from __future__ import annotations

import numpy as np
from scipy.special import betainc, betaincc, betaln

P_RANGE = (0.01, 0.20)
KAPPA_RANGE = (50.0, 2000.0)
# Raw shares in balanced_persistence; order: clean, meas-only, proc-only, both.
CLASS_NAMES = ("F9", "F1", "F2", "F10")
CLASS_SHARE = (0.20, 0.05, 0.05, 0.05)
# Whether each class has a continuous p on process / measurement side (otherwise p = 0).
CLASS_PROC = (False, False, True, True)
CLASS_MEAS = (False, True, False, True)


def class_log_weights() -> np.ndarray:
    w = np.asarray(CLASS_SHARE, dtype=np.float64)
    return np.log(w / w.sum())


def kappa_nodes(K: int) -> tuple[np.ndarray, np.ndarray]:
    """K-point Gauss-Legendre quadrature on logU[50, 2000]: returns (kappa_nodes, log_weights) summing to 1."""
    x, w = np.polynomial.legendre.leggauss(K)
    lo, hi = np.log(KAPPA_RANGE[0]), np.log(KAPPA_RANGE[1])
    nodes = np.exp(0.5 * (hi - lo) * x + 0.5 * (hi + lo))
    return nodes, np.log(w / w.sum())


def p_nodes(K: int) -> tuple[np.ndarray, np.ndarray]:
    """K-point Gauss-Legendre quadrature on U[0.01, 0.20]: returns (p_nodes, log_weights)."""
    x, w = np.polynomial.legendre.leggauss(K)
    lo, hi = P_RANGE
    return 0.5 * (hi - lo) * x + 0.5 * (hi + lo), np.log(w / w.sum())


def build_bank(Kp: int, Kk: int) -> dict[str, np.ndarray]:
    """Build static hyperparameter label bank for kernels.gpb_bank.

    Each label is s = (class, p_q, kappa_q, p_r, kappa_r): F9 has p=0 on both sides, F1 on meas
    only, F2 on proc only, and F10 draws independent quadrature nodes on both sides. Branch index
    k = 2*i_q + i_r, where i=1 scales that side's full covariance block by kappa.
    """
    pn, pw = p_nodes(Kp)
    kn, kw = kappa_nodes(Kk)
    side = [(0.0, 1.0, 0.0)]  # (p, kappa, log_weight); kappa is unused when p = 0
    cont = [(pn[i], kn[j], pw[i] + kw[j]) for i in range(Kp) for j in range(Kk)]
    cw = class_log_weights()
    labels = []
    for c, (hasq, hasr) in enumerate(zip(CLASS_PROC, CLASS_MEAS, strict=True)):
        for q in cont if hasq else side:
            for r in cont if hasr else side:
                labels.append((c, q, r, cw[c] + q[2] + r[2]))
    S = len(labels)
    sq = np.ones((S, 4))
    sr = np.ones((S, 4))
    lp = np.full((S, 4), -np.inf)
    lw0 = np.empty(S)
    meta = np.empty((S, 5))
    with np.errstate(divide="ignore"):
        for s, (c, q, r, lw) in enumerate(labels):
            for iq in (0, 1):
                for ir in (0, 1):
                    k = 2 * iq + ir
                    sq[s, k] = q[1] if iq else 1.0
                    sr[s, k] = r[1] if ir else 1.0
                    lp[s, k] = (np.log(q[0]) if iq else np.log1p(-q[0])) + (
                        np.log(r[0]) if ir else np.log1p(-r[0])
                    )
            lw0[s] = lw
            meta[s] = (c, q[0], q[1], r[0], r[1])
    return dict(sq=sq, sr=sr, lp=lp, lw0=lw0, meta=meta)


def log_beta_integral(
    a: np.ndarray, b: np.ndarray, lo: float = P_RANGE[0], hi: float = P_RANGE[1]
) -> np.ndarray:
    """log E_{p~U[lo,hi]}[p^a (1-p)^b] for nonnegative integer arrays a, b; returns -inf on underflow."""
    a = np.asarray(a, dtype=np.float64) + 1.0
    b = np.asarray(b, dtype=np.float64) + 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        low = betainc(a, b, lo)
        # Switch to upper-tail difference when lower tail approaches 1 to avoid 1-1 cancellation.
        d_lower = betainc(a, b, hi) - low
        d_upper = betaincc(a, b, lo) - betaincc(a, b, hi)
        d = np.where(low > 0.5, d_upper, d_lower)
        out = betaln(a, b) + np.log(d) - np.log(hi - lo)
    return np.where(np.isfinite(out), out, -np.inf)


def ltab(T: int, amax: int | None = None) -> np.ndarray:
    """L[a, t] = log E[p^a (1-p)^(t-a)] for 0 <= a <= amax, a <= t <= T (-inf elsewhere); shape [amax+1, T+1]."""
    amax = T if amax is None else min(int(amax), T)
    out = np.full((amax + 1, T + 1), -np.inf)
    t = np.arange(T + 1)
    for a in range(amax + 1):
        tt = t[a:]
        out[a, a:] = log_beta_integral(np.full(tt.shape, a), tt - a)
    return out


__all__ = [
    "CLASS_MEAS",
    "CLASS_NAMES",
    "CLASS_PROC",
    "CLASS_SHARE",
    "KAPPA_RANGE",
    "P_RANGE",
    "build_bank",
    "class_log_weights",
    "kappa_nodes",
    "log_beta_integral",
    "ltab",
    "p_nodes",
]
