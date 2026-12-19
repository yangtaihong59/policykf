"""B4, B7, B8 measurement generators, rewritten in Python.

Independent rewrite (not a translation of source text) from the papers' simulation
descriptions and the mathematics of the authors' public demos; no MATLAB/Octave
source text is copied.  The reference pools were produced by running the authors' scripts
in Octave 10.3.0, so the random numbers come from
:mod:`policykf_bench.datagen.octave_rng`.

Model (constant velocity, T = 1), as in :mod:`policykf_bench.datagen.matlab_benches`:

    x_k = F x_{k-1} + w_k,    z_k = H x_k + v_k,
    Q0 = q * [T^3/3*I2 T^2/2*I2; T^2/2*I2 T*I2],  R0 = r * I2.

B4  Gaussian mixture outliers: with prob. 1-p1 (1-p2) the step uses U1*Q0 (U2*R0).
    x_0 = 0, P0 = diag(1e4, 1e4, 100, 100); q = 1, r = 100, 100 steps.
    Huang et al., "A novel robust Student's t-based Kalman filter" (RSTKF; demo
    ``RSTKF Matlab Code/main.m``, ResearchGate publication 312299203).
B7  Same switch as B4 on q = 0.1, r = 10, 1000 steps, with a non-stationary scale:
    (Q, R) multiplied by (20, 10) for t <= 300, (50, 15) for 301..700, (20, 10) after.
    "A novel heavy-tailed mixture distribution based robust Kalman filter for
    cooperative localization", IEEE TII, doi:10.1109/TII.2020.3015001 (demo ``main2.m``).
B8  Heavy-tailed state noise (Q0 w.p. 0.9, else 100*Q0) and skew-t measurement noise
        Lambda_ii ~ Gamma(nu/2, scale nu/2),  u = |chol(Lambda^-1) n1|,
        v = Delta u + chol(Lambda^-1 R0) n2,   Delta = 5 I2, nu = 5,
    x_0 = [0 0 10 10]', P0 = 100 I4; q = 0.1, r = 10, 100 steps.
    "Robust Kalman filters based on Gaussian scale mixture distributions with application
    to target tracking" (Huang et al.; demo ``main.m``, ResearchGate publication 321841282).

Draw order inside each Octave stream: rand -> the switch uniforms; randn -> initial
estimate, then the state noise and measurement noise vectors of each step; randg ->
the two gamma variates of B8's measurement noise.  ``gamrnd(a, b)`` of statistics
1.7.7 is ``b * randg(a)``.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from policykf_bench.datagen.matlab_benches import model, utchol
from policykf_bench.datagen.octave_rng import OctaveRandom

BENCHES = {
    "B4": dict(
        q=1.0,
        r=100.0,
        ts=100,
        x0=(0.0, 0.0, 0.0, 0.0),
        P0=(1e4, 1e4, 100.0, 100.0),
        U1=100.0,
        U2=100.0,
        p1=0.95,
        p2=0.90,
    ),
    "B7": dict(
        q=0.1,
        r=10.0,
        ts=1000,
        x0=(0.0, 0.0, 0.0, 0.0),
        P0=(1e4, 1e4, 100.0, 100.0),
        U1=100.0,
        U2=100.0,
        p1=0.95,
        p2=0.90,
    ),
    "B8": dict(
        q=0.1,
        r=10.0,
        ts=100,
        x0=(0.0, 0.0, 10.0, 10.0),
        P0=(100.0,) * 4,
        p1=0.90,
        delta=5.0,
        nu=5.0,
    ),
}
RNGS = OctaveRandom.NAMES


def _b7_scale(t: int) -> tuple[float, float]:
    return (50.0, 15.0) if 301 <= t <= 700 else (20.0, 10.0)


def generate(bench: str, seeds) -> dict[str, np.ndarray]:
    """One record with the keys of an Octave reference pool (``lh_`` prefix dropped).

    ``seeds`` gives the five ``{rand,randn,randg,rande,randp}('state', s)`` seeds.
    """
    c = BENCHES[bench]
    rng = OctaveRandom()
    out = {}
    for name, s in zip(RNGS, seeds):
        rng.seed(name, float(s))
        out[f"rng_{name}_before"] = rng.state(name)
    F, H, Q0, R0 = model(c["q"], c["r"])
    P0 = np.diag(c["P0"])
    x = np.array(c["x0"])
    x0_hat = x + _matvec(utchol(P0), rng.randn(4))
    ts = c["ts"]
    truth = np.zeros((4, ts + 1))
    truth[:, 0] = x
    Z = np.zeros((2, ts))
    if bench == "B8":
        SQ0, SQ1 = utchol(Q0), utchol(100.0 * Q0)
        D = c["delta"] * np.eye(2)
        a = c["nu"] / 2.0
    for t in range(1, ts + 1):
        if bench == "B8":
            w = _matvec(SQ0 if rng.rand(1)[0] <= c["p1"] else SQ1, rng.randn(4))
            lam = np.diag([a * rng.randg(a) for _ in range(2)])
            inv_lam = np.diag(1.0 / np.diag(lam))
            uu = np.abs(_matvec(utchol(inv_lam), rng.randn(2)))
            v = _matvec(D, uu) + _matvec(utchol(_matmul(inv_lam, R0)), rng.randn(2))
        else:
            u1, u2 = rng.rand(2)
            Q = Q0 if u1 <= c["p1"] else c["U1"] * Q0
            R = R0 if u2 <= c["p2"] else c["U2"] * R0
            if bench == "B7":
                sq, sr = _b7_scale(t)
                Q, R = sq * Q, sr * R
            w = _matvec(utchol(Q), rng.randn(4))
            v = None
        x = _matvec(F, x) + w
        if v is None:
            v = _matvec(utchol(R), rng.randn(2))
        z = _matvec(H, x) + v
        truth[:, t] = x
        Z[:, t - 1] = z
    out.update(
        F=F,
        H=H,
        P0=P0,
        x0=np.array(c["x0"])[:, None],
        x0_hat=x0_hat[:, None],
        Q0=Q0,
        R0=R0,
        truth=truth,
        z=Z,
    )
    for name in RNGS:
        out[f"rng_{name}_after"] = rng.state(name)
    # Same memory layout as arrays read back from Octave's MAT file (column-major).
    return {k: np.asfortranarray(v) for k, v in out.items()}


if hasattr(math, "fma"):  # Python >= 3.13
    _fma = math.fma
else:

    def _fma(a: float, b: float, c: float) -> float:
        """Correctly rounded a*b + c (exact rational arithmetic, then one rounding)."""
        return float(Fraction(a) * Fraction(b) + Fraction(c))


# Octave 10.3 calls OpenBLAS dgemv for ``A*x``.  On the reference machine (x86-64 with
# AVX-512/FMA kernels) each output row is a fused multiply-add chain; the first term is
# a plain product.  The term order below was identified against 20000 random
# upper-triangular 4x4 and 2x2 products computed by Octave 10.3.0 / OpenBLAS 0.3.34;
# both orders reproduce every one of them bit for bit.
_GEMV_ORDER = {2: (0, 1), 4: (1, 0, 2, 3)}


def _matvec(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    order = _GEMV_ORDER.get(A.shape[1], tuple(range(A.shape[1])))
    y = np.empty(A.shape[0])
    for i in range(A.shape[0]):
        a = A[i]
        j0 = order[0]
        s = float(a[j0]) * float(x[j0])
        for j in order[1:]:
            s = _fma(float(a[j]), float(x[j]), s)
        y[i] = s
    return y


def _matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.stack([_matvec(A, B[:, j]) for j in range(B.shape[1])], axis=1)
