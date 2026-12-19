"""B1, B2, B3, B5, B6 measurement generators, rewritten in Python.

Independent rewrite (not a translation of source text) from the papers' simulation
descriptions and the mathematics of the authors' public demos; no MATLAB source
text is copied.

All five use the same linear target-tracking model (constant velocity,
sampling period T = 1):

    x_k = F x_{k-1} + w_k,    w_k ~ N(0, Q_k)
    z_k = H x_k     + v_k,    v_k ~ N(0, R_k)

    F = [I2 T*I2; 0 I2],  H = [I2 0],
    Q0 = q * [T^3/3*I2 T^2/2*I2; T^2/2*I2 T*I2],  R0 = r * I2,  x_0 = [0 0 10 10]'.

At every step a uniform draw decides whether Q_k (and, independently, R_k) is the
nominal matrix or a scaled "outlier" copy; the Gaussian draw is pushed through the
upper-triangular square root C (C C' = Q) of Grewal & Andrews' ``utchol``.

Papers (simulation sections):
  (bibliographic data as listed in ``datagen/README.md``)
  B1  Huang et al., IEEE TSP, doi:10.1109/TSP.2019.2939079 (demo ``main.m``,
      KL-divergence Student's t filter).
  B2  Huang et al., IEEE TAC, doi:10.1109/TAC.2020.3011443 (statistical similarity
      measure framework; demos ``main_data.m``, ``main_1.m``).
  B3  Bai et al., IEEE TAC, doi:10.1109/TAC.2022.3176837 (SSM-based adaptive robust KF).
  B5  "A sliding window variational outlier-robust Kalman filter based on Student's t
      noise modelling", IEEE TAES, doi:10.1109/TAES.2022.3164012.
  B6  "A novel multiple-outlier-robust Kalman filter", FITEE,
      doi:10.1631/FITEE.2000642.
  utchol: M. S. Grewal, A. P. Andrews, Kalman Filtering: Theory and Practice Using
      MATLAB, 3rd ed., Wiley, 2008.

Random numbers come from :mod:`policykf_bench.datagen.matlab_v5` (MATLAB's legacy
``rand('state')``/``randn('state')`` generators, reimplemented from published
descriptions).  The uniform and normal streams are independent, so only the order
of draws within each stream matters; that order follows the demos.

``engine="octave"`` reproduces the tuning/reserve pools, which were made by running
the same demos in Octave 10.3.0: the streams then come from
:mod:`policykf_bench.datagen.octave_rng` (``rand``/``randn`` with ``'state'`` seeding)
and matrix-vector products follow OpenBLAS's ``dgemv`` order
(:func:`policykf_bench.datagen.octave_benches._matvec`).
"""

from __future__ import annotations

import numpy as np

from policykf_bench.datagen.matlab_v5 import V5Normal, V5Uniform

# Bench -> settings.  ``x0_hat``: "before" draws the initial estimate from the
# generation normal stream before the loop; "after" reseeds with seeds 3/4 after it.
BENCHES = {
    "B1": dict(
        home="P_KL",
        q=1.0,
        r=100.0,
        ts=100,
        U1=1000.0,
        U2=1000.0,
        p1=0.95,
        p2=0.95,
        P0=(100.0, 100.0, 100.0, 100.0),
        x0_hat="before",
    ),
    "B2": dict(
        home="P_SSMFW",
        q=1.0,
        r=100.0,
        ts=200,
        U1=100.0,
        U2=500.0,
        p1=0.95,
        p2=0.95,
        P0=(10000.0, 10000.0, 100.0, 100.0),
        x0_hat="after",
    ),
    "B3": dict(
        home="P_AORKF",
        q=0.5,
        r=100.0,
        ts=200,
        U1=1000.0,
        U2=1000.0,
        p1=0.95,
        p2=0.90,
        P0=(10000.0, 10000.0, 100.0, 100.0),
        x0_hat="before",
    ),
    "B5": dict(
        home="P_SWT",
        q=0.5,
        r=100.0,
        ts=5000,
        U1=100.0,
        U2=100.0,
        p1=0.9,
        p2=0.9,
        P0=(10000.0, 10000.0, 100.0, 100.0),
        x0_hat="after",
    ),
    # B6: first half single switch (U0 on Q, U2 on R); second half per-axis switches.
    "B6": dict(
        home="P_MULTI",
        q=1.0,
        r=100.0,
        ts=1000,
        U0=300.0,
        U1=400.0,
        U2=500.0,
        U3=300.0,
        p1=0.97,
        p2=0.97,
        p3=0.90,
        P0=(10000.0, 10000.0, 100.0, 100.0),
        x0_hat="before",
    ),
}
HOMES = {v["home"]: k for k, v in BENCHES.items()}


def utchol(P: np.ndarray) -> np.ndarray:
    """Upper-triangular C with C C' = P (Grewal & Andrews), element by element.

    Columns are filled from the last to the first; the inner sums run over
    increasing k and are subtracted one term at a time (keeps rounding identical).
    """
    m = P.shape[0]
    C = np.zeros((m, m))
    for j in range(m - 1, -1, -1):
        for i in range(j, -1, -1):
            s = P[i, j]
            for k in range(j + 1, m):
                s = s - C[i, k] * C[j, k]
            C[j, i] = 0.0
            if i == j:
                C[i, j] = np.sqrt(max(0.0, s))
            elif C[j, j] == 0:
                C[i, j] = 0.0
            else:
                C[i, j] = s / C[j, j]
    return C


def _matvec(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """A @ x with left-to-right accumulation and no fused multiply-add."""
    out = np.empty(A.shape[0])
    for i in range(A.shape[0]):
        s = A[i, 0] * x[0]
        for k in range(1, A.shape[1]):
            s = s + A[i, k] * x[k]
        out[i] = s
    return out


def model(q: float, r: float, T: float = 1.0):
    I2, Z2 = np.eye(2), np.zeros((2, 2))
    F = np.block([[I2, T * I2], [Z2, I2]])
    H = np.block([[I2, Z2]])
    Q0 = np.block([[T**3 / 3 * I2, T**2 / 2 * I2], [T**2 / 2 * I2, T * I2]]) * q
    R0 = r * I2
    return F, H, Q0, R0


class _OctaveUniform:
    """``rand('state', s)`` stream of Octave, with the :class:`V5Uniform` interface."""

    def __init__(self, seed: int):
        from policykf_bench.datagen.octave_rng import OctaveRandom

        self._r = OctaveRandom()
        self._r.seed("rand", seed)

    def next(self) -> float:
        return float(self._r.rand(1)[0])


class _OctaveNormal:
    """``randn('state', s)`` stream of Octave, with the :class:`V5Normal` interface."""

    def __init__(self, seed: int):
        from policykf_bench.datagen.octave_rng import OctaveRandom

        self._r = OctaveRandom()
        self._r.seed("randn", seed)

    def randn(self, n: int, m: int = 1) -> np.ndarray:
        return self._r.randn(n * m).reshape(m, n).T


ENGINES = ("matlab", "octave")


def generate(bench: str, seeds, engine: str = "matlab") -> dict[str, np.ndarray]:
    """One record in the native layout of :func:`policykf_bench.datagen.paper_native.read_native`.

    ``seeds`` = (generation uniform, generation normal, initial uniform, initial normal).
    ``engine`` selects the reference interpreter being reproduced: "matlab" for the
    development and confirmation pools, "octave" for the tuning and reserve pools.
    """
    if engine == "matlab":
        Uniform, Normal, matvec = V5Uniform, V5Normal, _matvec
    elif engine == "octave":
        from policykf_bench.datagen.octave_benches import _matvec as matvec

        Uniform, Normal = _OctaveUniform, _OctaveNormal
    else:
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}")
    c = BENCHES[bench]
    seeds = [int(s) for s in seeds]
    u = Uniform(seeds[0])
    g = Normal(seeds[1])
    F, H, Q0, R0 = model(c["q"], c["r"])
    P0 = np.diag(c["P0"])
    x_init = np.array([0.0, 0.0, 10.0, 10.0])
    ts = c["ts"]

    def initial_estimate(stream):
        return x_init + matvec(utchol(P0), stream.randn(4, 1).ravel())

    if c["x0_hat"] == "before":
        x0_hat = initial_estimate(g)
    x = x_init.copy()
    X = np.zeros((ts, 4))
    Z = np.zeros((ts, 2))
    W = np.zeros((ts, 4))
    V = np.zeros((ts, 2))
    QA = np.zeros((ts, 4, 4))
    RA = np.zeros((ts, 2, 2))
    Q, R = Q0.copy(), R0.copy()
    for t in range(1, ts + 1):
        if bench == "B6" and t > ts // 2:
            uw1, uw2, uv1, uv2 = u.next(), u.next(), u.next(), u.next()
            Q = Q.copy()
            R = R.copy()
            sx = 1.0 if uw1 <= c["p1"] else c["U0"]
            sy = 1.0 if uw2 <= c["p3"] else c["U1"]
            for a, b in ((0, 0), (0, 2), (2, 2), (2, 0)):
                Q[a, b] = Q0[a, b] if sx == 1.0 else sx * Q0[a, b]
            for a, b in ((1, 1), (1, 3), (3, 1), (3, 3)):
                Q[a, b] = Q0[a, b] if sy == 1.0 else sy * Q0[a, b]
            R[0, 0] = R0[0, 0] if uv1 <= c["p2"] else c["U2"] * R0[0, 0]
            R[1, 1] = R0[1, 1] if uv2 <= c["p3"] else c["U3"] * R0[1, 1]
        elif bench == "B6":
            u1, u2 = u.next(), u.next()
            Q = Q0 if u1 <= c["p1"] else c["U0"] * Q0
            R = R0 if u2 <= c["p2"] else c["U2"] * R0
        else:
            u1, u2 = u.next(), u.next()
            Q = Q0 if u1 <= c["p1"] else c["U1"] * Q0
            R = R0 if u2 <= c["p2"] else c["U2"] * R0
        w = matvec(utchol(Q), g.randn(4, 1).ravel())
        v = matvec(utchol(R), g.randn(2, 1).ravel())
        x = matvec(F, x) + w
        z = matvec(H, x) + v
        X[t - 1], Z[t - 1], W[t - 1], V[t - 1] = x, z, w, v
        QA[t - 1], RA[t - 1] = Q, R
    if c["x0_hat"] == "after":
        Uniform(seeds[2])  # reseeded by the demo; no uniform draw follows
        x0_hat = initial_estimate(Normal(seeds[3]))
    out = dict(
        F=F,
        H=H,
        Q0=Q0,
        R0=R0,
        P0=P0,
        t0=np.zeros((1, 1)),
        time=np.arange(1, ts + 1, dtype=float)[None],
        x_true=X[None],
        z=Z[None],
        x0=x_init[None],
        x0_hat=x0_hat[None],
        w=W[None],
        v=V[None],
        Q=QA[None],
        R=RA[None],
    )
    out["q_scale"] = np.diagonal(out["Q"], axis1=-2, axis2=-1) / np.diag(Q0)
    out["r_scale"] = np.diagonal(out["R"], axis1=-2, axis2=-1) / np.diag(R0)
    out["q_event"] = out["q_scale"] != 1
    out["r_event"] = out["r_scale"] != 1
    return out
