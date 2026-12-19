"""Octave-compatible random streams for the B4/B7/B8 generators.

Independent re-implementation written from the published algorithms, not
from Octave source text:

* M. Matsumoto and T. Nishimura, "Mersenne Twister: a 623-dimensionally
  equidistributed uniform pseudo-random number generator", ACM TOMACS 8(1),
  1998 (MT19937 recurrence, tempering and the ``init_by_array`` seeding).
* G. Marsaglia and W. W. Tsang, "The Ziggurat Method for Generating Random
  Variables", J. Stat. Softw. 5(8), 2000 (256-strip normal ziggurat with
  r = 3.6541528853610088 and strip area v = 0.00492867323399).
* G. Marsaglia and W. W. Tsang, "A Simple Method for Generating Gamma
  Variables", ACM TOMS 26(3), 2000 (squeeze-and-reject gamma sampler).

Octave keeps one generator state per distribution (rand, randn, randg,
rande, randp).  ``rand('state', s)`` seeds that distribution's generator
with ``init_by_array([s mod 2^32])`` and ``rand('state')`` returns the 624
state words followed by the countdown to the next twist.  Which bits feed
the 53-bit uniforms, the 54-bit ziggurat draws and the sign were fixed by
comparing against ``octave-cli`` 10.3.0 output bit for bit
(tests/test_datagen_rng.py).
"""

from __future__ import annotations

import math

import numpy as np

N = 624
M = 397
_UPPER = 0x80000000
_LOWER = 0x7FFFFFFF
_A = 0x9908B0DF
_MASK = 0xFFFFFFFF


def _seed_words(seed: float) -> list[int]:
    """Octave converts a numeric seed to uint32 modulo 2^32 - 1."""
    d = float(seed)
    if not math.isfinite(d):
        return [0]
    top = float(2**32 - 1)
    d = math.fmod(d, top)
    if d < 0:
        d += top
    return [int(d) & _MASK]


class MT19937:
    """One Mersenne Twister stream with Octave's state import/export."""

    def __init__(self, seed: float | None = None):
        self.mt = np.zeros(N, dtype=np.uint32)
        self.pos = N  # words already handed out from the current block
        self.block: list[int] = []
        if seed is not None:
            self.seed(seed)

    # -- seeding ---------------------------------------------------------
    def _init_genrand(self, s: int) -> list[int]:
        mt = [0] * N
        mt[0] = s & _MASK
        for i in range(1, N):
            prev = mt[i - 1]
            mt[i] = (1812433253 * (prev ^ (prev >> 30)) + i) & _MASK
        return mt

    def seed_array(self, key: list[int]) -> None:
        mt = self._init_genrand(19650218)
        i, j = 1, 0
        klen = len(key)
        for _ in range(max(N, klen)):
            prev = mt[i - 1]
            mt[i] = ((mt[i] ^ ((prev ^ (prev >> 30)) * 1664525)) + key[j] + j) & _MASK
            i += 1
            j += 1
            if i >= N:
                mt[0] = mt[N - 1]
                i = 1
            if j >= klen:
                j = 0
        for _ in range(N - 1):
            prev = mt[i - 1]
            mt[i] = ((mt[i] ^ ((prev ^ (prev >> 30)) * 1566083941)) - i) & _MASK
            i += 1
            if i >= N:
                mt[0] = mt[N - 1]
                i = 1
        mt[0] = _UPPER
        self.mt = np.array(mt, dtype=np.uint32)
        self.pos = N
        self.block = []

    def seed(self, seed: float) -> None:
        self.seed_array(_seed_words(seed))

    def get_state(self) -> np.ndarray:
        """625x1 uint32 column, as returned by Octave's ``rand('state')``."""
        out = np.empty(N + 1, dtype=np.uint32)
        out[:N] = self.mt
        out[N] = N + 1 - self.pos
        return out.reshape(-1, 1)

    def set_state(self, state) -> None:
        s = np.asarray(state, dtype=np.float64).ravel()
        if s.size == N + 1 and 0 < s[N] <= N:
            self.mt = s[:N].astype(np.uint32)
            self.pos = N + 1 - int(s[N])
            self.block = self._temper(self.mt) if self.pos < N else []
        else:
            self.seed_array([_seed_words(v)[0] for v in s[: N + 1]])

    # -- generation ------------------------------------------------------
    @staticmethod
    def _temper(mt: np.ndarray) -> list[int]:
        y = mt.astype(np.uint32)
        y = y ^ (y >> np.uint32(11))
        y = y ^ ((y << np.uint32(7)) & np.uint32(0x9D2C5680))
        y = y ^ ((y << np.uint32(15)) & np.uint32(0xEFC60000))
        y = y ^ (y >> np.uint32(18))
        return y.tolist()

    def _twist(self) -> None:
        mt = self.mt.astype(np.uint64)
        new = np.empty(N, dtype=np.uint64)
        mag = np.array([0, _A], dtype=np.uint64)
        # first N-M words only depend on old values
        y = (mt[: N - M] & _UPPER) | (mt[1 : N - M + 1] & _LOWER)
        new[: N - M] = mt[M:] ^ (y >> np.uint64(1)) ^ mag[(y & np.uint64(1)).astype(np.intp)]
        # remaining words depend on freshly written ones; do them in chunks
        for k in range(N - M, N - 1, N - M):
            hi = min(k + (N - M), N - 1)
            y = (mt[k:hi] & _UPPER) | (mt[k + 1 : hi + 1] & _LOWER)
            new[k:hi] = (
                new[k + M - N : hi + M - N]
                ^ (y >> np.uint64(1))
                ^ mag[(y & np.uint64(1)).astype(np.intp)]
            )
        y = (mt[N - 1] & _UPPER) | (new[0] & _LOWER)
        new[N - 1] = new[M - 1] ^ (y >> np.uint64(1)) ^ mag[int(y & np.uint64(1))]
        self.mt = new.astype(np.uint32)
        self.block = self._temper(self.mt)
        self.pos = 0

    def u32(self) -> int:
        if self.pos >= N:
            self._twist()
        v = self.block[self.pos]
        self.pos += 1
        return v

    # -- distributions ---------------------------------------------------
    def uniform(self) -> float:
        """53-bit uniform on (0, 1); zero is never returned."""
        while True:
            a = self.u32() >> 5
            b = self.u32() >> 6
            if a or b:
                return (a * 67108864.0 + b) / 9007199254740992.0

    def _u54(self) -> int:
        lo = self.u32()
        hi = self.u32() & 0x3FFFFF
        return (hi << 32) | lo

    def normal(self) -> float:
        k, w, f = _ZIG
        while True:
            r = self._u54()
            mag = r >> 1
            idx = mag & 0xFF
            x = (-mag if r & 1 else mag) * w[idx]
            if mag < k[idx]:
                return x
            if idx == 0:
                while True:
                    xx = -_INV_R * math.log(self.uniform())
                    yy = -math.log(self.uniform())
                    if yy + yy > xx * xx:
                        break
                return -_R - xx if mag & 0x100 else _R + xx
            if (f[idx - 1] - f[idx]) * self.uniform() + f[idx] < math.exp(-0.5 * x * x):
                return x

    def gamma(self, a: float) -> float:
        """Marsaglia-Tsang gamma(a, 1) for a >= 1 using this stream."""
        if not a >= 1.0 or math.isinf(a):
            raise ValueError("only shape >= 1 is needed by the generators")
        d = a - 1.0 / 3.0
        c = 1.0 / math.sqrt(9.0 * d)
        while True:
            x = self.normal()
            v = 1.0 + c * x
            v = v * v * v
            if v <= 0:
                continue
            u = self.uniform()
            xsq = x * x
            if u >= 1.0 - 0.0331 * xsq * xsq and math.log(u) >= 0.5 * xsq + d * (
                1.0 - v + math.log(v)
            ):
                continue
            return d * v


_R = 3.6541528853610088
_INV_R = 0.27366123732975828
_V = 0.00492867323399
_SCALE = 9007199254740992.0  # 2^53


def _tables():
    k = [0] * 256
    w = [0.0] * 256
    f = [0.0] * 256
    x1 = _R
    w[255] = x1 / _SCALE
    f[255] = math.exp(-0.5 * x1 * x1)
    k[0] = int(x1 * f[255] / _V * _SCALE)
    w[0] = _V / f[255] / _SCALE
    f[0] = 1.0
    for i in range(254, 0, -1):
        x = math.sqrt(-2.0 * math.log(_V / x1 + f[i + 1]))
        k[i + 1] = int(x / x1 * _SCALE)
        w[i] = x / _SCALE
        f[i] = math.exp(-0.5 * x * x)
        x1 = x
    k[1] = 0
    return k, w, f


_ZIG = _tables()


class OctaveRandom:
    """The five per-distribution Octave streams used by the scripts."""

    NAMES = ("rand", "randn", "randg", "rande", "randp")

    def __init__(self):
        self.streams = {name: MT19937() for name in self.NAMES}

    def seed(self, name: str, value: float) -> None:
        self.streams[name].seed(value)

    def state(self, name: str) -> np.ndarray:
        return self.streams[name].get_state()

    def rand(self, n: int = 1) -> np.ndarray:
        s = self.streams["rand"]
        return np.array([s.uniform() for _ in range(n)])

    def randn(self, n: int = 1) -> np.ndarray:
        s = self.streams["randn"]
        return np.array([s.normal() for _ in range(n)])

    def randg(self, a: float) -> float:
        return self.streams["randg"].gamma(a)
