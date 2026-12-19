"""MATLAB 5 legacy generators ``rand('state',s)`` and ``randn('state',s)`` in NumPy.

Independent re-implementation from the published algorithm descriptions:

* uniform: Marsaglia's subtract-with-borrow generator on 32 doubles combined
  with a 32-bit xorshift integer that is XORed into the fraction bits, as
  described in C. Moler, *Numerical Computing with MATLAB*, ch. 9 "Random
  Numbers" (SIAM, 2004), and C. Moler, "Random thoughts", MATLAB News & Notes
  (1995).
* normal: the 64-level ziggurat of G. Marsaglia and W. W. Tsang, "A fast,
  easily implemented method for sampling from decreasing or symmetric unimodal
  density functions", SIAM J. Sci. Stat. Comput. 5(2):349-359, 1984, driven by
  a congruential + xorshift uniform, as summarised in Moler (2004) ch. 9.

No MathWorks source text is reproduced here.  Bitwise agreement with the
MATLAB built-ins was established empirically against the per-trajectory RNG
traces (``rng_start_*``, ``raw_u``, ``raw_g``) recorded when the B1/B2/B3/B5/B6
pools were produced; see ``tests/test_datagen_rng.py`` and
``tests/test_datagen_recipe.py``.
"""

from __future__ import annotations

import math
import struct

import numpy as np

_M32 = 0xFFFFFFFF
_TWO53 = float(2**53)
_C32 = float("2.328306436538696e-10")  # decimal approximation of 2**-32
_EXT = np.finfo(np.longdouble).nmant >= 63


def _log_ext(w: float) -> float:
    """Natural log evaluated in long double, then rounded to double.

    On x86-64 (80-bit long double) this matches the MATLAB traces in all but
    about 1 of 25 000 tail events (1 ulp); elsewhere it falls back to the
    correctly rounded double log.
    """
    if _EXT:
        return float(np.log(np.longdouble(w)))
    return math.log(w)


def _xorshift32(j: int) -> int:
    j ^= (j << 13) & _M32
    j ^= j >> 17
    j ^= (j << 5) & _M32
    return j


def _dbl_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def _bits_dbl(b: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", b))[0]


class V5Uniform:
    """Equivalent of MATLAB ``rand('state', seed)`` followed by ``rand``."""

    def __init__(self, seed: int):
        seed = int(seed)
        if not 0 <= seed < 2**32:
            raise ValueError("seed must be a 32-bit unsigned integer")
        if seed == 0:  # the xorshift has 0 as a fixed point; MATLAB starts from 2^31
            seed = 2**31
        # The 32 buffer entries are filled one bit at a time (MSB first, 53 bits
        # each) from bit 19 of successive xorshift states started at the seed.
        j = seed
        buf = []
        for _ in range(32):
            k = 0
            for _ in range(53):
                j = _xorshift32(j)
                k = (k << 1) | ((j >> 19) & 1)
            buf.append(k / _TWO53)
        self.z = buf
        self.i = 0
        self.borrow = 0.0
        self.j = seed

    def state_vector(self) -> np.ndarray:
        """The 35-element vector MATLAB returns for ``rand('state')`` at reset."""
        return np.array(self.z + [float(self.i), self.borrow, self.j * 2.0**-52])

    def next(self) -> float:
        z, i = self.z, self.i
        x = z[(i + 20) % 32] - z[(i + 5) % 32] - self.borrow
        if x < 0.0:
            x += 1.0
            self.borrow = 2.0**-53
        else:
            self.borrow = 0.0
        z[i] = x
        self.i = (i + 1) % 32
        j_old = self.j
        j_new = _xorshift32(j_old)
        self.j = j_new
        if x == 0.0:  # never observed; keep the arithmetic total
            return 0.0
        mask = ((j_new & 0xFFFFF) << 32) | j_old
        return _bits_dbl(_dbl_bits(x) ^ mask)

    def rand(self, *shape: int) -> np.ndarray:
        """Column-major fill, like MATLAB ``rand(m, n)``."""
        n = int(np.prod(shape)) if shape else 1
        vals = np.array([self.next() for _ in range(n)])
        return vals.reshape(shape, order="F") if shape else vals[0]


def _ziggurat_table() -> np.ndarray:
    from scipy.optimize import brentq

    n = 64
    c = math.sqrt(math.pi / 2) / n
    xn = brentq(lambda x: x * math.exp(-x * x / 2) - 3 * c, 1.0, 5.0, xtol=1e-300, rtol=1e-15)
    z = np.zeros(n + 1)
    z[n - 3 :] = xn
    for k in range(n - 4, -1, -1):
        z[k] = math.sqrt(-2 * math.log(math.exp(-(z[k + 1] ** 2) / 2) + c / z[k + 1]))
    z[n - 3 :] -= 1e-7
    return np.round(z * 1e7) / 1e7


def _r(x: float, p: int) -> float:
    s = 10.0**p
    return round(s * x) / s


class V5Normal:
    """Equivalent of MATLAB ``randn('state', seed)`` followed by ``randn``."""

    _z: np.ndarray | None = None
    _tips: tuple | None = None

    def __init__(self, seed: int):
        seed = int(seed)
        self.icng = 362436069
        self.jsr = seed if seed != 0 else 521288629
        if V5Normal._z is None:
            V5Normal._z = _ziggurat_table()
            V5Normal._tips = self._tip_constants(V5Normal._z)
        self.z = V5Normal._z

    def state_vector(self) -> np.ndarray:
        return np.array([self.icng, self.jsr], dtype=float)

    @staticmethod
    def _tip_constants(z: np.ndarray) -> tuple:
        f = lambda x: math.exp(-x * x / 2)
        n = len(z) - 1
        x0 = float(z[0])
        ratio = float(np.sum(z[:n] / z[1:]))
        b = _r(math.sqrt(math.sqrt(math.pi / 2) * x0 * (1 - ratio / n) / (1 - f(x0))), 7)
        a = _r(x0 / (b * (1 - f(x0))), 5)
        c = _r(1 + a * f(-x0), 5)
        c1 = 0.5 + n * z[n - 3] * (f(0.5 * (z[n - 3] + z[n - 4])) - f(z[n - 3])) / math.sqrt(
            math.pi / 2
        )
        c1 = _r(c1 - 0.0000057, 7)
        c2 = _r(2 - x0 / b, 6)
        pc = _r(math.sqrt(math.pi / 2) / n, 8)
        xn = _r(float(z[n]), 6)
        return a, b, c, c1, c2, pc, xn

    def _uni(self) -> tuple[float, int]:
        self.icng = (69069 * self.icng + 1234567) & _M32
        self.jsr = _xorshift32(self.jsr)
        m = (self.icng + self.jsr) & _M32
        if m >= 2**31:
            m -= 2**32
        return m * 2.0**-31, m % 64 + 1

    def _m(self) -> int:
        return int(self._uni()[0] * 2.0**31)

    def _tail(self, r: float, j: int) -> float:
        a, b, c, c1, c2, pc, xn = self._tips
        z = self.z
        sg = math.copysign(1.0, r) if r != 0 else 0.0
        x = (abs(r) - z[j - 1]) / (z[j] - z[j - 1])
        y = (1 + self._uni()[0]) / 2
        s = x + y
        if s > c2:
            return sg * (b - b * x)
        if s <= c1:
            return r
        x = b - b * x
        if y > c - a * math.exp(-x * x / 2):
            return sg * x
        if math.exp(-(z[j] ** 2) / 2) + y * pc / z[j] <= math.exp(-r * r / 2):
            return r
        while True:
            # Tail beyond xn.  The uniform here is formed as 0.5 + m*c with the
            # 16-digit decimal constant c ~ 2**-32 (not exactly 2**-32), and the
            # logarithm behaves like an extended-precision log rounded to double;
            # both details were identified from the recorded traces.
            x = _log_ext(0.5 + self._m() * _C32) / xn
            x2 = -2.0 * _log_ext(0.5 + self._m() * _C32)
            if x2 > x * x:
                return sg * (xn - x)

    def next(self) -> float:
        u, j = self._uni()
        rk = u * self.z[j]
        if abs(rk) < self.z[j - 1]:
            return rk
        return self._tail(rk, j)

    def randn(self, *shape: int) -> np.ndarray:
        n = int(np.prod(shape)) if shape else 1
        vals = np.array([self.next() for _ in range(n)])
        return vals.reshape(shape, order="F") if shape else vals[0]
