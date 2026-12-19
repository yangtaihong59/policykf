"""Known-value checks for the Python re-implementations of the legacy RNGs.

MATLAB 5 values are the classic ``rand('state',0)`` / ``randn('state',0)``
sequences; the Octave values were printed by ``octave-cli`` 10.3.0 with
``rand('state',42)``, ``randn('state',42)``, ``randg('state',42)``.
No asset is needed.
"""

from __future__ import annotations

import numpy as np

from policykf_bench.datagen.matlab_v5 import V5Normal, V5Uniform
from policykf_bench.datagen.octave_rng import OctaveRandom


def test_matlab_v5_uniform_state0():
    got = V5Uniform(0).rand(1, 4).ravel()
    want = [0.9501292851471754, 0.23113851357428783, 0.6068425835417866, 0.48598246870929973]
    assert got.tolist() == want


def test_matlab_v5_normal_state0():
    got = V5Normal(0).randn(1, 4).ravel()
    want = [-0.4325648115282207, -1.665584378238097, 0.12533230647483068, 0.28767642035854885]
    assert got.tolist() == want


def test_octave_streams_state42():
    o = OctaveRandom()
    for name in ("rand", "randn", "randg"):
        o.seed(name, 42)
    assert o.rand(3).tolist() == [0.6394267984578837, 0.025010755222666936, 0.27502931836911926]
    assert o.randn(3).tolist() == [-0.006545920389467027, -0.47788141818317387, -0.7136510428612115]
    g = np.array([o.randg(2.5) for _ in range(3)])
    assert g.tolist() == [2.1570456087120924, 1.2768214127740627, 0.8500043956569555]


def test_octave_state_vector_layout():
    o = OctaveRandom()
    o.seed("rand", 42)
    st = o.state("rand")
    # same as octave-cli: 625x1 uint32, starting 2147483648 3564348608 1266698288, ending 1
    assert st.shape == (625, 1) and st.dtype == np.uint32
    assert st[:3, 0].tolist() == [2147483648, 3564348608, 1266698288] and int(st[-1, 0]) == 1
