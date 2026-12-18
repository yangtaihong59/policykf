"""Parallel bootstrap blocks preserve the original RNG stream, column ordering, and bitwise results; threads must not impersonate processes."""
from __future__ import annotations

import numpy as np
import pytest

from policykf.bench.stats import independent_bootstrap, paired_bootstrap


@pytest.mark.parametrize("statistic", ["armse", "mse"])
def test_spawn_blocks_equal_serial_bitwise(statistic):
    rng = np.random.default_rng(801)
    arrays = [rng.uniform(.01, 9, size=(256, 100)) for _ in range(6)]
    events = []
    kwargs = dict(seed_parts=(801, 4), blocks=8, statistic=statistic)
    serial = paired_bootstrap(arrays, 0, **kwargs)
    parallel = paired_bootstrap(arrays, 0, workers=2, observer=events.append, **kwargs)
    np.testing.assert_array_equal(parallel, serial)
    assert events[-1]["completed"] == events[-1]["total"] == 8
    assert len(events[-1]["pids"]) == 2
    assert [e["block"] for e in events] == list(range(8))


def test_independent_populations_preserve_seed_streams():
    arrays = [np.arange(20).reshape(5, 4) + 1.]
    left, right = independent_bootstrap(arrays, arrays, seed_parts=(81,), blocks=1)
    np.testing.assert_array_equal(left, paired_bootstrap(arrays, 0,
        seed_parts=(81, 0), blocks=1))
    assert not np.array_equal(left, right)
    with pytest.raises(ValueError, match="workers"):
        paired_bootstrap(arrays, 0, workers=0)
