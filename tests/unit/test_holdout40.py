import numpy as np

from policykf_bench.l96.compare import BOUNDS, TRIALS
from policykf_bench.l96.families import CONTROLS, NAMES
from policykf_bench.l96.filters import DEFAULT, track
from policykf_bench.l96.holdout import PRIOR, SETS, grids, rank


def test_tuning_objective():
    row = dict(rmse=np.arange(4.0), tail=np.array([9.0, 9.01, 0.0, 0.0]), flags=np.zeros((4, 3)))
    assert rank(row) == (2.5, 1)
    row["flags"][0, 2] = 1
    assert rank(row) == (np.inf, 2)


def test_search_support():
    frozen = {k: {p: (sum(BOUNDS[p]) / 2) for p in DEFAULT[k]} for k in CONTROLS}
    for k in CONTROLS:
        grid = grids(k, frozen)
        assert len(grid) >= TRIALS
        for p, (lo, hi) in ((p, BOUNDS[p]) for p in DEFAULT[k]):
            assert min(d[p] for d in grid) <= lo and max(d[p] for d in grid) >= hi
    assert {d["max_iter"] for d in grids("VB", frozen)} == {3, 10, 50}
    assert grids("EKF", frozen) == [{}]


def test_vb_iterations():
    z = np.random.default_rng(7).normal(size=(4, 40))
    p = DEFAULT["VB"]
    x, flags = track(z, "VB", p)
    y, ref = track(z, "VB", dict(p, max_iter=50))
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(flags, ref)
    assert not np.array_equal(x, track(z, "VB", dict(p, max_iter=3))[0])


def test_seed_separation():
    seeds = {s for s, _ in SETS.values()}
    assert len(seeds) == 2 and seeds.isdisjoint(PRIOR.values())
    assert len(NAMES) == len(set(NAMES)) == 15
    assert SETS["test"][1] == 64 and SETS["tune"][1] == 16


def test_report_keeps_failed_trajectories_and_ties():
    from policykf_bench.l96.report_holdout import stats

    row = dict(
        rmse=np.array([1.0, 3.0, 5.0]),
        flags=np.array([[0, 0, 1], [0, 0, 0], [0, 0, 0]]),
        tail=np.array([10.0, 10.0, 9.0]),
    )
    summary = stats(row, np.array([1.0, 4.0, 2.0]))
    assert summary["div"] == 2 and summary["guards"][-1] == 1
    assert summary["policy_wins"] == summary["policy_losses"] == summary["ties"] == 1
    assert summary["median"] == summary["mean"] == 3
    assert summary["p95"] == 4.8
