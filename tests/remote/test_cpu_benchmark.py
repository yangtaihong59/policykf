"""CPU benchmark resource selection and consistent throughput aggregation; does not run long training."""

import pytest

from policykf.remote.cpu_benchmark import aggregate, free_cpus


def test_idle_selection_excludes_formal_cpus_and_busy_cores():
    before = {c: [0] * 8 for c in range(4)}
    after = {
        0: [5, 0, 0, 95, 0, 0, 0, 0],
        1: [90, 0, 0, 10, 0, 0, 0, 0],
        2: [0, 0, 0, 100, 0, 0, 0, 0],
        3: [10, 0, 0, 90, 0, 0, 0, 0],
    }
    cores, capacity = free_cpus(before, after, {0, 1, 3})
    assert cores == [0, 3] and capacity == pytest.approx(1.95)


def test_aggregate_counts_real_overlapping_workers():
    rows = [
        dict(pid=p, updates=20, steady_updates=16, steady_start=a, steady_end=b)
        for p, a, b in [(10, 0.0, 4.0), (11, 1.0, 5.0)]
    ]
    result = aggregate(rows)
    assert result["processes"] == 2
    assert result["steady_candidate_updates_per_second"] == 6.4
    assert result["per_process_updates_per_second"] == [4.0, 4.0]


def test_short_or_duplicate_worker_results_are_not_accepted():
    row = dict(pid=10, updates=20, steady_updates=16, steady_start=0.0, steady_end=4.0)
    with pytest.raises(ValueError, match="distinct process"):
        aggregate([row, row])
    with pytest.raises(ValueError, match="20 total"):
        aggregate([dict(row, updates=16)])
