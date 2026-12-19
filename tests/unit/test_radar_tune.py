import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pytest

pytest.importorskip("optuna")
from policykf_bench.tune import radar as r  # noqa: E402


def test_paired_score():
    ep = np.array([[[1.0, 9.0], [1.0, 9.0]], [[16.0, 16.0], [16.0, 16.0]]])
    assert r.score(ep, [1, 2]) == 2
    ep[1, 1, :] = np.inf
    assert r.score(ep, [1, 2]) == np.inf


def test_adapter_and_workers(monkeypatch):
    d = r.draw("F9", 4, 2026121390)
    monkeypatch.setattr(r, "DATA", d)
    with ProcessPoolExecutor(2, mp_context=get_context("fork")) as pool:
        jobs = {
            m: pool.submit(r.work, m, r.warm_starts(r.space(m))[0], np.arange(4))
            for m in r.BASELINES
        }
        assert len({a.result()[1] for a in jobs.values()}) == 2
    z, x0, P0, true = d
    for m, fn in r.BASELINES.items():
        x = fn(r.MODEL, z, x0, P0=P0).x
        np.testing.assert_array_equal(
            jobs[m].result()[0], np.square((x - true)[..., r.MODEL.pos]).sum(-1)
        )


def test_deterministic_study(tmp_path):
    def simulate():
        gen = r.study_run(tmp_path, "EKF", "F1", np.ones(15), dict(q=0.2, r=0.5))
        rows = None
        while True:
            try:
                tasks = gen.send(rows)
            except StopIteration:
                break
            rows = [(np.full((len(ids), r.STEPS), 1.0 + abs(p["q"] - 2)),) for m, p, ids in tasks]
        return json.loads((tmp_path / "EKF-F1.json").read_text())

    record = simulate()
    assert record == simulate()
    assert record["complete"] and record["tpe"] == 100
    assert len(record["selection"]) == 5
    assert record["chosen"]["lo"] <= 0 <= record["chosen"]["hi"]
    assert {i["trial"] for i in record["records"] if i["phase"] == "full"} >= {0, 1}


def test_report():
    from policykf_bench.tune.radar_report import combine, paired, summary

    ep = np.full((3, 105), 9.0)
    ep[1, -50:] = 9.01
    ep[2] = np.inf
    stats = summary((ep, np.ones_like(ep)), np.ones_like(ep))
    assert stats["divergent"] == 2 and stats["nonfinite"] == 1
    assert stats["mean_m"] == np.inf and np.isfinite(stats["median_m"])
    assert paired(np.array([1.0, 1.0, 2.0]), np.array([2.0, 1.0, 1.0])) == dict(
        wins=1, ties=1, losses=1
    )
    seq = combine([dict(x=x) for x in range(4)], ["x"])
    assert seq["x_std"] == np.std(range(4), ddof=1)
    assert seq["x_mean"] == 1.5


def test_requires_all_markers(tmp_path):
    from policykf_bench.tune.radar_report import summarize

    for s in (2, 3):
        (tmp_path / f"DONE-s{s}").touch()
    with pytest.raises(ValueError, match="waiting for seeds"):
        summarize(tmp_path, tmp_path, 2)
