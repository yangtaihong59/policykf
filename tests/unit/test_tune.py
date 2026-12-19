"""Tuning contracts: real spawn, deterministic replay, ASHA, warm start, stopping, and final selection."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import optuna
import pytest
import yaml

from policykf.datagen.model import trackset
from policykf_bench.pools import CONFIGS, file_sha256
from policykf_bench.stats import paired_bootstrap
from policykf_bench.tune import run, sampler_seed, select, stopped, valid, warm_starts
from policykf_bench.tune.cli import main, plan
from policykf_bench.tune.evaluators import evaluate
from tests import _assets as P


@pytest.fixture
def tiny(tmp_path):
    model = trackset()
    rng = np.random.default_rng(31)
    records = []
    for i in range(4):
        path = tmp_path / f"{i}.npz"
        np.savez(
            path,
            **{k: getattr(model, k) for k in ("F", "H", "Q0", "R0", "P0", "x0")},
            z=rng.normal(size=(1, 5, 2)),
            x0_hat=np.zeros((1, 4)),
            x_true=np.zeros((1, 5, 4)),
        )
        records.append(dict(path=str(path), sha256=file_sha256(path)))
    cell = dict(kind="native", n=4, T=5, records=records)
    space = dict(
        params=dict(
            gama=dict(type="float", scale="log", low=0.5, high=3.0, default=1.0),
            N=dict(type="ordinal", choices=[1, 2, 3], default=1),
        )
    )
    spec = dict(
        seed=17,
        bootstrap_seed=43,
        max_trials=6,
        fidelities=[2, 4],
        workers=2,
        batch=1,
        stop_window=50,
    )
    method = dict(adapter="python_baseline", name="Huber-KF")
    return spec, space, method, cell


@pytest.mark.parametrize("seed", [0, 17, 2**32 - 1, 2**32, 2**80 + 17, 202611191001])
def test_sampler_seed_uint32_boundary_and_reproducibility(seed):
    effective = sampler_seed(seed)
    assert 0 <= effective < 2**32
    if seed < 2**32:
        assert effective == seed  # Existing valid seeds do not change the candidate sequence.
    else:
        assert effective == int(np.random.SeedSequence(seed).generate_state(1, np.uint32)[0])
    left = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=effective))
    right = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=sampler_seed(seed)))
    assert [left.ask().suggest_float("x", 0.01, 10.0) for _ in range(5)] == [
        right.ask().suggest_float("x", 0.01, 10.0) for _ in range(5)
    ]


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_sampler_seed_rejects_invalid_domain(seed):
    with pytest.raises(ValueError, match="nonnegative integer"):
        sampler_seed(seed)


def test_asha_promotion_and_pruning():
    study = optuna.create_study(
        pruner=optuna.pruners.SuccessiveHalvingPruner(min_resource=1, reduction_factor=4)
    )
    trials = []
    for value in (1.0, 10.0, 0.5):
        t = study.ask()
        t.report(value, 1)
        prune = t.should_prune()
        trials.append(prune)
        study.tell(
            t,
            state=optuna.trial.TrialState.PRUNED if prune else optuna.trial.TrialState.COMPLETE,
            values=None if prune else value,
        )
    assert trials == [False, True, False]


def test_cost_benchmark_full_population_and_resume(tiny, tmp_path):
    from policykf_bench.tune.benchmark import benchmark

    spec, space, method, cell = tiny
    space = dict(space, method=method)
    candidates = [{"gama": 1.0, "N": 1}, {"gama": 2.0, "N": 2}]
    spec = dict(spec, mode="grid", candidates=candidates, max_trials=2, fidelities=[4])
    out = tmp_path / "cost"
    a = benchmark(spec, space, cell, out)
    rows = [json.loads(r) for r in (out / "batches.jsonl").read_text().splitlines()]
    assert len(rows) == 8 and len({r["pid"] for r in rows}) >= 2
    assert a["selection"] is False and a["full_fidelity_trials"] == 2
    for trial, params in enumerate(candidates):
        actual = np.concatenate(
            [np.load(out / f"trial-{trial:02d}-batch-{i:04d}.npz")["err2_pos"] for i in range(4)]
        )
        np.testing.assert_array_equal(actual, evaluate(method, params, cell, list(range(4))))
    before = (out / "batches.jsonl").read_bytes()
    b = benchmark(spec, space, cell, out)
    assert b["rows"] == a["rows"] and (out / "batches.jsonl").read_bytes() == before
    with pytest.raises(ValueError, match="changed"):
        benchmark(dict(spec, batch=2), space, cell, out)
    with pytest.raises(ValueError, match="single-fidelity"):
        benchmark(dict(spec, fidelities=[2, 4]), space, cell, out)


def test_independent_tune_pool_uses_native_layout(tiny):
    from policykf_bench.tune.evaluators import _batch

    _, _, method, native = tiny
    tuning = dict(native, kind="tune", format="native")
    for ids in ([0, 1, 2], [3, 1]):
        a, b = _batch(native, ids), _batch(tuning, ids)
        for key in ("z", "x0", "truth"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(
            evaluate(method, {"gama": 1.0, "N": 1}, native, ids),
            evaluate(method, {"gama": 1.0, "N": 1}, tuning, ids),
        )


def test_cost_benchmark_restart_references_verified_batches(tiny, tmp_path):
    from policykf_bench.tune.benchmark import benchmark

    spec, space, method, cell = tiny
    spec = dict(
        spec,
        workers=3,
        mode="grid",
        fidelities=[4],
        max_trials=2,
        candidates=[{"gama": 1.0, "N": 1}, {"gama": 2.0, "N": 2}],
    )
    space = dict(space, method=method)
    old, new = tmp_path / "before", tmp_path / "after"
    first = benchmark(spec, space, cell, old)
    # Simulate interruption of the 2nd candidate: only first two committed batches remain; 1st candidate's original wall clock is preserved.
    journal = old / "batches.jsonl"
    journal.write_bytes(b"".join(journal.read_bytes().splitlines(keepends=True)[:6]))
    (old / "trial-01-timing.json").unlink()
    before = {p.name: file_sha256(p) for p in old.iterdir() if p.is_file()}
    identity = first["identity"]
    with pytest.raises(ValueError, match="identity mismatch"):
        benchmark(spec, space, cell, new, workers=2, reuse_from=old, reuse_identity="wrong")
    with pytest.raises(ValueError, match="scientific config changed"):
        benchmark(
            dict(spec, batch=2),
            space,
            cell,
            new,
            workers=2,
            reuse_from=old,
            reuse_identity=identity,
        )
    result = benchmark(spec, space, cell, new, workers=2, reuse_from=old, reuse_identity=identity)
    assert result["rows"][0] == first["rows"][0]
    assert result["rows"][1]["workers"] == 2
    assert result["rows"][1]["resumed_batches"] == 2
    assert len((new / "batches.jsonl").read_text().splitlines()) == 2
    assert {p.name: file_sha256(p) for p in old.iterdir() if p.is_file()} == before
    assert (
        benchmark(spec, space, cell, new, workers=2, reuse_from=old, reuse_identity=identity)[
            "rows"
        ]
        == result["rows"]
    )
    with (old / "trial-00-batch-0000.npz").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="identity mismatch"):
        benchmark(spec, space, cell, new, workers=2, reuse_from=old, reuse_identity=identity)


def test_modelbased_contract_actual_updates_initial_covariance_and_failure(tiny, monkeypatch):
    from policykf_bench.tune import modelbased
    from policykf_bench.tune.evaluators import _batch

    _, _, _, cell = tiny
    batch = _batch(cell, [0, 1])
    batch["P0_filter"] = np.stack([np.eye(4), 7 * np.eye(4)])
    seen = []

    class Kernel:
        def mb_run(self, code, value, tol, cap, packed, z, T, x, p, iterations, failed):
            seen.append((code, value, tol, cap, packed.copy()))
            if code == 3:
                failed[0] = 1
                return 1
            x[:] = 0
            p[:] = np.eye(4)
            iterations[:] = value
            return 0

    monkeypatch.setattr(modelbased, "_library", lambda *args: Kernel())
    method = dict(name="NUV-OIKF", library="fake", library_sha256="fake")
    assert not modelbased.errors(method, {"I": 9}, batch).any()
    assert all(s[:4] == (1, 9, 1e-6, 1000) for s in seen)
    np.testing.assert_array_equal(seen[0][4][44:60].reshape(4, 4), np.eye(4))
    np.testing.assert_array_equal(seen[1][4][44:60].reshape(4, 4), 7 * np.eye(4))
    assert np.isinf(modelbased.errors(dict(method, name="MCKF"), {"sigma": 0.02}, batch)).all()
    for params in [{"I": 0}, {"I": 1.5}]:
        with pytest.raises(ValueError, match="iteration count"):
            modelbased.errors(method, params, batch)


def test_full_speed_uses_python_baseline_for_modelbased(tiny):
    _, _, _, cell = tiny
    spaces = yaml.safe_load((CONFIGS / "experiments/tuning/full-speed.yaml").read_text())
    assert spaces
    for key, spec in spaces.items():
        assert spec["method"]["adapter"] == "python_baseline", key
        assert "library" not in spec["method"], key
    e_am = evaluate(spaces["NUV-OIKF@B1"]["method"], {"I": 9}, cell, [0, 1])
    e_mc = evaluate(spaces["MCKF@B1"]["method"], {"sigma": 20.0}, cell, [0, 1])
    assert e_am.shape == e_mc.shape == (2, 5)
    assert np.isfinite(e_am).all() and np.isfinite(e_mc).all()


def test_bootstrap_independent_pools_do_not_pair_ids():
    from policykf_bench.stats import independent_bootstrap

    a = np.arange(1.0, 9.0).reshape(4, 2)
    left, right = independent_bootstrap([a], [a], seed_parts=(17,))
    assert left.shape == right.shape == (10000, 1)
    assert np.any(
        left != right
    )  # Two independent pools with identical arrays must not degenerate to zero difference.
    np.testing.assert_array_equal(left, paired_bootstrap([a], 0, seed_parts=(17, 0)))
    np.testing.assert_array_equal(right, paired_bootstrap([a], 0, seed_parts=(17, 1)))


def test_stopping_and_default(tiny):
    _, space, _, _ = tiny
    assert warm_starts(space)[0] == {"gama": 1.0, "N": 1}
    space["warm_start"] = [{"gama": 2.0, "N": 2}]
    assert len(warm_starts(space)) == 2
    assert not stopped([1.0] * 50)
    assert stopped([1.0] * 51)
    assert not stopped([1.0] + [0.99] * 50)
    space["constraints"] = [{"left": "gama", "op": ">=", "right": 1}]
    assert valid({"gama": 1.0, "N": 1}, space)
    assert not valid({"gama": 0.5, "N": 1}, space)


def test_tie_break_and_mse(tiny):
    _, space, _, _ = tiny
    # Two candidates differ per trajectory with equal mean: diff CI crosses zero, so distance-to-default decides final selection.
    a = np.array([[1.0, 2.0], [2.0, 1.0], [1.0, 2.0], [2.0, 1.0]])
    b = a[::-1]
    rows = [
        dict(trial=0, value=1.0, params={"gama": 2.0, "N": 1}),
        dict(trial=1, value=1.0, params={"gama": 1.0, "N": 1}),
    ]
    chosen, table = select(rows, [a, b], space, seed=17)
    assert chosen["trial"] == 1 and all(r["tied"] for r in table)
    constant = np.full((4, 2), 4.0)
    np.testing.assert_array_equal(
        paired_bootstrap([constant], 0, seed_parts=[17], statistic="mse"), np.full((10000, 1), 4.0)
    )
    np.testing.assert_array_equal(
        paired_bootstrap([constant], 0, seed_parts=[17]), np.full((10000, 1), 2.0)
    )
    with pytest.raises(ValueError, match="No finite full-fidelity"):
        select([dict(rows[0], value=np.inf)], [a], space, seed=17)


def test_determinism_resume_and_spawn(tiny, tmp_path, monkeypatch):
    import policykf_bench.tune as tune

    spec, space, method, cell = tiny
    direct = tmp_path / "direct"
    interrupted = tmp_path / "interrupted"
    a = run(spec, space, method, cell, cell, direct)
    original = tune.parallel_errors
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt("injected after one durable rung")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(tune, "parallel_errors", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(spec, space, method, cell, cell, interrupted)
    assert len((interrupted / "trials.jsonl").read_text().splitlines()) == 1
    # Simulate a torn trailing line before fsync; recovery discards only the trailing fragment without a newline.
    with (interrupted / "trials.jsonl").open("a") as stream:
        stream.write('{"partial":')
    b = run(spec, space, method, cell, cell, interrupted)
    assert a["chosen"] == b["chosen"]
    rows = []
    for root in (direct, interrupted):
        rows.append([json.loads(r) for r in (root / "trials.jsonl").read_text().splitlines()])
    assert [(r["params"], r["n"], r["value"]) for r in rows[0]] == [
        (r["params"], r["n"], r["value"]) for r in rows[1]
    ]
    pids = {pid for r in rows[0] for pid in r["pids"]}
    assert len(pids) >= 2 and os.getpid() not in pids
    for root in (direct, interrupted):
        for row in rows[0]:
            other = np.load(root / f"trial-{row['trial']:04d}-{row['n']}.npz")["err2_pos"]
            expected = np.load(direct / f"trial-{row['trial']:04d}-{row['n']}.npz")["err2_pos"]
            np.testing.assert_array_equal(other, expected)
    with pytest.raises(ValueError, match="changed"):
        run(dict(spec, seed=18), space, method, cell, cell, interrupted)


def test_dry_run_and_validation(tmp_path, capsys):
    P.pool_record("B1")
    config = yaml.safe_load((CONFIGS / "experiments/tuning/smoke-huber-b1.yaml").read_text())
    config["output_root"] = str(tmp_path / "uncreated")
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(config))
    assert main(["--exp", str(path), "--dry-run"]) == 0
    assert not Path(config["output_root"]).exists()
    assert json.loads(capsys.readouterr().out)["writes"] is False
    config["methods"] = ["PolicyKF-c"]
    path.write_text(yaml.safe_dump(config))
    assert main(["--exp", str(path), "--dry-run"]) == 0
    assert (
        json.loads(capsys.readouterr().out)["methods"]["PolicyKF-c"]["method"]["name"] == "PolicyKF"
    )
    config["tune"]["fidelities"] = [256, 64]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="strictly increasing"):
        plan(path)


def test_missing_input_and_forbidden_fail(tiny):
    _, space, method, cell = tiny
    cell = copy.deepcopy(cell)
    cell["records"][0]["path"] += ".missing"
    with pytest.raises(FileNotFoundError):
        evaluate(method, warm_starts(space)[0], cell, [0])
    cell["records"][0]["path"] = "/unavailable/confirm/data.npz"
    with pytest.raises(PermissionError):
        evaluate(method, warm_starts(space)[0], cell, [0])


def test_real_policykf_arm(tmp_path, monkeypatch):
    from policykf_bench.metrics import fixed_errors
    from policykf_bench.model_adapter import load_checkpoint
    from policykf_bench.model_adapter import run as infer
    from policykf_bench.pools import get_model
    from policykf_bench.tune.evaluators import _batch, pool_cell

    space = yaml.safe_load((CONFIGS / "experiments/tuning/spaces.yaml").read_text())["PolicyKF-c"]
    P.checkpoint(space["method"]["model"])
    P.pool_files("B1", n=2)
    cell = pool_cell({"registry": "B1"})
    net = load_checkpoint(get_model(space["method"]["model"]))
    reference = infer(net, _batch(cell, [0, 1]), "c100_fb")
    actual = evaluate(space["method"], {"c": 100}, cell, [0, 1])
    expected = fixed_errors(reference["err2_pos"], reference["finite"])
    assert actual.tobytes() == expected.tobytes()
    changed = evaluate(space["method"], {"c": 0.1}, cell, [0, 1])
    assert changed.shape == actual.shape and not np.array_equal(changed, actual)
    cell = dict(cell, n=2, records=cell["records"][:2])
    spec = dict(seed=17, bootstrap_seed=43, max_trials=1, fidelities=[2], workers=2, batch=1)
    out = tmp_path / "policykf-tune"
    run(spec, space, space["method"], cell, cell, out)
    provenance = json.loads((out / "provenance.json").read_text())
    model = get_model(space["method"]["model"])
    assert provenance["method"]["checkpoint"]["sha256"] == model["sha256"]
    monkeypatch.setattr("policykf_bench.tune.get_model", lambda _: dict(model, sha256="1" * 64))
    with pytest.raises(ValueError, match="changed"):
        run(spec, space, space["method"], cell, cell, out)
