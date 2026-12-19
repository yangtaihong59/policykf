"""Information isolation: reference reads only whitelisted fields; mutating truth, per-step noise, or contamination labels does not alter output."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from policykf_bench.baselines.bayes_ref import api, inputs
from policykf_bench.baselines.bayes_ref.homes import HOMES, _q0

F = np.block([[np.eye(2), np.eye(2)], [np.zeros((2, 2)), np.eye(2)]])
H = np.hstack([np.eye(2), np.zeros((2, 2))])
METHODS = [
    dict(kind="kf_nominal"),
    dict(kind="kf_mixcov"),
    dict(kind="gsf_rgen", M=64),
    dict(kind="rbpf_rgen", N=128),
    dict(kind="gsf_rprior", M=64, Kk=3),
    dict(kind="rbpf_rprior", N=128, Kk=3),
    dict(kind="gpb_rgen", L=3),
    dict(kind="gpb_rprior", L=2, Kp=3, Kk=3),
]


def _old_layout(path, T, rng, poison=False):
    """Legacy five-home layout (YH10 nominal parameters); when poison=True, replace all forbidden fields with arbitrary values."""
    spec = HOMES["YH10"]
    Q0, R0 = _q0(spec["q"]), spec["r"] * np.eye(2)
    base = np.random.default_rng(0)
    z = base.normal(0, 30, (1, T, 2)).cumsum(1)
    d = dict(
        F=F,
        H=H,
        Q0=Q0,
        R0=R0,
        P0=np.diag(spec["P0"]).astype(float),
        x0_hat=base.normal(0, 10, (1, 4)),
        z=z,
        t0=np.zeros((1, 1)),
        time=np.arange(1, T + 1)[None].astype(float),
    )
    g = rng if poison else np.random.default_rng(1)
    d.update(
        x_true=g.normal(size=(1, T, 4)),
        x0=g.normal(size=(1, 4)),
        w=g.normal(size=(1, T, 4)),
        v=g.normal(size=(1, T, 2)),
        Q=g.normal(size=(1, T, 4, 4)),
        R=g.normal(size=(1, T, 2, 2)),
        q_scale=g.normal(size=(1, T, 4)),
        r_scale=g.normal(size=(1, T, 2)),
        q_event=g.random((1, T, 4)) < 0.5,
        r_event=g.random((1, T, 2)) < 0.5,
    )
    np.savez(path, **d)


def test_filter_input_has_only_allowed_fields():
    names = {f.name for f in dataclasses.fields(inputs.FilterInput)}
    # source_resolved records resource location only, not numerical input available to the filter.
    assert names - {"source", "source_resolved"} == set(inputs.ALLOWED_FIELDS)
    assert not set(inputs.FORBIDDEN_FIELDS) & names


def test_forbidden_fields_do_not_change_reference(tmp_path):
    T = 40
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    _old_layout(a, T, np.random.default_rng(10))
    _old_layout(b, T, np.random.default_rng(99), poison=True)
    ia, ib = inputs.load_filter_input(a), inputs.load_filter_input(b)
    assert not np.array_equal(inputs.load_truth(a), inputs.load_truth(b))
    for cfg in METHODS:
        xa, Pa, _ = api.run("YH10", ia, cfg, seed=5)
        xb, Pb, _ = api.run("YH10", ib, cfg, seed=5)
        assert np.array_equal(xa, xb) and np.array_equal(Pa, Pb), cfg


def test_new_layout_forbidden_fields_and_missing_allowed(tmp_path):
    spec = HOMES["YH09"]
    T = 30
    rng = np.random.default_rng(3)
    common = dict(
        F=F,
        H=H,
        Q0=_q0(spec["q"]),
        R0=spec["r"] * np.eye(2),
        P0=np.diag(spec["P0"]).astype(float),
        x0_hat=rng.normal(0, 50, (4, 1)),
        z=rng.normal(0, 50, (2, T)).cumsum(1),
    )
    outs = []
    for s in (1, 2):
        g = np.random.default_rng(s)
        p = tmp_path / f"n{s}.npz"
        np.savez(
            p,
            **common,
            truth=g.normal(size=(4, T + 1)),
            x0=g.normal(size=(4, 1)),
            rng_randn_before=g.integers(0, 9, (625, 1)).astype(np.uint32),
        )
        outs.append(api.run("YH09", inputs.load_filter_input(p), dict(kind="gsf_rgen", M=32))[0])
        assert inputs.load_truth(p).shape == (T, 4)
    assert np.array_equal(outs[0], outs[1])
    bad = tmp_path / "bad.npz"
    np.savez(bad, **{k: v for k, v in common.items() if k != "x0_hat"}, x0=np.zeros((4, 1)))
    with pytest.raises(KeyError):
        inputs.load_filter_input(bad)


def test_evalset_loader_ignores_noise_labels(tmp_path):
    """Historical evalset: mutating noise_*, x_true, model_x0, and spec_json does not affect GENERIC reference output."""
    T, n = 30, 3
    base = np.random.default_rng(0)
    common = dict(
        model_F=F,
        model_H=H,
        model_Q0=_q0(0.5),
        model_R0=100 * np.eye(2),
        model_P0=np.diag([1e4, 1e4, 100, 100]),
        x0_hat=base.normal(0, 50, (n, 4)),
        z=base.normal(0, 50, (n, T, 2)).cumsum(1),
    )
    outs = []
    for s in (1, 2):
        g = np.random.default_rng(s)
        p = tmp_path / f"e{s}.npz"
        np.savez(
            p,
            **common,
            x_true=g.normal(size=(n, T, 4)),
            noise_w=g.normal(size=(n, T, 4)),
            noise_meas_contam=g.random((n, T, 2)) < 0.5,
            model_x0=g.normal(size=4),
            spec_json=np.array(str(s)),
        )
        ins = inputs.load_evalset_inputs(p, n)
        outs.append(
            [api.run("GENERIC", i, dict(kind="gpb_rprior", L=1, Kp=3, Kk=3))[0] for i in ins]
        )
        assert inputs.load_evalset_truth(p, n).shape == (n, T, 4)
    for a, b in zip(*outs, strict=True):
        assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        api.run("GENERIC", ins[0], dict(kind="gpb_rgen", L=1))
