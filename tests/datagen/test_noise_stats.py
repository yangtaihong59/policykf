"""Noise family statistical contract: empirical contamination rate, component variance, bias, autocorrelation, and labels."""

from __future__ import annotations

import numpy as np
import pytest

from policykf.datagen.model import trackset
from policykf.datagen.noise import (
    FAMILY_IDS,
    HELDOUT_FAMILIES,
    TRAIN_FAMILIES,
    NoiseSpec,
    noisegen,
    noiseset,
    paper_specs,
)

M = trackset()
R = 100.0
B, T = 20000, 200


def gen(spec: NoiseSpec, seed: int = 1, b: int = B, t: int = T):
    return noisegen(spec, M, t, b, np.random.default_rng(seed))


def rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b)


# ---------------------------------------------------------------- F1 / F2 / F3


def test_f1_meas_mixture():
    p, kappa = 0.10, 500.0
    nr = gen(NoiseSpec("F1", {"p": p, "kappa": kappa}))
    c = nr.meas_contam
    assert np.array_equal(c[..., 0], c[..., 1])  # Joint contamination: both channels drawn together
    assert rel(c.mean(), p) < 0.10
    assert rel(nr.v[~c].var(), R) < 0.05
    assert rel(nr.v[c].var(), kappa * R) < 0.15
    assert np.all(nr.r_scale[c] == kappa) and np.all(nr.r_scale[~c] == 1.0)
    assert not nr.proc_contam.any() and np.all(nr.q_scale == 1.0)


def test_f2_proc_mixture():
    p, kappa = 0.08, 300.0
    nr = gen(NoiseSpec("F2", {"p": p, "kappa": kappa}))
    c = nr.proc_contam
    assert rel(c.mean(), p) < 0.10
    qd = np.diag(M.Q0)
    for i in range(M.nx):
        assert rel(nr.w[..., i][~c].var(), qd[i]) < 0.05
        assert rel(nr.w[..., i][c].var(), kappa * qd[i]) < 0.15
    assert np.all(nr.q_scale[c] == kappa) and np.all(nr.q_scale[~c] == 1.0)
    assert not nr.meas_contam.any() and rel(nr.v.var(), R) < 0.05


def test_f3_per_channel():
    p, kappa = (0.03, 0.15), (1500.0, 80.0)
    nr = gen(NoiseSpec("F3", {"p": p, "kappa": kappa}))
    c = nr.meas_contam
    assert (
        abs(np.corrcoef(c[..., 0].ravel(), c[..., 1].ravel())[0, 1]) < 0.01
    )  # Independent channels
    for i in range(M.nz):
        vi, ci = nr.v[..., i], c[..., i]
        assert rel(ci.mean(), p[i]) < 0.10
        assert rel(vi[~ci].var(), R) < 0.05
        assert rel(vi[ci].var(), kappa[i] * R) < 0.15


# ---------------------------------------------------------------- F4


def test_f4_segments():
    proc = {"starts": (0, 50, 120), "p": (0.0, 0.2, 0.05), "kappa": (100.0, 400.0, 900.0)}
    meas = {
        "starts": (0, 30, 100, 160),
        "p": (0.25, 0.0, 0.1, 0.0),
        "kappa": (60.0, 1.0, 700.0, 1.0),
    }
    nr = gen(NoiseSpec("F4", {"proc": proc, "meas": meas}))
    for side, lab, sc in (
        ("proc", nr.proc_contam, nr.q_scale[..., 0]),
        ("meas", nr.meas_contam[..., 0], nr.r_scale[..., 0]),
    ):
        s = {"proc": proc, "meas": meas}[side]
        edges = list(s["starts"]) + [T]
        for j in range(len(s["p"])):
            seg = slice(edges[j], edges[j + 1])
            rate = lab[:, seg].mean()
            if s["p"][j] == 0.0:
                assert rate == 0.0
            else:
                assert rel(rate, s["p"][j]) < 0.10
                assert np.all(sc[:, seg][lab[:, seg]] == s["kappa"][j])


# ---------------------------------------------------------------- F5


F5_STEP = {
    "mode": "step",
    "ramp_len": 1,
    "switch": (60, 130),
    "levels": ((0.0, 0.0), (-40.0, 8.0), (25.0, 50.0)),
}
F5_RAMP = {
    "mode": "ramp",
    "ramp_len": 20,
    "switch": (50, 120),
    "levels": ((0.0, 0.0), (45.0, -10.0), (-30.0, 35.0)),
}


@pytest.mark.parametrize("params", [F5_STEP, F5_RAMP])
def test_f5_bias_mean(params):
    nr = gen(NoiseSpec("F5", params), b=5000)
    L, sw = params["ramp_len"], params["switch"]
    const = [(0, sw[0]), (sw[0] + L, sw[1]), (sw[1] + L, T)]
    for (a, b), lev in zip(const, params["levels"], strict=True):
        assert np.all(nr.bias_true[:, a:b] == np.asarray(lev))
        for i in range(M.nz):
            x = nr.v[:, a:b, i] - nr.bias_true[:, a:b, i]
            n = x.size
            assert abs(x.mean()) < 3 * np.sqrt(R) / np.sqrt(n)
            assert abs(nr.v[:, a:b, i].mean() - lev[i]) < 3 * np.sqrt(R) / np.sqrt(n)
    assert not nr.meas_contam.any() and not nr.proc_contam.any()


def test_f5_ramp_monotone():
    nr = gen(NoiseSpec("F5", F5_RAMP), b=4)
    b = nr.bias_true[0]
    L = F5_RAMP["ramp_len"]
    for j, s in enumerate(F5_RAMP["switch"]):
        seg = b[s - 1 : s + L]
        d = np.diff(seg, axis=0)
        sign = np.sign(np.asarray(F5_RAMP["levels"][j + 1]) - np.asarray(F5_RAMP["levels"][j]))
        assert np.all(d * sign >= 0) and np.all(np.abs(d) > 0)
        assert np.allclose(seg[0], F5_RAMP["levels"][j])
        assert np.allclose(seg[-1], F5_RAMP["levels"][j + 1])
    assert np.all(nr.bias_true == nr.bias_true[:1])  # Bias is deterministic for the same spec


# ---------------------------------------------------------------- F6 / H2


def lag1(v: np.ndarray, start: int = 20) -> float:
    x = v[:, start:]
    return float(
        np.sum(x[:, 1:] * x[:, :-1]) / np.sqrt(np.sum(x[:, 1:] ** 2) * np.sum(x[:, :-1] ** 2))
    )


@pytest.mark.parametrize("family,a", [("F6", 0.6), ("F6", 0.25), ("H2", 0.9)])
def test_colored_autocorr(family, a):
    nr = gen(NoiseSpec(family, {"a": a, "p": 0.05, "kappa": 100.0}))
    for i in range(M.nz):
        assert abs(lag1(nr.v[..., i]) - a) < 0.05
    assert np.all(nr.ar_coef == a)
    # r_scale/meas_contam describe driving noise e_k: e_k = v_k − a·v_{k−1}
    e = nr.v.copy()
    e[:, 1:] -= a * nr.v[:, :-1]
    c = nr.meas_contam
    assert rel(e[~c].var(), R) < 0.05
    assert rel(e[c].var(), 100.0 * R) < 0.15


# ---------------------------------------------------------------- F7


def test_f7_cosine_exact():
    p = {"cq0": 3.2, "cq1": 1.1, "cr0": 0.4, "cr1": 0.15}
    nr = gen(NoiseSpec("F7", p), b=8)
    k = np.arange(T)
    cq = p["cq0"] + p["cq1"] * np.cos(np.pi * (k + 1) / T)
    cr = p["cr0"] + p["cr1"] * np.cos(np.pi * (k + 1) / T)
    assert np.array_equal(nr.q_scale, np.broadcast_to(cq[None, :, None], nr.q_scale.shape))
    assert np.array_equal(nr.r_scale, np.broadcast_to(cr[None, :, None], nr.r_scale.shape))
    assert not nr.meas_contam.any() and not nr.proc_contam.any()


def test_f7_variance_follows_scale():
    p = {"cq0": 5.0, "cq1": 2.0, "cr0": 0.5, "cr1": 0.25}
    nr = gen(NoiseSpec("F7", p))
    for a, b in ((0, 20), (180, 200)):
        assert rel(nr.v[:, a:b].var(), (nr.r_scale[:, a:b].mean()) * R) < 0.05
        assert rel(nr.w[:, a:b, 2].var(), nr.q_scale[:, a:b, 2].mean() * M.Q0[2, 2]) < 0.05


# ---------------------------------------------------------------- F8


def test_f8_skew():
    delta = (25.0, -12.0)
    nr = gen(NoiseSpec("F8", {"p": 0.15, "delta": delta, "nu": 5.0}))
    c = nr.meas_contam
    assert np.array_equal(c[..., 0], c[..., 1])
    assert rel(c.mean(), 0.15) < 0.10
    for i in range(M.nz):
        vs = nr.v[..., i][c[..., i]]
        sem = vs.std() / np.sqrt(vs.size)
        assert np.sign(vs.mean()) == np.sign(delta[i])
        assert abs(vs.mean()) > 10 * sem
        assert rel(nr.v[..., i][~c[..., i]].var(), R) < 0.05
    # Skewed steps: r_scale = 1/λ, λ ~ Gamma(ν/2, 2/ν), so E[λ] = 1
    lam = 1.0 / nr.r_scale[c]
    assert rel(lam.mean(), 1.0) < 0.02
    assert np.all(nr.r_scale[~c] == 1.0) and not nr.bias_true.any()


# ---------------------------------------------------------------- F9


def test_f9_clean():
    nr = gen(NoiseSpec("F9", {}))
    assert not nr.meas_contam.any() and not nr.proc_contam.any()
    assert np.all(nr.q_scale == 1.0) and np.all(nr.r_scale == 1.0) and not nr.bias_true.any()
    assert rel(nr.v.var(), R) < 0.05
    Qhat = np.einsum("bti,btj->ij", nr.w, nr.w) / (B * T)
    assert np.all(np.abs(Qhat - M.Q0) < 0.03 * np.max(np.abs(M.Q0)))
    for i in range(M.nx):
        assert rel(Qhat[i, i], M.Q0[i, i]) < 0.05
    Rhat = np.einsum("bti,btj->ij", nr.v, nr.v) / (B * T)
    assert abs(Rhat[0, 1]) < 0.02 * R


# ---------------------------------------------------------------- F10


def test_f10_combos():
    base = {"proc": {"p": 0.1, "kappa": 200.0}, "meas": {"p": 0.1, "kappa": 300.0}}
    extras = {
        "F5": dict(F5_STEP),
        "F6": {"a": 0.5},
        "F7": {"cq0": 2.0, "cq1": 1.0, "cr0": 3.0, "cr1": 0.5},
    }
    for combo, extra in extras.items():
        nr = gen(NoiseSpec("F10", {**base, "combo": combo, "extra": extra}), b=2000)
        assert nr.meas_contam.any() and nr.proc_contam.any()
        assert rel(nr.meas_contam.mean(), 0.1) < 0.10
        assert rel(nr.proc_contam.mean(), 0.1) < 0.10
        if combo == "F5":
            assert (
                np.abs(nr.bias_true[:, -1]).min() > 0
            )  # Final segment has nonzero bias; initial segment is zero
        else:
            assert not nr.bias_true.any()
        if combo == "F6":
            assert np.all(nr.ar_coef == 0.5) and abs(lag1(nr.v[..., 0]) - 0.5) < 0.05
        else:
            assert np.all(nr.ar_coef == 0.0)
        if combo == "F7":
            clean = ~nr.proc_contam
            assert np.unique(nr.q_scale[..., 0][clean]).size > 100  # Slow cosine drift
            k = np.arange(T)
            cq = 2.0 + 1.0 * np.cos(np.pi * (k + 1) / T)
            exp = np.where(nr.proc_contam, 200.0, 1.0) * cq[None, :]
            assert np.array_equal(nr.q_scale[..., 0], exp)


# ---------------------------------------------------------------- H1 / H3


def test_h1_extrapolated_mixture():
    nr = gen(NoiseSpec("H1", {"side": "proc", "p": 0.25, "kappa": 4000.0}))
    assert rel(nr.proc_contam.mean(), 0.25) < 0.10 and not nr.meas_contam.any()
    assert rel(nr.w[..., 3][nr.proc_contam].var(), 4000.0 * M.Q0[3, 3]) < 0.15


def test_h3_triangle():
    amp, phase, period = (30.0, -12.0), (20.0, 60.0), 80
    nr = gen(NoiseSpec("H3", {"period": period, "amp": amp, "phase": phase}), b=4)
    b = nr.bias_true[0]
    assert np.allclose(b[0], 0.0)  # Initial bias is zero
    assert np.allclose(b[period // 4, 0], -amp[0]) and np.allclose(b[3 * period // 4, 0], amp[0])
    assert np.allclose(b[:-period], b[period:])  # Periodic
    for i in range(M.nz):
        assert np.max(np.abs(b[:, i])) <= abs(amp[i]) + 1e-12
        assert np.max(np.abs(np.diff(b[:, i]))) <= 4 * abs(amp[i]) / period + 1e-12


# ---------------------------------------------------------------- Parameter sampling ranges


def test_noiseset_ranges():
    rng = np.random.default_rng(7)
    sig = np.sqrt(R)
    for _ in range(300):
        p = noiseset("F1", rng, M, T).params
        assert 0.01 <= p["p"] <= 0.20 and 50 <= p["kappa"] <= 2000
        p = noiseset("F4", rng, M, T).params
        for side in ("proc", "meas"):
            s = p[side]
            assert len(s["starts"]) in (3, 4) and s["starts"][0] == 0
            assert np.all(np.diff(list(s["starts"]) + [T]) >= T // 10)
            assert all(0 <= x <= 0.3 for x in s["p"]) and all(50 <= x <= 1000 for x in s["kappa"])
        p = noiseset("F5", rng, M, T).params
        assert 1 <= len(p["switch"]) <= 3 and len(p["levels"]) == len(p["switch"]) + 1
        assert p["levels"][0] == (0.0,) * M.nz
        p3 = noiseset("H3", rng, M, T).params
        assert all(ph in (p3["period"] * 0.25, p3["period"] * 0.75) for ph in p3["phase"])
        assert all(0.5 * sig <= abs(x) <= 5 * sig for lv in p["levels"][1:] for x in lv)
        assert p["switch"][-1] + p["ramp_len"] <= T
        p = noiseset("F6", rng, M, T).params
        assert 0.2 <= p["a"] <= 0.8
        p = noiseset("F7", rng, M, T).params
        assert 0.1 <= p["cq0"] <= 10 and 0 <= p["cq1"] <= 0.5 * p["cq0"]
        p = noiseset("F8", rng, M, T).params
        assert 0.05 <= p["p"] <= 0.2 and 3 <= p["nu"] <= 10
        assert all(abs(d) <= 3 * sig for d in p["delta"])
        p = noiseset("H1", rng, M, T).params
        assert 0.2 <= p["p"] <= 0.3 and 2000 <= p["kappa"] <= 5000
        p = noiseset("H2", rng, M, T).params
        assert 0.8 <= p["a"] <= 0.95
        p = noiseset("H3", rng, M, T).params
        assert 40 <= p["period"] <= 200
    combos = {noiseset("F10", rng, M, T).params["combo"] for _ in range(60)}
    assert combos == {"F5", "F6", "F7"}


# ---------------------------------------------------------------- Cross-family general contracts


ALL = TRAIN_FAMILIES + HELDOUT_FAMILIES


@pytest.mark.parametrize("family", ALL)
def test_shapes_dtypes_reproducible(family):
    t, b = 150, 64
    specs = [noiseset(family, np.random.default_rng(3), M, t)] * b
    a1 = noisegen(specs, M, t, b, np.random.default_rng(11))
    a2 = noisegen(specs, M, t, b, np.random.default_rng(11))
    a3 = noisegen(specs, M, t, b, np.random.default_rng(12))
    shapes = {
        "w": (b, t, 4),
        "v": (b, t, 2),
        "meas_contam": (b, t, 2),
        "proc_contam": (b, t),
        "q_scale": (b, t, 4),
        "r_scale": (b, t, 2),
        "bias_true": (b, t, 2),
        "family_id": (b,),
        "ar_coef": (b,),
        "r_corr": (b,),
    }
    for name, shp in shapes.items():
        x = getattr(a1, name)
        assert x.shape == shp, name
        if name in ("meas_contam", "proc_contam"):
            assert x.dtype == np.bool_
        elif name == "family_id":
            assert x.dtype == np.int64 and np.all(x == FAMILY_IDS[family])
        else:
            assert x.dtype == np.float64 and np.all(np.isfinite(x))
        assert np.array_equal(x, getattr(a2, name)), name
    assert not np.array_equal(a1.v, a3.v) and not np.array_equal(a1.w, a3.w)
    assert np.all(a1.q_scale > 0) and np.all(a1.r_scale > 0)


def test_per_trajectory_specs():
    rng = np.random.default_rng(5)
    specs = [noiseset("F1", rng, M, T) for _ in range(400)]
    nr = noisegen(specs, M, T, 400, np.random.default_rng(6))
    p = np.array([s.params["p"] for s in specs])
    rate = nr.meas_contam[..., 0].mean(axis=1)
    assert np.corrcoef(p, rate)[0, 1] > 0.9
    with pytest.raises(ValueError):
        noisegen([specs[0], NoiseSpec("F9", {})], M, T, 2, rng)


# ---------------------------------------------------------------- Paper benchmarks


def test_paper_specs_generate():
    specs = paper_specs()
    assert len(specs) == 10
    for name, spec in specs.items():
        t = spec.params["T"]
        nr = noisegen(spec, M, t, 32, np.random.default_rng(2))
        assert np.all(nr.family_id == FAMILY_IDS[name]) and np.all(nr.family_id >= 20)
        assert nr.v.shape == (32, t, 2) and np.all(np.isfinite(nr.v))
        assert "model_note" in spec.params and "source" in spec.params


def test_paper_multi_requires_1000():
    spec = paper_specs(200)["P_MULTI"]
    with pytest.raises(ValueError):
        noisegen(spec, M, 200, 4, np.random.default_rng(0))
    with pytest.raises(ValueError):
        noisegen(paper_specs()["P_KL"], M, 200, 4, np.random.default_rng(0))


def test_paper_multi_stats():
    nr = noisegen(paper_specs()["P_MULTI"], M, 1000, 4000, np.random.default_rng(3))
    c, q = nr.meas_contam, nr.q_scale
    h = 500
    assert np.array_equal(c[:, :h, 0], c[:, :h, 1])  # Joint in first half
    assert rel(c[:, h:, 0].mean(), 0.03) < 0.10 and rel(c[:, h:, 1].mean(), 0.10) < 0.10
    assert np.all(nr.r_scale[:, h:, 1][c[:, h:, 1]] == 300.0)
    assert np.array_equal(q[:, h:, 0], q[:, h:, 2]) and np.array_equal(q[:, h:, 1], q[:, h:, 3])
    x_rate = (q[:, h:, 0] > 1).mean()
    y_rate = (q[:, h:, 1] > 1).mean()
    assert rel(x_rate, 0.03) < 0.10 and rel(y_rate, 0.10) < 0.10
    assert np.all(q[:, :h, 0] == q[:, :h, 1])


def test_paper_bias_and_inaccurate_qr():
    specs = paper_specs()
    nr = noisegen(specs["P_BIAS"], M, 1000, 8, np.random.default_rng(4))
    t = np.arange(1, 1001)
    exp = np.where((t < 1000 / 3) | (t > 2000 / 3), 10.0, 30.0)
    assert np.array_equal(nr.bias_true[0, :, 0], exp)
    nr = noisegen(specs["P_INACCQR"], M, 1000, 20000, np.random.default_rng(5))
    assert np.all(nr.r_corr == 0.5)
    seg = slice(0, 50)
    Rhat = np.einsum("bti,btj->ij", nr.v[:, seg], nr.v[:, seg]) / nr.v[:, seg, 0].size
    s = nr.r_scale[:, seg, 0].mean()
    assert rel(Rhat[0, 1], 0.5 * s * R) < 0.05 and rel(Rhat[0, 0], s * R) < 0.05
