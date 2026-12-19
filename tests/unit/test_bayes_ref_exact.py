"""Correctness of Gaussian-sum reference: p=0 degenerates to exact KF; short sequences match full-enumeration exact posterior; RBPF converges to the same posterior."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import integrate

from policykf_bench.baselines.bayes_ref import api, kernels, prior
from policykf_bench.baselines.bayes_ref.homes import HOMES, _q0, _stationary, _yh13
from policykf_bench.baselines.bayes_ref.inputs import FilterInput

F = np.block([[np.eye(2), np.eye(2)], [np.zeros((2, 2)), np.eye(2)]])
H = np.hstack([np.eye(2), np.zeros((2, 2))])


def kf_author(x, P, z, Q, R):
    """Line-by-line NumPy translation of the author's kf.m (independent implementation, bypassing numba kernels)."""
    xk1k = F @ x
    Pk1k = F @ P @ F.T + Q
    Pzz = H @ Pk1k @ H.T + R
    Pxz = Pk1k @ H.T
    K = Pxz @ np.linalg.inv(Pzz)
    return xk1k + K @ (z - H @ xk1k), Pk1k - K @ H @ Pk1k


def make_input(home: str, T: int, seed: int, heavy: bool = True) -> FilterInput:
    """Generate a small sample under nominal home-benchmark parameters (heavy-tailed measurements to exercise multiple components)."""
    spec = HOMES[home]
    rng = np.random.default_rng(seed)
    Q0, R0 = _q0(spec["q"]), spec["r"] * np.eye(2)
    P0 = np.diag(spec["P0"]).astype(float)
    x = np.array([0.0, 0.0, 10.0, 10.0])
    x0_hat = x + np.sqrt(np.diag(P0)) * rng.standard_normal(4)
    z = np.empty((T, 2))
    for k in range(T):
        sq = 30.0 if (heavy and rng.random() < 0.2) else 1.0
        sr = 30.0 if (heavy and rng.random() < 0.2) else 1.0
        x = F @ x + np.linalg.cholesky(sq * Q0) @ rng.standard_normal(4)
        z[k] = H @ x + np.sqrt(sr) * np.linalg.cholesky(R0) @ rng.standard_normal(2)
    return FilterInput(F=F, H=H, Q0=Q0, R0=R0, P0=P0, x0_hat=x0_hat, z=z, source="synthetic")


def run_tab(inp, tab, M):
    T = inp.z.shape[0]
    x, P, n = np.empty((T, 4)), np.empty((T, 4, 4)), np.zeros(T, dtype=np.int64)
    kernels.gsf_table(
        inp.z, inp.x0_hat, inp.P0, F, tab.Qb, tab.Rb, tab.hq, tab.hr, tab.hmu, tab.hlp, M, x, P, n
    )
    return x, P


def brute(inp, tab):
    """Full enumeration: run author KF on every component history and weight by prior * likelihood for exact per-step filtering mean and covariance."""
    T = inp.z.shape[0]
    Ks = [np.flatnonzero(np.isfinite(tab.hlp[k])) for k in range(T)]
    xs = np.zeros((T, 4))
    Ps = np.zeros((T, 4, 4))
    hist = []
    for seq in itertools.product(*Ks):
        x, P, lw = inp.x0_hat.copy(), inp.P0.copy(), 0.0
        row = []
        for k, j in enumerate(seq):
            Q, R = tab.Qb[tab.hq[k, j]], tab.Rb[tab.hr[k, j]]
            S = H @ (F @ P @ F.T + Q) @ H.T + R
            y = inp.z[k] - H @ F @ x - tab.hmu[k, j]
            lw += (
                tab.hlp[k, j]
                - 0.5 * y @ np.linalg.solve(S, y)
                - 0.5 * np.log(np.linalg.det(S))
                - np.log(2 * np.pi)
            )
            x, P = kf_author(x, P, inp.z[k] - tab.hmu[k, j], Q, R)
            row.append((lw, x, P))
        hist.append(row)
    for k in range(T):
        lw = np.array([h[k][0] for h in hist])
        w = np.exp(lw - lw.max())
        w /= w.sum()
        m = sum(wi * h[k][1] for wi, h in zip(w, hist, strict=True))
        C = sum(
            wi * (h[k][2] + np.outer(h[k][1] - m, h[k][1] - m))
            for wi, h in zip(w, hist, strict=True)
        )
        xs[k], Ps[k] = m, C
    return xs, Ps


def test_p0_reduces_to_author_kf():
    inp = make_input("YH10", 60, 1)
    x_ref, P_ref = [], []
    x, P = inp.x0_hat, inp.P0
    for k in range(60):
        x, P = kf_author(x, P, inp.z[k], inp.Q0, inp.R0)
        x_ref.append(x)
        P_ref.append(P)
    x_ref, P_ref = np.array(x_ref), np.array(P_ref)
    tab = _stationary(60, inp.Q0, inp.R0, 0.0, 1000.0, 0.0, 1000.0)
    for M in (1, 16, 256):
        x, P = run_tab(inp, tab, M)
        np.testing.assert_allclose(x, x_ref, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(P, P_ref, rtol=1e-10, atol=1e-9)
    xn, Pn, _ = api.run("YH10", inp, dict(kind="kf_nominal"))
    np.testing.assert_allclose(xn, x_ref, rtol=1e-10, atol=1e-9)
    Tn = 60
    xr, Pr = np.empty((Tn, 4)), np.empty((Tn, 4, 4))
    kernels.rbpf_table(
        inp.z,
        inp.x0_hat,
        inp.P0,
        F,
        tab.Qb,
        tab.Rb,
        tab.hq,
        tab.hr,
        tab.hmu,
        tab.hlp,
        64,
        3,
        0.5,
        xr,
        Pr,
    )
    np.testing.assert_allclose(xr, x_ref, rtol=1e-10, atol=1e-9)
    # Retaining only the "no contamination" class in R-prior must also degenerate to KF.
    knodes, klogw = prior.kappa_nodes(3)
    L = prior.ltab(Tn)
    only_clean = np.array([0.0, -np.inf, -np.inf, -np.inf])
    xp, Pp, n = np.empty((Tn, 4)), np.empty((Tn, 4, 4)), np.zeros(Tn, dtype=np.int64)
    kernels.gsf_prior(
        inp.z, inp.x0_hat, inp.P0, F, inp.Q0, inp.R0, knodes, klogw, L, only_clean, 32, xp, Pp, n
    )
    np.testing.assert_allclose(xp, x_ref, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(Pp, P_ref, rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize("home,T", [("YH10", 6), ("YH16", 7), ("YH21", 5)])
def test_gsf_matches_full_enumeration(home, T):
    inp = make_input(home, T, 7)
    tab = HOMES[home]["rgen"](T, inp.Q0, inp.R0)
    xb, Pb = brute(inp, tab)
    x, P = run_tab(inp, tab, 4**T)
    np.testing.assert_allclose(x, xb, rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(P, Pb, rtol=1e-7, atol=1e-6)


def test_gsf_matches_enumeration_yh13_stage2_16_components():
    inp = make_input("YH13", 4, 11)
    full = _yh13(1000, inp.Q0, inp.R0)
    sl = slice(500, 504)  # 16 components in phase 2 (t=501..504)
    tab = type(full)(full.Qb, full.Rb, full.hq[sl], full.hr[sl], full.hmu[sl], full.hlp[sl])
    np.testing.assert_allclose(np.exp(tab.hlp).sum(1), 1.0, rtol=1e-12)
    xb, Pb = brute(inp, tab)
    x, P = run_tab(inp, tab, 16**4)
    np.testing.assert_allclose(x, xb, rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(P, Pb, rtol=1e-7, atol=1e-6)


def _I_joint_quad(aq, bq, ar, br):
    lo, hi = prior.P_RANGE

    def integ(a, b):
        f = integrate.quad(lambda p: p**a * (1 - p) ** b, lo, hi, epsabs=0, epsrel=1e-12)[0]
        return f / (hi - lo)

    w = np.asarray(prior.CLASS_SHARE) / sum(prior.CLASS_SHARE)
    return (
        w[0] * (aq == 0) * (ar == 0)
        + w[1] * (aq == 0) * integ(ar, br)
        + w[2] * (ar == 0) * integ(aq, bq)
        + w[3] * integ(aq, bq) * integ(ar, br)
    )


def test_rprior_matches_independent_static_kappa_enumeration():
    """Independent enumeration with static kappa and numerically marginalized p matches the counting/lazy-label kernel."""
    T = 4
    inp = make_input("YH10", T, 5)
    knodes, klogw = prior.kappa_nodes(2)
    kw = np.exp(klogw)
    cache = {}
    rows = []
    for jq, jr in itertools.product(range(2), range(2)):
        for seq in itertools.product(range(4), repeat=T):
            x, P, ll = inp.x0_hat.copy(), inp.P0.copy(), 0.0
            aq = ar = 0
            row = []
            for k, s in enumerate(seq):
                iq, ir = s // 2, s % 2
                aq, ar = aq + iq, ar + ir
                Q = inp.Q0 * (knodes[jq] if iq else 1.0)
                R = inp.R0 * (knodes[jr] if ir else 1.0)
                S = H @ (F @ P @ F.T + Q) @ H.T + R
                y = inp.z[k] - H @ F @ x
                ll += -0.5 * y @ np.linalg.solve(S, y) - 0.5 * np.log(np.linalg.det(S))
                x, P = kf_author(x, P, inp.z[k], Q, R)
                key = (aq, k + 1 - aq, ar, k + 1 - ar)
                if key not in cache:
                    cache[key] = _I_joint_quad(*key)
                row.append((np.log(cache[key] * kw[jq] * kw[jr]) + ll, x, P))
            rows.append(row)
    xs = np.empty((T, 4))
    for k in range(T):
        lw = np.array([r[k][0] for r in rows])
        w = np.exp(lw - lw.max())
        w /= w.sum()
        xs[k] = sum(wi * r[k][1] for wi, r in zip(w, rows, strict=True))
    L = prior.ltab(T)
    x, P, n = np.empty((T, 4)), np.empty((T, 4, 4)), np.zeros(T, dtype=np.int64)
    kernels.gsf_prior(
        inp.z,
        inp.x0_hat,
        inp.P0,
        F,
        inp.Q0,
        inp.R0,
        knodes,
        klogw,
        L,
        prior.class_log_weights(),
        100000,
        x,
        P,
        n,
    )
    np.testing.assert_allclose(x, xs, rtol=1e-8, atol=1e-7)


def test_rbpf_converges_to_gsf():
    T = 30
    inp = make_input("YH10", T, 21)
    tab = HOMES["YH10"]["rgen"](T, inp.Q0, inp.R0)
    xg, Pg = run_tab(inp, tab, 4096)
    xr, Pr = np.empty((T, 4)), np.empty((T, 4, 4))
    kernels.rbpf_table(
        inp.z,
        inp.x0_hat,
        inp.P0,
        F,
        tab.Qb,
        tab.Rb,
        tab.hq,
        tab.hr,
        tab.hmu,
        tab.hlp,
        20000,
        9,
        0.5,
        xr,
        Pr,
    )
    sd = np.sqrt(np.einsum("tii->ti", Pg))
    # Monte Carlo error: max deviation ~0.1 sigma at N=2e4 (drops to 0.02 sigma at N=1e5; convergence with N verified manually).
    d = np.abs(xr - xg) / sd
    assert d.max() < 0.15 and d.mean() < 0.02
    knodes, klogw = prior.kappa_nodes(3)
    L = prior.ltab(T)
    cw = prior.class_log_weights()
    xp, Pp, n = np.empty((T, 4)), np.empty((T, 4, 4)), np.zeros(T, dtype=np.int64)
    kernels.gsf_prior(
        inp.z, inp.x0_hat, inp.P0, F, inp.Q0, inp.R0, knodes, klogw, L, cw, 8192, xp, Pp, n
    )
    xq, Pq = np.empty((T, 4)), np.empty((T, 4, 4))
    kernels.rbpf_prior(
        inp.z, inp.x0_hat, inp.P0, F, inp.Q0, inp.R0, knodes, klogw, L, cw, 20000, 4, 0.5, xq, Pq
    )
    sd = np.sqrt(np.einsum("tii->ti", Pp))
    d = np.abs(xq - xp) / sd
    assert d.max() < 0.15 and d.mean() < 0.02


def test_tables_are_normalized_and_follow_source_rules():
    for home in ("YH10", "YH22", "YH16", "YH21", "YH09"):
        spec = HOMES[home]
        tab = spec["rgen"](50, _q0(spec["q"]), spec["r"] * np.eye(2))
        np.testing.assert_allclose(np.exp(tab.hlp).sum(1), 1.0, rtol=1e-12)
    Q1, R1 = _q0(0.1), 10 * np.eye(2)
    tab = HOMES["YH12"]["rgen"](1000, Q1, R1)
    np.testing.assert_allclose(np.exp(tab.hlp).sum(1), 1.0, rtol=1e-12)
    # t=300 is (20,10), t=301 is (50,15), t=701 returns to (20,10); component 0 is clean.
    for t, cq, cr in ((300, 20, 10), (301, 50, 15), (700, 50, 15), (701, 20, 10)):
        np.testing.assert_allclose(tab.Qb[tab.hq[t - 1, 0]], cq * Q1)
        np.testing.assert_allclose(tab.Rb[tab.hr[t - 1, 0]], cr * R1)
        np.testing.assert_allclose(tab.Qb[tab.hq[t - 1, 2]], cq * 100 * Q1)
    tab = _yh13(1000, _q0(1.0), 100 * np.eye(2))
    assert np.isfinite(tab.hlp[499]).sum() == 4 and np.isfinite(tab.hlp[500]).sum() == 16
    np.testing.assert_allclose(np.exp(tab.hlp).sum(1), 1.0, rtol=1e-12)
    # Phase 2: component where x-axis Q block is scaled by 300x and y-axis is unchanged has probability 0.03 * 0.9.
    Q0 = _q0(1.0)
    for j in range(16):
        Qj = tab.Qb[tab.hq[500, j]]
        gx, gy = Qj[0, 0] / Q0[0, 0], Qj[1, 1] / Q0[1, 1]
        assert np.isclose([1.0, 300.0], gx, rtol=1e-14).any()
        assert np.isclose([1.0, 400.0], gy, rtol=1e-14).any()
        np.testing.assert_allclose(Qj[0, 2] / Q0[0, 2], gx)
        np.testing.assert_allclose(Qj[1, 3] / Q0[1, 3], gy)


def run_gpb(inp, tab, L):
    T = inp.z.shape[0]
    x, P = np.empty((T, 4)), np.empty((T, 4, 4))
    kernels.gpb_table(
        inp.z, inp.x0_hat, inp.P0, F, tab.Qb, tab.Rb, tab.hq, tab.hr, tab.hmu, tab.hlp, L, x, P
    )
    return x, P


@pytest.mark.parametrize("home,T", [("YH10", 6), ("YH09", 6), ("YH22", 5)])
def test_gpb_with_L_ge_T_is_exact(home, T):
    """GPB-L does not merge when L >= T and must match full-enumeration exact posterior; for smaller L, error decreases as L increases."""
    inp = make_input(home, T, 17)
    tab = HOMES[home]["rgen"](T, inp.Q0, inp.R0)
    xb, Pb = brute(inp, tab)
    x, P = run_gpb(inp, tab, T)
    np.testing.assert_allclose(x, xb, rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(P, Pb, rtol=1e-7, atol=1e-6)
    errs = [np.abs(run_gpb(inp, tab, L)[0] - xb).max() for L in range(T + 1)]
    assert errs[-1] < 1e-6 and errs[0] > errs[-1]


def test_gpb_p0_and_single_label_bank_reduce_to_kf_and_table():
    inp = make_input("YH16", 50, 2)
    T = 50
    tab0 = _stationary(T, inp.Q0, inp.R0, 0.0, 1000.0, 0.0, 1000.0)
    x_ref = []
    x, P = inp.x0_hat, inp.P0
    for k in range(T):
        x, P = kf_author(x, P, inp.z[k], inp.Q0, inp.R0)
        x_ref.append(x)
    for L in (0, 2, 4):
        np.testing.assert_allclose(run_gpb(inp, tab0, L)[0], np.array(x_ref), rtol=1e-10, atol=1e-9)
    # Single-label library (p_q=0.05, kappa_q=1000, p_r=0.1, kappa_r=1000) should match R-gen table GPB bitwise.
    tab = HOMES["YH16"]["rgen"](T, inp.Q0, inp.R0)
    sq = np.array([[1.0, 1.0, 1000.0, 1000.0]])
    sr = np.array([[1.0, 1000.0, 1.0, 1000.0]])
    lp = np.log(np.array([[0.95 * 0.9, 0.95 * 0.1, 0.05 * 0.9, 0.05 * 0.1]]))
    for L in (1, 3):
        xg, Pg = run_gpb(inp, tab, L)
        xb, Pb = np.empty((T, 4)), np.empty((T, 4, 4))
        nl = np.zeros(T, dtype=np.int64)
        kernels.gpb_bank(
            inp.z,
            inp.x0_hat,
            inp.P0,
            F,
            inp.Q0,
            inp.R0,
            sq,
            sr,
            lp,
            np.zeros(1),
            L,
            1e-16,
            xb,
            Pb,
            nl,
        )
        np.testing.assert_allclose(xb, xg, rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(Pb, Pg, rtol=1e-10, atol=1e-8)


def test_gpb_bank_matches_static_label_enumeration():
    """Primary R-prior implementation: label bank x (L >= T) matches independent "static label x full history" enumeration."""
    T = 4
    inp = make_input("YH10", T, 8)
    bank = prior.build_bank(2, 2)
    S = bank["sq"].shape[0]
    assert S == 1 + 2 * 4 + 16
    rows = []
    for s in range(S):
        for seq in itertools.product(range(4), repeat=T):
            x, P, lw = inp.x0_hat.copy(), inp.P0.copy(), bank["lw0"][s]
            row = []
            for k, j in enumerate(seq):
                if not np.isfinite(bank["lp"][s, j]):
                    lw = -np.inf
                Q, R = inp.Q0 * bank["sq"][s, j], inp.R0 * bank["sr"][s, j]
                S_ = H @ (F @ P @ F.T + Q) @ H.T + R
                y = inp.z[k] - H @ F @ x
                if np.isfinite(lw):
                    lw += (
                        bank["lp"][s, j]
                        - 0.5 * y @ np.linalg.solve(S_, y)
                        - 0.5 * np.log(np.linalg.det(S_))
                    )
                x, P = kf_author(x, P, inp.z[k], Q, R)
                row.append((lw, x))
            rows.append(row)
    xs = np.empty((T, 4))
    for k in range(T):
        lw = np.array([r[k][0] for r in rows])
        w = np.exp(lw - lw.max())
        w /= w.sum()
        xs[k] = sum(wi * r[k][1] for wi, r in zip(w, rows, strict=True))
    x, P, nl = np.empty((T, 4)), np.empty((T, 4, 4)), np.zeros(T, dtype=np.int64)
    kernels.gpb_bank(
        inp.z,
        inp.x0_hat,
        inp.P0,
        F,
        inp.Q0,
        inp.R0,
        bank["sq"],
        bank["sr"],
        bank["lp"],
        bank["lw0"],
        T,
        0.0,
        x,
        P,
        nl,
    )
    np.testing.assert_allclose(x, xs, rtol=1e-8, atol=1e-7)
