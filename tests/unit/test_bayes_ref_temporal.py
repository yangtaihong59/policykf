"""Temporally correlated noise family reference: i.i.d. degeneracy of Markov GPB, exactness of augmented colored KF, full enumeration, and whitelist."""

from __future__ import annotations

import itertools

import numpy as np

from policykf_bench.baselines.bayes_ref import api, inputs, kernels, kernels_gsm, temporal
from policykf_bench.baselines.bayes_ref.homes import _q0
from policykf_bench.baselines.bayes_ref.inputs import FilterInput

F = np.block([[np.eye(2), np.eye(2)], [np.zeros((2, 2)), np.eye(2)]])
H = np.hstack([np.eye(2), np.zeros((2, 2))])
Q0, R0, P0 = _q0(0.5), 100 * np.eye(2), np.diag([1e4, 1e4, 100.0, 100.0])


def _inp(T, seed, heavy=True):
    rng = np.random.default_rng(seed)
    x = np.array([0.0, 0.0, 10.0, 10.0])
    z = np.empty((T, 2))
    for k in range(T):
        x = F @ x + np.linalg.cholesky(
            Q0 * (20 if heavy and rng.random() < 0.3 else 1)
        ) @ rng.standard_normal(4)
        z[k] = x[:2] + np.sqrt(
            100 * (50 if heavy and rng.random() < 0.3 else 1)
        ) * rng.standard_normal(2)
    return FilterInput(
        F=F,
        H=H,
        Q0=Q0,
        R0=R0,
        P0=P0,
        x0_hat=np.array([0, 0, 10, 10.0]) + 30 * rng.standard_normal(4),
        z=z,
        source="synthetic",
    )


def _run_bank(bank, inp, L):
    T = inp.z.shape[0]
    n = bank.x0.shape[0]
    x, P, a = np.empty((T, n)), np.empty((T, n, n)), np.zeros(T, dtype=np.int64)
    kernels_gsm.gsm_gpb(
        inp.z,
        bank.x0,
        bank.P0,
        bank.F,
        bank.Hm,
        bank.Qm,
        bank.Rm,
        bank.qsc,
        bank.rsc,
        bank.logA,
        bank.logpi0,
        bank.lw0,
        L,
        0.0,
        x,
        P,
        a,
        np.zeros(0),
    )
    return x, P


def test_markov_with_iid_transition_equals_existing_gpb():
    """When every row of the transition matrix equals the stationary distribution, Markov GPB-L matches existing i.i.d. GPB-L (gpb_table) within bitwise tolerance."""
    T = 40
    inp = _inp(T, 3)
    p, kap = 0.1, 300.0
    lab = temporal._c1_label(inp, T, p, 1.0 / (1 - p) * 1.0, kap, "both", 0.0)
    # Set rows of A = pi: enter = p, stay = p -> length such that 1 - 1/L = p and p/(1-p)/L = p
    L_ = 1.0 / (1.0 - p)
    lab = temporal._c1_label(inp, T, p, L_, kap, "both", 0.0)
    np.testing.assert_allclose(
        np.exp(lab["logA"][0]), np.tile(np.exp(lab["logpi0"]), (4, 1)), rtol=1e-12
    )
    bank = temporal._build(inp, T, [lab])
    # gpb_table representation of the same model (branch ordering k = 2*i_q + i_r)
    Qb = bank.Qm[0]
    Rb = bank.Rm[0]
    hq = np.tile(np.arange(4)[None], (T, 1)).astype(np.int64)
    hlp = np.tile(bank.logpi0[0][None], (T, 1))
    for L in (1, 2, 3):
        xg, Pg = _run_bank(bank, inp, L)
        xt, Pt = np.empty((T, 4)), np.empty((T, 4, 4))
        kernels.gpb_table(
            inp.z, inp.x0_hat, inp.P0, F, Qb, Rb, hq, hq.copy(), np.zeros((T, 4, 2)), hlp, L, xt, Pt
        )
        np.testing.assert_allclose(xg[:, :4], xt, rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(Pg[:, :4, :4], Pt, rtol=1e-10, atol=1e-8)


def test_markov_gpb_matches_full_enumeration():
    """Persistent-contamination Markov chain (both sides) at T=5: GPB with L >= T matches exact per-sequence enumeration under the Markov prior."""
    T = 5
    inp = _inp(T, 7)
    lab = temporal._c1_label(inp, T, 0.15, 4.0, 500.0, "both", 0.0)
    bank = temporal._build(inp, T, [lab])
    A, pi = np.exp(lab["logA"][0]), np.exp(lab["logpi0"])
    rows = []
    for seq in itertools.product(range(4), repeat=T):
        lw = np.log(pi[seq[0]]) + sum(np.log(A[seq[k - 1], seq[k]]) for k in range(1, T))
        x, P, row = inp.x0_hat.copy(), inp.P0.copy(), []
        for k, m in enumerate(seq):
            Q, R = bank.Qm[0, m], bank.Rm[0, m]
            Pp = F @ P @ F.T + Q
            S = H @ Pp @ H.T + R
            y = inp.z[k] - H @ F @ x
            lw += -0.5 * y @ np.linalg.solve(S, y) - 0.5 * np.log(np.linalg.det(S))
            K = Pp @ H.T @ np.linalg.inv(S)
            x, P = F @ x + K @ y, Pp - K @ H @ Pp
            row.append((lw, x))
        rows.append(row)
    xs = np.empty((T, 4))
    for k in range(T):
        lw = np.array([r[k][0] for r in rows])
        w = np.exp(lw - lw.max())
        w /= w.sum()
        xs[k] = sum(wi * r[k][1] for wi, r in zip(w, rows, strict=True))
    x, _ = _run_bank(bank, inp, T)
    np.testing.assert_allclose(x[:, :4], xs, rtol=1e-8, atol=1e-7)


def test_augmented_colored_kf_matches_batch_exact():
    """Colored measurement noise (p=0 degenerates to pure Gaussian AR(1)): augmented KF matches joint Gaussian batch conditional expectation at every step."""
    T, a = 8, 0.7
    inp = _inp(T, 11, heavy=False)
    lab = temporal._c2_label(inp, T, a, 0.0, 1.0, 0.0)
    bank = temporal._build(inp, T, [lab])
    x, P = _run_bank(bank, inp, 0)
    # Batch: variable u = [x_{-1}, w_0..w_{T-1}, e_0..e_{T-1}]; x, v, z are linear functions of u.
    n_u = 4 + 4 * T + 2 * T
    mu = np.zeros(n_u)
    mu[:4] = inp.x0_hat
    Cu = np.zeros((n_u, n_u))
    Cu[:4, :4] = inp.P0
    for k in range(T):
        Cu[4 + 4 * k : 8 + 4 * k, 4 + 4 * k : 8 + 4 * k] = inp.Q0
        o = 4 + 4 * T + 2 * k
        Cu[o : o + 2, o : o + 2] = inp.R0
    Ax = np.zeros((T, 4, n_u))
    Av = np.zeros((T, 2, n_u))
    cur = np.zeros((4, n_u))
    cur[:, :4] = np.eye(4)
    vcur = np.zeros((2, n_u))
    for k in range(T):
        cur = F @ cur
        cur[:, 4 + 4 * k : 8 + 4 * k] += np.eye(4)
        Ax[k] = cur
        vcur = a * vcur
        o = 4 + 4 * T + 2 * k
        vcur[:, o : o + 2] += np.eye(2)
        Av[k] = vcur
    Az = np.stack([H @ Ax[k] + Av[k] for k in range(T)])
    for k in range(T):
        G = Az[: k + 1].reshape(-1, n_u)
        zz = inp.z[: k + 1].reshape(-1)
        Szz = G @ Cu @ G.T
        Sxz = Ax[k] @ Cu @ G.T
        m = Ax[k] @ mu + Sxz @ np.linalg.solve(Szz, zz - G @ mu)
        C = Ax[k] @ Cu @ Ax[k].T - Sxz @ np.linalg.solve(Szz, Sxz.T)
        np.testing.assert_allclose(x[k, :4], m, rtol=1e-7, atol=1e-6)
        np.testing.assert_allclose(P[k, :4, :4], C, rtol=1e-6, atol=1e-5)


def test_rbpf_agrees_with_gpb_on_markov_and_step_banks():
    T = 60
    inp = _inp(T, 5)
    for bank in (
        temporal.rgen_bank("C1d_both_d5_k1000", inp, T),
        temporal.rgen_bank("C3b_async_step", inp, T),
    ):
        # Synthetic data severely mismatches the model (30% large contamination); GPB needs L=6 to stay close to RBPF (~0.04 sigma at L=4).
        xg, Pg = _run_bank(bank, inp, 6)
        xr, Pr = np.empty_like(xg), np.empty_like(Pg)
        kernels_gsm.gsm_rbpf(
            inp.z,
            bank.x0,
            bank.P0,
            bank.F,
            bank.Hm,
            bank.Qm,
            bank.Rm,
            bank.qsc,
            bank.rsc,
            bank.logA,
            bank.logpi0,
            bank.lw0,
            20000,
            3,
            0.5,
            xr,
            Pr,
        )
        sd = np.sqrt(np.einsum("tii->ti", Pg[:, :4, :4]))
        d = np.abs(xr[:, :4] - xg[:, :4]) / sd
        assert d.mean() < 0.03 and d.max() < 0.3


def test_prior_banks_normalized_and_ranges():
    inp = _inp(20, 1)
    for c in temporal.CONDITIONS:
        for g in ("small", "ref"):
            b = temporal.rprior_bank(c, inp, 20, g)
            np.testing.assert_allclose(np.exp(b.lw0).sum(), 1.0, rtol=1e-10)
            A = np.exp(b.logA)
            np.testing.assert_allclose(A.sum(-1), 1.0, rtol=1e-10)
            np.testing.assert_allclose(np.exp(b.logpi0).sum(-1), 1.0, rtol=1e-10)


def test_training_prior_ranges_match_generators():
    import inspect

    from policykf.datagen import noise

    src = inspect.getsource(noise._draw_temporal_spec)
    for s in (
        "rng.uniform(0.02, 0.2)",
        "log_uniform(rng, 2, 40)",
        "log_uniform(rng, 50, 2000)",
        "p=[0.75, 0.125, 0.125]",
        "log_uniform(rng, 2, 32)",
    ):
        assert s in src, s
    src = inspect.getsource(noise.noiseset)
    assert '"a": _u(rng, 0.2, 0.8)' in src
    assert noise.F12_C0_RANGE == (0.05, 100.0)
    assert "_logu(rng, 0.1, 10.0)" in inspect.getsource(noise._draw_cos)


def test_whitelist_covers_temporal_datasets(tmp_path):
    """Mutating noise_*, x_true, spec_json, condition_json, and model_x0 in generated data does not affect reference output."""
    d = temporal.generate("C1a_meas_d20_k1000", 200, "dev", 3)
    outs = []
    for s in (1, 2):
        g = np.random.default_rng(s)
        dd = dict(d)
        for k in list(dd):
            if k.startswith("noise_") or k in ("x_true", "model_x0"):
                dd[k] = g.normal(size=np.shape(dd[k])).astype(np.float64)
        dd["spec_json"] = np.array(["x"] * 3)
        dd["condition_json"] = np.array(str(s))
        p = tmp_path / f"t{s}.npz"
        np.savez(p, **dd)
        ins = inputs.load_evalset_inputs(p, 3)
        outs.append(
            [
                api.run_temporal(
                    "C1a_meas_d20_k1000", i, dict(kind="t_gpb", level="rprior", grid="small", L=1)
                )[0]
                for i in ins
            ]
        )
    for a_, b_ in zip(*outs, strict=True):
        assert np.array_equal(a_, b_)


def test_generation_is_deterministic_and_pools_differ():
    a = temporal.generate("C2c_ar05_out", 200, "dev", 70)
    b = temporal.generate("C2c_ar05_out", 200, "dev", 70)
    c = temporal.generate("C2c_ar05_out", 200, "confirm", 70)
    assert np.array_equal(a["z"], b["z"]) and not np.array_equal(a["z"], c["z"])


def test_library_prior_weights_and_whitelist():
    """Family-unknown library: family prior matches training mix weights, both sub-library priors sum to 1, and output depends only on allowed inputs."""
    from policykf.datagen.data import train_mix

    mix = train_mix("balanced_persistence")
    for f, w in temporal.LIB_SHARES.items():
        assert abs(mix[f] - w) < 1e-12, f
    inp = _inp(30, 4)
    for level in ("deploy", "ref"):
        A, B, wA, wB = temporal.library_banks(inp, 30, level)
        np.testing.assert_allclose(np.exp(wA) + np.exp(wB), 1.0, rtol=1e-10)
        fams = {m.get("family") for m in A.meta}
        assert {"F9", "F1", "F2", "F10", "F13", "F14"} <= fams
        assert all(m.get("family") == "F6" for m in B.meta)
    x, P, info = api.run_library(inp, dict(kind="t_lib", level="deploy", L=1))
    assert np.isfinite(x).all() and np.isfinite(P).all()
    inp2 = FilterInput(**{**inp.__dict__, "source": "other"})
    x2, _, _ = api.run_library(inp2, dict(kind="t_lib", level="deploy", L=1))
    assert np.array_equal(x, x2)
