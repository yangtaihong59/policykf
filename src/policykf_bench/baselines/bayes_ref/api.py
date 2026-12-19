"""Single-trajectory reference filter runner wrappers (accepts FilterInput only; never truth or labels)."""

from __future__ import annotations

import time
from functools import lru_cache

import numpy as np

from policykf_bench.baselines.bayes_ref import kernels, prior
from policykf_bench.baselines.bayes_ref.homes import HypothesisTable, build_rgen, check_nominal
from policykf_bench.baselines.bayes_ref.inputs import FilterInput
from policykf_bench.baselines.bayes_ref.skew import DELTA, SCALE, SHAPE, SIGMA2

ESS_FRAC = 0.5


def _single(T: int, Q: np.ndarray, R: np.ndarray, mu=None) -> HypothesisTable:
    Qs = np.asarray(Q, dtype=np.float64)
    Rs = np.asarray(R, dtype=np.float64)
    if Qs.ndim == 2:
        Qs = np.broadcast_to(Qs, (T, 4, 4))
    if Rs.ndim == 2:
        Rs = np.broadcast_to(Rs, (T, 2, 2))
    mu = np.zeros((T, 1, 2)) if mu is None else np.asarray(mu, dtype=np.float64).reshape(T, 1, 2)
    idx = np.arange(T, dtype=np.int64)[:, None]
    return HypothesisTable(
        np.ascontiguousarray(Qs), np.ascontiguousarray(Rs), idx, idx.copy(), mu, np.zeros((T, 1))
    )


def mixture_moments(tab: HypothesisTable) -> HypothesisTable:
    """Collapse a per-step mixture table by moment matching into a single Gaussian (first/second moments for optimal linear KF)."""
    T = tab.hq.shape[0]
    Q = np.zeros((T, 4, 4))
    R = np.zeros((T, 2, 2))
    mu = np.zeros((T, 2))
    for k in range(T):
        p = np.exp(tab.hlp[k])
        p = p / p.sum()
        Q[k] = np.einsum("j,jab->ab", p, tab.Qb[tab.hq[k]])
        m = tab.hmu[k]
        mu[k] = p @ m
        R[k] = np.einsum("j,jab->ab", p, tab.Rb[tab.hr[k]] + m[:, :, None] * m[:, None, :])
        R[k] -= np.outer(mu[k], mu[k])
    return _single(T, Q, R, mu)


def _run_table(inp: FilterInput, tab: HypothesisTable, M: int):
    T = inp.z.shape[0]
    x = np.empty((T, 4))
    P = np.empty((T, 4, 4))
    n = np.zeros(T, dtype=np.int64)
    logZ, pruned = kernels.gsf_table(
        inp.z,
        inp.x0_hat,
        inp.P0,
        inp.F,
        tab.Qb,
        tab.Rb,
        tab.hq,
        tab.hr,
        tab.hmu,
        tab.hlp,
        int(M),
        x,
        P,
        n,
    )
    return x, P, dict(logZ=float(logZ), max_pruned_mass=float(pruned), max_components=int(n.max()))


PRUNE_REL = 1e-16


@lru_cache(maxsize=8)
def _bank(Kp: int, Kk: int) -> dict:
    return prior.build_bank(Kp, Kk)


@lru_cache(maxsize=4)
def _ltab(T: int) -> np.ndarray:
    return prior.ltab(T, amax=min(T, int(0.6 * T) + 20))


def run(
    home: str, inp: FilterInput, cfg: dict, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run a single trajectory according to cfg, returning (x [T,4], P [T,4,4], info).

    cfg["kind"]: kf_nominal | kf_mixcov | gpb_rgen (primary) | gpb_rprior (primary) |
    gsf_rgen / gsf_prior (pruning-only, pruning bias diagnostic only) | rbpf_rgen | rbpf_yh07 | rbpf_rprior.
    Seeds for stochastic methods are supplied by the caller per trajectory identity.
    """
    if home == "GENERIC":
        # Legacy eval sets: no specific author home; only R-prior / nominal KF allowed; H must be [I 0] (kernel assumption).
        np.testing.assert_array_equal(inp.H, np.hstack([np.eye(2), np.zeros((2, 2))]))
        if cfg["kind"] not in ("kf_nominal", "gpb_rprior", "rbpf_rprior"):
            raise ValueError("GENERIC supports only kf_nominal / gpb_rprior / rbpf_rprior")
    else:
        check_nominal(home, inp)
    T = inp.z.shape[0]
    kind = cfg["kind"]
    t0 = time.perf_counter()
    gmm = cfg.get("skew_gmm")
    if kind == "kf_nominal":
        x, P, info = _run_table(inp, _single(T, inp.Q0, inp.R0), 1)
    elif kind == "kf_mixcov":
        x, P, info = _run_table(inp, mixture_moments(build_rgen(home, inp, T, skew_gmm=gmm)), 1)
    elif kind == "gsf_rgen":
        x, P, info = _run_table(inp, build_rgen(home, inp, T, skew_gmm=gmm), cfg["M"])
    elif kind == "gpb_rgen":
        tab = build_rgen(home, inp, T, skew_gmm=gmm)
        x = np.empty((T, 4))
        P = np.empty((T, 4, 4))
        logZ = kernels.gpb_table(
            inp.z,
            inp.x0_hat,
            inp.P0,
            inp.F,
            tab.Qb,
            tab.Rb,
            tab.hq,
            tab.hr,
            tab.hmu,
            tab.hlp,
            int(cfg["L"]),
            x,
            P,
        )
        info = dict(logZ=float(logZ))
    elif kind == "gpb_rprior":
        bank = _bank(int(cfg["Kp"]), int(cfg["Kk"]))
        x = np.empty((T, 4))
        P = np.empty((T, 4, 4))
        nl = np.zeros(T, dtype=np.int64)
        pred = np.empty((T, 4)) if cfg.get("diagnostics", False) else None
        logZ = kernels.gpb_bank(
            inp.z,
            inp.x0_hat,
            inp.P0,
            inp.F,
            inp.Q0,
            inp.R0,
            bank["sq"],
            bank["sr"],
            bank["lp"],
            bank["lw0"],
            int(cfg["L"]),
            float(cfg.get("prune", PRUNE_REL)),
            x,
            P,
            nl,
            pred,
        )
        info = dict(
            logZ=float(logZ),
            labels_total=int(bank["sq"].shape[0]),
            labels_alive_end=int(nl[-1]),
            labels_alive_max_after_t20=int(nl[20:].max()),
        )
        if pred is not None:
            info["prediction"] = pred
    elif kind == "rbpf_rgen":
        tab = build_rgen(home, inp, T, skew_gmm=gmm)
        x = np.empty((T, 4))
        P = np.empty((T, 4, 4))
        logZ, nres = kernels.rbpf_table(
            inp.z,
            inp.x0_hat,
            inp.P0,
            inp.F,
            tab.Qb,
            tab.Rb,
            tab.hq,
            tab.hr,
            tab.hmu,
            tab.hlp,
            int(cfg["N"]),
            int(seed),
            ESS_FRAC,
            x,
            P,
        )
        info = dict(logZ=float(logZ), n_resample=int(nres))
    elif kind == "rbpf_yh07":
        if home != "YH07":
            raise ValueError("rbpf_yh07 is only valid for YH07")
        x = np.empty((T, 4))
        P = np.empty((T, 4, 4))
        nres = kernels.rbpf_yh07(
            inp.z,
            inp.x0_hat,
            inp.P0,
            inp.F,
            inp.Q0,
            0.1,
            100.0,
            DELTA,
            SIGMA2,
            SHAPE,
            SCALE,
            int(cfg["N"]),
            int(seed),
            ESS_FRAC,
            x,
            P,
        )
        info = dict(n_resample=int(nres))
    elif kind in ("gsf_rprior", "rbpf_rprior"):
        knodes, klogw = prior.kappa_nodes(int(cfg["Kk"]))
        L = _ltab(T)
        logcw = prior.class_log_weights()
        x = np.empty((T, 4))
        P = np.empty((T, 4, 4))
        if kind == "gsf_rprior":
            n = np.zeros(T, dtype=np.int64)
            kernels.gsf_prior(
                inp.z,
                inp.x0_hat,
                inp.P0,
                inp.F,
                inp.Q0,
                inp.R0,
                knodes,
                klogw,
                L,
                logcw,
                int(cfg["M"]),
                x,
                P,
                n,
            )
            info = dict(max_components=int(n.max()))
        else:
            nres = kernels.rbpf_prior(
                inp.z,
                inp.x0_hat,
                inp.P0,
                inp.F,
                inp.Q0,
                inp.R0,
                knodes,
                klogw,
                L,
                logcw,
                int(cfg["N"]),
                int(seed),
                ESS_FRAC,
                x,
                P,
            )
            info = dict(n_resample=int(nres))
    else:
        raise ValueError(f"Unknown method {kind}")
    info["seconds"] = time.perf_counter() - t0
    return x, P, info


__all__ = ["mixture_moments", "run"]


# ---------------------------------------------------------------------------
# Temporally correlated noise families (temporal-noise-confirmation-contract.md)
# ---------------------------------------------------------------------------


def run_temporal(
    cond: str, inp: FilterInput, cfg: dict, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, dict]:
    """cfg["kind"]: t_gpb | t_rbpf; cfg["level"]: rgen | rprior; rprior also accepts cfg["grid"].

    The label bank is built strictly from the condition name (true family params for R-gen) or
    training prior ranges (R-prior) plus allowed inputs.
    """
    from policykf_bench.baselines.bayes_ref import kernels_gsm, temporal

    np.testing.assert_array_equal(inp.H, np.hstack([np.eye(2), np.zeros((2, 2))]))
    T = inp.z.shape[0]
    t0 = time.perf_counter()
    if cfg["level"] == "rgen":
        bank = temporal.rgen_bank(cond, inp, T)
    elif cfg["level"] == "rprior":
        bank = temporal.rprior_bank(cond, inp, T, cfg.get("grid", "ref"))
    else:
        raise ValueError(cfg["level"])
    n = bank.x0.shape[0]
    x = np.empty((T, n))
    P = np.empty((T, n, n))
    info = dict(labels=bank.S, modes=bank.K)
    if cfg["kind"] == "t_gpb":
        alive = np.zeros(T, dtype=np.int64)
        L = int(cfg["L"]) if bank.K > 1 else 0
        logZ = kernels_gsm.gsm_gpb(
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
            float(cfg.get("prune", PRUNE_REL)),
            x,
            P,
            alive,
            np.zeros(0),
        )
        info.update(logZ=float(logZ), labels_alive_end=int(alive[-1]))
    elif cfg["kind"] == "t_rbpf":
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
            int(cfg["N"]),
            int(seed),
            ESS_FRAC,
            x,
            P,
        )
    else:
        raise ValueError(cfg["kind"])
    info["seconds"] = time.perf_counter() - t0
    return x[:, :4].copy(), P[:, :4, :4].copy(), info


def run_library(inp: FilterInput, cfg: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Family-unknown multi-model library: runs GPB-L on 4D and 6D augmented sub-banks and combines online by cumulative marginal likelihood.

    cfg: {"kind": "t_lib", "level": "deploy"|"ref", "L": int}. Requires no condition name (family-unknown).
    """
    from policykf_bench.baselines.bayes_ref import kernels_gsm, temporal

    np.testing.assert_array_equal(inp.H, np.hstack([np.eye(2), np.zeros((2, 2))]))
    T = inp.z.shape[0]
    t0 = time.perf_counter()
    A, B, wA, wB = temporal.library_banks(inp, T, cfg["level"])
    outs = []
    for bank, w in ((A, wA), (B, wB)):
        n = bank.x0.shape[0]
        x, P = np.empty((T, n)), np.empty((T, n, n))
        alive, lz = np.zeros(T, dtype=np.int64), np.full(T, -np.inf)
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
            int(cfg["L"]),
            float(cfg.get("prune", PRUNE_REL)),
            x,
            P,
            alive,
            lz,
        )
        lz = np.where(np.isfinite(lz), lz, -np.inf)
        outs.append((x[:, :4], P[:, :4, :4], w + lz, int(alive[-1])))
    lw = np.stack([o[2] for o in outs])  # [2,T]
    lw = lw - np.logaddexp.reduce(lw, axis=0)
    w = np.exp(lw)
    xs = np.stack([np.nan_to_num(o[0]) for o in outs])
    Ps = np.stack([np.nan_to_num(o[1]) for o in outs])
    x = np.einsum("bt,bti->ti", w, xs)
    d = xs - x[None]
    P = np.einsum("bt,btij->tij", w, Ps + d[..., :, None] * d[..., None, :])
    info = dict(
        seconds=time.perf_counter() - t0,
        labels_A=A.S,
        labels_B=B.S,
        weight_augmented_end=float(w[1, -1]),
        alive_end=(outs[0][3], outs[1][3]),
    )
    return x, P, info
