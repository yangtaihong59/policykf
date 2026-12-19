"""Temporally correlated noise confirmation suite: condition definitions, data generation, and three-level structural models (label banks).

Conditions (frozen per contract): 3 families x conditions x T in {200, 1000}, generated with
policykf.datagen.noise (including F13/F14) and policykf.datagen.model.trackset() (Fast training model:
q=0.5, r=100, P0=diag(1e4, 1e4, 100, 100)).

Reference filters only see FilterInput (F/H/Q0/R0/P0/x0_hat/z); family parameters in label banks
come from module constants (R-gen: true condition parameters; R-prior: Fast training prior ranges)
and never from data files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from policykf_bench.baselines.bayes_ref.inputs import FilterInput

# ---------------------------------------------------------------------------
# Conditions (parameter names match policykf.datagen.noise including F13/F14)
# ---------------------------------------------------------------------------

CONDITIONS: dict[str, dict] = {
    "C1a_meas_d20_k1000": dict(family="F13", p=0.10, length=20.0, kappa=1000.0, side="meas"),
    "C1b_meas_d5_k100": dict(family="F13", p=0.10, length=5.0, kappa=100.0, side="meas"),
    "C1c_proc_d20_k1000": dict(family="F13", p=0.10, length=20.0, kappa=1000.0, side="proc"),
    "C1d_both_d5_k1000": dict(family="F13", p=0.10, length=5.0, kappa=1000.0, side="both"),
    "C2a_ar05": dict(family="F6", a=0.5, p=0.01, kappa=50.0),
    "C2b_ar08": dict(family="F6", a=0.8, p=0.01, kappa=50.0),
    "C2c_ar05_out": dict(family="F6", a=0.5, p=0.10, kappa=1000.0),
    "C3a_cos": dict(family="F7", cq0=3.0, cq1=1.5, cr0=0.3, cr1=0.15),
    "C3b_async_step": dict(family="F14", mode="async", q_levels=(1.0, 16.0), r_levels=(8.0, 1.0)),
    "C3c_wide_cos": dict(family="F12", cq0=50.0, cq1=10.0, cr0=0.1, cr1=0.02),
}
T_VALUES = (200, 1000)
# Seed namespace: SeedSequence([TAG, pool_code, condition_idx, T, chunk_idx]); TAG is 64-bit ASCII
# "TEMPCONF", whose first two 32-bit words are (0x434F4E46, 0x54454D50), unique across the repo.
SEED_TAG = 0x54454D50434F4E46
POOL_CODE = {"dev": 0xD0, "confirm": 0xC0}
GEN_CHUNK = 64


def cells() -> list[tuple[str, int]]:
    return [(c, T) for c in CONDITIONS for T in T_VALUES]


def cell_id(cond: str, T: int) -> str:
    return f"{cond}_T{T}"


def _specs(cond: dict, T: int, B: int, rng: np.random.Generator):
    from policykf.datagen.noise import NoiseSpec

    f = cond["family"]
    if f == "F13":
        return [
            NoiseSpec(
                "F13",
                dict(p=cond["p"], length=cond["length"], kappa=cond["kappa"], side=cond["side"]),
            )
        ] * B
    if f == "F6":
        return [NoiseSpec("F6", dict(a=cond["a"], p=cond["p"], kappa=cond["kappa"]))] * B
    if f in ("F7", "F12"):
        return [NoiseSpec(f, {k: cond[k] for k in ("cq0", "cq1", "cr0", "cr1")})] * B
    if f == "F14":
        # Same switch-step sampling rule as persistence.draw_spec; levels and mode are fixed by condition.
        out = []
        for _ in range(B):
            cuts = [
                int(rng.integers(T // 5, 2 * T // 5)),
                int(rng.integers(3 * T // 5, 4 * T // 5)),
            ]
            rng.shuffle(cuts)
            out.append(
                NoiseSpec(
                    "F14",
                    dict(
                        mode=cond["mode"],
                        q_cut=cuts[0],
                        r_cut=cuts[1],
                        q_levels=tuple(cond["q_levels"]),
                        r_levels=tuple(cond["r_levels"]),
                    ),
                )
            )
        return out
    raise KeyError(f)


def generate(cond_name: str, T: int, pool: str, n: int) -> dict[str, np.ndarray]:
    """Generate n trajectories in chunks with stream SeedSequence([TAG, pool_code, cond_idx, T, chunk])."""
    from policykf.datagen.model import trackset
    from policykf.datagen.sim import specdump, trajsim

    cond = CONDITIONS[cond_name]
    ci = list(CONDITIONS).index(cond_name)
    model = trackset()
    parts = []
    for b0 in range(0, n, GEN_CHUNK):
        B = min(GEN_CHUNK, n - b0)
        rng = np.random.default_rng(
            np.random.SeedSequence([SEED_TAG, POOL_CODE[pool], ci, T, b0 // GEN_CHUNK])
        )
        specs = _specs(cond, T, B, rng)
        tb = trajsim(model, specs, T, B, rng)
        nz = tb.noise
        parts.append(
            dict(
                x_true=tb.x_true,
                z=tb.z,
                x0_hat=tb.x0_hat,
                noise_meas_contam=nz.meas_contam,
                noise_proc_contam=nz.proc_contam,
                noise_q_scale=nz.q_scale[..., 0].astype(np.float32),
                noise_r_scale=nz.r_scale[..., 0].astype(np.float32),
                noise_ar_coef=nz.ar_coef,
                spec_json=np.array(
                    [
                        specdump(tuple(specs))
                        if len(set(map(str, specs))) > 1
                        else specdump(specs[0])
                    ]
                    * B
                ),
            )
        )
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    for k in ("F", "H", "Q0", "R0", "P0", "x0"):
        out[f"model_{k}"] = getattr(model, k)
    out["condition_json"] = np.array(
        json.dumps(
            dict(
                name=cond_name,
                T=T,
                pool=pool,
                **{k: (list(v) if isinstance(v, tuple) else v) for k, v in cond.items()},
            )
        )
    )
    return out


# ---------------------------------------------------------------------------
# Label banks
# ---------------------------------------------------------------------------


@dataclass
class Bank:
    """General switching-model label bank (input to kernels_gsm)."""

    x0: np.ndarray  # [n]
    P0: np.ndarray  # [n,n]
    F: np.ndarray  # [S,n,n]
    Hm: np.ndarray  # [2,n]
    Qm: np.ndarray  # [S,K,n,n]
    Rm: np.ndarray  # [S,K,2,2]
    qsc: np.ndarray  # [S,T]
    rsc: np.ndarray  # [S,T]
    logA: np.ndarray  # [S,T,K,K]
    logpi0: np.ndarray  # [S,K]
    lw0: np.ndarray  # [S]
    meta: list

    @property
    def S(self) -> int:
        return int(self.Qm.shape[0])

    @property
    def K(self) -> int:
        return int(self.Qm.shape[1])


def gl(lo: float, hi: float, K: int, log: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """K-point Gauss-Legendre nodes and log-weights for uniform (or log-uniform when log=True) prior on [lo, hi]."""
    x, w = np.polynomial.legendre.leggauss(K)
    a, b = (np.log(lo), np.log(hi)) if log else (lo, hi)
    v = 0.5 * (b - a) * x + 0.5 * (b + a)
    return (np.exp(v) if log else v), np.log(w / w.sum())


def _log(x):
    with np.errstate(divide="ignore"):
        return np.log(x)


def _markov_A(p: float, length: float) -> np.ndarray:
    """Two-state Markov transition matching persistence.markov_mask: stay in 1 with 1-1/L, enter from 0 with p/(1-p)/L."""
    enter = p / (1 - p) / length
    stay = 1 - 1 / length
    return np.array([[1 - enter, enter], [1 - stay, stay]])


def _build(inp: FilterInput, T: int, labels: list[dict]) -> Bank:
    """Stack label dicts (each having F[n,n], Qm[K], Rm[K], qsc[T], rsc[T], logA[T,K,K], logpi0[K], lw0, meta) into a Bank."""
    n = labels[0]["F"].shape[0]
    x0 = np.zeros(n)
    x0[:4] = inp.x0_hat
    P0 = np.zeros((n, n))
    P0[:4, :4] = inp.P0
    Hm = np.zeros((2, n))
    Hm[:, :4] = inp.H
    if n == 6:
        Hm[:, 4:] = np.eye(2)
    st = lambda k: np.ascontiguousarray(np.stack([lab[k] for lab in labels]))  # noqa: E731
    lw0 = np.array([lab["lw0"] for lab in labels], dtype=np.float64)
    lw0 = lw0 - np.logaddexp.reduce(lw0)
    return Bank(
        x0=x0,
        P0=P0,
        F=st("F"),
        Hm=Hm,
        Qm=st("Qm"),
        Rm=st("Rm"),
        qsc=st("qsc"),
        rsc=st("rsc"),
        logA=st("logA"),
        logpi0=st("logpi0"),
        lw0=lw0,
        meta=[lab["meta"] for lab in labels],
    )


def _c1_label(inp, T, p, length, kappa, side, lw):
    """F13: independent process and measurement Markov chains with shared params; mode k=2*i_q+i_r; inactive side fixed at 0."""
    A = _markov_A(p, length)
    pi = np.array([1 - p, p])
    off = np.array([[1.0, 0.0], [1.0, 0.0]])
    Aq = A if side in ("proc", "both") else off
    Ar = A if side in ("meas", "both") else off
    piq = pi if side in ("proc", "both") else np.array([1.0, 0.0])
    pir = pi if side in ("meas", "both") else np.array([1.0, 0.0])
    Ak = np.kron(Aq, Ar)
    pik = np.kron(piq, pir)
    Qm = np.stack([inp.Q0 * (kappa if k // 2 else 1.0) for k in range(4)])
    Rm = np.stack([inp.R0 * (kappa if k % 2 else 1.0) for k in range(4)])
    return dict(
        F=inp.F,
        Qm=Qm,
        Rm=Rm,
        qsc=np.ones(T),
        rsc=np.ones(T),
        logA=np.broadcast_to(_log(Ak), (T, 4, 4)).copy(),
        logpi0=_log(pik),
        lw0=lw,
        meta=dict(p=p, length=length, kappa=kappa, side=side),
    )


def _c2_label(inp, T, a, p, kappa, lw):
    """F6: augmented state x_tilde=[x; v], v_k = a*v_{k-1} + e_k, e ~ (1-p)N(0,R0)+pN(0,kappa*R0), v_{-1}=0, R=0."""
    F = np.zeros((6, 6))
    F[:4, :4] = inp.F
    F[4:, 4:] = a * np.eye(2)
    Qm = np.zeros((2, 6, 6))
    for k, sc in enumerate((1.0, kappa)):
        Qm[k, :4, :4] = inp.Q0
        Qm[k, 4:, 4:] = sc * inp.R0
    pi = np.array([1 - p, p])
    return dict(
        F=F,
        Qm=Qm,
        Rm=np.zeros((2, 2, 2)),
        qsc=np.ones(T),
        rsc=np.ones(T),
        logA=np.broadcast_to(_log(pi)[None, None, :], (T, 2, 2)).copy(),
        logpi0=_log(pi),
        lw0=lw,
        meta=dict(a=a, p=p, kappa=kappa),
    )


def _cos(T, c0, c1):
    return c0 + c1 * np.cos(np.pi * np.arange(1, T + 1) / T)


def _c3cos_label(inp, T, cq0, cq1, cr0, cr1, lw):
    return dict(
        F=inp.F,
        Qm=inp.Q0[None],
        Rm=inp.R0[None],
        qsc=_cos(T, cq0, cq1),
        rsc=_cos(T, cr0, cr1),
        logA=np.zeros((T, 1, 1)),
        logpi0=np.zeros(1),
        lw0=lw,
        meta=dict(cq0=cq0, cq1=cq1, cr0=cr0, cr1=cr1),
    )


def _hazard(T, lo, hi):
    """Switch step ~ U{lo..hi-1} (rng.integers(lo, hi)); returns [T] conditional switch hazard given not yet switched."""
    h = np.zeros(T)
    for t in range(lo, hi):
        h[t] = 1.0 / (hi - t)
    return h


def _c3step_label(inp, T, q_levels, r_levels, q_first, lw, meta):
    """F14: one step change each on process/meas (second level for t >= cut); mode k=2*i_q+i_r (i=1 means switched)."""
    wa = (T // 5, 2 * T // 5)
    wb = (3 * T // 5, 4 * T // 5)
    hq = _hazard(T, *(wa if q_first else wb))
    hr = _hazard(T, *(wb if q_first else wa))
    logA = np.empty((T, 4, 4))
    for t in range(T):
        Aq = np.array([[1 - hq[t], hq[t]], [0.0, 1.0]])
        Ar = np.array([[1 - hr[t], hr[t]], [0.0, 1.0]])
        logA[t] = _log(np.kron(Aq, Ar))
    pi = np.array([1.0, 0.0, 0.0, 0.0])
    Qm = np.stack([inp.Q0 * q_levels[k // 2] for k in range(4)])
    Rm = np.stack([inp.R0 * r_levels[k % 2] for k in range(4)])
    return dict(
        F=inp.F,
        Qm=Qm,
        Rm=Rm,
        qsc=np.ones(T),
        rsc=np.ones(T),
        logA=logA,
        logpi0=_log(pi),
        lw0=lw,
        meta=meta,
    )


def rgen_bank(cond_name: str, inp: FilterInput, T: int) -> Bank:
    """R-gen: true family parameters known; only per-step latent state (contamination chain, switch order) is inferred from z."""
    c = CONDITIONS[cond_name]
    f = c["family"]
    if f == "F13":
        labs = [_c1_label(inp, T, c["p"], c["length"], c["kappa"], c["side"], 0.0)]
    elif f == "F6":
        labs = [_c2_label(inp, T, c["a"], c["p"], c["kappa"], 0.0)]
    elif f in ("F7", "F12"):
        labs = [_c3cos_label(inp, T, c["cq0"], c["cq1"], c["cr0"], c["cr1"], 0.0)]
    elif f == "F14":
        labs = [
            _c3step_label(inp, T, c["q_levels"], c["r_levels"], qf, np.log(0.5), dict(q_first=qf))
            for qf in (True, False)
        ]
    else:
        raise KeyError(f)
    return _build(inp, T, labs)


# R-prior quadrature grids (reference / fine sensitivity / deployable small). Keyed by family.
PRIOR_GRIDS = {
    "F13": {
        "ref": (3, 3, 3),
        "fine": (5, 5, 5),
        "small": (2, 2, 2),  # (Kp, Klen, Kkappa)
        "xfine": (7, 7, 7),
    },
    "F6": {"ref": (5, 3, 3), "fine": (7, 5, 5), "small": (3, 2, 2)},  # (Ka, Kp, Kkappa)
    "COS": {
        "ref": (5, 3),
        "fine": (9, 5),
        "small": (3, 2),  # (Kc0, Kratio) per side
        "xfine": (13, 7),
        "xxfine": (17, 9),
    },
    "F14": {
        "ref": (4,),
        "fine": (8,),
        "small": (2,),
        "xfine": (12,),  # (K_levels,)
        "tiny": (1,),
    },
    # xfine: supplementary dev-pool tier to check grid convergence when ref vs fine differs by >= 0.5%.
}


def prior_family(cond_name: str) -> str:
    f = CONDITIONS[cond_name]["family"]
    return "COS" if f in ("F7", "F12") else f


def rprior_bank(cond_name: str, inp: FilterInput, T: int, grid: str = "ref") -> Bank:
    """R-prior: knows only Fast's training prior ranges for the family (verified against policykf.datagen.noise)."""
    return _build(inp, T, _prior_labels(prior_family(cond_name), inp, T, grid))


def _prior_labels(fam: str, inp: FilterInput, T: int, grid) -> list[dict]:
    """Build prior labels for one family (within-family log-weights sum to 0); grid is a tier name or explicit tuple."""
    g = PRIOR_GRIDS[fam][grid] if isinstance(grid, str) else tuple(grid)
    labs = []
    if fam == "F13":
        # persistence.draw_spec: p~U[0.02,0.2], length~logU[2,40], kappa~logU[50,2000],
        # side in {meas 0.75, proc 0.125, both 0.125}
        pn, pw = gl(0.02, 0.2, g[0])
        ln, lwl = gl(2.0, 40.0, g[1], log=True)
        kn, kw = gl(50.0, 2000.0, g[2], log=True)
        for side, sw in (("meas", 0.75), ("proc", 0.125), ("both", 0.125)):
            for i, p in enumerate(pn):
                for j, L in enumerate(ln):
                    for k, kap in enumerate(kn):
                        labs.append(
                            _c1_label(inp, T, p, L, kap, side, np.log(sw) + pw[i] + lwl[j] + kw[k])
                        )
    elif fam == "F6":
        # noise.noiseset F6: a~U[0.2,0.8], p~U[0.01,0.2], kappa~logU[50,2000]
        an, aw = gl(0.2, 0.8, g[0])
        pn, pw = gl(0.01, 0.2, g[1])
        kn, kw = gl(50.0, 2000.0, g[2], log=True)
        for i, a in enumerate(an):
            for j, p in enumerate(pn):
                for k, kap in enumerate(kn):
                    labs.append(_c2_label(inp, T, a, p, kap, aw[i] + pw[j] + kw[k]))
    elif fam == "COS":
        # F7: c0~logU[0.1,10]; F12: c0~logU[0.05,100]; both c1/c0~U[0,0.5]; independent process/meas;
        # equal training shares (0.025 each) -> weight 1/2 each.
        rn, rw = gl(0.0, 0.5, g[1])
        for fname, lo, hi in (("F7", 0.1, 10.0), ("F12", 0.05, 100.0)):
            cn, cw = gl(lo, hi, g[0], log=True)
            side = [(c0, r, cw[i] + rw[j]) for i, c0 in enumerate(cn) for j, r in enumerate(rn)]
            for cq0, rq, wq in side:
                for cr0, rr, wr in side:
                    lab = _c3cos_label(inp, T, cq0, cq0 * rq, cr0, cr0 * rr, np.log(0.5) + wq + wr)
                    lab["meta"]["family"] = fname
                    labs.append(lab)
    elif fam == "F14":
        # persistence.draw_spec F14: mode in {q, r, async} uniform; levels logU[2,32], up/down 50/50;
        # switch-window order 50/50.
        ln, lwl = gl(2.0, 32.0, g[0], log=True)
        lev = [((1.0, v), w + np.log(0.5)) for v, w in zip(ln, lwl, strict=True)] + [
            ((v, 1.0), w + np.log(0.5)) for v, w in zip(ln, lwl, strict=True)
        ]
        one = [((1.0, 1.0), 0.0)]
        for mode, qs, rs in (("q", lev, one), ("r", one, lev), ("async", lev, lev)):
            for ql, wq in qs:
                for rl, wr in rs:
                    for qf in (True, False):
                        labs.append(
                            _c3step_label(
                                inp,
                                T,
                                ql,
                                rl,
                                qf,
                                np.log(1 / 3) + wq + wr + np.log(0.5),
                                dict(mode=mode, q_levels=ql, r_levels=rl, q_first=qf),
                            )
                        )
    return labs


# ---------------------------------------------------------------------------
# Family-unknown multi-model library (Task 2): union of structural models weighted by Fast mix shares
# ---------------------------------------------------------------------------

# balanced_persistence shares (policykf.datagen.data.train_mix) for representable families; F3/F4/F5/F8/F11 omitted.
LIB_SHARES = {
    "F9": 0.20,
    "F1": 0.05,
    "F2": 0.05,
    "F10": 0.05,
    "F13": 0.15,
    "F7": 0.025,
    "F12": 0.025,
    "F14": 0.05,
    "F6": 0.05,
}
LIB_GRIDS = {
    "deploy": {"iid": (2, 2), "F13": "small", "COS": "small", "F14": "tiny", "F6": "small"},
    "ref": {"iid": (3, 3), "F13": "ref", "COS": "ref", "F14": "ref", "F6": "ref"},
}


def _iid_label(inp, T, pq, kq, pr, kr, lw, meta):
    """i.i.d. block two-point mixture (F1/F2/F9/F10 mixture part): independent side indicators, mode k=2*i_q+i_r."""
    piq, pir = np.array([1 - pq, pq]), np.array([1 - pr, pr])
    pik = np.kron(piq, pir)
    Qm = np.stack([inp.Q0 * (kq if k // 2 else 1.0) for k in range(4)])
    Rm = np.stack([inp.R0 * (kr if k % 2 else 1.0) for k in range(4)])
    return dict(
        F=inp.F,
        Qm=Qm,
        Rm=Rm,
        qsc=np.ones(T),
        rsc=np.ones(T),
        logA=np.broadcast_to(_log(pik)[None, None, :], (T, 4, 4)).copy(),
        logpi0=_log(pik),
        lw0=lw,
        meta=meta,
    )


def _pad4(lab: dict) -> dict:
    """Pad a K=1 label to 4 modes (zero probability on modes 1..3) so it shares a bank with 4-mode families."""
    T = lab["qsc"].shape[0]
    la = np.full((T, 4, 4), -np.inf)
    la[:, :, 0] = 0.0
    return dict(
        lab,
        Qm=np.repeat(lab["Qm"], 4, axis=0),
        Rm=np.repeat(lab["Rm"], 4, axis=0),
        logA=la,
        logpi0=np.array([0.0, -np.inf, -np.inf, -np.inf]),
    )


def library_banks(inp: FilterInput, T: int, level: str) -> tuple[Bank, Bank, float, float]:
    """Return (4D sub-bank A, 6D augmented sub-bank B, log_prior A, log_prior B) normalized over library shares."""
    from policykf_bench.baselines.bayes_ref.prior import p_nodes

    grids = LIB_GRIDS[level]
    tot = sum(LIB_SHARES.values())
    labs = []
    # i.i.d. classes: p~U[0.01,0.2], kappa~logU[50,2000] (noise._draw_mix), per side for F9/F1/F2/F10
    Kp, Kk = grids["iid"]
    pn, pw = p_nodes(Kp)
    kn, kw = gl(50.0, 2000.0, Kk, log=True)
    side = [(p, k, pw[i] + kw[j]) for i, p in enumerate(pn) for j, k in enumerate(kn)]
    none = [(0.0, 1.0, 0.0)]
    for fam, qs, rs in (
        ("F9", none, none),
        ("F1", none, side),
        ("F2", side, none),
        ("F10", side, side),
    ):
        for pq, kq, wq in qs:
            for pr, kr, wr in rs:
                labs.append(
                    _iid_label(
                        inp,
                        T,
                        pq,
                        kq,
                        pr,
                        kr,
                        np.log(LIB_SHARES[fam] / tot) + wq + wr,
                        dict(family=fam, pq=pq, kq=kq, pr=pr, kr=kr),
                    )
                )
    for fam, share in (("F13", LIB_SHARES["F13"]), ("F14", LIB_SHARES["F14"])):
        for lab in _prior_labels(fam, inp, T, grids[fam]):
            lab["lw0"] = lab["lw0"] + np.log(share / tot)
            lab["meta"] = dict(lab["meta"], family=fam)
            labs.append(lab)
    for lab in _prior_labels("COS", inp, T, grids["COS"]):
        lab["lw0"] = lab["lw0"] + np.log((LIB_SHARES["F7"] + LIB_SHARES["F12"]) / tot)
        labs.append(_pad4(lab))
    labsB = []
    for lab in _prior_labels("F6", inp, T, grids["F6"]):
        lab["lw0"] = lab["lw0"] + np.log(LIB_SHARES["F6"] / tot)
        lab["meta"] = dict(lab["meta"], family="F6")
        labsB.append(lab)
    wA = np.logaddexp.reduce([lab["lw0"] for lab in labs])
    wB = np.logaddexp.reduce([lab["lw0"] for lab in labsB])
    return _build(inp, T, labs), _build(inp, T, labsB), float(wA), float(wB)


__all__ = [
    "Bank",
    "CONDITIONS",
    "PRIOR_GRIDS",
    "SEED_TAG",
    "T_VALUES",
    "cell_id",
    "cells",
    "generate",
    "gl",
    "prior_family",
    "rgen_bank",
    "rprior_bank",
]
