"""Out-of-family noise conditions (out-of-family-contract.md §2, frozen): data generation and oracle-model reference.

Generation uses only the nominal policykf.datagen.model.trackset() model; O6 compositional extrapolation
reuses training families from policykf.datagen.noise.noisegen.
Random stream: SeedSequence([OOF_TAG, pool_code, condition_idx, T, chunk_idx]), 64 trajectories per chunk.
"""

from __future__ import annotations

import json

import numpy as np

from policykf_bench.baselines.bayes_ref.inputs import FilterInput

OOF_TAG = 0x4F4F464556414C30  # ASCII "OOFEVAL0"
POOLS = {"A": 0xA1, "B": 0xB1}
GEN_CHUNK = 64
T_VALUES = (200, 1000)

# Frozen condition metadata serialized verbatim into `condition_json` inside generated NPZ pools.
# Legacy Unicode-escaped label strings are preserved verbatim to match SHA-256 digests in pools.manifest.json.
CONDITIONS: dict[str, dict] = {
    "O1a_t_meas_nu3": dict(
        kind="t", nu_meas=3.0, nu_proc=None, label="\u65cf\u5916\uff08\u4e0e F8 \u76f8\u90bb\uff09"
    ),
    "O1b_t_nu15_proc_t3": dict(kind="t", nu_meas=1.5, nu_proc=3.0, label="\u65cf\u5916"),
    "O2a_corr07": dict(kind="corr", rho=0.7, p=0.1, kappa=300.0, label="\u65cf\u5916"),
    "O2b_corr095": dict(kind="corr", rho=0.95, p=0.1, kappa=300.0, label="\u65cf\u5916"),
    "O3a_turn_mild": dict(
        kind="turn",
        w_lo=0.02,
        w_hi=0.05,
        label="\u65cf\u5916\uff08\u52a8\u529b\u5b66\u5931\u914d\uff09",
    ),
    "O3b_turn_hard": dict(
        kind="turn",
        w_lo=0.08,
        w_hi=0.15,
        label="\u65cf\u5916\uff08\u52a8\u529b\u5b66\u5931\u914d\uff09",
    ),
    "O4a_range_R_mild": dict(
        kind="range",
        d0=2000.0,
        label="\u65cf\u5916\uff08\u4e0e F12/F14 \u5c3a\u5ea6\u65cf\u76f8\u90bb\uff09",
    ),
    "O4b_range_R_strong": dict(kind="range", d0=500.0, label="\u65cf\u5916"),
    "O5a_ghost_mild": dict(kind="ghost", p_start=0.02, k=5, amp=100.0, label="\u8fb9\u754c"),
    "O5b_ghost_strong": dict(kind="ghost", p_start=0.02, k=20, amp=300.0, label="\u8fb9\u754c"),
    "O6a_combo2": dict(
        kind="combo",
        parts=("F13", "F6"),
        label="\u7ec4\u5408\u5916\u63a8\uff08\u4e0d\u7b97\u65cf\u5916\uff09",
    ),
    "O6b_combo3": dict(
        kind="combo",
        parts=("F13", "F6", "F7"),
        label="\u7ec4\u5408\u5916\u63a8\uff08\u4e0d\u7b97\u65cf\u5916\uff09",
    ),
}
COMBO_SPECS = {
    "F13": ("F13", dict(p=0.1, length=20.0, kappa=1000.0, side="meas")),
    "F6": ("F6", dict(a=0.5, p=0.05, kappa=100.0)),
    "F7": ("F7", dict(cq0=3.0, cq1=1.5, cr0=0.3, cr1=0.15)),
}


def cells() -> list[tuple[str, int]]:
    return [(c, T) for c in CONDITIONS for T in T_VALUES]


def cell_id(cond: str, T: int) -> str:
    return f"{cond}_T{T}"


def _ct(omega: np.ndarray):
    """Exact discrete-time coordinated turn (T=1 s): position increment matrix and velocity rotation matrix for omega [B]."""
    w = np.where(np.abs(omega) < 1e-9, 1e-9, omega)
    s, c = np.sin(w), np.cos(w)
    A = np.stack([np.stack([s / w, -(1 - c) / w], -1), np.stack([(1 - c) / w, s / w], -1)], -2)
    Rot = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    return A, Rot


def _chunk(cond: dict, T: int, B: int, rng: np.random.Generator, model) -> dict:
    Lq = np.linalg.cholesky(model.Q0)
    Lr = np.linalg.cholesky(model.R0)
    kind = cond["kind"]
    lab = {}
    x0 = np.broadcast_to(model.x0, (B, 4)).copy()
    if kind == "combo":
        from policykf.datagen.noise import NoiseSpec, noisegen

        parts = cond["parts"]
        bounds = np.linspace(0, T, len(parts) + 1).astype(int)
        w = np.empty((B, T, 4))
        v = np.empty((B, T, 2))
        seg = np.empty(T, dtype=np.int64)
        for j, name in enumerate(parts):
            fam, params = COMBO_SPECS[name]
            nr = noisegen(NoiseSpec(fam, params), model, T, B, rng)
            a, b = bounds[j], bounds[j + 1]
            w[:, a:b], v[:, a:b], seg[a:b] = nr.w[:, a:b], nr.v[:, a:b], j
        lab["segment_family"] = np.broadcast_to(seg, (B, T)).copy()
    else:
        w = rng.standard_normal((B, T, 4)) @ Lq.T
        v = rng.standard_normal((B, T, 2)) @ Lr.T
    if kind == "t":
        lam = rng.gamma(cond["nu_meas"] / 2, 2 / cond["nu_meas"], size=(B, T))
        v = v / np.sqrt(lam)[..., None]
        lab["lambda_meas"] = lam.astype(np.float32)
        if cond["nu_proc"]:
            lw = rng.gamma(cond["nu_proc"] / 2, 2 / cond["nu_proc"], size=(B, T))
            w = w / np.sqrt(lw)[..., None]
            lab["lambda_proc"] = lw.astype(np.float32)
    elif kind == "corr":
        rho = cond["rho"]
        s = np.sqrt(np.diag(model.R0))
        Lc = np.linalg.cholesky(s[:, None] * np.array([[1, rho], [rho, 1]]) * s[None, :])
        cont = rng.random((B, T)) < cond["p"]
        v = np.sqrt(np.where(cont, cond["kappa"], 1.0))[..., None] * (
            rng.standard_normal((B, T, 2)) @ Lc.T
        )
        lab["meas_contam"] = cont
    # Ground-truth state rollout
    x_true = np.empty((B, T, 4))
    x = x0.copy()
    turn = np.zeros((B, T), dtype=bool)
    omega_t = np.zeros((B, T))
    if kind == "turn":
        nseg = 2 if T == 200 else 6
        edges = np.linspace(0, T, nseg + 1).astype(int)
        for b in range(B):
            for j in range(nseg):
                L = int(rng.integers(20, 61))
                lo, hi = edges[j], edges[j + 1]
                L = min(L, hi - lo)
                st = int(rng.integers(lo, hi - L + 1))
                om = float(rng.choice([-1.0, 1.0]) * rng.uniform(cond["w_lo"], cond["w_hi"]))
                turn[b, st : st + L] = True
                omega_t[b, st : st + L] = om
    for k in range(T):
        if kind == "turn" and turn[:, k].any():
            A, Rot = _ct(omega_t[:, k])
            vel = x[:, 2:]
            pos = x[:, :2] + np.where(turn[:, k, None], np.einsum("bij,bj->bi", A, vel), vel)
            vel = np.where(turn[:, k, None], np.einsum("bij,bj->bi", Rot, vel), vel)
            x = np.concatenate([pos, vel], 1)
        else:
            x = x @ model.F.T
        x = x + w[:, k]
        x_true[:, k] = x
    if kind == "turn":
        lab["turn"] = turn
        lab["omega"] = omega_t.astype(np.float32)
    if kind == "range":
        sc = 1.0 + np.linalg.norm(x_true[..., :2], axis=-1) / cond["d0"]
        v = v * sc[..., None]
        lab["r_scale"] = (sc**2).astype(np.float32)
    z = x_true @ model.H.T + v
    if kind == "ghost":
        phi = rng.uniform(0, 2 * np.pi, size=B)
        d = cond["amp"] * np.stack([np.cos(phi), np.sin(phi)], -1)
        burst = np.zeros((B, T), dtype=bool)
        left = np.zeros(B, dtype=np.int64)
        u = rng.random((B, T))
        for k in range(T):
            start = (left == 0) & (u[:, k] < cond["p_start"])
            left = np.where(start, cond["k"], left)
            burst[:, k] = left > 0
            left = np.maximum(left - 1, 0)
        z = z + burst[..., None] * d[:, None, :]
        lab["burst"] = burst
        lab["offset"] = d
    x0_hat = model.x0[None] + rng.standard_normal((B, 4)) @ np.linalg.cholesky(model.P0).T
    return dict(x_true=x_true, z=z, x0_hat=x0_hat, **{f"label_{k}": v for k, v in lab.items()})


def generate(cond_name: str, T: int, pool: str, n: int) -> dict[str, np.ndarray]:
    from policykf.datagen.model import trackset

    model = trackset()
    ci = list(CONDITIONS).index(cond_name)
    parts = []
    for b0 in range(0, n, GEN_CHUNK):
        B = min(GEN_CHUNK, n - b0)
        rng = np.random.default_rng(
            np.random.SeedSequence([OOF_TAG, POOLS[pool], ci, T, b0 // GEN_CHUNK])
        )
        parts.append(_chunk(CONDITIONS[cond_name], T, B, rng, model))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    for k in ("F", "H", "Q0", "R0", "P0", "x0"):
        out[f"model_{k}"] = getattr(model, k)
    out["condition_json"] = np.array(
        json.dumps(dict(name=cond_name, T=T, pool=pool, **CONDITIONS[cond_name]), default=list)
    )
    return out


# ---------------------------------------------------------------------------
# oracle-model (knows the true out-of-family mechanism; bounds available headroom)
# ---------------------------------------------------------------------------


def _gamma_nodes(nu: float, K: int):
    from scipy.special import gamma as G
    from scipy.special import roots_genlaguerre

    x, w = roots_genlaguerre(K, nu / 2 - 1)
    return (2 / nu) * x, w / G(nu / 2)


def oracle_run(cond_name: str, inp: FilterInput, K: int = 8, L: int = 1):
    """O1: Gaussian sum via K-point generalized Gauss-Laguerre quadrature on lambda (i.i.d. modes);
    O2: known correlated R with outlier mixture; O4: known range-dependent R evaluated at the
    one-step predicted position (approximate). Returns None for other conditions."""
    from policykf_bench.baselines.bayes_ref import kernels_gsm, temporal

    c = CONDITIONS[cond_name]
    T = inp.z.shape[0]
    if c["kind"] == "range":
        x, P = inp.x0_hat.copy(), inp.P0.copy()
        xs, Ps = np.empty((T, 4)), np.empty((T, 4, 4))
        for k in range(T):
            x = inp.F @ x
            P = inp.F @ P @ inp.F.T + inp.Q0
            R = inp.R0 * (1 + np.linalg.norm(x[:2]) / c["d0"]) ** 2
            S = inp.H @ P @ inp.H.T + R
            G = P @ inp.H.T @ np.linalg.inv(S)
            x = x + G @ (inp.z[k] - inp.H @ x)
            P = P - G @ inp.H @ P
            P = 0.5 * (P + P.T)
            xs[k], Ps[k] = x, P
        return xs, Ps
    if c["kind"] == "t":
        lm, wm = _gamma_nodes(c["nu_meas"], K)
        if c["nu_proc"]:
            lp, wp = _gamma_nodes(c["nu_proc"], max(2, K // 2))
        else:
            lp, wp = np.ones(1), np.ones(1)
        modes = [
            (1 / a, 1 / b, np.log(wa) + np.log(wb))
            for a, wa in zip(lp, wp, strict=True)
            for b, wb in zip(lm, wm, strict=True)
        ]
        Qm = np.stack([inp.Q0 * q for q, _, _ in modes])
        Rm = np.stack([inp.R0 * r for _, r, _ in modes])
        lpi = np.array([m[2] for m in modes])
    elif c["kind"] == "corr":
        s = np.sqrt(np.diag(inp.R0))
        Rr = s[:, None] * np.array([[1, c["rho"]], [c["rho"], 1]]) * s[None, :]
        Qm = np.stack([inp.Q0, inp.Q0])
        Rm = np.stack([Rr, c["kappa"] * Rr])
        lpi = np.log([1 - c["p"], c["p"]])
    else:
        return None
    lpi = lpi - np.logaddexp.reduce(lpi)
    Kk = len(lpi)
    lab = dict(
        F=inp.F,
        Qm=Qm,
        Rm=Rm,
        qsc=np.ones(T),
        rsc=np.ones(T),
        logA=np.broadcast_to(lpi[None, None, :], (T, Kk, Kk)).copy(),
        logpi0=lpi,
        lw0=0.0,
        meta={},
    )
    bank = temporal._build(inp, T, [lab])
    x, P = np.empty((T, 4)), np.empty((T, 4, 4))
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
        1e-16,
        x,
        P,
        np.zeros(T, dtype=np.int64),
        np.zeros(0),
    )
    return x, P
