"""Multi-mechanism switches, composition, and U6-U8 preview pool injection."""

import os
import time

import generate
import numpy as np
from generate import CONDITIONS as EARLIER
from generate import OOF_CONDITIONS, POOL_CODE, N, propagate
from preview import FORMAL, U678, run_batch

from policykf.datagen.noise import _temporal_markov_mask, noisegen, noiseset
from policykf_bench.baselines.bayes_ref import oof

S = ("F1", "F2", "F5", "F6", "F7", "F8", "F13", "F14")
O = {
    key.split("_")[0]: OOF_CONDITIONS[key]
    for key in (
        "O1a_t_meas_nu3",
        "O1b_t_nu15_proc_t3",
        "O2a_corr07",
        "O3a_turn_mild",
        "O4a_range_R_mild",
    )
}
LIB = {"S": S, "A": S + tuple(O)}
CONDITIONS = {
    f"{kind}-{lib}": dict(kind=kind, library=lib)
    for kind in ("U6_chain", "U7_stack", "U8_onoff")
    for lib in LIB
}
CELLS = {f"OOFU-{name}_T{T}": (name, T) for name in CONDITIONS for T in oof.T_VALUES}
if FORMAL:
    CELLS = {**generate.CELLS, **CELLS}


def schedule(kind, lib, B, T, rng):
    M = len(LIB[lib])
    selected = np.zeros((B, M), bool)
    active = np.zeros((B, T, M), bool)
    for i, a in enumerate(active):
        if kind == "U6_chain":
            k = int(rng.integers(4, 7))
            order = rng.choice(M, k, replace=False)
            m = T // 10
            cuts = np.sort(rng.integers(0, T - k * m + 1, k - 1))
            edges = np.r_[0, cuts + m * np.arange(1, k), T]
            lengths = np.diff(edges)
            overlap = (rng.uniform(0, 0.2, k - 1) * np.minimum(lengths[:-1], lengths[1:])).astype(
                int
            )
            for j, stop in enumerate(edges[1:] + np.r_[overlap, 0]):
                a[edges[j] : stop, order[j]] = True
        elif kind == "U7_stack":
            order = rng.choice(M, 4, replace=False)
            while lib == "A" and (order < len(S)).all():
                order = rng.choice(M, 4, replace=False)
            a[:, order] = True
        else:
            order = rng.choice(M, 6, replace=False)
            gates = _temporal_markov_mask(rng, np.full(6, 1 / 3), np.full(6, T / 8), T).T
            for t in np.flatnonzero(gates.sum(1) > 4):
                on = np.flatnonzero(gates[t])
                gates[t, rng.choice(on, len(on) - 4, replace=False)] = False
            a[:, order] = gates
        selected[i, order] = True
    return selected, active


def turn_rates(gate, c, T, rng):
    omega = np.zeros(gate.shape)
    nturn = 2 if T == 200 else 6
    for i, mask in enumerate(gate):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        for a, b in edges.reshape(-1, 2):
            n = max(1, round(nturn * (b - a) / T))
            bounds = np.linspace(a, b, n + 1).astype(int)
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                length = min(int(rng.integers(20, 61)), hi - lo)
                start = int(rng.integers(lo, hi - length + 1))
                rate = rng.choice([-1.0, 1.0]) * rng.uniform(c["w_lo"], c["w_hi"])
                omega[i, start : start + length] = rate
    return omega


def chunk(condition, T, B, rng, model):
    lib = condition["library"]
    selected, active = schedule(condition["kind"], lib, B, T, rng)
    masks = dict(zip(LIB[lib], active.transpose(2, 0, 1)))
    w = rng.standard_normal((B, T, model.nx)) @ np.linalg.cholesky(model.Q0).T
    Lr = np.linalg.cholesky(model.R0)
    v = rng.standard_normal((B, T, model.nz)) @ Lr.T
    q, r, bias = np.ones_like(w), np.ones_like(v), np.zeros_like(v)
    omega = np.zeros((B, T))
    for j, name in enumerate(S):
        ids = np.flatnonzero(selected[:, j])
        if not len(ids):
            continue
        specs = [noiseset(name, rng, model, T) for _ in ids]
        noise = noisegen(specs, model, T, len(ids), rng)
        gate = masks[name][ids]
        rows, t = np.nonzero(gate)
        idx = ids[rows], t
        if name == "F5":
            bias[idx] = noise.bias_true[gate]
        elif name == "F6":
            v[idx] = noise.v[gate]
        elif name == "F8":
            # On steps already covered by F6, apply only F8's anomalous-channel 1/lam to avoid double-scaling the base.
            overlap = masks["F6"][idx]
            v[idx] = np.where(overlap[:, None], v[idx], noise.v[gate])
            r[idx] *= np.where(overlap[:, None], noise.r_scale[gate], 1.0)
        else:
            q[idx] *= noise.q_scale[gate]
            r[idx] *= noise.r_scale[gate]

    if lib == "A":
        for name in ("O1a", "O1b"):
            gate = masks[name]
            for side, scale in (("meas", r), ("proc", q)):
                nu = O[name]["nu_" + side]
                if nu is not None:
                    lam = rng.gamma(nu / 2, 2 / nu, size=gate.sum())
                    scale[gate] /= lam[:, None]
        gate, c = masks["O2a"], O["O2a"]
        s = np.sqrt(np.diag(model.R0))
        corr = np.array([[1.0, c["rho"]], [c["rho"], 1.0]])
        Lc = np.linalg.cholesky(s[:, None] * corr * s[None, :])
        v[gate] = (v[gate] / s) @ Lc.T
        contam = rng.random(gate.sum()) < c["p"]
        r[gate] *= np.where(contam, c["kappa"], 1.0)[:, None]
        omega = turn_rates(masks["O3a"], O["O3a"], T, rng)

    turns = omega != 0
    x_true = propagate(model, w * np.sqrt(q), turns, omega)
    labels = dict(label_active=active, label_selected=selected)
    if lib == "A":
        gate = masks["O4a"]
        sc = 1 + np.linalg.norm(x_true[gate, :2], axis=-1) / O["O4a"]["d0"]
        r[gate] *= sc[:, None] ** 2
        labels["label_turn"] = turns
    z = x_true @ model.H.T + v * np.sqrt(r) + bias
    x0_hat = model.x0[None] + rng.standard_normal((B, model.nx)) @ np.linalg.cholesky(model.P0).T
    return dict(x_true=x_true, z=z, x0_hat=x0_hat, **labels)


def work(cell):
    from native_home_common import save

    if cell in generate.CELLS:
        return generate.work(cell, U678 / "data")
    started = time.monotonic()
    name, T = CELLS[cell]
    oof.POOLS["U"] = POOL_CODE
    oof.CONDITIONS = {**EARLIER, **CONDITIONS}
    oof._chunk = chunk
    arrays = oof.generate(name, T, "U", N)
    names = LIB[CONDITIONS[name]["library"]]
    save(U678 / "data" / f"{cell}.npz", label_names=np.asarray(names), **arrays)
    return dict(cell=cell, pid=os.getpid(), seconds=time.monotonic() - started)


if __name__ == "__main__":
    U678.mkdir(parents=True, exist_ok=True)
    run_batch("generation", work, [(cell,) for cell in CELLS], len(CELLS), out=U678)
