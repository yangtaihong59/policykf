"""OOFU preview generator. Pools and _chunk are injected only inside generation workers."""

from pathlib import Path

import numpy as np
from preview import FORMAL

from policykf.datagen.noise import NoiseSpec, noisegen
from policykf_bench.baselines.bayes_ref import oof

CONDITIONS = {
    "U1_seq_t_corr_turn": {"parts": ("O1a_t_meas_nu3", "O2a_corr07", "O3a_turn_mild")},
    "U2_seq_f13_range_t": {"parts": ("F13", "O4a_range_R_mild", "O1b_t_nu15_proc_t3")},
    "U3_sim_turn_f6": {"parts": ("O3b_turn_hard", "F6")},
    "U4_sim_corr_range": {"parts": ("O2a_corr07", "O4a_range_R_mild")},
    "U5_sim_f13_f7": {"parts": ("F13", "F7")},
}
OOF_CONDITIONS = oof.CONDITIONS
N, POOL_CODE = (1000, 0xD2) if FORMAL else (64, 0xD1)
CELLS = {f"OOFU-{name}_T{T}": (name, T) for name in CONDITIONS for T in oof.T_VALUES}


def training_noise(name, model, T, B, rng):
    return noisegen(NoiseSpec(*oof.COMBO_SPECS[name]), model, T, B, rng)


def propagate(model, w, turns, omega):
    B, T = w.shape[:2]
    x_true = np.empty((B, T, 4))
    x = np.broadcast_to(model.x0, (B, 4)).copy()
    for k in range(T):
        turn = turns[:, k, None]
        if turn.any():
            A, rot = oof._ct(omega[:, k])
            vel = x[:, 2:]
            pos = x[:, :2] + np.where(turn, np.einsum("bij,bj->bi", A, vel), vel)
            vel = np.where(turn, np.einsum("bij,bj->bi", rot, vel), vel)
            x = np.concatenate([pos, vel], axis=1)
        else:
            x = x @ model.F.T
        x = x + w[:, k]
        x_true[:, k] = x

    return x_true


def chunk(condition, T, B, rng, model):
    w = rng.standard_normal((B, T, 4)) @ np.linalg.cholesky(model.Q0).T
    v = rng.standard_normal((B, T, 2)) @ np.linalg.cholesky(model.R0).T
    labels = {}
    turns = np.zeros((B, T), dtype=bool)
    omega = np.zeros((B, T))
    ranges = []

    def apply(name, a, b, nturn):
        if name == "F13" or name == "F6":
            noise = training_noise(name, model, b - a, B, rng)
            w[:, a:b], v[:, a:b] = noise.w, noise.v
            mask = np.zeros((B, T, model.nz), dtype=bool)
            mask[:, a:b] = noise.meas_contam
            labels[f"{name.lower()}_meas_contam"] = mask
            return
        c = OOF_CONDITIONS[name]
        shape = (B, b - a)
        if c["kind"] == "t":
            for side, field in (("meas", v), ("proc", w)):
                nu = c[f"nu_{side}"]
                if nu is not None:
                    lam = rng.gamma(nu / 2, 2 / nu, size=shape)
                    field[:, a:b] /= np.sqrt(lam)[..., None]
                    field_label = np.ones((B, T), dtype=np.float32)
                    field_label[:, a:b] = lam
                    labels[f"lambda_{side}"] = field_label
        elif c["kind"] == "corr":
            s = np.sqrt(np.diag(model.R0))
            corr = np.array([[1, c["rho"]], [c["rho"], 1]])
            Lc = np.linalg.cholesky(s[:, None] * corr * s[None, :])
            contaminated = rng.random(shape) < c["p"]
            v[:, a:b] = np.sqrt(np.where(contaminated, c["kappa"], 1))[..., None] * (
                rng.standard_normal((*shape, model.nz)) @ Lc.T
            )
            mask = np.zeros((B, T), dtype=bool)
            mask[:, a:b] = contaminated
            labels["meas_contam"] = mask
        elif c["kind"] == "turn":
            edges = np.linspace(a, b, nturn + 1).astype(int)
            for i in range(B):
                for lo, hi in zip(edges[:-1], edges[1:]):
                    length = min(int(rng.integers(20, 61)), hi - lo)
                    start = int(rng.integers(lo, hi - length + 1))
                    rate = rng.choice([-1.0, 1.0]) * rng.uniform(c["w_lo"], c["w_hi"])
                    turns[i, start : start + length] = True
                    omega[i, start : start + length] = rate
            labels["turn"] = turns
            labels["omega"] = omega.astype(np.float32)
        elif c["kind"] == "range":
            ranges.append((a, b, c["d0"]))

    parts = condition["parts"]
    nturn = 2 if T == 200 else 6
    if len(parts) == 3:
        edges = np.linspace(0, T, 4).astype(int)
        seg = np.empty(T, dtype=np.int64)
        for j, (name, a, b) in enumerate(zip(parts, edges[:-1], edges[1:])):
            apply(name, a, b, max(1, round(nturn / 3)))
            seg[a:b] = j
        labels["segment"] = np.broadcast_to(seg, (B, T)).copy()
    elif parts == ("F13", "F7"):
        f7 = training_noise("F7", model, T, B, rng)
        f13 = training_noise("F13", model, T, B, rng)
        w, v = f7.w, f7.v * np.sqrt(f13.r_scale)
        labels["f13_meas_contam"] = f13.meas_contam
        labels["f7_q_scale"] = f7.q_scale.astype(np.float32)
        labels["f7_r_scale"] = f7.r_scale.astype(np.float32)
    else:
        for name in parts:
            apply(name, 0, T, nturn)

    x_true = propagate(model, w, turns, omega)
    for a, b, d0 in ranges:
        sc = 1 + np.linalg.norm(x_true[:, a:b, :2], axis=-1) / d0
        v[:, a:b] *= sc[..., None]
        r_scale = np.ones((B, T), dtype=np.float32)
        r_scale[:, a:b] = sc**2
        labels["r_scale"] = r_scale
    z = x_true @ model.H.T + v
    x0_hat = model.x0[None] + rng.standard_normal((B, 4)) @ np.linalg.cholesky(model.P0).T
    return dict(
        x_true=x_true,
        z=z,
        x0_hat=x0_hat,
        **{f"label_{key}": value for key, value in labels.items()},
    )


def work(cell, directory):
    import os
    import time

    from native_home_common import save

    started = time.monotonic()
    name, T = CELLS[cell]
    oof.POOLS["U"] = POOL_CODE
    oof.CONDITIONS = CONDITIONS
    oof._chunk = chunk
    arrays = oof.generate(name, T, "U", N)
    path = Path(directory) / f"{cell}.npz"
    save(path, **arrays)
    return dict(path=str(path), cell=cell, pid=os.getpid(), seconds=time.monotonic() - started)


if __name__ == "__main__":
    from preview import OUT, run_batch

    OUT.mkdir(parents=True, exist_ok=True)
    run_batch("generation", work, [(cell, OUT / "data") for cell in CELLS], len(CELLS))
