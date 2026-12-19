"""Register the O-library in this process only; reuses original scheduling, random chunking, turn windows, and truth recursion."""

import csv
import json
import os
import time

import generate
import generate_u678 as base
import numpy as np
import preview

from policykf_bench.baselines.bayes_ref import oof

ROOT = preview.ROOT
FORMAL = preview.FORMAL
OUT = ROOT / "derived" / ("o-pool" if FORMAL else "o-pool-preview")
# evaluate.init_vb passes ROOT to P3's Octave adapter, whose temp directory is fixed at ROOT/scratch/tmp.
preview.ROOT = preview.U678 = preview.OUT = OUT
preview.SCRATCH = OUT / "scratch"
generate.N = N = 1000 if FORMAL else 16
O = {
    key.split("_")[0]: generate.OOF_CONDITIONS[key]
    for key in (
        "O1a_t_meas_nu3",
        "O1b_t_nu15_proc_t3",
        "O2a_corr07",
        "O2b_corr095",
        "O3a_turn_mild",
        "O3b_turn_hard",
        "O4a_range_R_mild",
        "O4b_range_R_strong",
    )
}
base.LIB["O"] = tuple(O)
NEW = {kind + "-O": dict(kind=kind, library="O") for kind in ("U6_chain", "U7_stack", "U8_onoff")}
ALL = {**generate.CONDITIONS, **base.CONDITIONS, **NEW}
CELLS = {f"OOFU-{name}_T{T}": (name, T) for name in NEW for T in oof.T_VALUES}
INDEX = {cell: 2 * list(ALL).index(name) + int(T == 1000) for cell, (name, T) in CELLS.items()}


def chunk(condition, T, B, rng, model):
    selected, active = base.schedule(condition["kind"], "O", B, T, rng)
    gates = dict(zip(O, active.transpose(2, 0, 1)))
    w = rng.standard_normal((B, T, model.nx)) @ np.linalg.cholesky(model.Q0).T
    v = rng.standard_normal((B, T, model.nz)) @ np.linalg.cholesky(model.R0).T
    q, r = np.ones_like(w), np.ones_like(v)
    for name in ("O1a", "O1b"):
        gate = gates[name]
        for side, scale in (("meas", r), ("proc", q)):
            nu = O[name]["nu_" + side]
            if nu is not None:
                scale[gate] /= rng.gamma(nu / 2, 2 / nu, size=gate.sum())[:, None]

    s = np.sqrt(np.diag(model.R0))
    for name in ("O2a", "O2b"):
        gate, c = gates[name], O[name]
        # Take only the first correlated base from the library when simultaneous; multiply all independent contamination variance scales.
        use = gate if name == "O2a" else gate & ~gates["O2a"]
        corr = np.array([[1.0, c["rho"]], [c["rho"], 1.0]])
        Lc = np.linalg.cholesky(s[:, None] * corr * s[None, :])
        v[use] = (v[use] / s) @ Lc.T
        contam = rng.random(gate.sum()) < c["p"]
        r[gate] *= np.where(contam, c["kappa"], 1.0)[:, None]

    omega = base.turn_rates(gates["O3a"], O["O3a"], T, rng)
    omega += base.turn_rates(gates["O3b"], O["O3b"], T, rng)
    turns = omega != 0
    x_true = generate.propagate(model, w * np.sqrt(q), turns, omega)
    for name in ("O4a", "O4b"):
        gate = gates[name]
        sc = 1 + np.linalg.norm(x_true[gate, :2], axis=-1) / O[name]["d0"]
        r[gate] *= sc[:, None] ** 2
    z = x_true @ model.H.T + v * np.sqrt(r)
    x0_hat = model.x0[None] + rng.standard_normal((B, model.nx)) @ np.linalg.cholesky(model.P0).T
    return dict(
        x_true=x_true,
        z=z,
        x0_hat=x0_hat,
        label_active=active,
        label_selected=selected,
        label_turn=turns,
    )


def work(cell):
    from native_home_common import save

    start = time.monotonic()
    name, T = CELLS[cell]
    oof.POOLS["U"] = generate.POOL_CODE
    oof.CONDITIONS = ALL
    oof._chunk = chunk
    arrays = oof.generate(name, T, "U", N)
    save(OUT / "data" / f"{cell}.npz", label_names=np.array(list(O)), **arrays)
    return dict(cell=cell, pid=os.getpid(), seconds=time.monotonic() - start)


def audit(cell):
    name, T = CELLS[cell]
    with np.load(OUT / "data" / f"{cell}.npz") as f:
        names = f["label_names"].tolist()
        selected, active, turn = (f["label_" + k] for k in ("selected", "active", "turn"))
        assert names == list(O) and json.loads(f["condition_json"].item())["library"] == "O"
        assert selected.shape == (N, len(O)) and active.shape == (N, T, len(O))
        assert selected.dtype == active.dtype == turn.dtype == bool and turn.shape == (N, T)
        assert not (active & ~selected[:, None]).any()
        assert not (
            turn & ~(active[:, :, names.index("O3a")] | active[:, :, names.index("O3b")])
        ).any()
        for key, shape in (("x_true", (N, T, 4)), ("z", (N, T, 2)), ("x0_hat", (N, 4))):
            arr = f[key]
            assert arr.shape == shape and np.isfinite(arr).all()
    counts, simultaneous = selected.sum(1), active.sum(2)
    if name.startswith("U6"):
        assert np.isin(counts, [4, 5, 6]).all() and (active.sum(1)[selected] >= T // 10).all()
        assert simultaneous.min() >= 1 and simultaneous.max() <= 2
    elif name.startswith("U7"):
        assert (counts == 4).all() and (active == selected[:, None]).all()
    else:
        assert (counts == 6).all() and simultaneous.max() <= 4
    print(cell, "O-only", N, "selected", selected.sum(), "active_steps", active.sum())
    return [
        dict(
            cell=cell,
            mechanism=k,
            selected=int(selected[:, j].sum()),
            ever_active=int(active[:, :, j].any(1).sum()),
            active_steps=int(active[:, :, j].sum()),
        )
        for j, k in enumerate(names)
    ]


if __name__ == "__main__":
    preview.run_batch("generation", work, [(c,) for c in CELLS], 6, out=OUT)
    rows = [row for cell in CELLS for row in audit(cell)]
    with (OUT / "label-counts.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
