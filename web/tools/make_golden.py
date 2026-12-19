"""Generate golden numerical verification data from the Python reference implementation.

Covers three fixed scenarios:
  1. clean          -- random CV + nominal Gaussian noise
  2. outlier_shock  -- drawn centripetal Catmull-Rom trajectory + measurement outliers +
                       process shocks + 250-sigma extreme outlier (triggers influence guard)
  3. bias_fault     -- random CV + sensor bias step + overconfident pushed-filter fault

Outputs step-by-step state x [T,4] and covariance P [T,4,4] for all 10 methods
(w16, w32, w64, kf, gpb1, aorkf, ssmkf_s, swrkf, astf, rprior), plus PolicyKF P_rep
and actions (lam/alpha/b/s/log_gamma/guard_changed) in both FP64 and FP32 network modes.

Usage:
    python3 web/tools/make_golden.py [--out web/tests/golden.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numba as nb
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import scenario_ref as demo_scenario  # noqa: E402

from policykf.core.checkpoint import load_checkpoint  # noqa: E402
from policykf.core.run import EvalPush  # noqa: E402
from policykf.core.run import run as policykf_run  # noqa: E402
from policykf.core.state import RunConfig  # noqa: E402
from policykf_bench.baselines.aorkf import aorkf_run, aorkf_update  # noqa: E402
from policykf_bench.baselines.bayes_ref import api as bayes_api  # noqa: E402
from policykf_bench.baselines.bayes_ref import kernels as bayes_kernels  # noqa: E402
from policykf_bench.baselines.kf import kf as kf_step_py  # noqa: E402
from policykf_bench.baselines.ssmkf import (  # noqa: E402
    V_DEFAULT,
    new_ssmkf_1_run,
    new_ssmkf_1_update,
)
from policykf_bench.baselines.stkf import new_stkf_run, new_stkf_update  # noqa: E402
from policykf_bench.baselines.swrkf import swrkf as swrkf_step_py  # noqa: E402
from policykf_bench.baselines.swrkf import swrkf_run  # noqa: E402

CKPTS = {
    "w16": "model-W16-L2-resln-push03-2026311101.pt",
    "w32": "model-W32-L2-resln-push03-2026311101.pt",
    "w64": "model-W64-L2-resln-push03-2026311101.pt",
}

EXAMPLE_WP = [[0, 0], [800, 200], [1500, 900], [2100, 1200]]

SCENARIO_SPECS = [
    (
        "clean",
        dict(
            version=2,
            mode="random_cv",
            T=120,
            traj_seed=101,
            x0_seed=101,
            noise=dict(seed=20261201, cards={}),
            faults={},
            manual=[],
        ),
    ),
    (
        "outlier_shock",
        dict(
            version=2,
            mode="drawn",
            waypoints=EXAMPLE_WP,
            speed=20.0,
            process_nominal=False,
            traj_seed=202,
            x0_seed=202,
            noise=dict(
                seed=20261202,
                cards={
                    "meas_outlier": dict(p=0.10, kappa=1000.0),
                    "proc_shock": dict(p=0.05, kappa=500.0),
                },
            ),
            faults={},
            # Inject a 5000*sigma_R extreme outlier at step 40, saturating the network's lam floor 1e-3 and exercising the influence_cap=100 guard
            manual=[dict(type="outlier", k=40, sigma=5000.0, angle_deg=35.0)],
        ),
    ),
    (
        "bias_fault",
        dict(
            version=2,
            mode="random_cv",
            T=120,
            traj_seed=303,
            x0_seed=303,
            noise=dict(
                seed=20261203,
                cards={
                    "bias_step": dict(t_s=50, mag=4.0, dir="fixed", angle=30.0),
                },
            ),
            faults={
                "push_overconf": dict(t=80, m=10.0, dir="fixed", angle=60.0, c=0.01),
            },
            manual=[],
        ),
    ),
]


def _apply_fault(x: np.ndarray, P: np.ndarray, faults: list[dict], k: int):
    for f in faults:
        if k == f["t"]:
            sh = np.asarray(f["shift"], dtype=np.float64)
            c = float(f["scale"])
            if np.any(sh) or c != 1.0:
                x = x.copy()
                x[..., :2] += sh
                P = P * c
    return x, P


def _run_kf_ref(model, z: np.ndarray, x0_hat: np.ndarray, faults: list[dict]):
    if not faults:
        inp = bayes_api.FilterInput(
            F=model.F,
            H=model.H,
            Q0=model.Q0,
            R0=model.R0,
            P0=model.P0,
            x0_hat=x0_hat,
            z=z,
            source="golden",
        )
        x, P, _ = bayes_api.run("GENERIC", inp, {"kind": "kf_nominal"})
        return x, P
    T = z.shape[0]
    x = x0_hat[None].copy()
    P = model.P0[None].copy()
    xs, Ps = np.empty((T, 4)), np.empty((T, 4, 4))
    for k in range(T):
        x, P = kf_step_py(x, P, model.F, model.H, z[k : k + 1], model.Q0, model.R0)
        P = 0.5 * (P + np.swapaxes(P, -1, -2))
        x, P = _apply_fault(x, P, faults, k)
        xs[k], Ps[k] = x[0], P[0]
    return xs, Ps


@nb.njit
def _gpb_bank_faults_nb(
    z,
    x0,
    P0,
    F,
    Q0,
    R0,
    lab_sq,
    lab_sr,
    lab_lp,
    lab_lw0,
    L,
    prune_rel,
    push_t,
    shift0,
    shift1,
    pscale,
):
    """Fault-enabled gpb_bank matching demo/hooks.py (golden reference for GPB1 / R-prior)."""
    T = z.shape[0]
    S, K = lab_sq.shape
    C = 1
    for _ in range(L):
        C *= K
    SC = S * C
    NEG_INF = -np.inf
    cm = np.zeros((SC, 4))
    cP = np.zeros((SC, 4, 4))
    clw = np.full(SC, NEG_INF)
    aw = np.zeros(SC)
    alive = np.ones(S, dtype=np.bool_)
    for s in range(S):
        clw[s * C] = lab_lw0[s]
        for a in range(4):
            cm[s * C, a] = x0[a]
            for b in range(4):
                cP[s * C, a, b] = P0[a, b]
    nm = np.zeros((SC * K, 4))
    nP = np.zeros((SC * K, 4, 4))
    nlw = np.full(SC * K, NEG_INF)
    keys = np.zeros(SC * K, dtype=np.int64)
    mp = np.empty(4)
    Pp = np.empty((4, 4))
    tmp = np.empty((4, 4))
    Pk = np.empty((4, 4))
    out_x = np.empty((T, 4))
    out_P = np.empty((T, 4, 4))

    for t in range(T):
        for s in range(S):
            base = s * C
            for j in range(C):
                for k in range(K):
                    nlw[(base + j) * K + k] = NEG_INF
            if not alive[s]:
                continue
            for j in range(C):
                g = base + j
                if clw[g] == NEG_INF:
                    continue
                bayes_kernels._predict(cm[g], cP[g], F, mp, Pp, tmp)
                for k in range(K):
                    lp = lab_lp[s, k]
                    if lp == NEG_INF:
                        continue
                    c = g * K + k
                    ll = bayes_kernels._update(
                        mp,
                        Pp,
                        Q0,
                        lab_sq[s, k],
                        R0,
                        lab_sr[s, k],
                        0.0,
                        0.0,
                        z[t, 0],
                        z[t, 1],
                        nm[c],
                        nP[c],
                        Pk,
                    )
                    nlw[c] = clw[g] + lp + ll
                    keys[c] = base + (j * K + k) % C
        lse, _ = bayes_kernels._logsumexp(nlw, SC * K)
        if t == push_t and (shift0 != 0.0 or shift1 != 0.0 or pscale != 1.0):
            for c in range(SC * K):
                nm[c, 0] += shift0
                nm[c, 1] += shift1
                for a in range(4):
                    for b in range(4):
                        nP[c, a, b] *= pscale
        bayes_kernels._moments(nm, nP, nlw, SC * K, lse, out_x, out_P, t)
        bayes_kernels._merge(nm, nP, nlw, keys, SC * K, SC, lse, cm, cP, clw, aw)
        for s in range(S):
            tot = 0.0
            for j in range(C):
                tot += aw[s * C + j]
            if alive[s] and tot < prune_rel:
                alive[s] = False
                for j in range(C):
                    clw[s * C + j] = NEG_INF
    return out_x, out_P


def _run_gpb_ref(
    model,
    z: np.ndarray,
    x0_hat: np.ndarray,
    faults: list[dict],
    *,
    Kp: int = 3,
    Kk: int = 3,
    L: int = 1,
):
    if not faults:
        inp = bayes_api.FilterInput(
            F=model.F,
            H=model.H,
            Q0=model.Q0,
            R0=model.R0,
            P0=model.P0,
            x0_hat=x0_hat,
            z=z,
            source="golden",
        )
        x, P, _ = bayes_api.run("GENERIC", inp, {"kind": "gpb_rprior", "Kp": Kp, "Kk": Kk, "L": L})
        return x, P

    assert len(faults) == 1
    f = faults[0]
    bank = bayes_api._bank(Kp, Kk)
    return _gpb_bank_faults_nb(
        z,
        x0_hat,
        model.P0,
        model.F,
        model.Q0,
        model.R0,
        bank["sq"],
        bank["sr"],
        bank["lp"],
        bank["lw0"],
        int(L),
        float(bayes_api.PRUNE_REL),
        int(f["t"]),
        float(f["shift"][0]),
        float(f["shift"][1]),
        float(f["scale"]),
    )


def _run_baseline_ref(name: str, model, z: np.ndarray, x0_hat: np.ndarray, faults: list[dict]):
    zB = z[None]
    x0B = x0_hat[None]
    if not faults:
        if name == "aorkf":
            r = aorkf_run(model, zB, x0B)
        elif name == "ssmkf_s":
            r = new_ssmkf_1_run(model, zB, x0B)
        elif name == "swrkf":
            r = swrkf_run(model, zB, x0B)
        elif name == "astf":
            r = new_stkf_run(model, zB, x0B)
        else:
            raise ValueError(name)
        return r.x[0], r.P[0]

    T = z.shape[0]
    xs, Ps = np.empty((T, 4)), np.empty((T, 4, 4))
    xkk = x0B.copy()
    Pkk = model.P0[None].copy()

    if name == "aorkf":
        for k in range(T):
            xk1k = (model.F @ xkk[..., None])[..., 0]
            Pk1k = model.F @ Pkk @ model.F.T + model.Q0
            xkk, Pkk, *_ = aorkf_update(
                xk1k, Pk1k, model.H, zB[:, k], model.R0, 5.0, 5.0, 2.0, 2.0, 50, 1e-8, 3
            )
            xkk, Pkk = _apply_fault(xkk, Pkk, faults, k)
            xs[k], Ps[k] = xkk[0], Pkk[0]
    elif name == "ssmkf_s":
        for k in range(T):
            xk1k = (model.F @ xkk[..., None])[..., 0]
            Pk1k = model.F @ Pkk @ model.F.T + model.Q0
            xkk, Pkk, *_ = new_ssmkf_1_update(
                xk1k, Pk1k, model.H, zB[:, k], model.R0, 11.0, V_DEFAULT[3], 50, 3
            )
            xkk, Pkk = _apply_fault(xkk, Pkk, faults, k)
            xs[k], Ps[k] = xkk[0], Pkk[0]
    elif name == "astf":
        v = 5.0
        for k in range(T):
            xkk1 = (model.F @ xkk[..., None])[..., 0]
            Pkk1 = model.F @ (((v - 2.0) / v) * Pkk) @ model.F.T + model.Q0
            xkk, Pkk, *_ = new_stkf_update(
                xkk1, Pkk1, model.H, zB[:, k], model.R0, v, 50, 0.15, 0.15
            )
            xkk, Pkk = _apply_fault(xkk, Pkk, faults, k)
            xs[k], Ps[k] = xkk[0], Pkk[0]
    elif name == "swrkf":
        L, N, rou = 10, 2, float(1.0 - np.exp(-4.0))
        xkk_A = x0B[:, None, :].copy()
        Pkk_A = model.P0[None, None].copy()
        ykk_A = np.full((1, 1), 5.0)
        Ykk_A = (5.0 * model.Q0)[None, None].copy()
        ukk_A = np.full((1, 1), 5.0)
        Ukk_A = (5.0 * model.R0)[None, None].copy()
        Qk, Rk = model.Q0[None].copy(), model.R0[None].copy()
        ksi, lam = np.zeros((1, 0)), np.zeros((1, 0))
        zA = np.zeros((1, 0, 2))
        for k in range(T):
            t = k + 1
            zA = np.concatenate([zA if t <= L else zA[:, 1:], zB[:, k, None]], axis=1)
            (xkk, Pkk, xkk_A, Pkk_A, ykk_A, Ykk_A, ukk_A, Ukk_A, Qk, Rk, ksi, lam) = swrkf_step_py(
                xkk_A,
                Pkk_A,
                ykk_A,
                Ykk_A,
                ukk_A,
                Ukk_A,
                Qk,
                Rk,
                model.F,
                model.H,
                zA,
                ksi,
                lam,
                5.0,
                5.0,
                rou,
                L,
                t,
                N,
                1e-8,
            )
            if any(k == f["t"] for f in faults):
                xkk, Pkk = _apply_fault(xkk, Pkk, faults, k)
                xkk_A[:, -1] = xkk
                Pkk_A[:, -1] = Pkk
            xs[k], Ps[k] = xkk[0], Pkk[0]
    else:
        raise ValueError(name)
    return xs, Ps


def _run_policykf_ref(net, model, z, x0_hat, faults, influence_cap: float | None):
    push = (
        tuple(
            EvalPush(
                int(f["t"]), torch.as_tensor([f["shift"]], dtype=torch.float64), float(f["scale"])
            )
            for f in faults
        )
        or None
    )
    cfg = RunConfig(influence_cap=influence_cap)
    with torch.inference_mode():
        rr = policykf_run(net, model, z[None], x0_hat[None], cfg=cfg, push=push)
    return dict(
        x=rr.x[0].numpy().tolist(),
        P=rr.P[0].numpy().tolist(),
        P_rep=rr.P_rep[0].numpy().tolist(),
        lam=rr.lam_act[0].numpy().tolist(),
        alpha=rr.alpha[0].numpy().tolist(),
        b=rr.b[0].numpy().tolist(),
        s=rr.s[0].numpy().tolist(),
        log_gamma=rr.log_gamma[0].numpy().tolist(),
        guard_changed=None
        if rr.guard_changed is None
        else rr.guard_changed[0].numpy().astype(int).tolist(),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate PolicyKF Web Demo golden reference file")
    ap.add_argument("--assets-dir", default=os.environ.get("POLICYKF_ASSETS", ""))
    ap.add_argument("--out", default=str(REPO_ROOT / "web/tests/golden.json"))
    args = ap.parse_args()

    if not args.assets_dir:
        raise SystemExit("Please set POLICYKF_ASSETS or pass --assets-dir")
    torch.set_num_threads(1)
    data_root = Path(args.assets_dir)

    nets_f64 = {}
    nets_f32 = {}
    for mid, rel in CKPTS.items():
        net32, _ = load_checkpoint(data_root / rel)
        net32.eval()
        nets_f32[mid] = net32
        net64, _ = load_checkpoint(data_root / rel)
        net64.eval().double()
        nets_f64[mid] = net64

    scenarios_out = []
    for name, spec in SCENARIO_SPECS:
        sc = demo_scenario.build(spec)
        model = sc["model"]
        z = sc["z"]
        x0_hat = sc["x0_hat"]
        faults = sc["faults"]
        print(f"Generating scenario {name:14s}: T={sc['T']}, faults={len(faults)}", flush=True)

        methods = {}
        # Classical baselines and Bayesian references (including R-prior)
        for mname, fn in [
            ("kf", lambda: _run_kf_ref(model, z, x0_hat, faults)),
            ("gpb1", lambda: _run_gpb_ref(model, z, x0_hat, faults, Kp=3, Kk=3, L=1)),
            ("rprior", lambda: _run_gpb_ref(model, z, x0_hat, faults, Kp=5, Kk=5, L=4)),
            ("aorkf", lambda: _run_baseline_ref("aorkf", model, z, x0_hat, faults)),
            ("ssmkf_s", lambda: _run_baseline_ref("ssmkf_s", model, z, x0_hat, faults)),
            ("swrkf", lambda: _run_baseline_ref("swrkf", model, z, x0_hat, faults)),
            ("astf", lambda: _run_baseline_ref("astf", model, z, x0_hat, faults)),
        ]:
            x, P = fn()
            methods[mname] = dict(x=x.tolist(), P=P.tolist())

        # PolicyKF: store both FP64 network reference (strict <=1e-9 check against JS FP64) and default FP32 reference (report delta)
        for mid in ("w16", "w32", "w64"):
            methods[mid] = _run_policykf_ref(
                nets_f64[mid], model, z, x0_hat, faults, influence_cap=100.0
            )
            methods[f"{mid}_py_f32"] = _run_policykf_ref(
                nets_f32[mid], model, z, x0_hat, faults, influence_cap=100.0
            )
            if name == "outlier_shock":
                # Also store the unguarded version to verify the guard triggers on the extreme outlier step as expected
                methods[f"{mid}_noguard"] = _run_policykf_ref(
                    nets_f64[mid], model, z, x0_hat, faults, influence_cap=None
                )

        entry = dict(
            name=name,
            T=sc["T"],
            x0=sc["x0"].tolist(),
            x0_hat=x0_hat.tolist(),
            truth=sc["truth"].tolist(),
            z=z.tolist(),
            faults=faults,
            methods=methods,
        )
        if sc["base"] is not None:
            entry["waypoints"] = spec["waypoints"]
            entry["speed"] = spec["speed"]
            entry["base"] = sc["base"].tolist()
        scenarios_out.append(entry)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(dict(format="policykf-web-golden-v1", scenarios=scenarios_out)), encoding="utf-8"
    )
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
