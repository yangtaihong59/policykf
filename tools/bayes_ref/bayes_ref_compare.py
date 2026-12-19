#!/usr/bin/env python3
"""selection1000 paired comparison and breadth diagnostic summary (all primary metrics via native_home_common.stats()).

    python tools/bayes_ref/bayes_ref_compare.py sel       # -> selection/summary.json, selection/tables.md
    python tools/bayes_ref/bayes_ref_compare.py breadth   # -> breadth_diag/summary.json, tables.md

Pairing: 4 Fast identities x each reference/deployable baseline, per home; per-trajectory bootstrap
(2000 resamples, fixed seed, shared resample for both sides of a pair) gives 95% CIs for ARMSE
difference and per-trajectory mean RMSE difference;
excess MSE share = (MSE_Fast - MSE_ref) / MSE_Fast, reported separately for position and velocity
(averaged over all trajectories x all time steps).
"""

from __future__ import annotations

import os

from policykf.paths import resource_path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = resource_path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from native_home_common import ROOT, read, sha, stats, write

BASE = resource_path(ROOT / "outputs/evaluations/bayes_reference_20260929")
SEL = BASE / "selection"
BRD = BASE / "breadth_diag"
OLD = {"YH10": "P_KL", "YH22": "P_SSMFW", "YH16": "P_AORKF", "YH13": "P_MULTI", "YH21": "P_SWT"}
JOINT = resource_path(ROOT / "outputs/runs/native_joint_fast_20260929/selection1000")
DEFAULTS = resource_path(ROOT / "outputs/evaluations/native_defaults_20260929/results")
FAST = ["v10fix_fast", "fast11", "shared_fast11", "joint_fast"]
KEYS = ("err2_pos", "err2_vel", "maha", "finite", "pd")
NBOOT = 2000
SEED = 20260929


def _cat(parts):
    return {
        k: np.concatenate([p[k] for p in parts]).astype(np.float64)
        if parts[0][k].dtype.kind == "f"
        else np.concatenate([p[k] for p in parts])
        for k in KEYS
    }


def load_chunks(d: Path):
    parts = []
    for p in sorted(d.glob("c*.npz")):
        m = read(p.with_suffix(".json"))
        if sha(p) != m["sha256"]:
            raise ValueError(f"Hash mismatch: {p}")
        with np.load(resource_path(p)) as a:
            parts.append({k: a[k] for k in KEYS})
    return _cat(parts)


def load_fast(home: str, name: str, man: list[dict]) -> dict:
    n = len(man)
    if name == "joint_fast":
        ids = json.loads((JOINT / f"{home}-inputs.json").read_text())
        if [r["sha256"] for r in ids] != [r["sha256"] for r in man]:
            raise ValueError(f"Joint fine-tuned input order/hash mismatch with reference: {home}")
        parts = []
        for p in sorted((JOINT / home).glob("[0-9]*.npz")):
            with np.load(resource_path(p)) as a:
                parts.append({k: a[k] for k in KEYS})
        d = _cat(parts)
    elif home in OLD:
        rows = sorted(
            (read(p) for p in (DEFAULTS / OLD[home] / name).glob("*.json")),
            key=lambda r: r["start"],
        )
        ids = [i for r in rows for i in r["input_ids"]]
        want = [f"selection-{OLD[home]}-{i:04d}" for i in range(1, n + 1)]
        if ids != want:
            raise ValueError(f"Fast trajectory order mismatch: {home}/{name}")
        parts = []
        for r in rows:
            if sha(r["path"]) != r["sha256"]:
                raise ValueError(r["path"])
            with np.load(resource_path(r["path"])) as a:
                parts.append({k: a[k] for k in KEYS})
        d = _cat(parts)
    else:
        with np.load(resource_path(SEL / "fast" / home / f"{name}.npz")) as a:
            d = {k: (a[k].astype(np.float64) if a[k].dtype.kind == "f" else a[k]) for k in KEYS}
    if len(d["err2_pos"]) != n:
        raise ValueError(f"Denominator mismatch: {home}/{name}")
    return d


def boot_weights(n: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(NBOOT, n))
    W = np.zeros((NBOOT, n))
    np.add.at(W, (np.repeat(np.arange(NBOOT), n), idx.ravel()), 1.0)
    return W / n


def boot_curves(d, W):
    """Per-resample ARMSE and mean per-trajectory RMSE (non-finite counted as inf per stats())."""
    ep = d["err2_pos"]
    fin = d["finite"] & np.isfinite(ep).all(1)
    e = np.where(fin[:, None], ep, 0.0)
    curve = W @ e  # [B,T]
    bad = W @ (~fin).astype(float)  # fraction of non-finite trajectories sampled
    armse = np.where(bad > 0, np.inf, np.sqrt(curve).mean(1))
    rmse = np.where(fin, np.sqrt(ep.mean(1)), np.inf)
    rm = np.where(bad > 0, np.inf, W @ np.where(fin, rmse, 0.0))
    return armse, rm, rmse


def ci(x):
    x = np.asarray(x)
    if not np.isfinite(x).all():
        return [None, None]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def pair(fd, rd, fb, rb):
    f_arm, f_rm, f_r = fb
    r_arm, r_rm, r_r = rb
    sf, sr = stats(fd), stats(rd)
    with np.errstate(invalid="ignore"):
        mse_f_p, mse_r_p = float(np.mean(fd["err2_pos"])), float(np.mean(rd["err2_pos"]))
        mse_f_v, mse_r_v = float(np.mean(fd["err2_vel"])), float(np.mean(rd["err2_vel"]))
    dr = f_r - r_r
    return dict(
        armse_diff=sf["armse"] - sr["armse"],
        armse_diff_ci95=ci(f_arm - r_arm),
        rmse_mean_diff=float(np.mean(dr)) if np.isfinite(dr).all() else None,
        rmse_mean_diff_ci95=ci(f_rm - r_rm),
        frac_traj_fast_better=float(np.mean(dr < 0)),
        mse_pos_fast=mse_f_p,
        mse_pos_ref=mse_r_p,
        excess_share_pos=(mse_f_p - mse_r_p) / mse_f_p,
        mse_vel_fast=mse_f_v,
        mse_vel_ref=mse_r_v,
        excess_share_vel=(mse_f_v - mse_r_v) / mse_f_v,
    )


def cmd_sel():
    plan = read(SEL / "plan.json")
    man_all = read(SEL / "inputs-manifest.json")
    out = dict(pool="selection1000", n_boot=NBOOT, seed=SEED, homes={})
    lines = []
    for home, cfgs in plan["configs"].items():
        man = man_all[home]
        W = boot_weights(len(man))
        data = {c["id"]: load_chunks(SEL / "results" / home / c["id"]) for c in cfgs}
        roles = {c["id"]: c["role"] for c in cfgs}
        secs = {}
        for c in cfgs:
            s = []
            for p in sorted((SEL / "results" / home / c["id"]).glob("c*.npz")):
                with np.load(resource_path(p)) as a:
                    s.append(a["seconds"])
            secs[c["id"]] = float(np.concatenate(s).mean())
        for f in FAST:
            data[f] = load_fast(home, f, man)
            roles[f] = "Fast"
        boots = {k: boot_curves(v, W) for k, v in data.items()}
        rows = {
            k: dict(role=roles[k], cpu_seconds_per_traj=secs.get(k), **stats(v))
            for k, v in data.items()
        }
        pairs = {}
        for f in FAST:
            for c in cfgs:
                if c["role"] in ("baseline", "R-gen-linear"):
                    continue
                pairs[f"{f}__vs__{c['id']}"] = pair(
                    data[f], data[c["id"]], boots[f], boots[c["id"]]
                )
        out["homes"][home] = dict(rows=rows, pairs=pairs)
        print(home, "done", flush=True)
        lines.append(f"### {home}\n")
        lines.append(
            "| Method | Role | ARMSE | Median | Mean | P95 | Div | NonFin | ANEES | CPU s/traj |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k, r in rows.items():
            an = f"{r['anees']:.3f}" if r["anees"] is not None else "—"
            cs = f"{r['cpu_seconds_per_traj']:.2f}" if r["cpu_seconds_per_traj"] else "—"
            lines.append(
                f"| {k} | {r['role']} | {r['armse']:.3f} | {r['rmse_median']:.3f} | "
                f"{r['rmse_mean']:.3f} | {r['rmse_p95']:.3f} | {r['n_divergent']} | "
                f"{r['n_nonfinite']} | {an} | {cs} |"
            )
        lines.append("")
    write(SEL / "summary.json", out)
    (SEL / "tables.md").write_text("\n".join(lines) + "\n")


def cmd_breadth():
    plan = read(BRD / "plan.json")
    out = dict(
        label="Historical dev data diagnostic (used in PolicyKF design iteration, not confirmatory)",
        n_boot=NBOOT,
        conditions={},
    )
    lines = [
        "| Condition | Nominal KF | R-prior L3 | R-prior L1 | v10fix | shared | v10fix-R-prior L3 "
        "[95%] | Excess MSE share (pos) |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for cname in plan["conditions"]:
        data = {c["id"]: load_chunks(BRD / "results" / cname / c["id"]) for c in plan["configs"]}
        for f in ("v10fix_fast", "shared_fast11"):
            with np.load(resource_path(BRD / "fast" / cname / f"{f}.npz")) as a:
                data[f] = {
                    k: (a[k].astype(np.float64) if a[k].dtype.kind == "f" else a[k]) for k in KEYS
                }
        W = boot_weights(len(data["kf_nominal"]["err2_pos"]))
        boots = {k: boot_curves(v, W) for k, v in data.items()}
        rows = {k: stats(v) for k, v in data.items()}
        pairs = {
            f"{f}__vs__{r}": pair(data[f], data[r], boots[f], boots[r])
            for f in ("v10fix_fast", "shared_fast11")
            for r in ("rprior_p5k5_L3", "rprior_p5k5_L1")
        }
        out["conditions"][cname] = dict(rows=rows, pairs=pairs)
        p = pairs["v10fix_fast__vs__rprior_p5k5_L3"]
        c95 = p["armse_diff_ci95"]
        cs = f"[{c95[0]:.2f}, {c95[1]:.2f}]" if c95[0] is not None else "[has non-finite]"
        lines.append(
            f"| {cname} | {rows['kf_nominal']['armse']:.2f} | "
            f"{rows['rprior_p5k5_L3']['armse']:.2f} | "
            f"{rows['rprior_p5k5_L1']['armse']:.2f}"
            f" | {rows['v10fix_fast']['armse']:.2f} | {rows['shared_fast11']['armse']:.2f}"
            f" | {p['armse_diff']:+.2f} {cs} | {p['excess_share_pos']:+.1%} |"
        )
        print(cname, "done", flush=True)
    write(BRD / "summary.json", out)
    (BRD / "tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("which", choices=["sel", "breadth"])
    a = ap.parse_args()
    cmd_sel() if a.which == "sel" else cmd_breadth()
