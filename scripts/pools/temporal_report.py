#!/usr/bin/env python3
"""Temporally correlated noise dev-pool summary: reference convergence, deployable classical representative selection, and directional pairing (non-confirmatory).

Criteria (written in contract):
    Convergence (K>1): adjacent GPB ladder relative ARMSE changes all < 0.5% from some tier onward; last two RBPF tiers < 0.5%;
        top RBPF vs top GPB relative diff < 0.5%; R-prior additionally requires fine vs ref grid diff < 0.5% at same L.
    Convergence (K=1, deterministic scale schedule): R-gen is exact KF;
        R-prior ref grid agrees within < 0.5% with fine grid and label-stratified RBPF.
    Frozen tier: smallest L satisfying subsequent adjacent changes < 0.5% and within <= 0.2% of top tier.
    Deployable representative: lowest dev-pool ARMSE among candidates with single-core B1 median runtime <= Fast v10fix on that cell;
        "info <= Fast" pool = R-prior tiers + i.i.d. p3k3 L1 + nominal KF + author methods; R-gen tier selected separately.
"""

from __future__ import annotations

import sys

import numpy as np

from policykf.paths import resource_path

HERE = resource_path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from native_home_common import read, sha, stats, write  # noqa: E402

DEV = resource_path(
    resource_path(__file__).resolve().parents[2]
    / "outputs/evaluations/temporal_confirm_20260930/dev"
)
KEYS = ("err2_pos", "err2_vel", "maha", "finite", "pd")
NBOOT, SEED = 2000, 20260930
FAST = ["v10fix_fast", "fast11", "shared_fast11", "joint_fast"]


def load(cell, cid):
    d = DEV / "results" / cell / cid
    parts = []
    for p in sorted(d.glob("c*.npz")):
        m = read(p.with_suffix(".json"))
        if sha(p) != m["sha256"]:
            raise ValueError(p)
        with np.load(resource_path(p)) as a:
            parts.append({k: a[k] for k in (*KEYS, "seconds")})
    if not parts:
        return None
    out = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    for k in ("err2_pos", "err2_vel", "maha"):
        out[k] = out[k].astype(np.float64)
    return out


def traj_mse(d):
    fin = d["finite"] & np.isfinite(d["err2_pos"]).all(1)
    return np.where(fin, d["err2_pos"].mean(1), np.inf)


def boot_ci(diff, rng_idx):
    if not np.isfinite(diff).all():
        return [None, None]
    b = diff[rng_idx].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def ladder_ok(vals):
    ch = [abs(a - b) / b for a, b in zip(vals, vals[1:], strict=False)]
    first = next((i for i in range(len(ch)) if all(c < 0.005 for c in ch[i:])), None)
    return ch, first


def all_configs(plan, cond):
    cf = list(plan["configs"][cond])
    for f in ("plan-extra.json", "plan-tiny.json", "plan-xxfine.json"):
        if (DEV / f).exists():
            cf += read(DEV / f)["configs"].get(cond, [])
    return cf


GRIDS = ("small", "tiny", "ref", "fine", "xfine")


def main():
    plan = read(DEV / "plan.json")
    tim = {}
    for f in ("classic.json", "octave.json", "fast.json"):
        p = DEV / "timing" / f
        if p.exists():
            for r in read(p)["rows"]:
                tim[(r["cell"], r["method"])] = r["median"]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, 256, size=(NBOOT, 256))
    out = dict(cells={}, rule=__doc__)
    for cell, rec in plan["cells"].items():
        cfgs = all_configs(plan, rec["condition"])
        byid = {c["id"]: c for c in cfgs}
        ids = list(byid) + ["vbakf_pr", "swvakf"] + FAST
        data = {k: v for k in ids if (v := load(cell, k)) is not None}
        rows = {
            k: dict(stats({kk: v[kk] for kk in KEYS}), b1_median=tim.get((cell, k)))
            for k, v in data.items()
        }
        A = {k: r["armse"] for k, r in rows.items()}
        conv = {}
        for lvl in ("rgen", "rprior"):
            g = sorted(
                [
                    c
                    for c in cfgs
                    if c.get("level") == lvl
                    and c["kind"] == "t_gpb"
                    and c.get("grid", "ref") == "ref"
                    and c["id"] in A
                ],
                key=lambda c: c.get("L", 0),
            )
            if not g:
                continue
            rb = sorted(
                [
                    c
                    for c in cfgs
                    if c.get("level") == lvl
                    and c["kind"] == "t_rbpf"
                    and c.get("s", 1) == 1
                    and c["id"] in A
                ],
                key=lambda c: c["N"],
            )
            gv = [A[c["id"]] for c in g]
            ch, first = ladder_ok(gv)
            top = gv[-1]
            rbv = [A[c["id"]] for c in rb]
            rch = [abs(a - b) / b for a, b in zip(rbv, rbv[1:], strict=False)]
            cross = abs(rbv[-1] - top) / top if rbv else None
            K1 = len(g) == 1 and g[0].get("L", 0) == 0
            # Parameter-grid convergence: adjacent grids (ref->fine->xfine) at same L; pick first grid within <0.5% of finer grid
            grid_used, grid_chk, flags = "ref", [], []
            chain = ("ref", "fine", "xfine", "xxfine")
            byL = {}
            if lvl == "rprior":
                for c in cfgs:
                    if (
                        c.get("level") == "rprior"
                        and c["kind"] == "t_gpb"
                        and c["id"] in A
                        and c.get("grid") in chain
                    ):
                        byL.setdefault(c.get("L", 0), {})[c["grid"]] = c["id"]
                grid_used = None
                for L, gg in sorted(byL.items()):
                    for a_, b_ in zip(chain, chain[1:], strict=False):
                        if a_ in gg and b_ in gg:
                            grid_chk.append(
                                dict(
                                    L=L,
                                    coarse=a_,
                                    fine=b_,
                                    rel=abs(A[gg[a_]] - A[gg[b_]]) / A[gg[b_]],
                                )
                            )
                for gname in chain[:-1]:
                    rel = [x["rel"] for x in grid_chk if x["coarse"] == gname]
                    if rel and max(rel) < 0.005:
                        grid_used = gname
                        break
                if grid_used is None:
                    flags.append("Parameter grid did not converge")
            frozen = None
            if K1:
                ok = lvl == "rgen" or (
                    grid_used is not None and cross is not None and cross < 0.005
                )
                frozen = (
                    g[0]["id"]
                    if lvl == "rgen"
                    else (byL.get(0, {}).get(grid_used) if grid_used else None)
                )
            else:
                ok = (
                    first is not None
                    and cross is not None
                    and cross < 0.005
                    and (not rch or rch[-1] < 0.005)
                    and (lvl == "rgen" or grid_used is not None)
                )
                if first is not None:
                    for c, v in zip(g[first:], gv[first:], strict=False):
                        if abs(v - top) / top <= 0.002:
                            frozen = c["id"]
                            break
                if lvl == "rprior" and frozen and grid_used not in (None, "ref"):
                    Lf = byid[frozen]["L"]
                    runs = sorted(L for L, gg in byL.items() if grid_used in gg)
                    up = [L for L in runs if L >= Lf]
                    Lg = up[0] if up else runs[-1]
                    refL = next((c["id"] for c in g if c.get("L") == Lg), None)
                    if refL is None or abs(A[refL] - A[frozen]) / A[frozen] > 0.002:
                        flags.append(
                            f"{grid_used} grid ran only at L={runs}, frozen L={Lf}; "
                            "falling back to ref grid and reporting grid sensitivity"
                        )
                    else:
                        frozen = byL[Lg][grid_used]
                if cross is not None and cross >= 0.005:
                    flags.append(f"Top GPB vs RBPF differ by {100 * cross:.2f}%")
                if rch and rch[-1] >= 0.005:
                    flags.append(f"Last two RBPF tiers differ by {100 * rch[-1]:.2f}%")
            conv[lvl] = dict(
                gpb=[(c["id"], A[c["id"]]) for c in g],
                adjacent=ch,
                rbpf=[(c["id"], A[c["id"]]) for c in rb],
                rbpf_adjacent=rch,
                rbpf_vs_gpb_top=cross,
                grid_checks=grid_chk,
                grid_used=grid_used,
                converged=bool(ok),
                frozen=frozen,
                flags=flags,
                reference_armse=A.get(frozen) if frozen else None,
            )
        fast_t = tim.get((cell, "v10fix_fast"))

        def eligible(k, cell=cell, fast_t=fast_t):
            return (
                fast_t is not None and tim.get((cell, k)) is not None and tim[(cell, k)] <= fast_t
            )

        pool_prior = [
            k
            for k in A
            if (k in byid and byid[k].get("level") == "rprior" and byid[k]["kind"] == "t_gpb")
            or k in ("iid_p3k3_L1", "kf_nominal", "swrkf", "vbakf_pr", "swvakf")
        ]
        pool_gen = [
            k
            for k in A
            if k in byid and byid[k].get("level") == "rgen" and byid[k]["kind"] == "t_gpb"
        ]
        ep = [k for k in pool_prior if eligible(k)]
        eg = [k for k in pool_gen if eligible(k)]
        rep_prior = min(ep, key=lambda k: A[k]) if ep else None
        rep_gen = min(eg, key=lambda k: A[k]) if eg else None
        mse = {k: traj_mse(v) for k, v in data.items()}
        refs = {
            "rep_prior": rep_prior,
            "rep_gen": rep_gen,
            "rprior_ref": conv.get("rprior", {}).get("frozen"),
            "rgen_ref": conv.get("rgen", {}).get("frozen"),
        }
        pairs = {}
        for f in FAST:
            for name, r in refs.items():
                if f in mse and r in mse:
                    dff = mse[f] - mse[r]
                    pairs[f"{f}__vs__{name}"] = dict(
                        ref=r,
                        mean_mse_diff=float(np.mean(dff)) if np.isfinite(dff).all() else None,
                        ci95=boot_ci(dff, idx),
                        armse_diff=A[f] - A[r],
                    )
        out["cells"][cell] = dict(
            condition=rec["condition"],
            T=rec["T"],
            rows=rows,
            convergence=conv,
            fast_b1=fast_t,
            representative_prior=rep_prior,
            eligible_prior=ep,
            representative_gen=rep_gen,
            eligible_gen=eg,
            dev_pairs_direction_only=pairs,
        )
        print(
            cell,
            {k: (v["converged"], v["frozen"], v.get("grid_used")) for k, v in conv.items()},
            "rep",
            rep_prior,
            rep_gen,
            flush=True,
        )
    write(DEV / "summary.json", out)


if __name__ == "__main__":
    main()
