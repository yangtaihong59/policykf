#!/usr/bin/env python3
"""Out-of-family evaluation summary: preselect best Huang et al. method on OOF-A (blind to OOF-B),
and generate full method tables and preregistered primary comparisons on OOF-B.

    python tools/pools/out_of_family_report.py preselect   # reads OOF-A only, writes preselect-A.json
    python tools/pools/out_of_family_report.py report      # OOF-B: summary-B.json and tables-B.md
"""

from __future__ import annotations

import sys

import numpy as np

from policykf.paths import resource_path

HERE = resource_path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from native_home_common import ROOT, read, sha, stats, write  # noqa: E402

OUT = resource_path(ROOT / "outputs/evaluations/out_of_family_20260930")
FAST = ["v10fix_fast", "fast11", "shared_fast11", "joint_fast"]
NBOOT, SEED, ZBON = 2000, 20260930, 3.23


def load(pool, cell, mid):
    d = OUT / f"results_{pool}" / cell / mid
    parts = []
    for p in sorted(d.glob("c*.npz")):
        m = read(p.with_suffix(".json"))
        if sha(p) != m["sha256"]:
            raise ValueError(p)
        with np.load(resource_path(p)) as a:
            parts.append({k: a[k] for k in a.files})
    if not parts:
        return None
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


def st(d):
    t = dict(
        err2_pos=d["err2_pos"].astype(np.float64),
        finite=d["finite"],
        pd=d["pd"],
        maha=d["maha_traj"][:, None],
    )
    return stats(t)


def traj_mse(d):
    e = d["err2_pos"].astype(np.float64)
    fin = d["finite"] & np.isfinite(e).all(1)
    return np.where(fin, e.mean(1), np.inf)


def methods_of(pool):
    """Exclude tuned group (as of 2026-09-30); files stay on disk but are omitted from tables and comparisons."""
    ids = set()
    for c in (OUT / f"results_{pool}").iterdir():
        for m in c.iterdir():
            if "_tuned_" not in m.name:
                ids.add(m.name)
    return sorted(ids)


def cells(pool):
    return {r["cell"]: r for r in read(OUT / "data-manifest.json")["rows"] if r["pool"] == pool}


def preselect():
    out = {}
    for cell in cells("A"):
        rows = {}
        for mid in methods_of("A"):
            if mid.startswith("huang_") and mid.endswith("_default"):
                d = load("A", cell, mid)
                if d is not None and len(d["err2_pos"]) == 256:
                    rows[mid] = st(d)["armse"]
        best = min(rows, key=lambda k: rows[k]) if rows else None
        out[cell] = dict(best_huang=best, armse_A=rows)
        print(cell, best, round(rows[best], 3) if best else None)
    write(
        OUT / "preselect-A.json",
        dict(
            rule="Lowest-ARMSE Huang et al. method on OOF-A (author default group only; "
            "tuned group removed as of 2026-09-30)",
            cells=out,
        ),
    )


def report():
    pre = read(OUT / "preselect-A.json")["cells"]
    rng = np.random.default_rng(SEED)
    res, lines = {}, []
    for cell, rec in cells("B").items():
        cond = rec["condition"]
        data = {
            m: d
            for m in methods_of("B")
            if (d := load("B", cell, m)) is not None and len(d["err2_pos"]) == 1000
        }
        rows = {
            m: dict(
                st(d),
                cpu_seconds_per_traj=float(np.mean(d["seconds"])),
                mse_vel=float(np.mean(d["mse_vel"])),
            )
            for m, d in data.items()
        }
        n = len(data["v10fix_fast"]["err2_pos"])
        idx = rng.integers(0, n, size=(NBOOT, n))
        comps = {"best_huang": pre[cell]["best_huang"], "lib_deploy": "lib_deploy"}
        pairs = {}
        for f in FAST:
            for name, ref in comps.items():
                if ref not in data or f not in data:
                    continue
                dff = traj_mse(data[f]) - traj_mse(data[ref])
                fin = np.isfinite(dff).all()
                b = dff[idx].mean(1) if fin else None
                mean = float(dff.mean()) if fin else None
                se = float(b.std(ddof=1)) if fin else None
                mf, mr = float(np.mean(data[f]["err2_pos"])), float(np.mean(data[ref]["err2_pos"]))
                vf, vr = rows[f]["mse_vel"], rows[ref]["mse_vel"]
                pairs[f"{f}__vs__{name}"] = dict(
                    ref=ref,
                    mean_mse_diff=mean,
                    ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
                    if fin
                    else [None, None],
                    bonferroni=[mean - ZBON * se, mean + ZBON * se] if fin else [None, None],
                    armse_diff=rows[f]["armse"] - rows[ref]["armse"],
                    frac_traj_fast_better=float(np.mean(dff < 0)),
                    excess_share_pos=(mf - mr) / mf,
                    excess_share_vel=(vf - vr) / vf,
                    nonfinite_fast=int((~np.isfinite(traj_mse(data[f]))).sum()),
                    nonfinite_ref=int((~np.isfinite(traj_mse(data[ref]))).sum()),
                )
        verdict = {}
        for name in comps:
            p = pairs.get(f"v10fix_fast__vs__{name}")
            if p is None or p["bonferroni"][0] is None:
                verdict[name] = "undetermined (non-finite or missing)"
            elif p["bonferroni"][0] > 0:
                verdict[name] = "Fast worse"
            elif p["bonferroni"][1] < 0:
                verdict[name] = "Fast better"
            else:
                verdict[name] = "inconclusive"
        res[cell] = dict(
            condition=cond,
            T=rec["T"],
            rows=rows,
            pairs=pairs,
            verdict=verdict,
            best_huang_preselected=comps["best_huang"],
            primary=not cond.startswith("O6"),
        )
        lines.append(f"### {cell}\n")
        lines.append("| Method | ARMSE | Median | Mean | P95 | Div | NonFin | ANEES | CPU s/traj |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m, r in sorted(rows.items(), key=lambda kv: kv[1]["armse"]):
            an = f"{r['anees']:.2f}" if r["anees"] is not None else "—"
            lines.append(
                f"| {m} | {r['armse']:.3f} | {r['rmse_median']:.3f} | "
                f"{r['rmse_mean']:.3f} | {r['rmse_p95']:.3f} | {r['n_divergent']} | "
                f"{r['n_nonfinite']} | {an} | {r['cpu_seconds_per_traj']:.3f} |"
            )
        lines.append("")
        print(cell, verdict, flush=True)
    write(
        OUT / "summary-B.json",
        dict(
            cells=res,
            n_boot=NBOOT,
            seed=SEED,
            z_bonferroni=ZBON,
            preselect_sha256=sha(OUT / "preselect-A.json"),
        ),
    )
    (OUT / "tables-B.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"preselect": preselect, "report": report}[sys.argv[1]]()
