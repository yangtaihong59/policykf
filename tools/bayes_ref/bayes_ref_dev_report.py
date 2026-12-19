#!/usr/bin/env python3
"""High-precision Bayesian reference dev pool: audit and report (kept separate from the runner so it can be edited without changing runner source fingerprints).

python tools/bayes_ref/bayes_ref_dev_report.py audit     # KF accuracy cross-check and YH07 noise-spec audit
python tools/bayes_ref/bayes_ref_dev_report.py report    # Convergence judgment, figures, summary.json, REPORT.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from policykf.paths import resource_path

sys.path.insert(0, str(resource_path(__file__).resolve().parent))

import bayes_ref_dev as dev  # noqa: E402
from native_home_common import write  # noqa: E402

from policykf_bench.baselines.bayes_ref import api, homes, inputs, skew  # noqa: E402
from policykf_bench.baselines.bayes_ref.api import _run_table, _single  # noqa: E402


def cmd_audit(out: Path) -> None:
    """(1) Trajectory-by-trajectory comparison of Python KF vs author Octave kf.m (all 256 trajectories);
    (2) YH17/YH20: exact KF with known deterministic Q_t/R_t vs author KF_oracle;
    (3) YH09: moment-matched KF vs author KF_mixture (D_Q/D_R);
    (4) YH07: empirical vs analytic measurement-noise moments on dev pool (uses truth strictly to verify spec)."""
    res = {}
    for h in ["YH07", "YH09", "YH12", "YH17", "YH20"]:
        rows = []
        for p in homes.dev_paths(h):
            inp = inputs.load_filter_input(p)
            T = inp.z.shape[0]
            tr = inputs.load_truth(p)
            with np.load(resource_path(p.parent / "metrics.npz")) as m:
                met = {k: m[k] for k in m.files}
            r = {}

            def rel(x, key, tr=tr, met=met):
                e = ((x[:, :2] - tr[:, :2]) ** 2).sum(1)
                return float(np.max(np.abs(e - met[key]) / (met[key] + 1e-12)))

            if h in ("YH17", "YH20"):
                Q, R = homes.deterministic_schedule(h, T)
                x, _, _ = _run_table(inp, _single(T, Q, R), 1)
                r["oracle_rel"] = rel(x, "KF_oracle" if h == "YH20" else "KF_oracle@alpha005")
                if h == "YH20":
                    x, _, _ = _run_table(inp, _single(T, inp.Q0, inp.R0), 1)
                    r["nominal_rel"] = rel(x, "KF_nominal")
                else:
                    for alpha in (5, 50, 100):
                        x, _, _ = _run_table(inp, _single(T, alpha * np.eye(4), inp.R0), 1)
                        r[f"nominal_alpha{alpha}_rel"] = rel(x, f"KF_nominal@alpha{alpha:03d}")
            else:
                x, _, _ = api.run(h, inp, dict(kind="kf_nominal"))
                r["nominal_rel"] = rel(x, "KF_nominal")
            if h == "YH09":
                x, _, _ = api.run(h, inp, dict(kind="kf_mixcov"))
                r["mixture_rel"] = rel(x, "KF_mixture")
            if h == "YH07":
                r["v"] = (inp.z - tr[:, :2]).ravel()
            rows.append(r)
        s = {k: float(max(r[k] for r in rows)) for k in rows[0] if k != "v"}
        if h == "YH07":
            from scipy.special import gammaln

            v = np.concatenate([r["v"] for r in rows])
            m, var = skew.exact_moments()
            alt = 5 * np.sqrt(2 / np.pi) * np.exp(gammaln(2.0) - gammaln(2.5)) / np.sqrt(0.4)
            s.update(
                v_n=int(v.size),
                v_mean=float(v.mean()),
                v_var=float(v.var()),
                v_mean_se=float(v.std() / np.sqrt(v.size)),
                exact_mean=m,
                exact_var=var,
                mean_if_scale_2_over_nu=float(alt),
            )
        res[h] = s
        print(h, s, flush=True)
    # (5) 5 legacy homes: per-step true Q/R multipliers relative to Q0/R0 and frequencies (spec verification only).
    for h, alias in homes.OLD_ALIAS.items():
        qs, rs = [], []
        for p in homes.dev_paths(h):
            with np.load(resource_path(p)) as a:
                Q, R, Q0, R0 = a["Q"][0], a["R"][0], a["Q0"], a["R0"]
            qs.append(np.stack([np.diag(Q[k]) / np.diag(Q0) for k in range(Q.shape[0])]))
            rs.append(np.stack([np.diag(R[k]) / np.diag(R0) for k in range(R.shape[0])]))
        qs, rs = np.stack(qs), np.stack(rs)  # [256,T,4]/[256,T,2]
        T = qs.shape[1]
        segs = [(0, T)] if h != "YH13" else [(0, T // 2), (T // 2, T)]
        info = {}
        for a0, a1 in segs:
            q, r = np.round(qs[:, a0:a1], 6), np.round(rs[:, a0:a1], 6)
            key = f"t{a0 + 1}-{a1}"
            info[key] = dict(
                q_values={
                    f"state{j}": {
                        str(v): float((q[..., j] == v).mean()) for v in np.unique(q[..., j])
                    }
                    for j in range(4)
                },
                r_values={
                    f"ch{j}": {str(v): float((r[..., j] == v).mean()) for v in np.unique(r[..., j])}
                    for j in range(2)
                },
                q_joint_all_states=bool(np.all(q == q[..., :1])),
                r_joint_channels=bool(np.all(r == r[..., :1])),
            )
        res[h] = info
        print(h, alias, info, flush=True)
    write(out / "audit.json", res)


def cmd_report(out: Path) -> None:
    dev.cmd_report(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["audit", "report"])
    ap.add_argument("--output", type=resource_path, default=dev.OUT)
    a = ap.parse_args()
    o = a.output.resolve()
    if a.action == "audit":
        cmd_audit(o)
    else:
        cmd_report(o)
