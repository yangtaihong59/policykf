"""Direct parity check of the C implementation against archived Octave fixtures (python/tests/matlab_compare/fixtures/reference_*.mat).

Uses the same tolerance as test_matlab_compare.py: per-step x and P within rtol=1e-6, atol=1e-9
(assert_allclose convention). Full-horizon comparison for new_stkf runs on synthetic fixtures
(P_KL, P_BIAS) only, while all fixtures also run teacher-forced single-step checks skipping steps
where the Octave input P is already non-PD. Read-only fixtures (nominal model, x0_hat, z only).

Usage: python3 octave_direct.py --out $POLICYKF_DATA/c-bench/octave_direct
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policykf_c import CLib, pack_model  # noqa: E402

FIX = Path(__file__).resolve().parents[3] / "tests/matlab_compare/fixtures"
FIXTURES = ("P_KL", "P_BIAS", "EVAL_P_KL", "EVAL_P_AORKF", "EVAL_P_MULTI")
SIM = ("P_KL", "P_BIAS")
RTOL, ATOL = 1e-6, 1e-9
TAGS = {
    "kf": "KF",
    "aorkf": "AORKF",
    "new_ssmkf_1": "SSMKF-S",
    "swrkf": "SWRKF",
    "new_stkf": "ASTF",
    "apivbkf_1": "RSTKF",
}


def allclose_report(a, b):
    ok = np.isclose(a, b, rtol=RTOL, atol=ATOL) | (np.isnan(a) & np.isnan(b))
    bad = ~ok
    d = np.abs(a - b)
    fin = np.isfinite(d)
    l2 = np.linalg.norm((a - b)[np.isfinite(a) & np.isfinite(b)]) / max(
        np.linalg.norm(b[np.isfinite(a) & np.isfinite(b)]), 1e-300
    )
    return dict(
        n_bad=int(bad.sum()),
        n=int(a.size),
        max_abs=float(d[fin].max()) if fin.any() else None,
        l2=float(l2),
    )


def spd(P):
    ok = np.isfinite(P).all(axis=(-1, -2))
    S = np.where(ok[..., None, None], (P + np.swapaxes(P, -1, -2)) / 2, np.eye(P.shape[-1]))
    return ok & (np.linalg.eigvalsh(S)[..., 0] > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lib = CLib("fp64")
    rows = []
    for name in FIXTURES:
        ref = scipy.io.loadmat(FIX / f"reference_{name}.mat")
        with np.load(FIX / f"input_{name}.npz", allow_pickle=False) as a:
            g = {
                k: np.asarray(a[k], dtype=np.float64)
                for k in ("model_F", "model_H", "model_Q0", "model_R0", "model_P0", "x0_hat", "z")
            }
        B, T, _ = g["z"].shape
        for tag, method in TAGS.items():
            Xr, Pr = ref[f"{tag}_X"], ref[f"{tag}_P"]
            X = np.empty_like(Xr)
            P = np.empty_like(Pr)
            for b in range(B):
                model = pack_model(
                    g["model_F"],
                    g["model_H"],
                    g["model_Q0"],
                    g["model_R0"],
                    g["model_P0"],
                    g["x0_hat"][b],
                )
                X[b], P[b], _ = lib.run(method, model, g["z"][b])
            row = dict(fixture=name, tag=tag, method=method, B=B, T=T, engine=str(ref["engine"][0]))
            if tag != "new_stkf" or name in SIM:
                rx, rp = allclose_report(X, Xr), allclose_report(P, Pr)
                row.update(full_x=rx, full_P=rp, full_pass=rx["n_bad"] == 0 and rp["n_bad"] == 0)
            if tag == "new_stkf":
                x_in = np.concatenate([g["x0_hat"][:, None], Xr[:, :-1]], axis=1)
                P_in = np.concatenate(
                    [np.broadcast_to(g["model_P0"], (B, 1, 4, 4)), Pr[:, :-1]], axis=1
                )
                valid = spd(P_in)
                X1, P1 = np.full_like(Xr, np.nan), np.full_like(Pr, np.nan)
                for b in range(B):
                    model = pack_model(
                        g["model_F"],
                        g["model_H"],
                        g["model_Q0"],
                        g["model_R0"],
                        g["model_P0"],
                        g["x0_hat"][b],
                    )
                    for k in range(T):
                        if valid[b, k]:
                            X1[b, k], P1[b, k], _ = lib.step_from(
                                "ASTF", model, x_in[b, k], P_in[b, k], g["z"][b, k]
                            )
                m = valid
                tx, tp = allclose_report(X1[m], Xr[m]), allclose_report(P1[m], Pr[m])
                row.update(
                    teacher_x=tx,
                    teacher_P=tp,
                    teacher_steps=int(m.sum()),
                    teacher_pass=tx["n_bad"] == 0 and tp["n_bad"] == 0,
                )
            rows.append(row)
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in row.items()
                        if k in ("fixture", "tag", "full_pass", "teacher_pass")
                    },
                    ensure_ascii=False,
                ),
                "x",
                row.get("full_x", {}).get("l2"),
                "P",
                row.get("full_P", {}).get("l2"),
                flush=True,
            )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "octave_direct.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
