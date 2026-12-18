"""Per-step multiply-accumulate (MAC) counts: analytical formulas following complexity.md verified against instrumented counts.

Counting rules (complexity.md): D(a,b,c)=abc; dot product of length k counts k; outer product a*b^T
counts ab; LU factorization counts q(q-1)(2q-1)/6 and each RHS counts q(q-1); element-wise scaling/add/sub,
division, sqrt/exp/log, and comparisons are not counted. This implementation also counts the two 4-D norms
for convergence checks (4 MACs each), which are not listed in the complexity.md table.

Usage: python3 macs.py --bin $POLICYKF_DATA/c-bench/timing/timing.bin --out DIR
       python3 macs.py --bin .../timing.bin --out DIR --policykf $POLICYKF_DATA/c-bench/weights
PolicyKF: network follows E11 REPORT.md closed form (layer 1: 3H(23+H), subsequent layers: 6H^2,
4 control heads: 8H, calibration head: (H+23)*32 + 32*2, dense matmuls only), plus LN variance dot
product (L*H for pre-LN residual) and actual KF-side MACs (steady-state 333, see POLICYKF_KF).
The instrumented network count is checked separately via single-step net_eval.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests/python"))
from policykf_c import CLib  # noqa: E402

# Per-stage MAC constants (this implementation; see README "Operation Count" section)
CPRED = 16 + 64 + 64  # F*x + (F*P)*F^T
U_KFM = (
    8 + 32 + 16 + 32 + 9 + 8 + 32 + 64
)  # kf.m measurement update: Hx, HP, HPH^T, PH^T, K, Knu, KH, KHP = 201
NORMS = 8  # Convergence check ||dx||, ||x||
D_FULL = 16 + 4 + 8 + 48  # dx*dx^T + r*r^T + Hx + HPH^T = 76 (D in complexity.md)
SOLVE44, SOLVE22, RDIV42 = 62, 5, 9
ASTF_IT = 248  # ASTF per iteration (see README)
SW_FWD = CPRED + U_KFM  # SWRKF forward step: 345
SW_BWD = 762  # SWRKF backward step (RTS + F_Q + F_R)
SW_NOISE = SOLVE44 + SOLVE22  # SWRKF per-window-step tr(F_Q Q^-1), tr(F_R R^-1)

FORMULA = {
    "KF": "Cpred(144) + U_kf.m(201) = 345; minimal KSK^T form in complexity.md is 265",
    "AORKF": "144 + n*(U 201 + norms 8) + (n - conv)*(D 76 + Solve44 62 + Solve22 5)",
    "SSMKF-S": "144 + n_R*(U 201 + D_R 60 + Solve22 5) + n_Q*(U 201 + D_Q 16 + Solve44 62)",
    "SWRKF": "n*(M*(fwd 345 + bwd 762) + norms 8) + (n - conv)*M*(Solve44 62 + Solve22 5)",
    "ASTF": "144 + n*248 + n_match*62 (one 4x4 mrdivide per match_1 iteration)",
    "RSTKF": "144 + Inv44 62 + n*(Inv44 62 + U 201 + norms 8) + (n - conv)*(D 76 + D1E 64 + Solve22 5 + Inv44 62)",
    "GPB1": "complexity.md: parents*144 + cands*121; this H=[I 0] specialization counted separately",
    "R-prior": "complexity.md: parents*144 + cands*121; this H=[I 0] specialization counted separately",
}
UPPER = {
    "KF": 345,
    "AORKF": 144 + 50 * (U_KFM + NORMS + D_FULL + SOLVE44 + SOLVE22),
    "SSMKF-S": 144 + 50 * (U_KFM + 60 + SOLVE22) + 50 * (U_KFM + 16 + SOLVE44),
    "SWRKF": 2 * (10 * (SW_FWD + SW_BWD) + NORMS) + 2 * 10 * SW_NOISE,
    "ASTF": 144 + 50 * ASTF_IT + 100 * 62,
    "RSTKF": 144 + 62 + 50 * (62 + U_KFM + NORMS + D_FULL + 64 + SOLVE22 + 62),
    "GPB1": 361 * 144 + 1369 * 121,
    "R-prior": 160801 * 144 + 641601 * 121,
}
PAR = {"GPB1": (3, 3, 1, 1e-16), "R-prior": (5, 5, 4, 1e-16)}


def formula_per_step(method: str, d: np.ndarray) -> np.ndarray:
    n, c = d[:, 0], d[:, 1]
    if method == "KF":
        return np.full(len(d), float(CPRED + U_KFM))
    if method == "AORKF":
        return CPRED + n * (U_KFM + NORMS) + (n - c) * (D_FULL + SOLVE44 + SOLVE22)
    if method == "SSMKF-S":
        return CPRED + d[:, 0] * (U_KFM + 60 + SOLVE22) + d[:, 1] * (U_KFM + 16 + SOLVE44)
    if method == "SWRKF":
        M = d[:, 2]
        return n * (M * (SW_FWD + SW_BWD) + NORMS) + (n - c) * M * SW_NOISE
    if method == "ASTF":
        return CPRED + n * ASTF_IT + d[:, 2] * 62
    if method == "RSTKF":
        return CPRED + 62 + n * (62 + U_KFM + NORMS) + (n - c) * (D_FULL + 64 + SOLVE22 + 62)
    # GPB: complexity.md convention
    return d[:, 1] * 144 + d[:, 2] * 121


# ---- PolicyKF (C2): network uses E11 closed form (dense matmul), plus LN variance dot and actual KF count ----
POLICYKF_KF = dict(
    Cpred=144,
    innov=8 + 32 + 16,
    dz=8,
    whiten=1 + 1 + 2,
    PHt=32,
    Sk=16,
    chol=1,
    solve=8,
    Hx=8,
    Kinnov=8,
    KS=16,
    KSKt=32,
)  # Steady-state 333; first step skips dz H*xhat+ (325)
E11_KF = 320  # E11 REPORT.md: full step = network + 320


def policykf_formula(H: int, L: int, resln: bool, T: int) -> dict:
    D, C = 23, 32
    net = 3 * H * (D + H) + (L - 1) * 6 * H * H + 8 * H + C * (H + D) + 2 * C
    ln = L * H if resln else 0
    kf = sum(POLICYKF_KF.values()) - POLICYKF_KF["dz"] / T
    return dict(net_e11=net, ln=ln, kf=kf, total=net + ln + kf, e11_total=net + E11_KF)


def policykf_rows(lib, wdir: Path, inputs) -> list[dict]:
    rows = []
    for m in json.loads((wdir / "manifest.json").read_text())["models"]:
        blob = (wdir / f"{m['name']}.pkfnet").read_bytes()
        info = lib.policykf_info(blob)
        for name, model, z in inputs:
            T = len(z)
            lib.macs_reset()
            lib.policykf_run(blob, model, z)
            total = lib.macs() / T
            lib.macs_reset()
            lib.net_eval(blob, np.zeros((T, 23)), np.zeros((T, info["hidden"] * info["layers"])))
            net = lib.macs() / T
            f = policykf_formula(info["hidden"], info["layers"], bool(info["resln"]), T)
            rows.append(
                dict(
                    method="PolicyKF",
                    model=m["name"],
                    input=name,
                    T=T,
                    n_params=m["n_params"],
                    macs_instrumented=total,
                    net_instrumented=net,
                    kf_instrumented=total - net,
                    formula=f,
                    net_equals_formula=bool(abs(net - f["net_e11"] - f["ln"]) < 1e-9),
                    kf_equals_formula=bool(abs(total - net - f["kf"]) < 1e-9),
                )
            )
            print(
                f"{name:16s} {m['name']:28s} inst {total:10.1f} (net {net:.0f}, KF {total - net:.2f})"
                f"  formula {f['total']:.2f}  E11 {f['e11_total']}",
                flush=True,
            )
    return rows


def read_bin(path: Path):
    raw = path.read_bytes()
    assert raw[:8] == b"PKFBIN01"
    n = struct.unpack_from("<i", raw, 8)[0]
    off, out = 12, []
    for _ in range(n):
        name = raw[off : off + 64].split(b"\0")[0].decode()
        T = struct.unpack_from("<i", raw, off + 64)[0]
        model = np.frombuffer(raw, "<f8", 64, off + 68).copy()
        z = np.frombuffer(raw, "<f8", 2 * T, off + 68 + 512).reshape(T, 2).copy()
        off += 68 + 512 + 16 * T
        out.append((name, model, z))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-rprior-long", action="store_true")
    ap.add_argument(
        "--policykf",
        default="",
        help="PolicyKF weights directory: measure PolicyKF only and write macs_policykf.json",
    )
    args = ap.parse_args()
    lib = CLib("macs")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.policykf:
        rows = policykf_rows(lib, Path(args.policykf), read_bin(Path(args.bin)))
        (out / "macs_policykf.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        return
    rows = []
    for name, model, z in read_bin(Path(args.bin)):
        for method in ("KF", "GPB1", "R-prior", "AORKF", "SSMKF-S", "SWRKF", "ASTF", "RSTKF"):
            if method == "R-prior" and args.skip_rprior_long and len(z) > 1000:
                continue
            cm = "GPB" if method in PAR else method
            lib.macs_reset()
            _, _, d = lib.run(cm, model, z, par=PAR.get(method))
            measured = lib.macs() / len(z)
            f = float(formula_per_step(method, d).mean())
            row = dict(
                method=method,
                input=name,
                T=len(z),
                macs_instrumented=measured,
                macs_formula=f,
                upper_bound=UPPER[method],
                formula=FORMULA[method],
            )
            if method in PAR:
                row["complexity_md_actual"] = f  # parents*144 + cands*121 (actual surviving counts)
                row["mean_parents"] = float(d[:, 1].mean())
                row["mean_cands"] = float(d[:, 2].mean())
                row["mean_alive_labels"] = float(d[:, 0].mean())
            else:
                row["formula_equals_instrumented"] = bool(abs(f - measured) < 1e-9)
                row["mean_iter"] = float(d[:, 0].mean()) if method != "KF" else 0.0
                if method == "SSMKF-S":
                    row["mean_iter_Q"] = float(d[:, 1].mean())
                if method == "ASTF":
                    row["mean_match"] = float(d[:, 2].mean())
            rows.append(row)
            print(
                f"{name:16s} {method:8s} inst {measured:14.1f}  formula {f:14.1f}  upper {UPPER[method]}",
                flush=True,
            )
    (out / "macs.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
