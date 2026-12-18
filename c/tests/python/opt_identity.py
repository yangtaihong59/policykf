"""Verify whether primary (-O2) and supplementary (-O3 -march=native) builds produce bit-identical outputs (FP64 and FP32 separately; C1 methods and PolicyKF).

Usage: python3 opt_identity.py --out $POLICYKF_DATA/c-bench/opt_identity.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs as I  # noqa: E402
from policykf_c import GPB1, RPRIOR, CLib  # noqa: E402

WEIGHTS = Path(
    os.environ.get(
        "POLICYKF_C_WEIGHTS", os.environ.get("POLICYKF_DATA", "$POLICYKF_DATA") + "/weights"
    )
)
CASES = (
    ("KF", None),
    ("GPB1", GPB1),
    ("AORKF", None),
    ("SSMKF-S", None),
    ("SWRKF", None),
    ("ASTF", None),
    ("RSTKF", None),
)


def policykf_blobs():
    for m in json.loads((WEIGHTS / "manifest.json").read_text())["models"]:
        yield m["name"], (WEIGHTS / f"{m['name']}.pkfnet").read_bytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = I.selection("YH10", 0, 2) + I.selection("YH16", 0, 2) + I.selection("YH22", 0, 2)
    items += I.selection("YH21", 0, 1)
    for cell in I.oof_cells():
        items += I.oof(cell, 0, 1)
    policykf_items = [
        I.selection("YH16", 0, 1)[0],
        I.oof(I.oof_cells()[0], 0, 1)[0],
        I.e8_items("B0", 0, 1)[3],
    ]
    res = {}
    for prec in ("fp64", "fp32"):
        a, b = CLib(prec), CLib(f"o3n_{prec}")
        n_same = n = 0
        diff = []
        for it in items:
            cases = list(CASES) + ([("R-prior", RPRIOR)] if it.T <= 100 else [])
            for name, par in cases:
                if name == "ASTF" and prec == "fp32":  # ASTF does not support FP32 build
                    continue
                cm = "GPB" if par else name
                xa, Pa, da = a.run(cm, it.model64(), it.z, par=par)
                xb, Pb, db = b.run(cm, it.model64(), it.z, par=par)
                same = (
                    np.array_equal(xa, xb, equal_nan=True)
                    and np.array_equal(Pa, Pb, equal_nan=True)
                    and np.array_equal(da, db, equal_nan=True)
                )
                n += 1
                n_same += same
                if not same:
                    diff.append(dict(method=name, input=it.name))
        res[prec] = dict(cases=n, bit_identical=n_same, different=diff)
        print(prec, f"{n_same}/{n} bit-identical", diff[:5], flush=True)
        # PolicyKF (C2): 12 exported models x 3 inputs, comparing xhat+, P+, P_rep, and all outputs
        n_same = n = 0
        diff = []
        for model, blob in policykf_blobs():
            for it in policykf_items:
                ra = a.policykf_run(blob, it.model64(), it.z, it.push_k, it.push_dx, it.push_scale)
                rb = b.policykf_run(blob, it.model64(), it.z, it.push_k, it.push_dx, it.push_scale)
                same = all(np.array_equal(ra[k], rb[k], equal_nan=True) for k in ra)
                n += 1
                n_same += same
                if not same:
                    diff.append(dict(method="PolicyKF", model=model, input=it.name))
        res[f"policykf_{prec}"] = dict(cases=n, bit_identical=n_same, different=diff)
        print(f"PolicyKF {prec}", f"{n_same}/{n} bit-identical", diff[:5], flush=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
