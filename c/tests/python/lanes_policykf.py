"""Effect of dot-product accumulation lane count on FP32 single-eval error (basis for choosing POLICYKF_DOT_LANES).

    python3 lanes_policykf.py --out $POLICYKF_DATA/c-bench/parity_policykf/lanes.json

Compiles mixed builds (KF FP64, network FP32) for POLICYKF_DOT_LANES in {1, 8, 16, 32} into build/lanes/,
runs single-step network evaluation (teacher forcing) on the exact FP32 features and states fed into the
network along PT32 trajectories, and compares against the PT64 network; PT32 itself (PyTorch FP32 network
with MKL/OpenBLAS kernels) serves as the control. lanes=1 is sequential accumulation.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
LANES = (1, 8, 16, 32)
MODELS = (
    "W64-L1-2026311101",
    "W64-L4-resln-2026311101",
    "W256-L1-2026311101",
    "W256-L2-resln-2026311101",
)
INPUTS = (
    "YH16-sel0001",
    "OOFA-O1a_t_meas_nu3_T200-000",
    "OOFA-O5b_ghost_strong_T200-000",
    "E8-B0-000-P2a",
    "E8-B2-000-none",
)


def build(lanes: int, outdir: Path) -> Path:
    src = sorted(str(p) for p in (ROOT / "src").glob("*.c"))
    so = outdir / f"libpolicykf_mixed_{lanes}.so"
    cmd = [
        "cc",
        "-std=c99",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wshadow",
        "-Wstrict-prototypes",
        "-DPOLICYKF_NET_FLOAT",
        "-Wdouble-promotion",
        f"-DPOLICYKF_DOT_LANES={lanes}",
        f"-I{ROOT / 'include'}",
        f"-I{ROOT / 'bench'}",
        "-fPIC",
        "-shared",
        "-o",
        str(so),
        *src,
        str(ROOT / "bench/policykf_dispatch.c"),
        str(HERE / "policykf_harness.c"),
        "-lm",
    ]
    subprocess.run(cmd, check=True)
    return so


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import policykf_c
    import policykf_ref as R  # noqa: F401  (places source-final at front of sys.path)
    import torch
    from parity_policykf import SE_GROUPS, WEIGHTS, build_inputs

    bdir = ROOT / "build" / "lanes"
    bdir.mkdir(parents=True, exist_ok=True)
    for n in LANES:
        build(n, bdir)
    policykf_c.BUILD = bdir
    libs = {n: policykf_c.CLib(f"mixed_{n}") for n in LANES}
    items = {it.name: it for it in build_inputs(2, 1, 1)}
    res = dict(lanes=list(LANES), models=list(MODELS), inputs=list(INPUTS), results={})
    for model in MODELS:
        meta = json.loads((WEIGHTS / f"{model}.json").read_text())
        blob = (WEIGHTS / f"{model}.pkfnet").read_bytes()
        ck = meta["checkpoint"]
        pooled: dict = {}
        for name in INPUTS:
            it = items[name]
            pt = R.run_official(it, ck)
            feats = pt["feat"]
            h_in = np.vstack([np.zeros((1, pt["h"].shape[1])), pt["h"][:-1]])
            o64, h64 = R.net_eval(ck, feats, h_in, torch.float64)
            srcs = {"pt32": R.net_eval(ck, feats, h_in, torch.float32)}
            for n, lib in libs.items():
                srcs[f"c_lanes{n}"] = lib.net_eval(blob, feats, h_in)
            for k, (o, h) in srcs.items():
                d = pooled.setdefault(k, {g: [] for g in [*SE_GROUPS, "h_l2"]})
                for g, (a, b) in SE_GROUPS.items():
                    d[g].append(np.max(np.abs(o[:, a:b] - o64[:, a:b]), axis=1))
                den = np.linalg.norm(h64, axis=1)
                d["h_l2"].append(np.linalg.norm(h - h64, axis=1) / np.where(den > 0, den, 1))
        res["results"][model] = {
            k: {
                g: dict(
                    median=float(np.median(np.concatenate(v))),
                    p99=float(np.quantile(np.concatenate(v), 0.99)),
                    max=float(np.concatenate(v).max()),
                )
                for g, v in d.items()
            }
            for k, d in pooled.items()
        }
        r = res["results"][model]
        print(
            model,
            "h_l2 median",
            {k: f"{v['h_l2']['median']:.2e}" for k, v in r.items()},
            flush=True,
        )
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
