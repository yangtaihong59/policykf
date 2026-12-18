"""Run free-running C vs PyTorch parity rollouts on the actual timing inputs and compare ARMSE per model, seed, and scenario."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from inputs import BAYES, BUILD, MAIN, MODELS, OTHERS, OUT, P7, C, sha, trajectories

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["POLICYKF_C_BUILD"] = str(BUILD / "current/build")
os.environ["POLICYKF_C_LEGACY_P_REF"] = "0"
sys.path.insert(0, str(C / "tests/python"))
import policykf_ref as ref  # noqa: E402
from policykf_c import CLib  # noqa: E402


def truths(folder: Path, data: list) -> dict:
    """Load ground-truth positions from the exact trajectories used to generate timing.bin."""
    result = {}
    for item in json.loads((folder / "timing-inputs.json").read_text())["items"]:
        name, model, z = data[item["index"]]
        if folder == MAIN:
            source = P7.parent / "prior-table/data" / (item["family"] + ".npz")
            i = item["traj"]
        else:
            source = Path(item["source"])
            assert "/data/selection/" in str(source) and sha(source) == item["sha256"]
            i = 0
        with np.load(source) as raw:
            assert np.array_equal(z, raw["z"][i])
            assert np.array_equal(model[60:], raw["x0_hat"][i])
            result[name] = raw["x_true"][i, :, :2]
    return result


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compare(preview: bool) -> None:
    lib = CLib("mixed")
    print("PyTorch", ref.torch.__version__, "CPU", flush=True)
    weights = json.loads((OUT / "weights.json").read_text())
    rows = []
    metrics = []
    dest = BUILD / "pilot" if preview else OUT
    for folder, tags, cap in [(MAIN, MODELS, 100), (BAYES, OTHERS, None)]:
        data = trajectories(folder)
        truth = truths(folder, data)
        for tag in tags[:: 5 if cap else 2] if preview else tags:
            meta = weights[tag]
            ckpt = meta["checkpoint"]
            net = ref.load_net(ckpt)
            assert all(
                p.device.type == "cpu" and p.dtype == ref.torch.float32
                for p in net.parameters()
            )
            blob = Path(meta["file"]).read_bytes()
            errors = {}
            for name, m, z in data[:1] if preview else data:
                it = SimpleNamespace(
                    F=m[:16].reshape(4, 4),
                    H=m[16:24].reshape(2, 4),
                    Q0=m[24:40].reshape(4, 4),
                    R0=m[40:44].reshape(2, 2),
                    P0=m[44:60].reshape(4, 4),
                    x0_hat=m[60:],
                    z=z,
                    push_k=-1,
                )
                c = lib.policykf_run(blob, m, z, influence_cap=cap)
                pt = ref.run_official(it, ckpt, influence_cap=cap)
                assert pt["x"].dtype == np.float64
                family = name.split("-")[0]
                error = np.stack(
                    [
                        np.sum((a["x"][:, :2] - truth[name]) ** 2, axis=1)
                        for a in (c, pt)
                    ]
                )
                errors.setdefault(family, []).append(error)
                pos = np.linalg.norm(c["x"][:, :2] - pt["x"][:, :2], axis=1)
                row = dict(
                    tag=tag,
                    traj=name,
                    T=len(z),
                    c_final0=c["x"][-1, 0],
                    pos_max_m=pos.max(),
                    pos_argmax_1based=pos.argmax() + 1,
                    vel_max_mps=np.linalg.norm(
                        c["x"][:, 2:] - pt["x"][:, 2:], axis=1
                    ).max(),
                )
                for key in c:
                    d = c[key] - pt[key]
                    assert np.isfinite(d).all()
                    row[key + "_max_abs"] = np.abs(d).max()
                    if key in ("x", "P", "P_rep"):
                        row[key + "_rel_L2"] = np.linalg.norm(d) / max(
                            1e-300, np.linalg.norm(pt[key])
                        )
                rows.append(row)
            for family, e in errors.items():
                a, b = np.sqrt(np.mean(e, axis=0)).mean(axis=-1)
                metrics.append(
                    dict(
                        tag=tag,
                        family=family,
                        n=len(e),
                        c_armse_m=a,
                        pt_armse_m=b,
                        abs_m=abs(a - b),
                        rel=abs(a / b - 1),
                    )
                )
            print(tag, len(rows), len(metrics), flush=True)
            write_rows(dest / "parity.csv", rows)
            write_rows(dest / "armse.csv", metrics)
    if not preview:
        assert (
            len(rows) == 948
            and len(metrics) == 273
            and sum(a["T"] for a in rows) == 426000
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    compare(ap.parse_args().preview)
