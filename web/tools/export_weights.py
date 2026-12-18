"""Export PolicyKF checkpoints (W16 / W32 / W64) into browser weight binaries and manifest.

Usage:
    python3 web/tools/export_weights.py [--assets-dir $POLICYKF_ASSETS] [--out web/weights] [--dtype f32]

Notes:
- Original PyTorch checkpoint weights are stored in float32; by default they are packed as
  little-endian float32 (<f4) and promoted losslessly to Float64Array in the browser.
  Passing --dtype f64 writes little-endian float64 (<f8), bit-identical after promotion.
- Each checkpoint file SHA-256 and state_dict SHA-256 is verified prior to export.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from policykf.core.checkpoint import load_checkpoint, sha256_file  # noqa: E402
from policykf.core.features import evidence_threshold  # noqa: E402

# Public primary models consistent with demo/registry.py and tools/release-assets.json (seed 2026311101)
MODELS: list[dict] = [
    dict(
        id="w16",
        label="W16-L2 push03",
        rel="model-W16-L2-resln-push03-2026311101.pt",
        checkpoint_sha256="f34462435c36651256e4aa2787085e798986d21a2396f96934c0d296c5953beb",
        note="6400 updates; seed 2026311101",
    ),
    dict(
        id="w32",
        label="W32-L2 push03",
        rel="model-W32-L2-resln-push03-2026311101.pt",
        checkpoint_sha256="9319d0b9ce3b5945f2f2a4bb2e22108f1c691bcfc5a55cb78386591f04f4aad7",
        note="6400 updates; seed 2026311101",
    ),
    dict(
        id="w64",
        label="W64-L2 push03",
        rel="model-W64-L2-resln-push03-2026311101.pt",
        checkpoint_sha256="0662d8c810f140bd8e69a2980b4d6857b70ce6a6bc0550117fdc535ba64ec871",
        note="6400 updates; seed 2026311101",
    ),
]


def tensors_in_order(net, sd: dict[str, torch.Tensor]) -> list[tuple[str, np.ndarray]]:
    """Collect all parameter tensors in a fixed order matching c/src/policykf_net.c, ensuring every key is used once."""
    L = net.layers
    names: list[str] = []
    for layer in range(L):
        pre = "gru" if layer == 0 else f"gru_stack.{layer - 1}"
        names += [f"{pre}.weight_ih", f"{pre}.weight_hh", f"{pre}.bias_ih", f"{pre}.bias_hh"]
    if L > 1:
        for i in range(L - 1):
            names += [f"gru_stack_ln.{i}.weight", f"gru_stack_ln.{i}.bias"]
        names += ["gru_out_ln.weight", "gru_out_ln.bias"]
    for head in ("lam", "alpha", "db", "s"):
        names += [f"head_{head}.weight", f"head_{head}.bias"]
    names += ["cal_mlp.0.weight", "cal_mlp.0.bias", "head_cal.weight", "head_cal.bias"]

    if sorted(names) != sorted(sd.keys()):
        raise ValueError(
            f"state_dict key mismatch: extra {sorted(set(sd) - set(names))}, missing {sorted(set(names) - set(sd))}"
        )
    out: list[tuple[str, np.ndarray]] = []
    for name in names:
        t = sd[name].detach().cpu().contiguous()
        if t.dtype != torch.float32:
            raise ValueError(f"Expected float32 tensor, got {name}: {t.dtype}")
        out.append((name, t.numpy()))
    return out


def export_one(spec: dict, data_root: Path, out_dir: Path, dtype_tag: str) -> dict:
    ckpt = data_root / spec["rel"]
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    file_sha = sha256_file(ckpt)
    if file_sha != spec["checkpoint_sha256"]:
        raise ValueError(
            f"{spec['id']} checkpoint SHA-256 mismatch: {file_sha} != {spec['checkpoint_sha256']}"
        )

    net, payload = load_checkpoint(ckpt)
    cfg = net.config()
    if cfg.get("d_feat") != 23 or cfg.get("nz") != 2 or cfg.get("n_alpha") != 2:
        raise ValueError(f"Unsupported model config: {cfg}")
    arrays = tensors_in_order(net, payload["state_dict"])

    np_dtype = np.dtype("<f4") if dtype_tag == "f32" else np.dtype("<f8")
    flat = np.concatenate([a.reshape(-1) for _, a in arrays]).astype(np_dtype)
    raw = flat.tobytes()
    bin_name = f"{spec['id']}.bin"
    bin_path = out_dir / bin_name
    bin_path.write_bytes(raw)
    bin_sha = hashlib.sha256(raw).hexdigest()

    tensors = []
    off = 0
    for name, arr in arrays:
        tensors.append(dict(name=name, shape=list(arr.shape), offset=off, size=int(arr.size)))
        off += int(arr.size)
    assert off == int(flat.size)

    return dict(
        id=spec["id"],
        label=spec["label"],
        note=spec["note"],
        file=bin_name,
        dtype="float32" if dtype_tag == "f32" else "float64",
        endian="little",
        bytes=len(raw),
        sha256=bin_sha,
        n_params=int(flat.size),
        checkpoint_sha256=file_sha,
        state_dict_sha256=payload["state_dict_sha256"],
        r_train=float(net.r_train),
        ev_threshold=float(evidence_threshold(2)),
        config=cfg,
        tensors=tensors,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Export PolicyKF W16/W32/W64 browser weights")
    ap.add_argument("--assets-dir", default=os.environ.get("POLICYKF_ASSETS", ""))
    ap.add_argument("--out", default=str(REPO_ROOT / "web/weights"))
    ap.add_argument("--dtype", choices=("f32", "f64"), default="f32")
    args = ap.parse_args()

    if not args.assets_dir:
        raise SystemExit("Please set POLICYKF_ASSETS or pass --assets-dir")
    data_root = Path(args.assets_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    for spec in MODELS:
        entry = export_one(spec, data_root, out_dir, args.dtype)
        entries.append(entry)
        print(
            f"{entry['id']:4s}  params={entry['n_params']:6d}  bytes={entry['bytes']:7d}  "
            f"sha256={entry['sha256'][:16]}..."
        )

    manifest = dict(
        format="policykf-web-weights-v1",
        note="Original PyTorch checkpoint weights are stored in float32; saved as little-endian float32 and losslessly promoted to Float64Array in the browser",
        models={e["id"]: e for e in entries},
    )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
