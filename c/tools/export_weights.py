"""Export PolicyKF PyTorch checkpoints to the C binary weight format (.pkfnet).

Usage:
    python c/tools/export_weights.py --out DIR --checkpoint model.pt --name W32-L2
    python c/tools/export_weights.py --out DIR --audit final-training-audit.json

Binary format (little-endian):
- 320-byte header starting with magic ``PKFNET01`` (version 2; C loader also accepts
  legacy ``LRKFNET1`` blobs for backward compatibility).
- Contiguous little-endian float32 parameter payload ordered as:
  GRU layers [W_ih, W_hh, b_ih, b_hh] -> pre-LN residual layer norms [weight, bias]
  and output LN -> policy heads lam/alpha/db/s [weight, bias] -> calibration head
  [cal_mlp.0, head_cal].
- Sidecar JSON with configuration, tensor table, source SHA-256, and output SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch

from policykf.core.checkpoint import load_checkpoint
from policykf.core.features import evidence_threshold
from policykf.core.net import ALPHA_MAX, LAM_MIN, SHIFT_C

HEADER = 320
MAGIC = b"PKFNET01"
SUPPORTED_KEYS = {
    "d_feat",
    "nz",
    "n_alpha",
    "hidden",
    "lam_min",
    "alpha_max",
    "shift_c",
    "heads",
    "evidence",
    "cal_hidden",
    "gru_layers",
    "feature_p_ref_diag",
    "loss_mse_reference",
    "alpha_floor_one",
    "bias_clip",
    "dz_mode",
    "gru_residual_ln",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def checkpoint_r_train(payload: dict) -> float:
    """Extract training nominal measurement variance from checkpoint metadata."""
    config = payload.get("config", {})
    if "nominal_model" in config:
        value = config["nominal_model"].get("R0")
        label = "config.nominal_model.R0"
    else:
        value = config.get("model", {}).get("r")
        label = "config.model.r"
    if value is None:
        raise ValueError(f"Checkpoint is missing {label}")
    a = np.asarray(value, dtype=np.float64)
    if a.ndim == 0:
        r = float(a)
    elif a.ndim == 2 and a.shape[0] > 0 and a.shape[0] == a.shape[1]:
        r = float(a[0, 0])
        if not np.isfinite(r) or not np.array_equal(a, np.eye(a.shape[0]) * r):
            raise ValueError(f"{label} must be a positive isotropic diagonal matrix")
    else:
        raise ValueError(f"{label} must be a positive scalar or isotropic diagonal matrix")
    if not np.isfinite(r) or r <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return r


def tensors_in_order(net, sd: dict) -> list[tuple[str, np.ndarray]]:
    H, L = net.hidden, net.layers
    resln = L > 1
    names = []
    for layer in range(L):
        pre = "gru" if layer == 0 else f"gru_stack.{layer - 1}"
        names += [f"{pre}.weight_ih", f"{pre}.weight_hh", f"{pre}.bias_ih", f"{pre}.bias_hh"]
    if resln:
        for i in range(L - 1):
            names += [f"gru_stack_ln.{i}.weight", f"gru_stack_ln.{i}.bias"]
        names += ["gru_out_ln.weight", "gru_out_ln.bias"]
    for head in ("lam", "alpha", "db", "s"):
        names += [f"head_{head}.weight", f"head_{head}.bias"]
    names += ["cal_mlp.0.weight", "cal_mlp.0.bias", "head_cal.weight", "head_cal.bias"]
    if sorted(names) != sorted(sd):
        raise ValueError(
            f"state_dict keys do not match export order: extra={sorted(set(sd) - set(names))}, "
            f"missing={sorted(set(names) - set(sd))}"
        )
    out = []
    for n in names:
        t = sd[n].detach().cpu()
        if t.dtype != torch.float32:
            raise ValueError(f"Expected FP32 tensor for {n}, got {t.dtype}")
        out.append((n, t.numpy()))
    shapes = dict((n, a.shape) for n, a in out)
    assert shapes["gru.weight_ih"] == (3 * H, 23) and shapes["head_lam.weight"] == (2, H)
    assert shapes["cal_mlp.0.weight"] == (32, H + 23) and shapes["head_cal.weight"] == (2, 32)
    return out


def check_config(net, cfg: dict) -> None:
    extra = set(cfg) - SUPPORTED_KEYS
    if extra:
        raise ValueError(f"Unsupported net_config keys for C export: {sorted(extra)}")
    ok = (
        cfg["d_feat"] == 23
        and cfg["nz"] == 2
        and cfg["n_alpha"] == 2
        and cfg["evidence"]
        and list(cfg["heads"]) == ["lam", "alpha", "db", "s", "cal"]
        and cfg["cal_hidden"] == 32
        and cfg.get("dz_mode", "compensated") in ("raw", "compensated")
        and net.feature_p_ref_diag is not None
        and net.layers <= 4
        and net.hidden <= 256
    )
    if not ok:
        raise ValueError(f"Checkpoint configuration is outside C library support: {cfg}")


def export(
    ckpt: Path,
    name: str,
    out_dir: Path,
    expect_sha: str | None = None,
    *,
    magic: bytes = MAGIC,
    ext: str = ".pkfnet",
) -> dict:
    file_sha = sha256(ckpt)
    if expect_sha is not None and file_sha != expect_sha:
        raise ValueError(f"SHA-256 mismatch for {ckpt}")
    net, payload = load_checkpoint(ckpt)
    cfg = dict(payload["net_config"])
    check_config(net, cfg)
    arrays = tensors_in_order(net, payload["state_dict"])
    n_params = int(sum(a.size for _, a in arrays))
    H, L = net.hidden, net.layers
    resln = int(L > 1)
    head = bytearray(HEADER)
    struct.pack_into("<8sI", head, 0, magic, 2)
    struct.pack_into(
        "<9I",
        head,
        12,
        23,
        H,
        L,
        resln,
        32,
        int(cfg.get("alpha_floor_one", True)),
        int(cfg.get("dz_mode", "compensated") == "compensated"),
        1,
        n_params,
    )
    struct.pack_into(
        "<5d",
        head,
        48,
        float(cfg.get("lam_min", LAM_MIN)),
        float(cfg.get("alpha_max", ALPHA_MAX)),
        float(cfg.get("shift_c", SHIFT_C)),
        float(net.bias_clip if net.bias_clip is not None else 0.0),
        float(evidence_threshold(2)),
    )
    struct.pack_into("<4d", head, 88, *[float(v) for v in net.feature_p_ref_diag])
    for off, s in ((120, name), (184, file_sha), (248, payload["state_dict_sha256"])):
        b = s.encode()[:64]
        head[off : off + len(b)] = b
    r_train = checkpoint_r_train(payload)
    struct.pack_into("<d", head, 312, r_train)
    data = np.concatenate([a.reshape(-1) for _, a in arrays]).astype("<f4")
    assert data.size == n_params
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}{ext}"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(bytes(head) + data.tobytes())
    tmp.replace(path)
    table, off = [], 0
    for n, a in arrays:
        table.append(dict(name=n, shape=list(a.shape), offset=off))
        off += a.size
    meta = dict(
        name=name,
        file=str(path),
        file_sha256=sha256(path),
        bytes=path.stat().st_size,
        n_params=n_params,
        checkpoint=str(ckpt),
        checkpoint_sha256=file_sha,
        state_dict_sha256=payload["state_dict_sha256"],
        updates=payload.get("updates"),
        epoch=payload.get("epoch"),
        net_config=cfg,
        ev_threshold=float(evidence_threshold(2)),
        tensors=table,
        r_train=r_train,
        blob_version=2,
        format=f"{magic.decode()} v2: 320-byte header + little-endian FP32 parameters (include/policykf_net.h)",
    )
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


def main():
    ap = argparse.ArgumentParser(description="Export PolicyKF checkpoints to .pkfnet weights for C/MCU")
    ap.add_argument("--out", required=True, help="Output directory for .pkfnet and sidecar JSON files")
    ap.add_argument("--audit", help="Training audit JSON listing runs to export")
    ap.add_argument("--checkpoint", help="Single checkpoint .pt path")
    ap.add_argument("--name", help="Export name for single checkpoint")
    args = ap.parse_args()
    out = Path(args.out)
    metas = []
    if args.audit:
        audit = json.loads(Path(args.audit).read_text())
        for r in audit["runs"]:
            metas.append(export(Path(r["checkpoint"]), r["name"], out, r.get("checkpoint_sha256")))
    elif args.checkpoint and args.name:
        metas.append(export(Path(args.checkpoint), args.name, out, None))
    else:
        ap.error("Specify either --audit or both --checkpoint and --name")
    manifest = dict(count=len(metas), models=metas)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Exported {len(metas)} model(s) -> {out}")


if __name__ == "__main__":
    main()
