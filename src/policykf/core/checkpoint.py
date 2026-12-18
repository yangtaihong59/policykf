"""Checkpoint serialization and verification (schema policykf.checkpoint.v1; also reads assets-v1 lrkf.checkpoint.v1)."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path

import torch

from policykf.core.net import PolicyKFNet, net_from_config
from policykf.paths import resource_path

CHECKPOINT_SCHEMA = "policykf.checkpoint.v1"
ACCEPTED_CHECKPOINT_SCHEMAS = (CHECKPOINT_SCHEMA, "lrkf.checkpoint.v1")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(resource_path(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    """Hash key name, dtype, shape, and raw bytes in sorted key order."""
    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Write to a temp file in the same directory, fsync, then os.replace."""
    path = resource_path(path)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(resource_path(tmp), "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_checkpoint(path: str | Path, payload: dict) -> str:
    """Atomically write checkpoint, return file SHA-256, and write ``<path>.sha256`` sidecar."""
    path = Path(path)
    buf = io.BytesIO()
    torch.save(payload, buf)
    data = buf.getvalue()
    atomic_write_bytes(path, data)
    digest = hashlib.sha256(data).hexdigest()
    atomic_write_bytes(path.with_name(path.name + ".sha256"), f"{digest}  {path.name}\n".encode())
    return digest


def load_payload(path: str | Path, map_location: str = "cpu") -> dict:
    """Load and verify checkpoint payload with SHA-256 and safe weights_only deserialization."""
    path = resource_path(path)
    expected = path.with_name(path.name + ".sha256").read_text().split()[0]
    if sha256_file(path) != expected:
        raise ValueError(f"Checkpoint file SHA-256 mismatch with sidecar: {path}")
    # assets-v1 checkpoints record config.torch as torch.torch_version.TorchVersion (a str subclass).
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("schema") not in ACCEPTED_CHECKPOINT_SCHEMAS:
        raise ValueError(f"Unknown checkpoint schema {payload.get('schema')!r}")
    if state_dict_sha256(payload["state_dict"]) != payload["state_dict_sha256"]:
        raise ValueError("Checkpoint state_dict SHA-256 mismatch")
    return payload


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> tuple[PolicyKFNet, dict]:
    """Load, verify, and instantiate network; returns (net, payload). Call net.eval() before inference."""
    payload = load_payload(path, map_location)
    net = net_from_config(payload["net_config"])
    net.load_state_dict(payload["state_dict"])  # strict: key sets must match exactly
    net.r_train = payload.get("config", {}).get("model", {}).get("r")
    return net, payload


__all__ = [
    "CHECKPOINT_SCHEMA",
    "atomic_write_bytes",
    "load_checkpoint",
    "load_payload",
    "save_checkpoint",
    "sha256_file",
    "state_dict_sha256",
]
