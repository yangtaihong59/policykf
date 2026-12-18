"""PolicyKF training: recipe YAML + seed -> checkpoint. Reading order: recipe.py -> loop.py -> loss.py.

Also re-exports recipe-independent artifact utilities (reused by Phase B and other research lines);
load_checkpoint returns the active core network.
"""

from policykf.core.checkpoint import (
    CHECKPOINT_SCHEMA,
    atomic_write_bytes,
    load_checkpoint,
    save_checkpoint,
    sha256_file,
    state_dict_sha256,
)
from policykf.train.loop import atomic_write_json, main

__all__ = [
    "CHECKPOINT_SCHEMA",
    "atomic_write_bytes",
    "atomic_write_json",
    "load_checkpoint",
    "main",
    "save_checkpoint",
    "sha256_file",
    "state_dict_sha256",
]
