"""Fixed inputs for paper PC timing benchmarks. Opens only original P7 and the four public selection scenarios."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np

C = Path(__file__).resolve().parents[2]
_DATA_ENV = os.environ.get("PC_TIMING_DATA") or os.environ.get("POLICYKF_DATA")
D = Path(_DATA_ENV).resolve() if _DATA_ENV else Path("$POLICYKF_DATA")
ROOT = Path(os.environ.get("PC_TIMING_ROOT", C / "build/pc_timing")).resolve()
BUILD = ROOT / "scratch"
OUT = ROOT / "derived"
P7 = Path(
    os.environ.get("PC_TIMING_P7", D / "pc-timing/gapfill-eval")
)
MB = Path(
    os.environ.get(
        "PC_TIMING_MB", D / "pc-timing/modelbased-prior"
    )
)
CT = Path(os.environ.get("PC_TIMING_CT", D / "c-bench"))
SL = Path(os.environ.get("PC_TIMING_SL", D / "pc-timing/small-ladder"))
TUNED = Path(os.environ.get("PC_TIMING_TUNED", D / "tuned-cost-20261204/out"))
CASES = {"YH10": "B1", "YH22": "B2", "YH16": "B3", "YH21": "B5"}
MAIN = P7 / "timing"
BAYES = CT / "timing_policykf"
_VB_DEFAULT = [
    "AORKF",
    "SSMKF-S",
    "SWRKF",
    "ASTF",
    "RSTKF",
    "SSMKF",
    "MORKF",
    "IVBKF",
    "VBAKF-PR",
    "SWVAKF",
    "RSTKF-YH07",
    "st_ghsst",
    "sl_ghsst",
    "vg_ghsst",
    "st_ghvg",
    "sl_ghvg",
    "vg_ghvg",
    "RSTKF_fixed",
    "STKF",
    "mixture_STKF",
]
_P7_META = P7 / "events/P7-machine.json"
VB = json.loads(_P7_META.read_text())["VB20"] if _P7_META.is_file() else _VB_DEFAULT
ANCHORS = ["RSTKF_fixed", "SSMKF-S", "SWRKF"]
TRIO = ["W16-L2", "W32-L2", "W64-L2"]
SEEDS = [2026311101, 2026311201, 2026311301, 2026311401, 2026311501]
MODELS = [f"{m}-resln-push03-{s}" for m in TRIO for s in SEEDS]
OTHERS = [
    f"{m}-{s}"
    for m in ("W16-L1", "W32-L1", "W64-L1", "W64-L4-resln", "W256-L1", "W256-L2-resln")
    for s in SEEDS[:2]
]
TAGS = VB + MODELS + ["OIKF-default", "OIKF-tuned", "MCKF-default", "MCKF-tuned", "KF"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trajectories(folder: Path) -> list:
    meta = json.loads((folder / "timing-inputs.json").read_text())
    path = folder / "timing.bin"
    assert sha(path) == meta["sha256"]
    result = []
    with path.open("rb") as f:
        magic, n = struct.unpack("<8si", f.read(12))
        assert magic in (b"PKFBIN01", b"LRKFBIN1") and n == len(meta["items"]) == (
            60 if folder == MAIN else 4
        )
        for i, item in enumerate(meta["items"]):
            name, t = struct.unpack("<64si", f.read(68))
            name = name.rstrip(b"\0").decode()
            assert item["index"] == i and item["T"] == t
            if folder == MAIN:
                assert (
                    t == 400
                    and item["traj"] == i % 4
                    and name == f"{item['family']}-{i % 4:04}"
                )
            else:
                assert name == item["name"] and name.split("-")[0] in CASES
            model = np.fromfile(f, "<f8", 64)
            z = np.fromfile(f, "<f8", 2 * t).reshape(t, 2)
            result.append((name, model, z))
        assert not f.read()
    return result
