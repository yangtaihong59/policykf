"""Fixed inputs for parity checks and benchmarking (read-only, SHA-256 verified per file).

Sources:
  * selection1000: fixed order from bayes_reference_20260929/selection/inputs-manifest.json
    (trajectory_id order), taking the first trajectories of YH10/YH16/YH22; timing also takes
    the 1st trajectory of YH21 (same input as paper evidence-B). Reads F/H/Q0/R0/P0/x0_hat/z
    strictly via the allowlisted loader load_filter_input.
  * Out-of-family pool OOF-A: out_of_family_20260930/data_A, verified against data-manifest.json;
    reads only nominal model, x0_hat, z. OOF-B (data_B), confirmation pools, and test64 are rejected.
  Ground truth is read only after filtering via truth() for RMSE computation.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from policykf.paths import resource_path
from policykf_bench.baselines.bayes_ref.inputs import load_filter_input, load_truth

OUT = Path(os.environ.get("POLICYKF_DATA", "$POLICYKF_DATA")) / "outputs"
SEL_MANIFEST = OUT / "evaluations/bayes_reference_20260929/selection/inputs-manifest.json"
OOF_DIR = OUT / "evaluations/out_of_family_20260930"
FORBIDDEN = ("confirmation", "confirm_sealed", "data_B", "results_B", "test64", "OOF-B", "/confirm")


def _guard(p: Path) -> Path:
    s = str(p)
    if any(f in s for f in FORBIDDEN):
        raise PermissionError(f"Access to sealed/forbidden path denied: {s}")
    return p


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@dataclass
class Item:
    """Single fixed input: nominal model + initial estimate + measurements; truth_ref is post-hoc only."""

    name: str
    home: str  # YH10 / YH16 / YH22 / YH21, or GENERIC (out-of-family pool)
    F: np.ndarray
    H: np.ndarray
    Q0: np.ndarray
    R0: np.ndarray
    P0: np.ndarray
    x0_hat: np.ndarray
    z: np.ndarray  # [T,2]
    source: str
    sha256: str
    truth_ref: tuple  # ("npz", path), ("oof", path, index), or ("e8", path, index, push)
    push_k: int = -1  # E8 perturbation: modify xhat+, P+ after step push_k (-1 disables)
    push_dx: tuple = (0.0, 0.0)
    push_scale: float = 1.0

    @property
    def T(self) -> int:
        return int(self.z.shape[0])

    def model64(self) -> np.ndarray:
        parts = [
            np.asarray(a, dtype=np.float64).reshape(-1)
            for a in (self.F, self.H, self.Q0, self.R0, self.P0, self.x0_hat)
        ]
        return np.ascontiguousarray(np.concatenate(parts))

    def truth(self) -> np.ndarray:
        if self.truth_ref[0] == "array":
            return np.asarray(self.truth_ref[1], dtype=np.float64)
        if self.truth_ref[0] == "npz":
            return load_truth(self.truth_ref[1])
        if self.truth_ref[0] == "e8":
            with np.load(_guard(Path(self.truth_ref[1])), allow_pickle=False) as a:
                w = a["w"][self.truth_ref[2]][None]
                v = a["v"][self.truth_ref[2]][None]
            return e8_truth_measure(w, v, self.truth_ref[3])[0][0]
        with np.load(_guard(resource_path(self.truth_ref[1])), allow_pickle=False) as a:
            return np.asarray(a["x_true"][self.truth_ref[2]], dtype=np.float64)


def synthetic_items(
    n: int = 3, T: int = 60, *, r0_scale: float = 1.0, push: bool = False, seed: int = 20261218
) -> list[Item]:
    """Generate deterministic synthetic CV trajectories with outliers/shocks for standalone C parity tests."""
    from policykf.datagen.model import trackset
    from policykf.datagen.noise import NoiseSpec
    from policykf.datagen.sim import trajsim

    m = trackset(r=100.0 * r0_scale)
    rng = np.random.default_rng(seed)
    spec = NoiseSpec(
        family="F10",
        params=dict(
            proc=dict(p=0.05, kappa=50.0),
            meas=dict(p=0.10, kappa=100.0),
            combo="none",
            extra={},
        ),
    )
    batch = trajsim(m, spec, T, n, rng)
    out = []
    for i in range(n):
        kw = {}
        if push and i == n - 1:
            kw = dict(push_k=min(30, T - 5), push_dx=(150.0, -100.0), push_scale=0.01)
        out.append(
            Item(
                name=f"synth-{i:02d}",
                home="SYNTH",
                F=m.F,
                H=m.H,
                Q0=m.Q0,
                R0=m.R0,
                P0=m.P0,
                x0_hat=np.asarray(batch.x0_hat[i], dtype=np.float64),
                z=np.ascontiguousarray(batch.z[i], dtype=np.float64),
                source="synthetic",
                sha256="0" * 64,
                truth_ref=("array", np.asarray(batch.x_true[i], dtype=np.float64)),
                **kw,
            )
        )
    return out


def selection(home: str, start: int, stop: int) -> list[Item]:
    man = json.loads(resource_path(SEL_MANIFEST).read_text())
    out = []
    for i, rec in enumerate(man[home][start:stop], start=start):
        p = _guard(resource_path(rec["path"]))
        got = sha256(p)
        if got != rec["sha256"]:
            raise ValueError(f"selection input SHA-256 mismatch: {p}")
        inp = load_filter_input(p)
        out.append(
            Item(
                name=f"{home}-sel{i + 1:04d}",
                home=home,
                F=inp.F,
                H=inp.H,
                Q0=inp.Q0,
                R0=inp.R0,
                P0=inp.P0,
                x0_hat=inp.x0_hat,
                z=inp.z,
                source=str(p),
                sha256=got,
                truth_ref=("npz", str(p)),
            )
        )
    return out


def oof_cells() -> list[str]:
    man = json.loads(resource_path(OOF_DIR / "data-manifest.json").read_text())
    return [r["cell"] for r in man["rows"] if r["pool"] == "A"]


def oof(cell: str, start: int, stop: int) -> list[Item]:
    man = json.loads(resource_path(OOF_DIR / "data-manifest.json").read_text())
    rows = [r for r in man["rows"] if r["pool"] == "A" and r["cell"] == cell]
    if len(rows) != 1:
        raise KeyError(cell)
    p = _guard(resource_path(rows[0]["path"]))
    got = sha256(p)
    if got != rows[0]["sha256"]:
        raise ValueError(f"OOF-A input SHA-256 mismatch: {p}")
    keys = ("model_F", "model_H", "model_Q0", "model_R0", "model_P0", "x0_hat", "z")
    with np.load(p, allow_pickle=False) as a:
        g = {k: np.asarray(a[k], dtype=np.float64) for k in keys}
    out = []
    for i in range(start, stop):
        out.append(
            Item(
                name=f"OOFA-{cell}-{i:03d}",
                home="GENERIC",
                F=g["model_F"],
                H=g["model_H"],
                Q0=g["model_Q0"],
                R0=g["model_R0"],
                P0=g["model_P0"],
                x0_hat=g["x0_hat"][i].copy(),
                z=g["z"][i].copy(),
                source=f"{p}#{i}",
                sha256=got,
                truth_ref=("oof", str(p), i),
            )
        )
    return out


def write_bin(path: Path, items: list[Item]) -> None:
    """Benchmark input binary: magic "PKFBIN01", count, then per-item name[64], T, model[64], z[T][2] (little-endian)."""
    with open(path, "wb") as f:
        f.write(b"PKFBIN01")
        f.write(struct.pack("<i", len(items)))
        for it in items:
            nm = it.name.encode()[:63]
            f.write(nm + b"\0" * (64 - len(nm)))
            f.write(struct.pack("<i", it.T))
            f.write(it.model64().astype("<f8").tobytes())
            f.write(np.ascontiguousarray(it.z, dtype="<f8").tobytes())


# ---------------------------------------------------------------------------
# E8 perturbation samples (read-only official E8 inputs; generation matches E8 code/e8.py truth_measure / parameters)
# ---------------------------------------------------------------------------

E8_DIR = Path(os.environ.get("POLICYKF_DATA", "$POLICYKF_DATA") + "/push-eval")
E8_T0 = 99
E8_PUSHES = ("none", "P1a", "P1b", "P2a", "P2b", "P3")


def _trackset():
    T = 1.0
    I2, O2 = np.eye(2), np.zeros((2, 2))
    F = np.block([[I2, T * I2], [O2, I2]])
    H = np.block([[I2, O2]])
    Q0 = 0.5 * np.block([[T**3 / 3 * I2, T**2 / 2 * I2], [T**2 / 2 * I2, T * I2]])
    R0 = 100.0 * I2
    P0 = np.diag([1e4, 1e4, 100.0, 100.0])
    x0 = np.array([0.0, 0.0, 10.0, 10.0])
    return F, H, Q0, R0, P0, x0


def e8_truth_measure(w: np.ndarray, v: np.ndarray, push: str):
    """E8 code/e8.py truth_measure: P1a/P1b scale process noise at step T0 by sqrt(100) / sqrt(1000)."""
    F, H, _, _, _, x0 = _trackset()
    w = w.copy()
    if push.startswith("P1"):
        w[:, E8_T0] *= np.sqrt(100.0 if push == "P1a" else 1000.0)
    x = np.broadcast_to(x0, (len(w), 4)).copy()
    xs = np.empty((len(w), 200, 4))
    for k in range(200):
        x = x @ F.T + w[:, k]
        xs[:, k] = x
    return xs, xs @ H.T + v


def e8_parameters(push: str, direction: np.ndarray):
    """E8 code/e8.py parameters: P2a/P2b shift position by 50/200 m; P3 shifts 50 m and scales P by 0.01."""
    if push in ("P2a", "P2b", "P3"):
        return direction * (200.0 if push == "P2b" else 50.0), (0.01 if push == "P3" else 1.0)
    return np.zeros_like(direction), 1.0


def e8_items(background: str, start: int, stop: int, pushes=E8_PUSHES) -> list[Item]:
    p = _guard(E8_DIR / "formal/data" / f"{background}.npz")
    expect = json.loads((E8_DIR / "final-artifact-sha256.json").read_text())[str(p)]
    got = sha256(p)
    if got != expect:
        raise ValueError(f"E8 input SHA-256 mismatch: {p}")
    F, H, Q0, R0, P0, _ = _trackset()
    out = []
    with np.load(p, allow_pickle=False) as a:
        for i in range(start, stop):
            for push in pushes:
                _, z = e8_truth_measure(a["w"][i][None], a["v"][i][None], push)
                dx, scale = e8_parameters(push, a["direction"][i])
                hooked = push in ("P2a", "P2b", "P3")
                out.append(
                    Item(
                        name=f"E8-{background}-{i:03d}-{push}",
                        home="GENERIC",
                        F=F,
                        H=H,
                        Q0=Q0,
                        R0=R0,
                        P0=P0,
                        x0_hat=a["x0_hat"][i].copy(),
                        z=z[0],
                        source=f"{p}#{i}",
                        sha256=got,
                        truth_ref=("e8", str(p), i, push),
                        push_k=E8_T0 if hooked else -1,
                        push_dx=tuple(float(v) for v in dx),
                        push_scale=float(scale),
                    )
                )
    return out
