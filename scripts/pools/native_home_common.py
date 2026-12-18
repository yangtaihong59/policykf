"""Native-home inputs and fixed-denominator metrics; generates no random samples and loads no learned models."""

from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np

from policykf.paths import resource_path, with_resource_locations

ROOT = resource_path(__file__).resolve().parents[2]
RETURN = resource_path(ROOT / "outputs/transfers/matlab-return/20260929T001400-67061c35")
OPEN = RETURN / "open-data"
PRODUCTION = OPEN / "production-20260928"
HOMES = {"P_KL": 100, "P_SSMFW": 200, "P_AORKF": 200, "P_MULTI": 1000, "P_SWT": 5000}
HOSTS = {
    "P_KL": ["ASTF", "RSTKF"],
    "P_SSMFW": ["SSMKF", "SSMKF-S"],
    "P_AORKF": ["AORKF"],
    "P_MULTI": ["MORKF"],
    "P_SWT": ["SWRKF"],
}
FAST = ["v10fix_fast", "fast11", "shared_fast11"]


def read(path):
    return json.loads(resource_path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with resource_path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def write(path, value):
    path = resource_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(
            clean(with_resource_locations(value) if isinstance(value, dict) else value),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    tmp.replace(path)


def save(path, **arrays):
    path = resource_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def load_records(records):
    rows = []
    for r in records:
        path = resource_path(r["npz"])
        if sha(path) != r["npz_sha256"]:
            raise ValueError(f"input changed: {path}")
        with np.load(resource_path(path)) as a:
            rows.append({k: a[k] for k in a.files})
    first = rows[0]
    for r in rows[1:]:
        for k in ("F", "H", "Q0", "R0", "P0", "x0", "time"):
            np.testing.assert_array_equal(r[k], first[k])
    result = dict(first)
    for k in ("z", "x0_hat", "x_true", "q_event", "r_event"):
        result[k] = np.concatenate([r[k] for r in rows])
    return result


def terms(x, P, truth):
    with np.errstate(all="ignore"):
        physical = np.isreal(x).all((1, 2)) & np.isreal(P).all((1, 2, 3))
        # Non-real raw outputs are kept in raw traces but excluded from physical ranking metrics.
        x_metric, P_metric = np.real(x), np.real(P)
        e = truth - x_metric
        ep = np.sum(e[..., :2] ** 2, axis=-1)
        ev = np.sum(e[..., 2:] ** 2, axis=-1)
        finite = np.isfinite(x).all((1, 2)) & np.isfinite(P).all((1, 2, 3))
        finite &= physical & np.isfinite(ep).all(1) & np.isfinite(ev).all(1)
        maha = np.full(ep.shape, np.nan)
        pd = np.zeros(len(x), dtype=bool)
        for b in np.flatnonzero(finite):
            try:
                pd[b] = bool(
                    (
                        np.linalg.eigvalsh(P_metric[b] / 2 + P_metric[b].swapaxes(-1, -2) / 2) > 0
                    ).all()
                )
            except np.linalg.LinAlgError:
                pd[b] = False
            try:
                maha[b] = (e[b] * np.linalg.solve(P_metric[b], e[b, ..., None])[..., 0]).sum(-1)
            except np.linalg.LinAlgError:
                pass
    return dict(err2_pos=ep, err2_vel=ev, finite=finite, pd=pd, maha=maha)


def stats(d):
    ep = d["err2_pos"]
    n, T = ep.shape
    with np.errstate(all="ignore"):
        finite = d["finite"] & np.isfinite(ep).all(1)
        rmse = np.where(finite, np.sqrt(ep.mean(1)), np.inf)
        tail = np.sqrt(ep[:, -50:].mean(1))
        divergent = ~finite | ~np.isfinite(tail) | (tail > 100)
        curve = np.sqrt(np.where(finite[:, None], ep, np.inf).mean(0))
        eligible = finite & d["pd"] & np.isfinite(d["maha"]).all(1)
        return dict(
            n=n,
            T=T,
            rmse_median=float(np.median(rmse)),
            rmse_mean=float(rmse.mean()),
            rmse_p95=float(np.sort(rmse)[math.ceil(0.95 * n) - 1]),
            armse=float(curve.mean()),
            n_nonfinite=int((~finite).sum()),
            n_divergent=int(divergent.sum()),
            n_not_pd=int((finite & ~d["pd"]).sum()),
            anees=float(d["maha"][eligible].mean() / 4) if eligible.any() else None,
            anees_n=int(eligible.sum()),
        )
