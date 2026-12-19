"""Single evaluation dispatch for three adapter classes: Python baselines, public FP64 C kernels, and PolicyKF checkpoints."""

from __future__ import annotations

import json

import numpy as np

from policykf_bench.metrics import fixed_errors
from policykf_bench.pools import check_forbidden, get_model, get_pool, record_digests, verify_file
from policykf_bench.rollout import load_batch


def pool_cell(spec: dict) -> dict:
    """Resolve explicit pool reference; legacy search plans read only the listed records."""
    if "registry" in spec:
        extra = set(spec) - {"registry"}
        if extra - {"home", "input_root", "alpha"}:
            raise ValueError("Unknown pool entry metadata")
        cell = get_pool(spec["registry"])
        return dict(cell, **{key: spec[key] for key in extra})
    if "plan" in spec:
        plan = json.loads(check_forbidden(spec["plan"]).read_text())
        records = plan["records"][spec["home"]]
        return dict(
            kind="native",
            n=len(records),
            T=records[0]["T"],
            records=[dict(r, path=r["npz"], sha256=r["npz_sha256"]) for r in records],
        )
    return dict(spec)


def _batch(cell: dict, ids: list[int]) -> dict:
    if cell["kind"] == "native" or (cell["kind"] == "tune" and cell.get("format") == "native"):
        return load_batch(dict(cell, records=[cell["records"][i] for i in ids]), 0, len(ids))
    if ids == list(range(ids[0], ids[-1] + 1)):
        return load_batch(cell, ids[0], ids[-1] + 1)
    # Preserve original ordering and per-trajectory P0 for non-contiguous indices.
    rows = [load_batch(cell, i, i + 1) for i in ids]
    return dict(
        rows[0],
        **{
            k: np.concatenate([r[k] for r in rows])
            for k in ("z", "x0", "truth", "P0_filter")
            if k in rows[0]
        },
    )


def _errors(x: np.ndarray, covariance: np.ndarray, truth: np.ndarray) -> np.ndarray:
    finite = np.isfinite(x).all((1, 2)) & np.isfinite(covariance).all((1, 2, 3))
    finite &= np.isreal(x).all((1, 2)) & np.isreal(covariance).all((1, 2, 3))
    return fixed_errors(np.square(np.real(x)[..., :2] - truth[..., :2]).sum(-1), finite)


def _native_p0(cell: dict, ids: list[int]) -> np.ndarray | None:
    if cell["kind"] != "native" and not (cell["kind"] == "tune" and cell.get("format") == "native"):
        return None
    p0 = []
    for i in ids:
        record = cell["records"][i]
        with np.load(verify_file(record["path"], record_digests(record))) as data:
            p0.append(data["P0"])
    return np.stack(p0)


def python_baseline(method: dict, params: dict, cell: dict, ids: list[int]) -> np.ndarray:
    """Explicit Python baseline table; new methods register an existing run function."""
    from policykf_bench.baselines import BASELINES

    batch = truncated_batch(cell, ids)
    p0 = batch.get("P0_filter")
    if p0 is None:
        p0 = _native_p0(cell, ids)
    with np.errstate(all="ignore"):
        r = BASELINES[method["name"]](batch["model"], batch["z"], batch["x0"], P0=p0, **params)
    return _errors(r.x, r.P, batch["truth"])


def policykf_arm(method: dict, params: dict, cell: dict, ids: list[int]) -> np.ndarray:
    """Run PolicyKF via bench checkpoint/inference/feedback; c is the sole guardrail parameter."""
    from policykf_bench.arms import Arm
    from policykf_bench.model_adapter import load_checkpoint, run

    r = run(
        load_checkpoint(
            method["checkpoint"] if "checkpoint" in method else get_model(method["model"])
        ),
        _batch(cell, ids),
        Arm("tune", params["c"]),
    )
    return fixed_errors(r["err2_pos"], r["finite"])


def modelbased_c(method: dict, params: dict, cell: dict, ids: list[int]) -> np.ndarray:
    """Reuse archived public FP64 C kernels with fixed tol/cap and unchanged formulas."""
    from policykf_bench.tune.modelbased import errors

    batch = truncated_batch(cell, ids)
    p0 = _native_p0(cell, ids)
    if p0 is not None:
        # Native trajectories may have differing P0; pass each trajectory's P0 to the C kernel without broadcasting the first.
        batch["P0_filter"] = p0
    return errors(method, params, batch)


def truncated_batch(cell: dict, ids: list[int]) -> dict:
    """Explicit low-fidelity prefix truncation only; public reader and PolicyKF eval contracts stay intact."""
    batch = _batch(cell, ids)
    if "evaluation_T" in cell:
        T = cell["evaluation_T"]
        if not 1 <= T <= batch["z"].shape[1]:
            raise ValueError("Low-fidelity evaluation_T exceeds input horizon")
        batch = dict(batch, z=batch["z"][:, :T], truth=batch["truth"][:, :T])
    return batch


ADAPTERS = {
    "python_baseline": python_baseline,
    "modelbased_c": modelbased_c,
    "policykf_arm": policykf_arm,
}


def evaluate(method: dict, params: dict, pool_cell: dict, traj_index: list[int]) -> np.ndarray:
    """Return [n, T] squared position errors using the same explicit trajectory index across candidates."""
    return fixed_errors(ADAPTERS[method["adapter"]](method, params, pool_cell, traj_index))
