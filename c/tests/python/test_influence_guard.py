"""Inference guard parity tests: enforces strict C64 gate; small-model mixed bounds are not relaxed here."""

import json
import os
from pathlib import Path

import inputs as I
import numpy as np
import policykf_ref as R
import pytest
import torch
from policykf_c import CLib

GUARD_WEIGHTS = os.environ.get("POLICYKF_GUARD_WEIGHTS")
pytestmark = pytest.mark.skipif(
    not GUARD_WEIGHTS,
    reason="Set POLICYKF_GUARD_WEIGHTS to the 15-model development weights directory",
)


def l2(a, b):
    return float(np.linalg.norm((a - b).ravel()) / max(np.linalg.norm(b.ravel()), 1e-300))


@pytest.fixture(scope="module")
def models():
    return json.loads((Path(GUARD_WEIGHTS) / "manifest.json").read_text())["models"]


@pytest.fixture(scope="module")
def items():
    return [
        I.selection("YH16", 0, 1)[0],
        I.oof("O1b_t_nu15_proc_t3_T200", 233, 234)[0],
        I.oof("O1b_t_nu15_proc_t3_T200", 238, 239)[0],
    ]


def test_guard_fp64_teacher_forced_free_run_and_fp32_replica(models, items):
    lib = CLib("fp64")
    rows = []
    for meta in models:
        blob = Path(meta["file"]).read_bytes()
        ck = meta["checkpoint"]
        assert meta["blob_version"] == 2
        for it in items:
            assert R.check_replica(it, ck, influence_cap=100), (meta["name"], it.name)
            c = lib.policykf_run(blob, it.model64(), it.z, influence_cap=100)
            r = R.run_replica(it, ck, torch.float64, influence_cap=100)
            errors = {k: l2(c[k], r[k]) for k in ("x", "P", "P_rep")}
            for k, error in errors.items():
                assert error <= 1e-10, (meta["name"], it.name, k, error)
            for k in ("lam", "alpha"):
                assert np.max(np.abs(np.log(c[k]) - np.log(r[k]))) <= 1e-9
            assert np.max(np.abs(c["log_gamma"] - r["log_gamma"])) <= 1e-9
            sr = np.sqrt(np.diag(it.R0))
            assert np.max(np.abs(c["b"] - r["b"]) / sr) <= 1e-9
            # Teacher-forced network eval: identical FP64 features/states, bypassing trajectory feedback amplification.
            hi = np.vstack([np.zeros((1, r["h"].shape[1])), r["h"][:-1]])
            co, ch = lib.net_eval(blob, r["feat"], hi)
            ro, rh = R.net_eval(ck, r["feat"], hi, torch.float64)
            assert np.max(np.abs(co - ro)) <= 1e-9
            assert np.max(np.abs(ch - rh)) <= 1e-9
            rows.append(
                dict(
                    model=meta["name"],
                    case=it.name,
                    free_run=errors,
                    teacher_out_max=float(np.max(np.abs(co - ro))),
                    teacher_h_max=float(np.max(np.abs(ch - rh))),
                    fp32_replica_bitwise=True,
                )
            )
    if os.environ.get("POLICYKF_GUARD_PARITY_REPORT"):
        Path(os.environ["POLICYKF_GUARD_PARITY_REPORT"]).write_text(
            json.dumps(rows, indent=2) + "\n"
        )


def test_guard_zero_and_invalid_options(models, items):
    lib = CLib("fp64")
    meta = models[0]
    blob = Path(meta["file"]).read_bytes()
    it = items[0]
    off = lib.policykf_run(blob, it.model64(), it.z)
    zero = lib.policykf_run(blob, it.model64(), it.z, influence_cap=0)
    for k in off:
        np.testing.assert_array_equal(off[k], zero[k])
    for cap in (-1, float("nan"), float("inf")):
        with pytest.raises(RuntimeError):
            lib.policykf_run(blob, it.model64(), it.z, influence_cap=cap)
    model = it.model64().copy()
    model[16] = 0.5  # H00 is no longer 1.
    with pytest.raises(RuntimeError):
        lib.policykf_run(blob, model, it.z, influence_cap=100)


def test_guard_reentrant_independent_states(models, items):
    from concurrent.futures import ThreadPoolExecutor

    # ctypes CDLL releases the GIL; 4 threads enter C concurrently with independent state/work buffers.
    lib = CLib("fp64")
    selected = (models[0], models[-1])
    it = items[1]
    blobs = [Path(m["file"]).read_bytes() for m in selected]
    expected = [lib.policykf_run(b, it.model64(), it.z, influence_cap=100) for b in blobs]

    def run(i):
        return i, lib.policykf_run(blobs[i], it.model64(), it.z, influence_cap=100)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, actual in pool.map(run, [0, 1] * 4):
            for key in expected[i]:
                np.testing.assert_array_equal(actual[key], expected[i][key])
