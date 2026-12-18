"""Hard parity gate for P_ref v2 between C and core Python; tolerances match parity_policykf.CRITERIA.

Defaults to v2 comparison; set POLICYKF_C_LEGACY_P_REF=1 to explicitly select legacy fixed P_ref.
"""
from __future__ import annotations

import json
import os
import struct
import sys
from dataclasses import replace
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import inputs as I  # noqa: E402
import numpy as np  # noqa: E402
import policykf_ref as R  # noqa: E402
import pytest  # noqa: E402
from parity_policykf import CRITERIA, compare  # noqa: E402
from policykf_c import CLib  # noqa: E402

WEIGHTS = Path(os.environ.get("POLICYKF_C_WEIGHTS", os.environ.get("POLICYKF_DATA", "$POLICYKF_DATA") + "/weights"))
MODELS = tuple(f"W{w}-L2-resln-2026311101" for w in (16, 32, 64))


def _make_synth_weight(tmp_dir: Path, name: str, hidden: int) -> tuple[bytes, str]:
    import importlib.util

    import torch

    from policykf.core.checkpoint import CHECKPOINT_SCHEMA, save_checkpoint, state_dict_sha256
    from policykf.core.net import PolicyKFNet

    exp_path = Path(__file__).resolve().parents[2] / "tools/export_weights.py"
    spec = importlib.util.spec_from_file_location("export_weights", exp_path)
    exporter = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(exporter)

    torch.manual_seed(hidden + 100)
    net = PolicyKFNet(hidden=hidden, layers=2)
    with torch.no_grad():
        for p in net.parameters():
            p.uniform_(-0.05, 0.05)
    sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    ck = tmp_dir / f"{name}.pt"
    save_checkpoint(
        ck,
        dict(
            schema=CHECKPOINT_SCHEMA,
            net_config=net.config(),
            state_dict=sd,
            state_dict_sha256=state_dict_sha256(sd),
            config={"model": {"r": 100.0}},
            epoch=1,
            updates=1,
        ),
    )
    meta = exporter.export(ck, name, tmp_dir)
    return Path(meta["file"]).read_bytes(), str(ck)


_SYNTH_CACHE: dict[str, tuple[bytes, str]] = {}


def weights(name, tmp_dir: Path | None = None):
    if (WEIGHTS / f"{name}.json").is_file():
        meta = json.loads((WEIGHTS / f"{name}.json").read_text())
        p = WEIGHTS / f"{name}.pkfnet"
        return (p if p.is_file() else WEIGHTS / f"{name}.lrkfnet").read_bytes(), meta["checkpoint"]
    if name not in _SYNTH_CACHE:
        import tempfile

        hidden = 16 if "W16" in name else 32 if "W32" in name else 64
        d = tmp_dir or Path(tempfile.mkdtemp(prefix="policykf-c-pref-"))
        _SYNTH_CACHE[name] = _make_synth_weight(d, name, hidden)
    return _SYNTH_CACHE[name]


def _sel_or_synth(home: str, count: int, *, r0_scale: float = 1.0):
    if I.SEL_MANIFEST.is_file():
        return I.selection(home, 0, count)
    return I.synthetic_items(min(count, 4), T=40, r0_scale=r0_scale, seed=20261218 + hash(home) % 1000)


def check(c, r, item):
    q = compare(c, r, np.sqrt(np.diag(item.R0)), item.truth())
    assert q["nonfinite_a"] == q["nonfinite_b"] == 0, q
    for k, v in CRITERIA["c64_vs_pt64"].items():
        assert q[k] <= v, (item.name, k, q[k], v)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("home", ["YH12", "YH07"])
def test_sample_parity(name, home):
    """Verify FP32 replica bitwise parity and FP64 C-vs-Python parity across model widths."""
    blob, ck = weights(name)
    lib = CLib("fp64")
    r0_scale = 0.1 if home == "YH12" else 0.01
    for item in _sel_or_synth(home, 2, r0_scale=r0_scale):
        assert R.check_replica(item, ck)
        check(lib.policykf_run(blob, item.model64(), item.z), R.run_replica(item, ck), item)


def test_c1_bitwise_64x100():
    blob, ck = weights(MODELS[1])
    lib = CLib("fp64")
    for item in _sel_or_synth("YH09", 64, r0_scale=1.0):
        item = replace(item, z=item.z[:100])
        assert np.array_equal(item.R0, np.eye(2) * struct.unpack_from("<d", blob, 312)[0])
        a = lib.policykf_run(blob, item.model64(), item.z, feats=True, hidden=True, nh=64,
                         legacy_p_ref=False)
        b = lib.policykf_run(blob, item.model64(), item.z, feats=True, hidden=True, nh=64,
                         legacy_p_ref=True)
        for k in a:
            assert a[k].tobytes() == b[k].tobytes(), (item.name, k)
        check(a, R.run_replica(item, ck), item)


def test_c_amplitude_equivariance_c01():
    blob, _ = weights(MODELS[0])
    lib = CLib("fp64")
    item = _sel_or_synth("YH09", 1, r0_scale=1.0)[0]
    item = replace(item, z=item.z[:50])
    c, a = .1, np.sqrt(.1)
    scaled = replace(item, Q0=item.Q0*c, R0=item.R0*c, P0=item.P0*c,
                     x0_hat=item.x0_hat*a, z=item.z*a)
    x = lib.policykf_run(blob, item.model64(), item.z, feats=True, legacy_p_ref=False)
    y = lib.policykf_run(blob, scaled.model64(), scaled.z, feats=True, legacy_p_ref=False)
    for key in x:
        factor = c if key in ("P", "P_rep") else a if key in ("x", "b") else 1.
        np.testing.assert_allclose(y[key], x[key]*factor, rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize("R0", [np.diag([10., 20.]), [[10., 1.], [1., 10.]], np.zeros((2, 2))])
def test_invalid_scenario_r0_rejected(R0):
    blob, _ = weights(MODELS[0])
    item = replace(_sel_or_synth("YH09", 1, r0_scale=1.0)[0], R0=np.asarray(R0))
    with pytest.raises(RuntimeError):
        CLib("fp64").policykf_run(blob, item.model64(), item.z[:1], legacy_p_ref=False)


def test_blob_requires_positive_training_r():
    blob, _ = weights(MODELS[0])
    for r in (0., -1., float("nan"), float("inf")):
        bad = bytearray(blob)
        struct.pack_into("<d", bad, 312, r)
        with pytest.raises(RuntimeError):
            CLib("fp64").policykf_info(bytes(bad))
