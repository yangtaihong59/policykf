"""PolicyKF (C2) quick test suite (2nd pytest process in make test, ~30 s): C FP64 vs PyTorch FP64 network reference.

Reference invokes repo core via policykf_ref; make test keeps C1/C2 in separate processes.
Weight directory defaults to $POLICYKF_DATA/weights (output of tools/export_weights.py) and can be
overridden via POLICYKF_C_WEIGHTS. See parity_policykf.py for full parity.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import inputs as I  # noqa: E402
import numpy as np  # noqa: E402
import policykf_ref as R  # noqa: E402  (imported before inputs)
import pytest  # noqa: E402
import torch  # noqa: E402
from policykf_c import CLib  # noqa: E402

WEIGHTS = Path(os.environ.get("POLICYKF_C_WEIGHTS", os.environ.get("POLICYKF_DATA", "$POLICYKF_DATA") + "/weights"))
MODELS = ("W64-L2-resln-2026311101", "W256-L1-2026311201", "W64-L4-plain-2026311101")


def l2(a, b):
    return float(np.linalg.norm((a - b).ravel()) / np.linalg.norm(b.ravel()))


def _build_synthetic_weights(tmp_path: Path) -> dict:
    import importlib.util

    from policykf.core.checkpoint import CHECKPOINT_SCHEMA, save_checkpoint, state_dict_sha256
    from policykf.core.net import PolicyKFNet

    exp_path = Path(__file__).resolve().parents[2] / "tools/export_weights.py"
    spec = importlib.util.spec_from_file_location("export_weights", exp_path)
    exporter = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(exporter)

    out = {}
    for name, hidden, layers in (
        ("W64-L2-resln-2026311101", 64, 2),
        ("W256-L1-2026311201", 32, 1),
        ("W64-L4-plain-2026311101", 16, 2),
    ):
        torch.manual_seed(hidden * 10 + layers)
        net = PolicyKFNet(hidden=hidden, layers=layers)
        with torch.no_grad():
            for p in net.parameters():
                p.uniform_(-0.05, 0.05)
        sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        ck = tmp_path / f"{name}.pt"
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
        meta = exporter.export(ck, name, tmp_path)
        out[name] = (Path(meta["file"]).read_bytes(), str(ck))
    return out


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    if not (WEIGHTS / "manifest.json").exists():
        return _build_synthetic_weights(tmp_path_factory.mktemp("c_weights"))
    out = {}
    for m in MODELS:
        meta = __import__("json").loads((WEIGHTS / f"{m}.json").read_text())
        p = WEIGHTS / f"{m}.pkfnet"
        out[m] = ((p if p.is_file() else WEIGHTS / f"{m}.lrkfnet").read_bytes(), meta["checkpoint"])
    return out


@pytest.fixture(scope="module")
def items():
    if I.SEL_MANIFEST.is_file() and (I.E8_DIR / "formal/data/B0.npz").is_file():
        return [I.selection("YH16", 0, 1)[0], I.e8_items("B0", 0, 1)[3]]
    return I.synthetic_items(2, T=50, push=True)


def test_fp64_vs_pytorch_fp64(weights, items):
    lib = CLib("fp64")
    for m, (blob, ck) in weights.items():
        for it in items:
            c = lib.policykf_run(blob, it.model64(), it.z, it.push_k, it.push_dx, it.push_scale)
            r = R.run_replica(it, ck, torch.float64)
            for k in ("x", "P", "P_rep"):
                assert l2(c[k], r[k]) <= 1e-10, (m, it.name, k)
            for k in ("lam", "alpha"):
                assert np.max(np.abs(np.log(c[k]) - np.log(r[k]))) <= 1e-9, (m, it.name, k)
            assert np.max(np.abs(c["log_gamma"] - r["log_gamma"])) <= 1e-9, (m, it.name)
            sr = np.sqrt(np.diag(it.R0))
            assert np.max(np.abs(c["b"] - r["b"]) / sr) <= 1e-9, (m, it.name)


def test_replica_matches_official(weights, items):
    _, ck = weights[MODELS[0]]
    assert R.check_replica(items[1], ck)


def test_mixed_single_eval_like_pytorch(weights, items):
    """Single-step network eval: Cmixed median FP32 error must be <= 1.5x PyTorch FP32."""
    lib = CLib("mixed")
    blob, ck = weights["W256-L1-2026311201"]
    pt = R.run_official(items[0], ck)
    feats = pt["feat"]
    h_in = np.vstack([np.zeros((1, pt["h"].shape[1])), pt["h"][:-1]])
    _, h32 = R.net_eval(ck, feats, h_in, torch.float32)
    _, h64 = R.net_eval(ck, feats, h_in, torch.float64)
    _, hc = lib.net_eval(blob, feats, h_in)
    e32 = np.median(np.linalg.norm(h32 - h64, axis=1) / np.linalg.norm(h64, axis=1))
    ec = np.median(np.linalg.norm(hc - h64, axis=1) / np.linalg.norm(h64, axis=1))
    assert ec <= 1.5 * e32, (ec, e32)


def test_fp32_and_mixed_run(weights, items):
    blob, ck = weights[MODELS[1]]
    it = items[0]
    pt = R.run_official(it, ck)
    for prec in ("fp32", "mixed"):
        c = CLib(prec).policykf_run(blob, it.model64(), it.z)
        assert np.isfinite(c["x"]).all() and l2(c["x"], pt["x"]) < 1e-5, prec


def test_blob_checks(weights):
    lib = CLib("fp64")
    blob, _ = weights[MODELS[0]]
    info = lib.policykf_info(blob)
    assert (info["hidden"], info["layers"], info["resln"]) == (64, 2, 1)
    with pytest.raises(RuntimeError):
        lib.policykf_info(b"X" + blob[1:])                 # Bad magic
    old = bytearray(blob)
    old[8:12] = (1).to_bytes(4, "little")
    with pytest.raises(RuntimeError, match="unsupported blob version"):
        lib.policykf_info(bytes(old))
    with pytest.raises(RuntimeError):
        lib.policykf_info(blob[:-4])                       # Truncated
