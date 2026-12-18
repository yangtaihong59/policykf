"""Format compatibility and C-vs-Python parity tests for .pkfnet / PKFNET01 and schema v1.

Verifies:
1. Checkpoint schema ``policykf.checkpoint.v1`` and legacy ``lrkf.checkpoint.v1`` both load
   and yield bitwise-identical weights and forward outputs.
2. Recipe schema ``policykf.recipe.v1`` and legacy ``lrkf.recipe.v1`` both validate identically.
3. C weight export writes ``PKFNET01`` (``.pkfnet``) whose payload bytes match legacy
   ``LRKFNET1`` (``.lrkfnet``) identically after the 8-byte magic; if ``c/build/libpolicykf_f64.so``
   is built, both blobs load via C ``policykf_net_load`` and produce bitwise-identical C filter
   trajectories matching Python ``policykf.core.run.run``.
4. Regression array-digest manifests load cleanly under ``policykf.array-digests.v1``.
"""

from __future__ import annotations

import ctypes
import importlib.util
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from tests.regression.digest_manifest import load_manifest

from policykf.core.checkpoint import (
    CHECKPOINT_SCHEMA,
    load_checkpoint,
    save_checkpoint,
    state_dict_sha256,
)
from policykf.core.net import PolicyKFNet
from policykf.core.run import run as py_run
from policykf.core.state import RunConfig
from policykf.datagen.model import trackset
from policykf.paths import configs_dir, repo_root
from policykf.train.recipe import load_recipe


def _make_sample_checkpoint(path: Path, schema: str) -> Path:
    torch.manual_seed(42)
    net = PolicyKFNet(hidden=16, layers=2)
    with torch.no_grad():
        for p in net.parameters():
            p.uniform_(-0.05, 0.05)
    sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    payload = {
        "schema": schema,
        "net_config": net.config(),
        "state_dict": sd,
        "state_dict_sha256": state_dict_sha256(sd),
        "config": {"model": {"r": 100.0}},
        "epoch": 1,
        "updates": 10,
    }
    save_checkpoint(path, payload)
    return path


def test_checkpoint_new_and_legacy_schema_bitwise_identical(tmp_path):
    p_new = _make_sample_checkpoint(tmp_path / "new.pt", CHECKPOINT_SCHEMA)
    p_old = _make_sample_checkpoint(tmp_path / "old.pt", "lrkf.checkpoint.v1")
    net_new, pay_new = load_checkpoint(p_new)
    net_old, pay_old = load_checkpoint(p_old)
    assert pay_new["schema"] == "policykf.checkpoint.v1"
    assert pay_old["schema"] == "lrkf.checkpoint.v1"
    assert net_new.r_train == net_old.r_train == 100.0
    for k, t_new in net_new.state_dict().items():
        assert torch.equal(t_new, net_old.state_dict()[k])


def test_recipe_new_and_legacy_schema_identical(tmp_path):
    base_path = configs_dir() / "recipes" / "push03.yaml"
    r_new = load_recipe(base_path)
    assert r_new["schema"] == "policykf.recipe.v1"
    raw = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    raw["schema"] = "lrkf.recipe.v1"
    legacy_path = tmp_path / "legacy-push03.yaml"
    legacy_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    r_old = load_recipe(legacy_path)
    assert {k: v for k, v in r_new.items() if k != "schema"} == {
        k: v for k, v in r_old.items() if k != "schema"
    }


def test_regression_digests_load_all():
    expected_counts = {
        "demo-lamcap": 512,
        "regress-ko": 144,
        "regress-lamcap": 80,
        "regress-seeds5": 2664,
    }
    for name, count in expected_counts.items():
        man = load_manifest(name)
        assert man["schema"] == "policykf.array-digests.v1"
        assert len(man["shards"]) == count


def _load_exporter():
    root = repo_root()
    for rel in ("c/tools/export_weights.py", "c/tools/export_policykf.py"):
        cand = root / rel
        if cand.is_file():
            spec = importlib.util.spec_from_file_location("c_exporter", cand)
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            return mod
    pytest.skip("C exporter tool not found")


def test_pkfnet_and_legacy_lrkfnet_c_loader_bitwise_identical(tmp_path):
    exporter = _load_exporter()
    ckpt = _make_sample_checkpoint(tmp_path / "w16.pt", CHECKPOINT_SCHEMA)
    out_new = tmp_path / "new"
    out_old = tmp_path / "old"
    meta_new = exporter.export(ckpt, "w16", out_new, magic=b"PKFNET01", ext=".pkfnet")
    meta_old = exporter.export(ckpt, "w16", out_old, magic=b"LRKFNET1", ext=".lrkfnet")
    blob_new = Path(meta_new["file"]).read_bytes()
    blob_old = Path(meta_old["file"]).read_bytes()
    assert blob_new[:8] == b"PKFNET01"
    assert blob_old[:8] == b"LRKFNET1"
    assert blob_new[8:] == blob_old[8:]

    # Also verify C library loads both blobs and gives bitwise-identical outputs matching Python.
    root = repo_root()
    so_path = root / "c" / "build" / "libpolicykf_fp64.so"
    if not so_path.is_file():
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            return
        so_path = tmp_path / "libpolicykf_fp64.so"
        c_dir = root / "c"
        srcs = sorted((c_dir / "src").glob("*.c")) + [
            c_dir / "bench" / "policykf_dispatch.c",
            c_dir / "tests" / "policykf_harness.c",
        ]
        subprocess.run(
            [
                cc,
                "-std=c99",
                "-O2",
                "-fPIC",
                "-shared",
                f"-I{c_dir / 'include'}",
                f"-I{c_dir / 'bench'}",
                "-o",
                str(so_path),
                *[str(s) for s in srcs],
                "-lm",
            ],
            check=True,
        )

    lib = ctypes.CDLL(str(so_path))
    lib.policykf_net_param_count.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.policykf_net_param_count.restype = ctypes.c_size_t
    n_new = lib.policykf_net_param_count(blob_new, len(blob_new))
    n_old = lib.policykf_net_param_count(blob_old, len(blob_old))
    assert n_new == n_old == meta_new["n_params"] > 0

    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    lib.policykf_h_policykf_run_guard.argtypes = [
        ctypes.c_char_p,
        ctypes.c_long,
        c_dbl_p,
        c_dbl_p,
        ctypes.c_int,
        ctypes.c_int,
        c_dbl_p,
        ctypes.c_double,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        ctypes.c_int,
        ctypes.c_double,
    ]
    lib.policykf_h_policykf_run_guard.restype = ctypes.c_int

    m = trackset()
    rng = np.random.default_rng(12345)
    T = 40
    z = rng.standard_normal((T, 2)) * 10.0
    x0_hat = m.x0 + rng.standard_normal(4) * 5.0
    model_vec = np.concatenate(
        [m.F.ravel(), m.H.ravel(), m.Q0.ravel(), m.R0.ravel(), m.P0.ravel(), x0_hat.ravel()]
    ).astype(np.float64)
    z_flat = np.ascontiguousarray(z, dtype=np.float64)
    zero_dx = np.zeros(2, dtype=np.float64)
    null_p = ctypes.cast(0, c_dbl_p)

    def run_c(blob: bytes):
        x_out = np.zeros((T, 4), dtype=np.float64)
        p_out = np.zeros((T, 16), dtype=np.float64)
        pr_out = np.zeros((T, 16), dtype=np.float64)
        outs = np.zeros((T, 12), dtype=np.float64)
        rc = lib.policykf_h_policykf_run_guard(
            blob,
            len(blob),
            model_vec.ctypes.data_as(c_dbl_p),
            z_flat.ctypes.data_as(c_dbl_p),
            T,
            -1,
            zero_dx.ctypes.data_as(c_dbl_p),
            1.0,
            x_out.ctypes.data_as(c_dbl_p),
            p_out.ctypes.data_as(c_dbl_p),
            pr_out.ctypes.data_as(c_dbl_p),
            outs.ctypes.data_as(c_dbl_p),
            null_p,
            null_p,
            0,
            100.0,
        )
        assert rc == 0, f"policykf_h_policykf_run_guard returned {rc}"
        return x_out, p_out, pr_out, outs

    xn, pn, prn, on = run_c(blob_new)
    xo, po, pro, oo = run_c(blob_old)
    assert xn.tobytes() == xo.tobytes()
    assert pn.tobytes() == po.tobytes()
    assert prn.tobytes() == pro.tobytes()
    assert on.tobytes() == oo.tobytes()

    # Compare FP64 C rollout against Python core.run.run (with net.double())
    net, _ = load_checkpoint(ckpt)
    net.eval().double()
    with torch.inference_mode():
        rr = py_run(net, m, z[None], x0_hat[None], cfg=RunConfig(influence_cap=100.0))
    np.testing.assert_allclose(xn, rr.x[0].numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pn.reshape(T, 4, 4), rr.P[0].numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(prn.reshape(T, 4, 4), rr.P_rep[0].numpy(), rtol=1e-12, atol=1e-12)
