"""Unit tests for two-level pool verification (SHA-256 fast path + array-content fallback)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from policykf_bench import content_check
from policykf_bench import pools as bench_pools
from policykf_bench.datagen import pools as datagen_pools


def _save_npz(path: Path, arrays: dict[str, np.ndarray], *, compressed: bool = True) -> str:
    fn = np.savez_compressed if compressed else np.savez
    with path.open("wb") as stream:
        fn(stream, **arrays)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_fixture(tmp_path: Path):
    """Create a synthetic reference pool + content manifest in an isolated config_dir."""
    rng = np.random.default_rng(20261219)
    arrays = {
        "z": rng.standard_normal((16, 40, 2)),
        "x_true": rng.standard_normal((16, 40, 4)),
        "x0_hat": rng.standard_normal((16, 4)) * 10.0,
        "P0_filter": np.broadcast_to(np.diag([10000.0, 10000.0, 100.0, 100.0]), (16, 4, 4)).copy(),
        "p0_group": rng.integers(0, 4, size=16, dtype=np.int64),
        "meas_contam": rng.random((16, 40, 2)) < 0.05,
    }
    ref_path = tmp_path / "pool-prior-F1.npz"
    ref_sha = _save_npz(ref_path, arrays, compressed=True)

    spec = content_check.build_file_spec(
        ref_path, ref_sha, approx_keys=("P0_filter", "x0_hat"), rtol=1e-12
    )
    cfg_dir = tmp_path / "configs"
    man_path = cfg_dir / "manifests" / "pools.content.json"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sketch_version": content_check.SKETCH_VERSION,
                "sketch_block_size": content_check.SKETCH_BLOCK_SIZE,
                "sketch_n_proj": content_check.SKETCH_N_PROJ,
                "default_rtol": content_check.DEFAULT_RTOL,
                "files": {"pool-prior-F1.npz": spec},
            }
        ),
        encoding="utf-8",
    )
    return ref_path, ref_sha, arrays, cfg_dir, spec


@pytest.fixture(autouse=True)
def _clear_caches():
    content_check._specs_by_sha.cache_clear()
    yield
    content_check._specs_by_sha.cache_clear()


def test_fast_path_exact_sha_skips_content_check(tmp_path, monkeypatch):
    ref_path, ref_sha, _, cfg_dir, _ = _make_fixture(tmp_path)
    monkeypatch.setattr(content_check, "configs_dir", lambda start=None: cfg_dir)

    def _boom(*args, **kwargs):
        raise AssertionError("Level-2 content check must not run on SHA-256 fast path")

    monkeypatch.setattr(bench_pools, "verify_content", _boom)
    assert bench_pools.verify_file(ref_path, ref_sha) == ref_path


def test_ulp_difference_on_approx_arrays_passes_with_notice(tmp_path, monkeypatch, capsys):
    _, ref_sha, arrays, cfg_dir, _ = _make_fixture(tmp_path)
    monkeypatch.setattr(content_check, "configs_dir", lambda start=None: cfg_dir)

    perturbed = {k: v.copy() for k, v in arrays.items()}
    perturbed["P0_filter"][0, 0, 0] = np.nextafter(perturbed["P0_filter"][0, 0, 0], np.inf)
    perturbed["x0_hat"][3, 2] = np.nextafter(perturbed["x0_hat"][3, 2], -np.inf)
    alt_path = tmp_path / "alt-ulp.npz"
    alt_sha = _save_npz(alt_path, perturbed, compressed=True)
    assert alt_sha != ref_sha

    assert bench_pools.verify_file(alt_path, ref_sha) == alt_path
    err = capsys.readouterr().err
    assert "round-off differences" in err
    assert "P0_filter" in err and "x0_hat" in err


def test_container_only_difference_passes_bit_exact(tmp_path, monkeypatch, capsys):
    _, ref_sha, arrays, cfg_dir, _ = _make_fixture(tmp_path)
    monkeypatch.setattr(content_check, "configs_dir", lambda start=None: cfg_dir)

    uncompressed = tmp_path / "uncompressed.npz"
    alt_sha = _save_npz(uncompressed, arrays, compressed=False)
    assert alt_sha != ref_sha

    assert bench_pools.verify_file(uncompressed, ref_sha) == uncompressed
    err = capsys.readouterr().err
    assert "all arrays bit-identical" in err


def test_exact_array_ulp_flip_is_rejected(tmp_path, monkeypatch):
    _, ref_sha, arrays, cfg_dir, _ = _make_fixture(tmp_path)
    monkeypatch.setattr(content_check, "configs_dir", lambda start=None: cfg_dir)

    # Non-transcendental float array z is marked exact -> even 1 ULP must fail.
    bad_z = {k: v.copy() for k, v in arrays.items()}
    bad_z["z"][0, 0, 0] = np.nextafter(bad_z["z"][0, 0, 0], np.inf)
    p = tmp_path / "bad-z.npz"
    _save_npz(p, bad_z)
    with pytest.raises(ValueError, match="exact array 'z'"):
        bench_pools.verify_file(p, ref_sha)

    # Integer array flip must fail.
    bad_int = {k: v.copy() for k, v in arrays.items()}
    bad_int["p0_group"][0] ^= 1
    p_int = tmp_path / "bad-int.npz"
    _save_npz(p_int, bad_int)
    with pytest.raises(ValueError, match="exact array 'p0_group'"):
        bench_pools.verify_file(p_int, ref_sha)

    # Boolean array flip must fail.
    bad_bool = {k: v.copy() for k, v in arrays.items()}
    bad_bool["meas_contam"][0, 0, 0] = ~bad_bool["meas_contam"][0, 0, 0]
    p_bool = tmp_path / "bad-bool.npz"
    _save_npz(p_bool, bad_bool)
    with pytest.raises(ValueError, match="exact array 'meas_contam'"):
        bench_pools.verify_file(p_bool, ref_sha)


def test_approx_array_real_errors_are_rejected(tmp_path, monkeypatch):
    _, ref_sha, arrays, cfg_dir, _ = _make_fixture(tmp_path)
    monkeypatch.setattr(content_check, "configs_dir", lambda start=None: cfg_dir)

    # 0. Whole archive from another seed (wrong seed or wrong family): exact arrays differ
    other = {k: v.copy() for k, v in arrays.items()}
    other["z"] = np.random.default_rng(1).standard_normal(arrays["z"].shape)
    p0 = tmp_path / "other-seed.npz"
    _save_npz(p0, other)
    with pytest.raises(ValueError, match="exact array 'z'"):
        bench_pools.verify_file(p0, ref_sha)

    # 1. Wrong seed on approx array
    wrong_seed = {k: v.copy() for k, v in arrays.items()}
    wrong_seed["x0_hat"] = np.random.default_rng(999).standard_normal(arrays["x0_hat"].shape) * 10.0
    p1 = tmp_path / "wrong-seed.npz"
    _save_npz(p1, wrong_seed)
    with pytest.raises(ValueError, match="x0_hat"):
        bench_pools.verify_file(p1, ref_sha)

    # 2. Localized corruption above tolerance on a single element
    bad_elem = {k: v.copy() for k, v in arrays.items()}
    bad_elem["x0_hat"][0, 0] += 1e-6
    p2 = tmp_path / "bad-elem.npz"
    _save_npz(p2, bad_elem)
    with pytest.raises(ValueError, match="x0_hat"):
        bench_pools.verify_file(p2, ref_sha)

    # 3. Swapped rows (identical sum/l1/l2/min/max, caught by projections)
    swapped = {k: v.copy() for k, v in arrays.items()}
    swapped["x0_hat"][[0, 1]] = swapped["x0_hat"][[1, 0]]
    p3 = tmp_path / "swapped.npz"
    _save_npz(p3, swapped)
    with pytest.raises(ValueError, match="projection"):
        bench_pools.verify_file(p3, ref_sha)

    # 4. Non-finite value in approx array
    nan_arr = {k: v.copy() for k, v in arrays.items()}
    nan_arr["x0_hat"][0, 0] = np.nan
    p4 = tmp_path / "nan.npz"
    _save_npz(p4, nan_arr)
    with pytest.raises(ValueError, match="non-finite"):
        bench_pools.verify_file(p4, ref_sha)

    # 5. Truncated shape
    trunc = {k: v.copy() for k, v in arrays.items()}
    trunc["x0_hat"] = trunc["x0_hat"][:8]
    p5 = tmp_path / "trunc.npz"
    _save_npz(p5, trunc)
    with pytest.raises(ValueError, match="shape"):
        bench_pools.verify_file(p5, ref_sha)

    # 6. Wrong dtype
    bad_dtype = {k: v.copy() for k, v in arrays.items()}
    bad_dtype["x0_hat"] = bad_dtype["x0_hat"].astype(np.float32)
    p6 = tmp_path / "dtype.npz"
    _save_npz(p6, bad_dtype)
    with pytest.raises(ValueError, match="dtype"):
        bench_pools.verify_file(p6, ref_sha)

    # 7. Missing key
    missing = {k: v.copy() for k, v in arrays.items() if k != "x0_hat"}
    p7 = tmp_path / "missing.npz"
    _save_npz(p7, missing)
    with pytest.raises(ValueError, match="key mismatch"):
        bench_pools.verify_file(p7, ref_sha)


def test_unregistered_sha_and_non_npz_never_fallback(tmp_path, monkeypatch):
    ref_path, _, _, cfg_dir, _ = _make_fixture(tmp_path)
    monkeypatch.setattr(content_check, "configs_dir", lambda start=None: cfg_dir)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bench_pools.verify_file(ref_path, "0" * 64)

    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"checkpoint")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bench_pools.verify_file(ckpt, "0" * 64)


def test_datagen_pools_check_uses_content_fallback(tmp_path, monkeypatch):
    _, ref_sha, arrays, cfg_dir, _ = _make_fixture(tmp_path)
    monkeypatch.setattr(content_check, "configs_dir", lambda start=None: cfg_dir)
    monkeypatch.setattr(
        datagen_pools,
        "_manifest_digests",
        lambda require_pools_manifest=True: {"pool-prior-F1.npz": {ref_sha}},
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    ulp = {k: v.copy() for k, v in arrays.items()}
    ulp["P0_filter"][1, 2, 2] = np.nextafter(ulp["P0_filter"][1, 2, 2], np.inf)
    _save_npz(out_dir / "pool-prior-F1.npz", ulp)

    bad, content_ok = datagen_pools.check(out_dir, ["pool-prior-F1.npz"])
    assert bad == []
    assert content_ok == 1

    # Corrupt exact array -> must fail check
    ulp["z"][0, 0, 0] += 1.0
    _save_npz(out_dir / "pool-prior-F1.npz", ulp)
    bad2, content_ok2 = datagen_pools.check(out_dir, ["pool-prior-F1.npz"])
    assert bad2 == ["pool-prior-F1.npz"]
    assert content_ok2 == 0
