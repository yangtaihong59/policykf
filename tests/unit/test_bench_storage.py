"""Byte-level contract for array SHA and ZIP compression without numerical tolerances."""

from __future__ import annotations

import hashlib
import json
import zipfile

import numpy as np
import pytest
import yaml

from policykf.bench.rollout import load_experiment
from policykf.bench.storage import array_digest, write_shard


def test_digest_framing_layout_dtype_shape_and_raw_bits():
    a = np.arange(12, dtype="<f8").reshape(3, 4)
    raw = json.dumps("<f8").encode() + b"\0[3,4]\0" + a.tobytes(order="C")
    assert array_digest(a) == dict(
        dtype="<f8", shape=[3, 4], sha256=hashlib.sha256(raw).hexdigest()
    )
    assert array_digest(a) == array_digest(np.asfortranarray(a))
    assert array_digest(a) != array_digest(a.reshape(4, 3))
    assert array_digest(a) != array_digest(a.astype(">f8"))
    assert array_digest(a.view("<i8")) != array_digest(a)
    assert array_digest(np.array([0.0])) != array_digest(np.array([-0.0]))
    nans = np.array([0x7FF8000000000001, 0x7FF8000000000002], dtype=np.uint64).view(np.float64)
    assert np.isnan(nans).all()
    assert array_digest(nans[:1]) != array_digest(nans[1:])
    assert array_digest(np.array(1.0))["shape"] == []
    assert array_digest(np.empty((0, 2)))["shape"] == [0, 2]
    structured = np.zeros(2, dtype=[("value", "<f8"), ("vector", "<i4", (2,))])
    digest = array_digest(structured)
    assert digest == json.loads(json.dumps(digest))
    with pytest.raises(ValueError, match="object"):
        array_digest(np.array([object()]))


def test_compressed_and_stored_shards_preserve_every_array_byte(tmp_path):
    arrays = dict(
        err2_pos=np.array([[0.0, -0.0, np.nan, np.inf], [1, 2, 3, 4]])[:, ::-1],
        finite=np.array([True, False]),
        trigger_steps=np.array([0, 9], dtype=np.int64),
        endian=np.array([1.0, -0.0], dtype=">f8"),
        empty=np.empty((2, 0)),
        scalar=np.array(7, dtype=np.int16),
    )
    for compress in (True, False):
        path = write_shard(tmp_path / f"{compress}.npz", arrays, compress=compress)
        with zipfile.ZipFile(path) as archive:
            assert {i.compress_type for i in archive.infolist()} == {
                zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
            }
        with np.load(path, allow_pickle=False) as saved:
            assert set(saved.files) == set(arrays)
            for key, source in arrays.items():
                actual = saved[key]
                assert actual.dtype == source.dtype and actual.shape == source.shape
                assert actual.tobytes(order="C") == source.tobytes(order="C")
                assert array_digest(actual) == array_digest(source)
    assert not list(tmp_path.glob("*.tmp.npz"))


@pytest.mark.parametrize("compress", [True, False, "false", 1])
def test_compression_config_is_explicit_boolean(tmp_path, compress):
    spec = dict(
        schema_version=1,
        name="compression",
        models=["fixture"],
        pools=["fixture"],
        arms=["plain"],
        resources=dict(workers=2, compress=compress),
    )
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(spec))
    if isinstance(compress, bool):
        assert load_experiment(path)["resources"]["compress"] is compress
    else:
        with pytest.raises(ValueError, match="compress must be a bool"):
            load_experiment(path)


def test_memory_regression_no_outputs_and_single_materialization(tmp_path, monkeypatch):
    from tests.regression import memory_rollout
    from tests.regression.digest_manifest import shard_key

    arrays = dict(
        err2_pos=np.ones((2, 3)),
        finite=np.ones(2, dtype=bool),
        trigger_steps=np.zeros(2, dtype=np.int64),
        channel_hits=np.zeros(2),
    )
    jobs = [
        dict(
            identity=dict(model="model", cell="cell", arm="plain", start=i),
            pool=dict(kind="native"),
        )
        for i in (0, 2)
    ]
    manifest = dict(
        shards={
            shard_key(j["identity"]): dict(arrays={k: array_digest(v) for k, v in arrays.items()})
            for j in jobs
        }
    )
    monkeypatch.setattr(memory_rollout, "load_manifest", lambda _: manifest)
    monkeypatch.setattr(memory_rollout, "calculate_shard", lambda _: (arrays, {}))
    destination = tmp_path / "scratch" / "pytest"
    result = memory_rollout.regression_group(("fixture", jobs, None, str(destination)))
    assert not destination.exists()
    assert result["shards"] == 2 and result["errors"].shape == (4, 3)
    selection = "fixture/" + shard_key(jobs[1]["identity"])
    result = memory_rollout.regression_group(("fixture", jobs, selection, str(destination)))
    assert result["materialized"] == [selection]
    paths = list(destination.rglob("*.npz"))
    assert len(paths) == 1
    with np.load(paths[0], allow_pickle=False) as saved:
        assert saved["err2_pos"].tobytes() == arrays["err2_pos"].tobytes()
    arrays["err2_pos"][0, 0] = -0.0
    with pytest.raises(AssertionError):
        memory_rollout.regression_group(("fixture", jobs, None, str(destination)))
