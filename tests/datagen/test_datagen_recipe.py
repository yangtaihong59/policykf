"""Datagen recipe tests: assembly, seed expansion, npz output, and CLI error paths.

Most cases use synthetic author files or the built-in Python generator and require
no external author code, Octave installation, or release assets.
"""

from __future__ import annotations

import hashlib
import io
import json

import numpy as np
import pytest

from policykf_bench.datagen import native_recipe as nr


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _synthetic(tmp_path):
    """A three-line "author file" plus a recipe that selects lines 1 and 3 and inserts a bridge statement."""
    src = tmp_path / "author" / "sub"
    src.mkdir(parents=True)
    body = "a = 1;\nb = rand(2);\nc = a + 1;\n"
    (src / "entry.m").write_text(body, encoding="utf-8")
    (src / "helper.m").write_text("function y = helper(x)\ny = x;\n", encoding="utf-8")
    expected = "a = 1;\nlh_x = 0;\nc = a + 2;"
    recipe = {
        "bench": "BX",
        "generator_file": "generator.m",
        "generator_sha256": _sha(expected.encode()),
        "author_files": {
            "entry": {"name": "entry.m", "sha256": _sha(body.encode()), "encoding": "utf-8"}
        },
        "author_dir_helpers": [
            {"name": "helper.m", "sha256": _sha((src / "helper.m").read_bytes())}
        ],
        "ops": [
            ["author", "entry", 1, 1],
            ["text", "lh_x = 0;"],
            ["author_sub", "entry", 3, "+ 1", "+ 2"],
        ],
    }
    return tmp_path / "author", recipe, expected


def test_assemble_generator_from_author_lines(tmp_path):
    root, recipe, expected = _synthetic(tmp_path)
    index = nr.index_author_files(root)
    assert nr.assemble_generator(recipe, index).decode() == expected
    gen = nr.stage_sources(recipe, index, tmp_path / "stage")
    assert gen.read_text() == expected
    assert (tmp_path / "stage" / "helper.m").exists()


def test_assemble_rejects_modified_author_code(tmp_path):
    root, recipe, _ = _synthetic(tmp_path)
    (root / "sub" / "entry.m").write_text("a = 2;\nb = rand(2);\nc = a + 1;\n")
    with pytest.raises(nr.DatagenError, match="Could not find entry.m"):
        nr.assemble_generator(recipe, nr.index_author_files(root))


def test_assemble_rejects_wrong_generator_sha(tmp_path):
    root, recipe, _ = _synthetic(tmp_path)
    recipe["generator_sha256"] = "0" * 64
    with pytest.raises(nr.DatagenError, match="SHA-256"):
        nr.assemble_generator(recipe, nr.index_author_files(root))


def test_author_sub_requires_unique_anchor(tmp_path):
    root, recipe, _ = _synthetic(tmp_path)
    recipe["ops"] = [["author_sub", "entry", 2, "x", "y"]]
    with pytest.raises(nr.DatagenError, match="anchor"):
        nr.assemble_generator(recipe, nr.index_author_files(root))


def test_seed_formula_expansion():
    recipe = nr.load_recipe("B4")
    recs = nr.split_records(recipe, "confirm")
    assert len(recs) == 1000
    assert recs[0] == ("0000/input.npz", [814238000 + 90000 + k for k in range(5)])
    assert recs[7][1][0] == 814238000 + 90000 + 7 * 5


@pytest.mark.parametrize("bench", ["B1", "B2", "B3", "B5", "B6"])
def test_confirm_seeds_are_public(bench):
    recipe = nr.load_recipe(bench)
    conf = recipe["splits"]["confirm"]
    assert "status" not in conf and len(conf["seeds"]) == 1000
    recs = nr.split_records(recipe, "confirm")
    assert len(recs) == 1000 and all(len(s) == 4 for _, s in recs)


@pytest.mark.parametrize("bench", nr.BENCHES)
def test_shipped_recipes_are_complete(bench):
    recipe = nr.load_recipe(bench)
    assert recipe["bench"] == bench
    for split in ("dev", "confirm"):
        recs = nr.split_records(recipe, split)
        shas = nr.read_sha_list(recipe, split)
        assert len(recs) == len(shas) == 1000
        assert {rel for rel, _ in recs} == set(shas)
        assert all(len(s) == 64 for s in shas.values())
        known = set(recipe.get("python_known_ulp", {}).get(split, ()))
        assert known <= set(shas)


def test_npz_bytes_deterministic_and_loadable():
    arrays = [("F", np.eye(3)), ("z", np.arange(6.0).reshape(2, 3))]
    a, b = nr.npz_bytes(arrays), nr.npz_bytes(arrays)
    assert a == b
    with np.load(io.BytesIO(a)) as d:
        assert list(d.files) == ["F", "z"]
        np.testing.assert_array_equal(d["z"], arrays[1][1])


def test_unknown_bench_and_range():
    with pytest.raises(nr.DatagenError):
        nr.load_recipe("B9")
    assert nr._parse_range("3:5", 10) == range(3, 5)
    assert nr._parse_range(None, 4) == range(4)


def test_missing_octave_gives_install_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(nr.DatagenError, match="conda create -n octave"):
        nr.find_octave(None)


def test_cli_errors_return_2(tmp_path, capsys):
    assert nr.main(["--bench", "B5", "--split", "confirm", "--engine", "matlab"]) == 2
    assert (
        nr.main(
            ["--bench", "B8", "--split", "confirm", "--engine", "octave", "--out", str(tmp_path)]
        )
        == 2
    )
    assert (
        nr.main(
            [
                "--bench",
                "B8",
                "--split",
                "dev",
                "--engine",
                "octave",
                "--author-src",
                str(tmp_path),
                "--out",
                str(tmp_path / "o"),
            ]
        )
        == 2
    )
    assert nr.main(["--bench", "B4", "--split", "dev", "--from-mat", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "--author-src" in err


@pytest.mark.parametrize("bench", nr.BENCHES)
@pytest.mark.parametrize("split", ["dev", "confirm"])
def test_python_engine_head_bitwise(bench, split, tmp_path, capsys):
    """Default Python engine regenerates the first two records of each benchmark split, matching reference sha256 byte-for-byte."""
    rc = nr.main(
        [
            "--bench",
            bench,
            "--split",
            split,
            "--range",
            "0:2",
            "--workers",
            "1",
            "--out",
            str(tmp_path),
            "--check",
        ]
    )
    rep = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and rep["match"] == 2 and rep["n_mismatch"] == 0, rep


TUNE_COUNTS = {"B1": 10, "B2": 10, "B3": 10, "B4": 10, "B5": 5, "B6": 5, "B7": 5, "B8": 10}


@pytest.mark.parametrize("bench", nr.BENCHES)
def test_tune_seed_files_cover_registry(bench):
    """Each tuning/reserve pool has 1000 records matching pools.manifest.json."""
    from policykf_bench.pools import MissingManifestError

    recipe = nr.load_recipe(bench)
    pools = nr.load_tune(bench)["pools"]
    assert len(pools) == TUNE_COUNTS[bench] and "tune1000" in pools
    width = 5 if recipe["kind"] == "octave_script" else 4
    for split in pools:
        assert nr.is_tune(split)
        recs = nr.split_records(recipe, split)
        try:
            shas = nr.read_sha_list(recipe, split)
        except MissingManifestError as exc:
            pytest.skip(str(exc))
        assert len(recs) == len(shas) == 1000
        assert [rel for rel, _ in recs] == list(shas)
        assert all(len(s) == width for _, s in recs)


@pytest.mark.parametrize(
    "bench,split",
    [(b, "tune1000") for b in nr.BENCHES] + [("B1", "tune-reserve-J"), ("B5", "tune-reserve-05")],
)
def test_python_engine_tune_head_bitwise(bench, split, tmp_path, capsys):
    """First two records of tuning/reserve pools match Octave 10.3.0 digests bitwise."""
    from policykf_bench.pools import MissingManifestError

    try:
        nr.pools_manifest_path()
    except MissingManifestError as exc:
        pytest.skip(str(exc))
    rc = nr.main(
        [
            "--bench",
            bench,
            "--split",
            split,
            "--range",
            "0:2",
            "--workers",
            "1",
            "--out",
            str(tmp_path),
            "--check",
        ]
    )
    rep = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and rep["match"] == 2 and rep["n_mismatch"] == 0, rep


def test_tune_split_rejects_other_engines(tmp_path):
    assert (
        nr.main(
            ["--bench", "B1", "--split", "tune1000", "--engine", "matlab", "--out", str(tmp_path)]
        )
        == 2
    )
    with pytest.raises(SystemExit):
        nr.main(["--bench", "B1", "--split", "tune9"])


def test_python_engine_known_ulp_record(tmp_path, capsys):
    """B6 dev pool record 0063: only the noise sample differs by 1 ulp; filter inputs x_true and z match bitwise."""
    rel = "selection-P_MULTI-0063.npz"
    recipe = nr.load_recipe("B6")
    assert rel in recipe["python_known_ulp"]["dev"]
    rc = nr.main(
        [
            "--bench",
            "B6",
            "--split",
            "dev",
            "--range",
            "62:63",
            "--workers",
            "1",
            "--out",
            str(tmp_path),
            "--check",
        ]
    )
    rep = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and rep["known_ulp"] == [rel] and rep["n_mismatch"] == 0


def test_known_ulp_records_have_python_digest():
    """Every python_known_ulp record has a sha256_python digest registered in pools.manifest.json."""
    from policykf_bench.pools import MissingManifestError, record_digests

    try:
        man_path = nr.pools_manifest_path()
    except MissingManifestError as exc:
        pytest.skip(str(exc))
    reg = json.loads(man_path.read_text(encoding="utf-8"))
    for bench in ("B5", "B6"):
        recipe = nr.load_recipe(bench)
        known = recipe["python_known_ulp"]["dev"]
        alt = nr.python_digests(recipe, "dev")
        assert sorted(alt) == sorted(known)
        for r in reg[bench]["records"]:
            d = record_digests(r)
            assert len(d) == (2 if r["path"].rsplit("/", 1)[1] in known else 1)


def _octave_or_skip():
    try:
        return nr.find_octave(None)
    except nr.DatagenError:
        pytest.skip(f"Octave {nr.OCTAVE_VERSION} is required (octave-cli on PATH)")


def test_regenerate_b8_confirm_head_bitwise(tmp_path):
    _octave_or_skip()
    pytest.skip(
        "Optional Octave cross-check requires external original author MATLAB sources (--author-src)"
    )
