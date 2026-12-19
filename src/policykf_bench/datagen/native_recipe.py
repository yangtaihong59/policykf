"""Generate native B1-B8 data pools (dev and confirm), defaulting to this repository's Python generators.

Default engine ``python``: policykf_bench.datagen.matlab_benches (B1/B2/B3/B5/B6) and
policykf_bench.datagen.octave_benches (B4/B7/B8) are clean-room reimplementations of the math from the
papers and public author demos, using matlab_v5 (legacy MATLAB rand/randn('state')) and octave_rng
(Octave MT19937 and ziggurat); requires only NumPy/SciPy without downloading original author code.
Outputs are written in the published deterministic npz format and can be verified byte-for-byte
against sha256-<split>.txt via --check.

Two cross-check engines are also kept (--engine octave|matlab): src/policykf_bench/datagen/seeds/<B>/recipe.json
records SHA-256 digests of author entry scripts and helpers, line slices to extract, bridge
statements to insert around them, seed formulas, and per-record seeds; the generator is assembled
from the recipe (verified byte-for-byte against generator_sha256) and run alongside author helpers
in MATLAB or Octave. Original author .m files are not redistributed here (no explicit license).
The reference engine for B4/B7/B8 is Octave 10.3.0 (+ statistics 1.7.7 dist_fun);
the reference engine for B1/B2/B3/B5/B6 is MATLAB (legacy RNG; Octave's identically named API differs).

Reference data for tuning and reserve pools (--split tune1000 / tune-reserve-XX) were all produced
by Octave 10.3.0 running author code (including B1/B2/B3/B5/B6), with seeds in
src/policykf_bench/datagen/seeds/<B>/tune-seeds.json; the Python engine switches B1/B2/B3/B5/B6 to Octave streams
(matlab_benches.generate(engine="octave")), and --check compares against per-file sha256 entries
in $POLICYKF_ASSETS/pools.manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from policykf_bench.pools import pools_manifest_path

RECIPE_ROOT = Path(__file__).resolve().parent / "seeds"
BENCHES = tuple(f"B{i}" for i in range(1, 9))
OCTAVE_VERSION = "10.3.0"
RNGS = ("rand", "randn", "randg", "rande", "randp")
# Array order in confirm pool npz files (matches published assets); dev pools are sorted by key.
CONFIRM_KEYS = (
    "F",
    "H",
    "Q0",
    "R0",
    "P0",
    "x0",
    "x0_hat",
    "z",
    "truth",
    *(f"rng_{r}_{w}" for r in RNGS for w in ("before", "after")),
)
NATIVE_KEYS = (
    "F",
    "H",
    "Q0",
    "R0",
    "P0",
    "t0",
    "time",
    "x_true",
    "z",
    "x0",
    "x0_hat",
    "w",
    "v",
    "Q",
    "R",
    "q_scale",
    "r_scale",
    "q_event",
    "r_event",
)
OCTAVE_HINT = (
    "Requires Octave 10.3.0 and statistics 1.7.7, e.g.:\n"
    "  conda create -n octave -c conda-forge octave=10.3.0\n"
    "  curl -LO https://github.com/gnu-octave/statistics/archive/refs/tags/release-1.7.7.tar.gz\n"
    '  octave-cli --eval "pkg install release-1.7.7.tar.gz"\n'
    "Then pass --octave pointing to octave-cli (or put it on PATH); alternatively unpack and pass "
    "--statistics-path pointing to inst/dist_fun. See datagen/README.md."
)


class DatagenError(RuntimeError):
    """Raised when recipe, author code, or engine preconditions are not met."""


# ---------------------------------------------------------------- Recipes and generator


def load_recipe(bench: str) -> dict:
    if bench not in BENCHES:
        raise DatagenError(f"Unknown benchmark {bench}; expected one of {', '.join(BENCHES)}")
    return json.loads((RECIPE_ROOT / bench / "recipe.json").read_text(encoding="utf-8"))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def index_author_files(root: Path) -> dict[str, Path]:
    """Recursively index all .m files under root by content SHA-256 (independent of author directory layout)."""
    if not root.is_dir():
        raise DatagenError(f"Author code directory does not exist: {root}")
    out: dict[str, Path] = {}
    for p in sorted(root.rglob("*.m")):
        if p.is_file():
            out.setdefault(_sha(p.read_bytes()), p)
    return out


def _lookup(index: dict[str, Path], name: str, sha: str, hint: str = "") -> Path:
    if sha not in index:
        where = f" (author package path: {hint})" if hint else ""
        raise DatagenError(
            f"Could not find {name}{where} with sha256={sha} in author code; "
            "ensure --author-src points to unmodified original author code"
        )
    return index[sha]


def _decode(raw: bytes, encoding: str) -> list[str]:
    return raw.decode(encoding).splitlines()


def assemble_generator(recipe: dict, index: dict[str, Path]) -> bytes:
    """Assemble generator from recipe ops: author=line slice, author_sub=single substitution, text=bridge line."""
    lines = {}
    for role, f in recipe["author_files"].items():
        p = _lookup(index, f["name"], f["sha256"], f.get("source_hint", ""))
        lines[role] = _decode(p.read_bytes(), f["encoding"])
    out: list[str] = []
    for op in recipe["ops"]:
        if op[0] == "author":
            out += lines[op[1]][op[2] - 1 : op[3]]
        elif op[0] == "author_sub":
            line = lines[op[1]][op[2] - 1]
            if line.count(op[3]) != 1:
                raise DatagenError(f"Substitution anchor is not unique: {op[3]!r}")
            out.append(line.replace(op[3], op[4]))
        elif op[0] == "text":
            out.append(op[1])
        else:
            raise DatagenError(f"Unknown recipe op {op[0]}")
    data = "\n".join(out).encode("utf-8")
    if _sha(data) != recipe["generator_sha256"]:
        raise DatagenError(
            "Assembled generator SHA-256 does not match recipe; author code version mismatch or corrupted recipe"
        )
    return data


def stage_sources(recipe: dict, index: dict[str, Path], stage: Path) -> Path:
    """Copy author helper scripts flat into stage, write the generator, and return its path."""
    stage.mkdir(parents=True, exist_ok=True)
    for h in recipe["author_dir_helpers"]:
        shutil.copyfile(_lookup(index, h["name"], h["sha256"]), stage / h["name"])
    gen = stage / recipe["generator_file"]
    gen.write_bytes(assemble_generator(recipe, index))
    return gen


# ---------------------------------------------------------------- Seeds and records

TUNE_SPLIT = re.compile(r"^tune(1000|-reserve-[0-9A-Z]{1,2})$")


def is_tune(split: str) -> bool:
    return bool(TUNE_SPLIT.match(split))


def load_tune(bench: str) -> dict:
    return json.loads((RECIPE_ROOT / bench / "tune-seeds.json").read_text(encoding="utf-8"))


def tune_pool(recipe: dict, split: str) -> dict:
    pools = load_tune(recipe["bench"])["pools"]
    if split not in pools:
        raise DatagenError(
            f"{recipe['bench']} has no split {split}; available: {', '.join(sorted(pools))}"
        )
    return pools[split]


def split_asset(recipe: dict, split: str) -> str:
    return tune_pool(recipe, split)["asset"] if is_tune(split) else recipe["asset"][split]


def split_records(recipe: dict, split: str) -> list[tuple[str, list[int]]]:
    """Return [(relative_filename, seed_list)]; raises on withheld confirm pools."""
    if is_tune(split):
        t = tune_pool(recipe, split)
        return [
            (t["record_name"].format(id=i + 1, idx=i), list(seeds))
            for i, seeds in enumerate(t["seeds"])
        ]
    s = recipe["splits"].get(split)
    if s is None:
        raise DatagenError(f"{recipe['bench']} has no split {split}")
    if s.get("status") == "withheld":
        raise DatagenError(
            f"{recipe['bench']} confirm pool is withheld ({s.get('note', '')}); "
            "seeds and data are not yet released"
        )
    if "seed_formula" in s:
        f = s["seed_formula"]
        base = f["root"] + f["home_no"] * 10000
        return [
            (
                s["record_name"].format(idx=i),
                [base + i * f["stride"] + k for k in range(len(f["streams"]))],
            )
            for i in range(1000)
        ]
    return [(s["record_name"].format(id=i + 1), list(seeds)) for i, seeds in enumerate(s["seeds"])]


def sha_list_path(recipe: dict, split: str, engine: str = "python") -> Path | None:
    """Reference sha256 list: prefers original engine (MATLAB/Octave) sha256-<split>.txt;
    confirm pools for B1/B2/B3/B5/B6 lack original-engine references, so the Python engine falls
    back to sha256-<split>-python.txt (output of this repo's Python generator; its kf_nominal
    error matches the published GPB2 confirm results bitwise, see README)."""
    d = RECIPE_ROOT / recipe["bench"]
    for p in [d / f"sha256-{split}.txt"] + (
        [d / f"sha256-{split}-python.txt"] if engine == "python" else []
    ):
        if p.exists():
            return p
    return None


def read_sha_list(recipe: dict, split: str, engine: str = "python") -> dict[str, str]:
    if is_tune(split):
        return registry_sha(recipe, split)
    p = sha_list_path(recipe, split, engine)
    if p is None:
        raise DatagenError(f"{recipe['bench']} split {split} has no reference sha256 list")
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        sha, rel = line.split("  ", 1)
        out[rel] = sha
    return out


def registry_sha(recipe: dict, split: str) -> dict[str, str]:
    """Reference for tuning/reserve pools: per-file sha256 from configs/pools.manifest.json."""
    t = tune_pool(recipe, split)
    reg = json.loads(pools_manifest_path().read_text(encoding="utf-8"))
    prefix = f"$POLICYKF_ASSETS/{t['asset']}/"
    return {
        r["path"][len(prefix) :]: r["sha256"]
        for r in reg[t["registry"]]["records"]
        if r["path"].startswith(prefix)
    }


def python_digests(recipe: dict, split: str) -> dict[str, str]:
    """Return sha256_python entries recorded for known-1-ulp records."""
    from policykf_bench.pools import MissingManifestError

    try:
        reg = json.loads(pools_manifest_path().read_text(encoding="utf-8"))
        prefix = f"$POLICYKF_ASSETS/{recipe['asset'][split]}/"
        return {
            r["path"][len(prefix) :]: r["sha256_python"]
            for r in reg[recipe["bench"]]["records"]
            if r["path"].startswith(prefix) and "sha256_python" in r
        }
    except MissingManifestError:
        return dict(recipe.get("python_known_ulp_sha256", {}).get(split, {}))


class _DeterministicZipInfo(zipfile.ZipInfo):
    """Align Python 3.10 FileHeader(zip64=True) with Python 3.11+ (CPython gh-88221)."""

    def FileHeader(self, zip64=None):
        if sys.version_info < (3, 11) and zip64:
            self.extract_version = max(self.extract_version, zipfile.ZIP64_VERSION)
            self.create_version = max(self.create_version, zipfile.ZIP64_VERSION)
        header = super().FileHeader(zip64)
        if sys.version_info < (3, 11) and zip64 and not (self.flag_bits & 0x08):
            header = header[:18] + struct.pack("<LL", 0xFFFFFFFF, 0xFFFFFFFF) + header[26:]
        return header


def npz_bytes(arrays) -> bytes:
    """Deterministic npz serialization: fixed timestamp/permissions and default compression, matching published assets byte-for-byte."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for key, value in arrays:
            info = _DeterministicZipInfo(key + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            with z.open(info, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(value), allow_pickle=False)
    return buf.getvalue()


def octave_arrays(mat: Path, split: str) -> list[tuple[str, np.ndarray]]:
    from scipy.io import loadmat

    d = loadmat(mat, mat_dtype=True)
    keys = CONFIRM_KEYS if split == "confirm" else tuple(sorted(CONFIRM_KEYS))
    return [(k, d["lh_" + k]) for k in keys]


def native_arrays(mat: Path) -> list[tuple[str, np.ndarray]]:
    from policykf_bench.datagen.paper_native import read_native

    d = read_native(mat)
    return [(k, d[k]) for k in NATIVE_KEYS]


# ---------------------------------------------------------------- Engines


def _q(p) -> str:
    return "'" + str(p).replace("'", "''") + "'"


def find_octave(explicit: str | None) -> str:
    exe = explicit or shutil.which("octave-cli")
    if not exe or not Path(exe).exists():
        raise DatagenError("octave-cli not found.\n" + OCTAVE_HINT)
    out = subprocess.run([exe, "--version"], capture_output=True, text=True, env=_octave_env(exe))
    m = re.search(r"version (\S+)", out.stdout)
    if not m or m.group(1) != OCTAVE_VERSION:
        got = m.group(1) if m else "unknown"
        raise DatagenError(
            f"{exe} has version {got}, but reference data were generated with Octave {OCTAVE_VERSION}; "
            "RNG and numerical implementations vary across versions so bitwise parity cannot be guaranteed.\n"
            + OCTAVE_HINT
        )
    return exe


def _octave_env(exe: str) -> dict:
    env = dict(os.environ)
    home = Path(exe).resolve().parent.parent
    if (home / "share" / "octave").is_dir():
        env.setdefault("OCTAVE_HOME", str(home))
    return env


def find_statistics(exe: str, explicit: str | None) -> Path:
    """Return the dist_fun directory of statistics 1.7.7; queries Octave's installed packages if omitted."""
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            raise DatagenError(f"--statistics-path does not exist: {p}")
        return p
    code = (
        "[~,i]=pkg('list','statistics'); if isempty(i), disp('NONE'); "
        "else, printf('%s\\n%s\\n', i{1}.version, i{1}.dir); end"
    )
    out = subprocess.run(
        [exe, "--quiet", "--eval", code], capture_output=True, text=True, env=_octave_env(exe)
    ).stdout.split()
    if not out or out[0] == "NONE":
        raise DatagenError(
            "Octave does not have the statistics package installed; pass --statistics-path "
            "pointing to statistics-1.7.7/inst/dist_fun, or install it.\n" + OCTAVE_HINT
        )
    if out[0] != "1.7.7":
        raise DatagenError(f"statistics package version is {out[0]}; reference data require 1.7.7.")
    return Path(out[1]) / "dist_fun"


def _octave_one(job) -> str:
    exe, stage, gen, stats, seeds, rel, out, work, split = job
    w = Path(work)
    w.mkdir(parents=True, exist_ok=True)
    code = f"addpath({_q(stage)});\naddpath({_q(stats)});\n"
    for r, s in zip(RNGS, seeds):
        code += f"{r}('state',{s}); lh_rng_{r}_before={r}('state');\n"
    code += f"run({_q(gen)});\n"
    code += "".join(f"lh_rng_{r}_after={r}('state');\n" for r in RNGS)
    code += "save('-mat7-binary','input.mat');\n"
    (w / "driver.m").write_text(code, encoding="utf-8")
    res = subprocess.run(
        [exe, "--quiet", "--no-gui", "driver.m"],
        cwd=w,
        env=_octave_env(exe),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not (w / "input.mat").exists():
        raise DatagenError(f"Octave failed to generate {rel}:\n{res.stdout}\n{res.stderr}")
    target = Path(out) / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(npz_bytes(octave_arrays(w / "input.mat", split)))
    shutil.rmtree(w)
    return rel


def run_matlab(exe: str, recipe: dict, stage: Path, records, mat_dir: Path) -> None:
    """Run a single MATLAB session to generate each .mat sequentially (matching batch mode: independent seed per record)."""
    mat_dir.mkdir(parents=True, exist_ok=True)
    home = recipe["home"]
    lines = [
        f"addpath({_q(stage)},'-begin'); clear utchol",
        f"assert(strcmp(which('utchol'),fullfile({_q(stage)},'utchol.m')));",
    ]
    for rel, seeds in records:
        mat = mat_dir / (Path(rel).stem + ".mat")
        lines.append(
            f"v={recipe['function']}([{' '.join(map(str, seeds))}]); v.home='{home}'; "
            f"save({_q(mat)},'-struct','v','-v7');"
        )
    driver = stage / "policykf_driver.m"
    driver.write_text("\n".join(lines) + "\n", encoding="utf-8")
    res = subprocess.run([exe, "-batch", f"run({_q(driver)})"])
    if res.returncode != 0:
        raise DatagenError("MATLAB generation failed; see output above")


def _python_one(job) -> str:
    bench, kind, seeds, rel, out, split = job
    if kind == "octave_script":
        from policykf_bench.datagen.octave_benches import generate

        d = generate(bench, seeds)
        keys = tuple(sorted(CONFIRM_KEYS)) if split == "dev" else CONFIRM_KEYS
    else:
        from policykf_bench.datagen.matlab_benches import generate

        # Tuning/reserve pools were generated by Octave running author code, so switch RNG stream and matmul order to Octave.
        d = generate(bench, seeds, engine="octave" if is_tune(split) else "matlab")
        keys = NATIVE_KEYS
    target = Path(out) / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(npz_bytes([(k, d[k]) for k in keys]))
    return rel


def _convert_mat(job) -> str:
    mat, rel, out = job
    target = Path(out) / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(npz_bytes(native_arrays(Path(mat))))
    return rel


# ---------------------------------------------------------------- Entry point


def _parse_range(text: str | None, n: int) -> range:
    if not text:
        return range(n)
    a, _, b = text.partition(":")
    return range(int(a or 0), int(b) if b else n)


def check_outputs(
    recipe: dict, split: str, out: Path, rels, engine: str = "python"
) -> tuple[int, list[str]]:
    if not is_tune(split) and sha_list_path(recipe, split, engine) is None:
        raise DatagenError(
            f"{recipe['bench']} split {split} has no reference sha256 list for engine {engine}; cannot run --check"
        )
    expected = read_sha_list(recipe, split, engine)
    bad = [rel for rel in rels if _sha((out / rel).read_bytes()) != expected[rel]]
    return len(rels) - len(bad), bad


def _split_arg(text: str) -> str:
    if text in ("dev", "confirm") or is_tune(text):
        return text
    raise argparse.ArgumentTypeError(f"Unknown split {text!r}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m policykf_bench datagen",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--bench", required=True, choices=BENCHES)
    p.add_argument(
        "--split",
        required=True,
        type=_split_arg,
        help="dev | confirm | tune1000 | tune-reserve-XX (see tune-seeds.json for XX)",
    )
    p.add_argument(
        "--author-src",
        help="Root directory of original author MATLAB code (for --engine octave|matlab)",
    )
    p.add_argument(
        "--engine",
        choices=("python", "octave", "matlab"),
        default="python",
        help="python (default, no author code needed); octave/matlab cross-check paths invoking author code via recipe",
    )
    p.add_argument("--octave", help="Path to octave-cli (default: octave-cli on PATH)")
    p.add_argument("--matlab", help="Path to matlab executable (default: matlab on PATH)")
    p.add_argument("--statistics-path", help="Path to statistics-1.7.7/inst/dist_fun directory")
    p.add_argument(
        "--from-mat", help="B1-B6: convert existing MATLAB .mat files to npz without running MATLAB"
    )
    p.add_argument(
        "--out", help="Output directory (default: $POLICYKF_ASSETS/<asset> or ./<asset>)"
    )
    p.add_argument(
        "--range", help="Generate only slice a:b (0-based, start inclusive, end exclusive)"
    )
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument(
        "--check",
        action="store_true",
        help="Verify each generated file against the repository sha256 list",
    )
    a = p.parse_args(argv)
    try:
        return _run(a)
    except DatagenError as exc:
        print(f"datagen: {exc}", file=sys.stderr)
        return 2


def _run(a) -> int:
    recipe = load_recipe(a.bench)
    records = split_records(recipe, a.split)
    sel = _parse_range(a.range, len(records))
    records = [records[i] for i in sel]
    asset = split_asset(recipe, a.split)
    out = Path(a.out) if a.out else Path(os.environ.get("POLICYKF_ASSETS") or ".") / asset
    workers = max(1, min(a.workers, len(records)))
    kind = recipe["kind"]
    engine = a.engine or "python"
    print(
        f"datagen {a.bench}/{a.split}: {len(records)} records -> {out} ({engine})", file=sys.stderr
    )
    if is_tune(a.split) and (engine != "python" or a.from_mat):
        raise DatagenError(
            "Tuning/reserve pools only support --engine python; reference sha256 digests come from "
            "Octave 10.3.0 running author code (see configs/pools.manifest.json)"
        )

    if engine == "python" and not a.from_mat:
        jobs = [(a.bench, kind, seeds, rel, str(out), a.split) for rel, seeds in records]
        with ProcessPoolExecutor(workers) as ex:
            for k, _ in enumerate(ex.map(_python_one, jobs, chunksize=4), 1):
                if k % 200 == 0:
                    print(f"  {k}/{len(jobs)}", file=sys.stderr)
    elif a.from_mat:
        if kind != "matlab_function":
            raise DatagenError("--from-mat is only supported for MATLAB outputs of B1/B2/B3/B5/B6")
        src = Path(a.from_mat)
        jobs = [(src / (Path(rel).stem + ".mat"), rel, str(out)) for rel, _ in records]
        missing = [str(j[0]) for j in jobs if not j[0].exists()]
        if missing:
            raise DatagenError(f"Missing {len(missing)} .mat files, e.g. {missing[0]}")
        with ProcessPoolExecutor(workers) as ex:
            list(ex.map(_convert_mat, jobs, chunksize=8))
    else:
        root = a.author_src
        if not root:
            raise DatagenError(
                "Specify the author MATLAB code directory with --author-src "
                "(see docs/datagen.md, or use the default --engine python)"
            )
        index = index_author_files(Path(root))
        tmp = Path(tempfile.mkdtemp(prefix=f"policykf-datagen-{a.bench}-"))
        try:
            stage = tmp / "src"
            gen = stage_sources(recipe, index, stage)
            if engine == "octave":
                if kind != "octave_script":
                    raise DatagenError(
                        f"{a.bench} reference data were generated by MATLAB using legacy "
                        "rand('state')/randn('state') RNGs; Octave's identically named API differs, "
                        "so results will not match published data and would be mislabeled as MATLAB. "
                        "Use --engine matlab, or use the default --engine python."
                    )
                exe = find_octave(a.octave)
                stats = find_statistics(exe, a.statistics_path)
                jobs = [
                    (
                        exe,
                        str(stage),
                        str(gen),
                        str(stats),
                        seeds,
                        rel,
                        str(out),
                        str(tmp / "work" / f"{i:05d}"),
                        a.split,
                    )
                    for i, (rel, seeds) in enumerate(records)
                ]
                with ProcessPoolExecutor(workers) as ex:
                    for k, _ in enumerate(ex.map(_octave_one, jobs), 1):
                        if k % 100 == 0:
                            print(f"  {k}/{len(jobs)}", file=sys.stderr)
            else:
                if kind != "matlab_function":
                    raise DatagenError(
                        f"{a.bench} reference engine is Octave {OCTAVE_VERSION}; "
                        "use --engine octave"
                    )
                exe = a.matlab or shutil.which("matlab")
                if not exe:
                    raise DatagenError(
                        "matlab executable not found; use --from-mat to convert existing .mat files, "
                        "or use the default --engine python."
                    )
                mat_dir = tmp / "mat"
                run_matlab(exe, recipe, stage, records, mat_dir)
                jobs = [(mat_dir / (Path(rel).stem + ".mat"), rel, str(out)) for rel, _ in records]
                with ProcessPoolExecutor(workers) as ex:
                    list(ex.map(_convert_mat, jobs, chunksize=8))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    rels = [rel for rel, _ in records]
    if a.check:
        ok, bad = check_outputs(recipe, a.split, out, rels, "matlab" if a.from_mat else engine)
        known = set()
        if engine == "python" and not a.from_mat:
            known = set(recipe.get("python_known_ulp", {}).get(a.split, ()))
        alt = python_digests(recipe, a.split) if known else {}
        ulp = [
            rel
            for rel in bad
            if rel in known and alt.get(rel) == hashlib.sha256((out / rel).read_bytes()).hexdigest()
        ]
        bad = [rel for rel in bad if rel not in ulp]
        print(
            json.dumps(
                dict(
                    bench=a.bench,
                    split=a.split,
                    files=len(rels),
                    match=ok,
                    known_ulp=ulp,
                    mismatch=bad[:20],
                    n_mismatch=len(bad),
                ),
                ensure_ascii=False,
            )
        )
        if ulp:
            print(
                "known_ulp: these records differ from MATLAB reference by 1 ulp in noise w or v only; "
                "x_true and z match (see python_known_ulp in recipe.json)",
                file=sys.stderr,
            )
        return 0 if not bad else 1
    print(
        json.dumps(
            dict(bench=a.bench, split=a.split, files=len(rels), out=str(out)), ensure_ascii=False
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
