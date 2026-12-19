"""Fixed-seed evaluation set generator.

    python -m policykf_bench.datagen.evalset --out outputs/eval --seed 20260925

Contents:
    F1..F10 and H1..H3: 1000 trajectories each at T = 200 and T = 1000; each trajectory draws an
    independent spec.
    Paper benchmark sets: 1000 trajectories each at the evaluation horizon from paper_specs(); all
    trajectories in a file share the same spec.
Each family/horizon writes one <family>_T<T>.npz (TrajBatch.save format) plus manifest.json
(seed, per-file SHA-256, spec summary, generation timestamp, and source fingerprint).

Each file uses an independent stream SeedSequence([seed, family_id, T]), spawning two substreams for
spec sampling and noise generation, so files are mutually independent and order-invariant.

Incremental append (rate-switching families)::

    python -m policykf_bench.datagen.evalset --out outputs/eval --append F11 H4

Generates only <family>_T<T>.npz files not yet in the manifest (default T = 200, 1000; B and seed
read from manifest; same RNG stream rule) without touching existing files; raises an error if an
entry or file already exists. Original manifest entries, SHA-256 digests, and timestamps are preserved;
new entries include ``appended_at``, an entry is recorded in ``appends`` (timestamp, files, source
fingerprint, byte count), and ``total_bytes`` is updated to the sum across all files. Full ``evalgen``
family membership is unchanged (excludes F11/H4).
The wide-range slow-drift family F12 is likewise appended via ``--append F12``
(family_id 16), leaving older file SHA-256 digests unchanged.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from policykf.datagen.model import trackset
from policykf.datagen.noise import (
    FAMILY_IDS,
    HELDOUT_FAMILIES,
    RATE_SWITCH_FAMILIES,
    TRAIN_FAMILIES,
    NoiseSpec,
    noiseset,
    paper_specs,
)
from policykf.datagen.sim import trajsim
from policykf.paths import resource_path

DEFAULT_SEED = 20260925
EVAL_B = 1000
EVAL_T = (200, 1000)


def sha256file(path: Path) -> str:
    h = hashlib.sha256()
    with open(resource_path(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _flatten(params: dict, prefix: str = "") -> dict:
    """Flatten nested params into {"a.b": scalar_or_tuple} for summary reporting."""
    out: dict = {}
    for k, v in params.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def specsummary(specs: NoiseSpec | tuple[NoiseSpec, ...]) -> dict:
    """Record params verbatim for paper benchmarks; record min/max and category counts for random families."""
    if isinstance(specs, NoiseSpec):
        return {"shared": True, "params": specs.params}
    flat = [_flatten(s.params) for s in specs]
    summary: dict = {}
    for key in sorted({k for f in flat for k in f}):
        vals = [f[key] for f in flat if key in f]
        nums = []
        for v in vals:
            items = v if isinstance(v, tuple) else (v,)
            for x in items:
                if isinstance(x, tuple):
                    nums.extend(y for y in x if isinstance(y, (int, float)))
                elif isinstance(x, (int, float)) and not isinstance(x, bool):
                    nums.append(x)
        if nums:
            summary[key] = {"n": len(vals), "min": float(min(nums)), "max": float(max(nums))}
        else:
            counts: dict = {}
            for v in vals:
                counts[str(v)] = counts.get(str(v), 0) + 1
            summary[key] = {"n": len(vals), "counts": counts}
    return {"shared": False, "params": summary}


def _source_fingerprint() -> dict:
    root = Path(__file__).resolve().parent
    return {p.name: sha256file(p) for p in sorted(root.glob("*.py"))}


def evalgen(out: Path, seed: int = DEFAULT_SEED, B: int = EVAL_B) -> dict:
    """Generate all evaluation files and return the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    model = trackset()
    jobs: list[tuple[str, int]] = [
        (f, T) for f in TRAIN_FAMILIES + HELDOUT_FAMILIES for T in EVAL_T
    ]
    papers = paper_specs()
    jobs += [(name, int(sp.params["T"])) for name, sp in papers.items()]

    t0 = time.perf_counter()
    files: dict = {}
    for family, T in jobs:
        tj = time.perf_counter()
        ss = np.random.SeedSequence([seed, FAMILY_IDS[family], T])
        spec_ss, noise_ss = ss.spawn(2)
        if family in papers:
            spec: NoiseSpec | tuple[NoiseSpec, ...] = papers[family]
        else:
            srng = np.random.default_rng(spec_ss)
            spec = tuple(noiseset(family, srng, model, T) for _ in range(B))
        batch = trajsim(model, spec, T, B, np.random.default_rng(noise_ss))
        name = f"{family}_T{T}.npz"
        path = out / name
        tmp = out / f".{name}.tmp.npz"
        batch.save(tmp)
        tmp.replace(path)
        files[name] = {
            "family": family,
            "family_id": FAMILY_IDS[family],
            "T": T,
            "B": B,
            "sha256": sha256file(path),
            "bytes": path.stat().st_size,
            "seconds": round(time.perf_counter() - tj, 3),
            "spec": specsummary(spec),
        }
        print(
            f"{name:22s} {path.stat().st_size / 2**20:8.1f} MiB {time.perf_counter() - tj:6.1f} s",
            flush=True,
        )

    manifest = {
        "schema": "policykf_bench.datagen.evalset.v1",
        "seed": seed,
        "B": B,
        "generated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(
            timespec="seconds"
        ),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "total_bytes": sum(f["bytes"] for f in files.values()),
        "model": {"q": 0.5, "r": 100.0, "T": 1.0},
        "stream": "SeedSequence([seed, family_id, T]).spawn(2) → (spec, noise)",
        "numpy": np.__version__,
        "source_sha256": _source_fingerprint(),
        "files": files,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def _now() -> str:
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")


def evalappend(
    out: Path,
    families: tuple[str, ...] | list[str] = RATE_SWITCH_FAMILIES,
    Ts: tuple[int, ...] | list[int] = EVAL_T,
) -> dict:
    """Incrementally append family files to an existing evaluation directory without regenerating or modifying existing files; returns the updated manifest.

    seed and B are read from manifest; stream SeedSequence([seed, family_id, T]).spawn(2) matches evalgen.
    """
    mpath = out / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    seed, B = int(manifest["seed"]), int(manifest["B"])
    model = trackset()
    jobs = [(f, int(T)) for f in families for T in Ts]
    for f, T in jobs:
        if f not in FAMILY_IDS or f.startswith("P_"):
            raise ValueError(f"Only random families (F/H) can be appended, got {f!r}")
        name = f"{f}_T{T}.npz"
        if name in manifest["files"] or (out / name).exists():
            raise FileExistsError(
                f"{name} already exists (in manifest or on disk); append will not overwrite"
            )
    t0 = time.perf_counter()
    at = _now()
    new: dict = {}
    for family, T in jobs:
        tj = time.perf_counter()
        ss = np.random.SeedSequence([seed, FAMILY_IDS[family], T])
        spec_ss, noise_ss = ss.spawn(2)
        srng = np.random.default_rng(spec_ss)
        spec = tuple(noiseset(family, srng, model, T) for _ in range(B))
        batch = trajsim(model, spec, T, B, np.random.default_rng(noise_ss))
        name = f"{family}_T{T}.npz"
        path = out / name
        tmp = out / f".{name}.tmp.npz"
        batch.save(tmp)
        tmp.replace(path)
        new[name] = {
            "family": family,
            "family_id": FAMILY_IDS[family],
            "T": T,
            "B": B,
            "sha256": sha256file(path),
            "bytes": path.stat().st_size,
            "seconds": round(time.perf_counter() - tj, 3),
            "spec": specsummary(spec),
            "appended_at": at,
        }
        print(
            f"{name:22s} {path.stat().st_size / 2**20:8.1f} MiB {time.perf_counter() - tj:6.1f} s",
            flush=True,
        )
    manifest["files"].update(new)
    manifest.setdefault("appends", []).append(
        {
            "at": at,
            "families": list(families),
            "T": [int(T) for T in Ts],
            "files": sorted(new),
            "bytes": sum(f["bytes"] for f in new.values()),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "numpy": np.__version__,
            "source_sha256": _source_fingerprint(),
        }
    )
    manifest["total_bytes"] = sum(f["bytes"] for f in manifest["files"].values())
    tmp = out / ".manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(mpath)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate PolicyKF fixed-seed evaluation set")
    ap.add_argument("--out", type=resource_path, required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--B", type=int, default=EVAL_B)
    ap.add_argument(
        "--append",
        nargs="+",
        default=None,
        metavar="FAMILY",
        help="Incrementally append these families (e.g., F11 H4) to an existing eval set without regenerating other files",
    )
    ap.add_argument(
        "--T", default=None, help="Horizons for --append, comma-separated; default 200,1000"
    )
    args = ap.parse_args()
    if args.append:
        Ts = tuple(int(x) for x in args.T.split(",")) if args.T else EVAL_T
        m = evalappend(args.out, tuple(args.append), Ts)
        a = m["appends"][-1]
        print(
            f"appended {len(a['files'])} files, {a['bytes'] / 2**20:.1f} MiB, "
            f"{a['elapsed_seconds']:.1f} s"
        )
        return
    m = evalgen(args.out, args.seed, args.B)
    print(f"total {m['total_bytes'] / 2**20:.1f} MiB, {m['elapsed_seconds']:.1f} s")


if __name__ == "__main__":
    main()
