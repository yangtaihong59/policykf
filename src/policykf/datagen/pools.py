"""Generate every data pool used in the paper from scratch (replaces downloading pools).

    python -m policykf pools --kind all --out DIR [--workers N] [--check]
    python -m policykf pools --kind prior|long|perturb|temporal|oofa|l96c|l96d|bench --out DIR

Pool kinds and their seeds:

  bench     B1-B8 development, confirmation, tune1000 and tuning-reserve pools; runs
            `python -m policykf datagen --bench Bk --split ...` (Python engine) for each
  prior     pool-prior-{F1..F14,F10m}.npz      fixed_set(1024 runs, T=400, seed=2026121601, random_p0_v1)
  long      pool-long-{F1,F2,F11,F13}-T{1e4,1e5}.npz   SeedSequence([2026110101, family, T]), 64 runs
  perturb   pool-perturb-{P0,P1,P2}.npz        SeedSequence([2026110208, 0xE8, 0, background, i]), 256 runs
  temporal  pool-temporal-dev-<cell>.npz       baselines.bayes_ref.temporal.generate(..., "dev", 256)
  oofa      pool-oofa-dev-<cell>.npz           baselines.bayes_ref.oof.generate(..., "A", 256)
  l96c      data-l96-40c-pools/{tune,eval,clean}/<i>.npz   policykf.l96.splits.SPLITS
  l96d      data-l96-40d-{tune,test}.npz       policykf.l96.holdout.SETS

File names equal the asset names used by the registries, so with --out $POLICYKF_ASSETS
(the default) the experiment configs read the generated pools directly. The SHA-256 of
every file is listed in $POLICYKF_ASSETS/pools.manifest.json and configs/l96-pools.sha256;
--check compares each generated file against them (bench pools are checked by
`datagen --check`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

KINDS = ("bench", "prior", "long", "perturb", "temporal", "oofa", "l96c", "l96d")
PRIOR_SEED = 2026121601
PRIOR_FAMILIES = tuple(f"F{i}" for i in range(1, 15)) + ("F10m",)
LONG_SEED = 2026110101
LONG_CELLS = tuple((f, T) for f in ("F1", "F2", "F11", "F13") for T in (10_000, 100_000))
PERTURB_SEED = (2026110208, 0xE8)
PERTURB_EVENTS = {"P0": (0.0, 0.0), "P1": (0.0, 0.05), "P2": (0.05, 0.10)}
PERTURB_T, PERTURB_T0, PERTURB_N = 200, 99, 256
MODEL_KEYS = ("F", "H", "Q0", "R0", "P0", "x0")
L96C_SPLITS = ("tune", "eval", "clean")


def _save(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


# ---------------------------------------------------------------- single pools


def _prior(job) -> str:
    from policykf.datagen.data import fixed_set
    from policykf.datagen.model import trackset

    out, fam = job
    model = trackset()
    b = fixed_set(model, (fam,), 1024, 400, PRIOR_SEED, p0_profile="random_p0_v1")
    name = f"pool-prior-{fam}.npz"
    _save(
        Path(out) / name,
        z=b.z,
        x0_hat=b.x0_hat,
        x_true=b.x_true,
        P0_filter=b.P0_filter,
        p0_group=b.p0_group,
        meas_contam=b.meas_contam,
        proc_contam=b.proc_contam,
        q_scale=b.q_scale.astype(np.float32),
        r_scale=b.r_scale.astype(np.float32),
        bias_true=b.bias_true,
        family_id=b.family_id,
        **{k: getattr(model, k) for k in MODEL_KEYS},
    )
    return name


def _long(job) -> str:
    from policykf.datagen.data import family_batch
    from policykf.datagen.model import trackset

    out, fam, T = job
    rng = np.random.default_rng(np.random.SeedSequence([LONG_SEED, int(fam[1:]), T]))
    model = trackset()
    b = family_batch(model, fam, 64, T, rng)
    name = f"pool-long-{fam}-T{T}.npz"
    _save(
        Path(out) / name,
        z=b.z,
        x_true=b.x_true,
        x0_hat=b.x0_hat,
        proc=b.proc_contam,
        meas=b.meas_contam,
        **{k: getattr(model, k) for k in MODEL_KEYS},
    )
    return name


def perturb_pool(background: str, n: int = PERTURB_N) -> dict[str, np.ndarray]:
    """Background pool of the single-step push experiment: per-run process/measurement noise,
    outlier events, initial-state error and push direction."""
    from policykf.datagen.model import trackset

    m = trackset()
    bi = int(background[1])
    pq, pr = PERTURB_EVENTS[background]
    LQ, LR, LP = (
        np.linalg.cholesky(m.Q0).T,
        np.linalg.cholesky(m.R0).T,
        np.linalg.cholesky(m.P0).T,
    )
    T = PERTURB_T
    rows = []
    for i in range(n):
        seed = [*PERTURB_SEED, 0, bi, i]
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        w = rng.standard_normal((T, 4)) @ LQ
        v = rng.standard_normal((T, 2)) @ LR
        q_event = rng.random(T) < pq
        r_event = rng.random(T) < pr
        w = w * np.sqrt(np.where(q_event, 1000.0, 1.0))[:, None]
        v = v * np.sqrt(np.where(r_event, 1000.0, 1.0))[:, None]
        x0_hat = m.x0 + rng.standard_normal(4) @ LP
        phi = rng.uniform(0, 2 * np.pi)
        rows.append(
            dict(
                w=w,
                v=v,
                q_event=q_event,
                r_event=r_event,
                x0_hat=x0_hat,
                direction=np.array([np.cos(phi), np.sin(phi)]),
                seed=np.array(seed, dtype=np.uint64),
            )
        )
    a = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    win = slice(PERTURB_T0 - 5, PERTURB_T0 + 11)
    a["clean_local"] = ~(a["q_event"][:, win] | a["r_event"][:, win]).any(1)
    return a


def _perturb(job) -> str:
    out, background = job
    name = f"pool-perturb-{background}.npz"
    _save(Path(out) / name, **perturb_pool(background))
    return name


def _bayes_ref(job) -> str:
    from policykf.baselines.bayes_ref import oof, temporal

    out, kind, cond, T = job
    mod, pool, prefix = (
        (temporal, "dev", "pool-temporal-dev")
        if kind == "temporal"
        else (oof, "A", "pool-oofa-dev")
    )
    name = f"{prefix}-{mod.cell_id(cond, T)}.npz"
    _save(Path(out) / name, **mod.generate(cond, T, pool, 256))
    return name


def _l96c(job) -> str:
    from policykf.datagen.lorenz import evaluation
    from policykf.l96.model import D
    from policykf.l96.splits import SPLITS

    out, split, i = job
    seed, _ = SPLITS[split]
    d = evaluation(i, seed, dim=D, clean=split == "clean")
    assert all(np.isfinite(v).all() and v.shape == (1000, D) for v in d.values())
    target = Path(out) / "data-l96-40c-pools" / split / f"{i}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **d)
    return str(target.relative_to(out))


def _l96d_part(job):
    from policykf.l96.holdout import generate

    return generate(job)


# ---------------------------------------------------------------- job lists


def _jobs(kind: str, out: str) -> list:
    if kind == "prior":
        return [(_prior, (out, f)) for f in PRIOR_FAMILIES]
    if kind == "long":
        return [(_long, (out, f, T)) for f, T in LONG_CELLS]
    if kind == "perturb":
        return [(_perturb, (out, b)) for b in PERTURB_EVENTS]
    if kind in ("temporal", "oofa"):
        from policykf.baselines.bayes_ref import oof, temporal

        mod = temporal if kind == "temporal" else oof
        return [(_bayes_ref, (out, kind, c, T)) for c, T in mod.cells()]
    if kind == "l96c":
        from policykf.l96.splits import SPLITS

        return [(_l96c, (out, s, i)) for s in L96C_SPLITS for i in range(SPLITS[s][1])]
    raise ValueError(kind)


def _call(item):
    fn, arg = item
    return fn(arg)


def _l96d(out: Path, workers: int) -> list[str]:
    from policykf.l96 import holdout as h

    names = []
    with ProcessPoolExecutor(max(1, min(workers, len(h.NAMES)))) as ex:
        for split, (seed, n) in h.SETS.items():
            parts = list(ex.map(_l96d_part, [(seed, n, f) for f in h.NAMES]))
            data = {k: np.concatenate([g[k] for g in parts]) for k in h.KEYS}
            name = f"data-l96-40d-{split}.npz"
            out.mkdir(parents=True, exist_ok=True)
            h.save(out / name, **data)
            names.append(name)
            print(f"  {name}", file=sys.stderr)
    return names


def bench_splits() -> list[tuple[str, str]]:
    from policykf.datagen.native_recipe import BENCHES, load_tune

    return [(b, s) for b in BENCHES for s in ("dev", "confirm", *sorted(load_tune(b)["pools"]))]


def _bench(out: Path, workers: int, check: bool) -> int:
    from policykf.datagen.native_recipe import main as datagen

    rc = 0
    for b, s in bench_splits():
        from policykf.datagen.native_recipe import load_recipe, split_asset

        asset = split_asset(load_recipe(b), s)
        argv = ["--bench", b, "--split", s, "--out", str(out / asset), "--workers", str(workers)]
        rc |= datagen(argv + (["--check"] if check else []))
    return rc


# ---------------------------------------------------------------- checks


def _manifest_digests(require_pools_manifest: bool = True) -> dict[str, set[str]]:
    """File name relative to --out -> set of accepted SHA-256 digests.

    Sources: pools.manifest.json (in $POLICYKF_ASSETS or configs/manifests/) and
    configs/l96-pools.sha256."""
    from policykf.bench.pools import MissingManifestError, pools_manifest_path
    from policykf.paths import configs_dir

    configs = configs_dir()
    prefix = "$POLICYKF_ASSETS/"
    out: dict[str, set[str]] = {}

    def add(entry):
        digs = {entry[k] for k in ("sha256", "sha256_python") if entry.get(k)}
        if digs:
            out.setdefault(entry["path"].removeprefix(prefix), set()).update(digs)

    try:
        man_path = pools_manifest_path(configs)
    except MissingManifestError:
        if require_pools_manifest:
            raise
        man_path = None
    if man_path is not None:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        for item in man.values():
            for entry in item.get("records") or [item]:
                add(entry)
    for line in (configs / "l96-pools.sha256").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            out.setdefault(name.strip(), set()).add(digest)
    return out


def _check_detailed(out: Path, names: list[str]) -> tuple[list[str], int]:
    """Compare generated files against manifests (Level-1 SHA-256, Level-2 array content)."""
    from policykf.bench.content_check import (
        lookup_content_spec,
        notify_content_fallback,
        verify_npz_content,
    )

    known = _manifest_digests()
    bad: list[str] = []
    content_ok = 0
    for name in names:
        exp = known.get(name)
        target = out / name
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        if exp is None:
            print(f"  no reference sha256: {name}", file=sys.stderr)
        elif got in exp:
            continue
        else:
            hit = lookup_content_spec(exp) if target.suffix == ".npz" else None
            if hit is not None:
                pool_name, spec, header = hit
                try:
                    result = verify_npz_content(
                        target,
                        pool_name,
                        spec,
                        block_size=header["sketch_block_size"],
                        n_proj=header["sketch_n_proj"],
                        default_rtol=header["default_rtol"],
                    )
                except ValueError as exc:
                    print(f"  {exc}", file=sys.stderr)
                    bad.append(name)
                else:
                    notify_content_fallback(target, result)
                    content_ok += 1
            else:
                bad.append(name)
    return bad, content_ok


def check(out: Path, names: list[str]) -> list[str]:
    bad, _ = _check_detailed(out, names)
    return bad


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m policykf pools",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--kind", required=True, choices=(*KINDS, "all"), nargs="+")
    p.add_argument("--out", help="output directory (default $POLICYKF_ASSETS)")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument(
        "--check",
        action="store_true",
        help="compare every generated file with its registered sha256",
    )
    a = p.parse_args(argv)
    out_s = a.out or os.environ.get("POLICYKF_ASSETS")
    if not out_s:
        p.error("give --out or set $POLICYKF_ASSETS")
    out = Path(out_s)
    kinds = KINDS if "all" in a.kind else tuple(dict.fromkeys(a.kind))
    rc = 0
    for kind in kinds:
        print(f"pools {kind} -> {out}", file=sys.stderr)
        if kind == "bench":
            rc |= _bench(out, a.workers, a.check)
            continue
        if kind == "l96d":
            names = _l96d(out, a.workers)
        else:
            jobs = _jobs(kind, str(out))
            with ProcessPoolExecutor(max(1, min(a.workers, len(jobs)))) as ex:
                names = list(ex.map(_call, jobs))
        if a.check:
            bad, content_ok = _check_detailed(out, names)
            if content_ok:
                exact_ok = len(names) - len(bad) - content_ok
                print(
                    f"  {kind}: {len(names) - len(bad)}/{len(names)} verified "
                    f"({exact_ok} SHA-256 exact, {content_ok} array-content ULP match)",
                    file=sys.stderr,
                )
            else:
                print(
                    f"  {kind}: {len(names) - len(bad)}/{len(names)} match the manifest",
                    file=sys.stderr,
                )
            rc |= bool(bad)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
