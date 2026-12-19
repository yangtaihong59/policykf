"""Frozen pool54 specification loader and local pure-Python baseline CLI runner.

Computes classic, variational-Bayesian, model-based, and Bayesian-reference baselines
directly from locally generated data pools using the in-repo Python implementations,
writing per-key ``<out>/<key>.npz`` (``err2_pos``, ``finite``) + atomic ``.json``
sidecars with SHA-256 verification and multi-process spawn resume.

Examples::

    python -m policykf_bench baselines --suite bench prior54 --profile quick --out outputs/baselines
    python -m policykf_bench baselines --exp configs/experiments/paper/demo-lamcap.yaml --profile quick
    python -m policykf_bench baselines --suite prior54 --profile paper-core --workers 16
    python -m policykf_bench baselines --suite all --profile paper-full --workers 16
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from policykf.datagen.model import TrackModel
from policykf.paths import resource_path
from policykf_bench.baselines import BASELINES
from policykf_bench.metrics import fixed_errors, position_metrics
from policykf_bench.pools import (
    CONFIGS,
    MissingManifestError,
    check_forbidden,
    default_baselines_dir,
    file_sha256,
    get_pool,
    load_registry,
    verify_file,
)
from policykf_bench.rollout import load_batch, load_experiment, stamp, write_json
from policykf_bench.storage import write_shard

SUITES = ("bench", "bench54", "prior54", "temporal", "oofa", "all")
PROFILES: dict[str, dict[str, Any]] = {
    "quick": {
        "limit": 64,
        "include_expensive_bayes": False,
        "include_bench54": False,
        "description": "Deterministic first 64 trajectories per pool; skips expensive R-gen/R-prior.",
    },
    "paper-core": {
        "limit": None,
        "include_expensive_bayes": False,
        "include_bench54": False,
        "description": "Full pools for classic/VB/model-based baselines and GPB1; skips R-gen/R-prior.",
    },
    "paper-full": {
        "limit": None,
        "include_expensive_bayes": True,
        "include_bench54": True,
        "description": "Full pools including expensive R-gen/R-prior references and B1-B8 54-config sweep.",
    },
}

BENCHES = tuple(f"B{i}" for i in range(1, 9))
PRIOR_FAMILIES = tuple([f"F{i}" for i in range(1, 15)] + ["F10m"])

_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def config_slug(config_id: str) -> str:
    """Convert a pool54 config_id (e.g. ``AORKF@YH16:default``) to its registry slug."""
    return config_id.replace("@", "-").replace(":", "_")


@lru_cache(maxsize=4)
def _load_pool54_yaml(path: Path, mtime_ns: int) -> dict[str, Any]:
    del mtime_ns
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"pool54.yaml schema_version must be 1: {path}")
    if len(data.get("pool54", [])) != 54:
        raise ValueError(f"Expected 54 entries in pool54.yaml: {path}")
    return data


def load_pool54_spec(config_dir: str | Path | None = None) -> dict[str, Any]:
    """Load the frozen baseline specification from ``configs/pool54.yaml``."""
    root = Path(config_dir) if config_dir is not None else CONFIGS
    path = resource_path(root / "pool54.yaml")
    return _load_pool54_yaml(path, path.stat().st_mtime_ns)


def get_pool54_configs(config_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Return the ordered list of 54 frozen baseline config records."""
    return [dict(c) for c in load_pool54_spec(config_dir)["pool54"]]


def resolve_config_spec(config_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Resolve a config_id, slug, or named candidate into ``{id, algorithm, params}``."""
    named = spec.get("named_candidates", {})
    if config_id in named:
        config_id = named[config_id]
    for entry in spec["pool54"]:
        if entry["id"] == config_id or entry["slug"] == config_id:
            return {
                "id": entry["id"],
                "slug": entry["slug"],
                "algorithm": entry["algorithm"],
                "params": dict(entry.get("params", {})),
            }
    legacy = spec.get("legacy_configs", {})
    if config_id in legacy:
        entry = legacy[config_id]
        return {
            "id": config_id,
            "slug": config_slug(config_id),
            "algorithm": entry["algorithm"],
            "params": dict(entry.get("params", {})),
        }
    raise KeyError(f"Unknown baseline config_id: {config_id}")


def _assets_root(assets_dir: str | Path | None = None) -> Path:
    if assets_dir is not None:
        return Path(assets_dir).expanduser().resolve()
    env = os.environ.get("POLICYKF_ASSETS", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    raise FileNotFoundError(
        "POLICYKF_ASSETS is not set and --assets-dir was not provided. "
        "Set POLICYKF_ASSETS to the directory containing generated data pools."
    )


def _track_model_from_npz(a) -> TrackModel:
    prefix = "" if "F" in a else "model_"
    return TrackModel(
        F=np.asarray(a[prefix + "F"], dtype=np.float64),
        H=np.asarray(a[prefix + "H"], dtype=np.float64),
        Q0=np.asarray(a[prefix + "Q0"], dtype=np.float64),
        R0=np.asarray(a[prefix + "R0"], dtype=np.float64),
        P0=np.asarray(a[prefix + "P0"], dtype=np.float64),
        x0=np.asarray(a[prefix + "x0"], dtype=np.float64).reshape(4),
        T=1.0,
        nx=4,
        nz=2,
    )


def _load_native_dir(
    bench: str, split: str, limit: int | None, assets_dir: str | Path | None = None
) -> dict[str, Any]:
    """Load B1-B8 native pool directly from generated files verified against repo seed digests."""
    from policykf_bench.datagen.native_recipe import load_recipe, split_asset

    assets = _assets_root(assets_dir)
    recipe = load_recipe(bench)
    folder = check_forbidden(assets / split_asset(recipe, split))
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Missing native {split} pool directory {folder}. "
            f"Generate it with: python -m policykf_bench datagen --bench {bench} --split {split} --out {folder}"
        )

    seeds_dir = Path(__file__).resolve().parents[1] / "datagen" / "seeds" / bench
    sha_candidates = (
        [seeds_dir / "sha256-confirm.txt", seeds_dir / "sha256-confirm-python.txt"]
        if split == "confirm"
        else [seeds_dir / "sha256-dev.txt", seeds_dir / "sha256-dev-python.txt"]
    )
    records: list[tuple[Path, tuple[str, ...]]] = []
    sha_map: dict[str, list[str]] = {}
    ordered_rels: list[str] = []
    for cand in sha_candidates:
        if cand.is_file():
            for line in filter(None, cand.read_text(encoding="utf-8").splitlines()):
                digest, rel = line.split("  ", 1)
                if rel not in sha_map:
                    ordered_rels.append(rel)
                sha_map.setdefault(rel, []).append(digest)
    if ordered_rels:
        for rel in ordered_rels:
            records.append((folder / rel, tuple(sha_map[rel])))
    else:
        for p in sorted(folder.glob("*.npz")):
            records.append((p, ()))

    pool_n = len(records)
    stop = pool_n if limit is None else min(int(limit), pool_n)
    rows = []
    for path, digests in records[:stop]:
        actual = verify_file(path, digests) if digests else check_forbidden(path)
        with np.load(actual, allow_pickle=False) as a:
            row = {k: a[k] for k in ("F", "H", "Q0", "R0", "P0", "x0", "x0_hat", "z")}
            if "x_true" in a:
                row["x_true"] = a["x_true"]
            else:
                row["truth"] = a["truth"]
            rows.append(row)

    model = _track_model_from_npz(rows[0])
    if "x_true" in rows[0]:
        z = np.concatenate([r["z"] for r in rows], axis=0).astype(np.float64, copy=False)
        x0 = np.concatenate([r["x0_hat"] for r in rows], axis=0).astype(np.float64, copy=False)
        truth = np.concatenate([r["x_true"] for r in rows], axis=0).astype(np.float64, copy=False)
    else:
        z = np.stack([r["z"].T for r in rows], axis=0).astype(np.float64, copy=False)
        x0 = np.stack([r["x0_hat"].reshape(4) for r in rows], axis=0).astype(np.float64, copy=False)
        truth = np.stack([r["truth"][:, 1:].T for r in rows], axis=0).astype(np.float64, copy=False)
    return {
        "model": model,
        "z": np.ascontiguousarray(z),
        "x0": np.ascontiguousarray(x0),
        "truth": np.ascontiguousarray(truth),
        "P0_filter": None,
        "pool_n": pool_n,
    }


def _fallback_npz_path(cell: str, assets_dir: str | Path | None = None) -> Path:
    assets = _assets_root(assets_dir)
    if cell.startswith("prior-"):
        fam = cell.removeprefix("prior-")
        return check_forbidden(assets / f"pool-prior-{fam}.npz")
    if cell.startswith("temporal-"):
        cond = cell.removeprefix("temporal-")
        return check_forbidden(assets / f"pool-temporal-dev-{cond}.npz")
    if cell.startswith("OOFA-"):
        cond = cell.removeprefix("OOFA-")
        return check_forbidden(assets / f"pool-oofa-dev-{cond}.npz")
    raise KeyError(f"Unsupported pool cell without manifest: {cell}")


@lru_cache(maxsize=2)
def _load_pool_data(
    cell: str,
    split: str,
    limit: int | None,
    assets_dir: str | None = None,
    config_dir: str | None = None,
) -> dict[str, Any]:
    """Load pool arrays for one cell with SHA-256 verification and worker-local caching."""
    if split == "confirm":
        if cell not in BENCHES:
            raise ValueError(f"--split confirm is only supported for B1-B8, got {cell}")
        return _load_native_dir(cell, "confirm", limit, assets_dir=assets_dir)

    if assets_dir is None:
        try:
            pool = get_pool(cell, config_dir=config_dir)
            pool_n = int(pool["n"])
            stop = pool_n if limit is None else min(int(limit), pool_n)
            batch = load_batch(pool, 0, stop)
            return {
                "model": batch["model"],
                "z": np.ascontiguousarray(batch["z"], dtype=np.float64),
                "x0": np.ascontiguousarray(batch["x0"], dtype=np.float64),
                "truth": np.ascontiguousarray(batch["truth"], dtype=np.float64),
                "P0_filter": (
                    np.ascontiguousarray(batch["P0_filter"], dtype=np.float64)
                    if "P0_filter" in batch
                    else None
                ),
                "pool_n": pool_n,
            }
        except MissingManifestError:
            pass

    if cell in BENCHES:
        return _load_native_dir(cell, "dev", limit, assets_dir=assets_dir)

    path = _fallback_npz_path(cell, assets_dir=assets_dir)
    if not path.is_file():
        kind = (
            "prior"
            if cell.startswith("prior-")
            else ("temporal" if cell.startswith("temporal-") else "oofa")
        )
        raise FileNotFoundError(
            f"Missing pool file {path}. Generate it with: "
            f"python -m policykf_bench pools --kind {kind} --out {path.parent}"
        )
    with np.load(path, allow_pickle=False) as a:
        pool_n = int(a["z"].shape[0])
        stop = pool_n if limit is None else min(int(limit), pool_n)
        model = _track_model_from_npz(a)
        z = np.ascontiguousarray(a["z"][:stop], dtype=np.float64)
        x0 = np.ascontiguousarray(a["x0_hat"][:stop], dtype=np.float64)
        truth = np.ascontiguousarray(a["x_true"][:stop], dtype=np.float64)
        p0f = (
            np.ascontiguousarray(a["P0_filter"][:stop], dtype=np.float64)
            if "P0_filter" in a
            else None
        )
    return {
        "model": model,
        "z": z,
        "x0": x0,
        "truth": truth,
        "P0_filter": p0f,
        "pool_n": pool_n,
    }


def _run_python_filter(
    algorithm: str,
    params: dict[str, Any],
    data: dict[str, Any],
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one pure-Python baseline filter across trajectories in memory-bounded chunks."""
    runner = BASELINES[algorithm]
    model = data["model"]
    z = data["z"]
    x0 = data["x0"]
    truth = data["truth"]
    p0f = data["P0_filter"]
    n, T = z.shape[0], z.shape[1]
    step = min(chunk_size, 250) if T >= 2000 else max(1, chunk_size)

    err2_parts: list[np.ndarray] = []
    fin_parts: list[np.ndarray] = []
    for start in range(0, n, step):
        stop = min(start + step, n)
        p0_arg = p0f[start:stop] if p0f is not None else None
        with np.errstate(all="ignore"):
            if p0_arg is not None:
                res = runner(model, z[start:stop], x0[start:stop], P0=p0_arg, **params)
            else:
                res = runner(model, z[start:stop], x0[start:stop], **params)
        fin = (
            np.isfinite(res.x).all((1, 2))
            & np.isfinite(res.P).all((1, 2, 3))
            & np.isreal(res.x).all((1, 2))
            & np.isreal(res.P).all((1, 2, 3))
        )
        raw_err2 = np.square(np.real(res.x)[..., :2] - truth[start:stop, :, :2]).sum(-1)
        err2_parts.append(fixed_errors(raw_err2, fin))
        fin_parts.append(np.asarray(fin, dtype=bool))
    return np.concatenate(err2_parts, axis=0), np.concatenate(fin_parts, axis=0)


def _run_bayes_ref_filter(
    home: str,
    bayes_cfg: dict[str, Any],
    data: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Run a Bayesian reference filter (GPB1, R-gen, R-prior) per trajectory."""
    try:
        from policykf_bench.baselines.bayes_ref import api, skew
        from policykf_bench.baselines.bayes_ref.inputs import FilterInput
    except ImportError as exc:
        raise RuntimeError(
            "Bayesian reference baselines (GPB1/R-gen/R-prior) require optional dependency "
            "`numba`. Install with `pip install -e '.[bench]'` or pass `--no-bayes`."
        ) from exc

    model = data["model"]
    z = data["z"]
    x0 = data["x0"]
    truth = data["truth"]
    p0f = data["P0_filter"]
    n, T = z.shape[0], z.shape[1]

    cfg = dict(bayes_cfg)
    if cfg.get("kind") == "gpb_rgen" and home == "YH07" and "skew_gmm" not in cfg:
        cfg["skew_gmm"] = skew.yh07_gmm(int(cfg.get("G", 8)))

    err2 = np.empty((n, T), dtype=np.float64)
    fin = np.empty(n, dtype=bool)
    for i in range(n):
        p0_i = p0f[i] if p0f is not None else model.P0
        inp = FilterInput(
            F=model.F,
            H=model.H,
            Q0=model.Q0,
            R0=model.R0,
            P0=p0_i,
            x0_hat=x0[i],
            z=z[i],
            source=f"in-memory#{i}",
        )
        with np.errstate(all="ignore"):
            x_est, P_est, _ = api.run(home, inp, cfg)
        ok = bool(np.isfinite(x_est).all() and np.isfinite(P_est).all())
        fin[i] = ok
        if ok:
            err2[i] = np.square(x_est[:, :2] - truth[i, :, :2]).sum(-1)
        else:
            err2[i] = np.inf
    return err2, fin


def _candidate_scope_for_key(
    key: str,
    domain: str,
    spec: dict[str, Any],
    baselines_reg: dict[str, Any] | None,
) -> list[str]:
    if baselines_reg and key in baselines_reg:
        scope = baselines_reg[key].get("candidate_scope")
        if isinstance(scope, list) and scope:
            return list(scope)
    if domain == "temporal":
        return list(spec["temporal_vb_candidates"])
    if domain == "oofa":
        return list(spec["oofa_vb_default_candidates"])
    raise ValueError(f"No candidate_scope available for {key}")


def _baseline_artifact_paths(out_dir: Path, key: str) -> tuple[Path, Path]:
    npz_path = check_forbidden(out_dir / f"{key}.npz")
    meta_path = check_forbidden(out_dir / f"{key}.json")
    return npz_path, meta_path


def completed_baseline(job: dict[str, Any], *, force: bool = False) -> dict[str, Any] | None:
    """Return verified completion metadata if artifact matches identity and SHA-256, else None."""
    if force:
        return None
    npz_path = check_forbidden(job["path"])
    sidecar = npz_path.with_suffix(".json")
    if not sidecar.is_file():
        return None
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    if record.get("status") != "completed" or not npz_path.is_file():
        raise ValueError(f"Baseline artifact incomplete: {npz_path} (re-run with --force)")
    if file_sha256(npz_path) != record.get("sha256"):
        raise ValueError(f"Baseline artifact corrupted (SHA-256 mismatch): {npz_path}")
    if record.get("identity") != job["identity"]:
        raise ValueError(
            f"Baseline artifact identity changed for {job['key']} at {npz_path}; "
            "use a different --out directory or pass --force to overwrite."
        )
    return dict(record, reused=True)


def _execute_job(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one baseline job (one output key) and write .npz + .json atomically."""
    for env_key in _THREAD_ENV_KEYS:
        os.environ[env_key] = "1"

    prev = completed_baseline(job, force=job.get("force", False))
    if prev is not None:
        return prev

    begin = time.monotonic()
    data = _load_pool_data(
        job["cell"],
        job["split"],
        job["limit"],
        assets_dir=job.get("assets_dir"),
        config_dir=job.get("config_dir"),
    )
    chunk_size = int(job.get("chunk_size", 256))
    kind = job["kind"]
    extra: dict[str, Any] = {}

    if kind == "python":
        err2, fin = _run_python_filter(job["algorithm"], job["params"], data, chunk_size=chunk_size)
    elif kind == "bayes_ref":
        err2, fin = _run_bayes_ref_filter(job["bayes_home"], job["bayes_cfg"], data)
    elif kind == "best_vb":
        best_name: str | None = None
        best_armse = float("inf")
        best_err2: np.ndarray | None = None
        best_fin: np.ndarray | None = None
        cand_summary: dict[str, dict[str, Any]] = {}
        for cand in job["candidates"]:
            e2_c, fin_c = _run_python_filter(
                cand["algorithm"], cand["params"], data, chunk_size=chunk_size
            )
            pm_c = position_metrics(e2_c, fin_c)
            armse_c = float(pm_c["armse_m"])
            cand_summary[cand["name"]] = {
                "config_id": cand["config_id"],
                "algorithm": cand["algorithm"],
                "armse_m": armse_c if np.isfinite(armse_c) else None,
                "n_divergent": int(pm_c["n_divergent"]),
                "n_nonfinite": int(pm_c["n_nonfinite"]),
            }
            if best_err2 is None or (np.isfinite(armse_c) and armse_c < best_armse):
                best_name = cand["name"]
                best_armse = armse_c
                best_err2 = e2_c
                best_fin = fin_c
        assert best_err2 is not None and best_fin is not None
        err2, fin = best_err2, best_fin
        extra["underlying_method"] = best_name
        extra["candidates"] = cand_summary
    else:
        raise ValueError(f"Unknown baseline job kind: {kind}")

    pm = position_metrics(err2, fin)
    npz_path = write_shard(job["path"], {"err2_pos": err2, "finite": fin}, compress=True)
    digest = file_sha256(npz_path)
    metrics_json = {
        "armse_m": float(pm["armse_m"]) if np.isfinite(pm["armse_m"]) else None,
        "mse_m2": float(pm["mse_m2"]) if np.isfinite(pm["mse_m2"]) else None,
        "rmse_median_m": float(pm["rmse_median_m"]) if np.isfinite(pm["rmse_median_m"]) else None,
        "rmse_p95_m": float(pm["rmse_p95_m"]) if np.isfinite(pm["rmse_p95_m"]) else None,
        "n_nonfinite": int(pm["n_nonfinite"]),
        "n_divergent": int(pm["n_divergent"]),
    }
    record = {
        "status": "completed",
        "key": job["key"],
        "cell": job["cell"],
        "method": job["method"],
        "kind": job["pool_kind"],
        "config_id": job.get("config_id"),
        "profile": job["profile"],
        "split": job["split"],
        "n": int(err2.shape[0]),
        "T": int(err2.shape[1]),
        "pool_n": int(data["pool_n"]),
        "storage": "local_npz",
        "error_key": "err2_pos",
        "finite_key": "finite",
        "path": str(npz_path),
        "sha256": digest,
        "identity": job["identity"],
        "metrics": metrics_json,
        "seconds": time.monotonic() - begin,
        "pid": os.getpid(),
        "utc8": stamp(),
        **extra,
    }
    write_json(npz_path.with_suffix(".json"), record)
    return dict(record, reused=False)


def _make_python_job(
    *,
    key: str,
    cell: str,
    pool_kind: str,
    method: str,
    cfg: dict[str, Any],
    out_dir: Path,
    profile: str,
    split: str,
    limit: int | None,
    chunk_size: int,
    assets_dir: str | None,
    config_dir: str | None,
    force: bool,
) -> dict[str, Any]:
    npz_path, _ = _baseline_artifact_paths(out_dir, key)
    identity = {
        "key": key,
        "cell": cell,
        "split": split,
        "method": method,
        "kind": "python",
        "limit": limit,
        "config_id": cfg["id"],
        "algorithm": cfg["algorithm"],
        "params": cfg["params"],
    }
    return {
        "key": key,
        "cell": cell,
        "pool_kind": pool_kind,
        "method": method,
        "kind": "python",
        "config_id": cfg["id"],
        "algorithm": cfg["algorithm"],
        "params": cfg["params"],
        "profile": profile,
        "split": split,
        "limit": limit,
        "chunk_size": chunk_size,
        "assets_dir": assets_dir,
        "config_dir": config_dir,
        "force": force,
        "path": str(npz_path),
        "identity": identity,
    }


def _make_bayes_job(
    *,
    key: str,
    cell: str,
    pool_kind: str,
    method: str,
    bayes_home: str,
    bayes_cfg: dict[str, Any],
    out_dir: Path,
    profile: str,
    split: str,
    limit: int | None,
    assets_dir: str | None,
    config_dir: str | None,
    force: bool,
) -> dict[str, Any]:
    npz_path, _ = _baseline_artifact_paths(out_dir, key)
    identity = {
        "key": key,
        "cell": cell,
        "split": split,
        "method": method,
        "kind": "bayes_ref",
        "limit": limit,
        "bayes_home": bayes_home,
        "bayes_cfg": bayes_cfg,
    }
    return {
        "key": key,
        "cell": cell,
        "pool_kind": pool_kind,
        "method": method,
        "kind": "bayes_ref",
        "config_id": method,
        "bayes_home": bayes_home,
        "bayes_cfg": bayes_cfg,
        "profile": profile,
        "split": split,
        "limit": limit,
        "assets_dir": assets_dir,
        "config_dir": config_dir,
        "force": force,
        "path": str(npz_path),
        "identity": identity,
    }


def _make_best_vb_job(
    *,
    key: str,
    cell: str,
    pool_kind: str,
    candidate_names: list[str],
    spec: dict[str, Any],
    out_dir: Path,
    profile: str,
    split: str,
    limit: int | None,
    chunk_size: int,
    assets_dir: str | None,
    config_dir: str | None,
    force: bool,
) -> dict[str, Any]:
    npz_path, _ = _baseline_artifact_paths(out_dir, key)
    candidates = []
    for cname in candidate_names:
        resolved = resolve_config_spec(cname, spec)
        candidates.append(
            {
                "name": cname,
                "config_id": resolved["id"],
                "algorithm": resolved["algorithm"],
                "params": resolved["params"],
            }
        )
    identity = {
        "key": key,
        "cell": cell,
        "split": split,
        "method": "best_VB",
        "kind": "best_vb",
        "limit": limit,
        "candidates": candidates,
    }
    return {
        "key": key,
        "cell": cell,
        "pool_kind": pool_kind,
        "method": "best_VB",
        "kind": "best_vb",
        "config_id": "best_VB",
        "candidates": candidates,
        "profile": profile,
        "split": split,
        "limit": limit,
        "chunk_size": chunk_size,
        "assets_dir": assets_dir,
        "config_dir": config_dir,
        "force": force,
        "path": str(npz_path),
        "identity": identity,
    }


def _job_for_registry_key(
    key: str,
    *,
    spec: dict[str, Any],
    baselines_reg: dict[str, Any],
    out_dir: Path,
    profile: str,
    split: str,
    limit: int | None,
    chunk_size: int,
    include_bayes: bool,
    vb_tuned_variant: str,
    assets_dir: str | None,
    config_dir: str | None,
    force: bool,
) -> dict[str, Any] | None:
    """Build a single baseline job for an explicit registry key (e.g. from --exp)."""
    parts = key.split("/")
    if parts[0] == "prior54" and len(parts) == 3:
        fam, slug = parts[1], parts[2]
        cfg = resolve_config_spec(slug, spec)
        return _make_python_job(
            key=key,
            cell=f"prior-{fam}",
            pool_kind="prior",
            method=slug,
            cfg=cfg,
            out_dir=out_dir,
            profile=profile,
            split="dev",
            limit=limit,
            chunk_size=chunk_size,
            assets_dir=assets_dir,
            config_dir=config_dir,
            force=force,
        )

    if len(parts) != 2:
        raise ValueError(f"Unsupported baseline key format: {key}")
    cell, method = parts

    if cell in BENCHES:
        bh = spec["bench_homes"][cell]
        if method == "KF":
            cfg = resolve_config_spec("KF-nominal:default", spec)
            return _make_python_job(
                key=key,
                cell=cell,
                pool_kind="native",
                method="KF",
                cfg=cfg,
                out_dir=out_dir,
                profile=profile,
                split=split,
                limit=limit,
                chunk_size=chunk_size,
                assets_dir=assets_dir,
                config_dir=config_dir,
                force=force,
            )
        if method == "VB_default":
            cfg = resolve_config_spec(bh["VB_default"], spec)
            return _make_python_job(
                key=key,
                cell=cell,
                pool_kind="native",
                method="VB_default",
                cfg=cfg,
                out_dir=out_dir,
                profile=profile,
                split=split,
                limit=limit,
                chunk_size=chunk_size,
                assets_dir=assets_dir,
                config_dir=config_dir,
                force=force,
            )
        if method == "VB_tuned":
            cid = bh["VB_tuned_legacy"] if vb_tuned_variant == "legacy" else bh["VB_tuned"]
            cfg = resolve_config_spec(cid, spec)
            return _make_python_job(
                key=key,
                cell=cell,
                pool_kind="native",
                method="VB_tuned",
                cfg=cfg,
                out_dir=out_dir,
                profile=profile,
                split=split,
                limit=limit,
                chunk_size=chunk_size,
                assets_dir=assets_dir,
                config_dir=config_dir,
                force=force,
            )
        if method == "GPB1":
            if not include_bayes:
                return None
            return _make_bayes_job(
                key=key,
                cell=cell,
                pool_kind="native",
                method="GPB1",
                bayes_home="GENERIC",
                bayes_cfg=dict(spec["gpb1"]),
                out_dir=out_dir,
                profile=profile,
                split=split,
                limit=limit,
                assets_dir=assets_dir,
                config_dir=config_dir,
                force=force,
            )
        if method == "R-gen":
            if not include_bayes:
                return None
            return _make_bayes_job(
                key=key,
                cell=cell,
                pool_kind="native",
                method="R-gen",
                bayes_home=bh["home"],
                bayes_cfg=dict(bh["R_gen"]),
                out_dir=out_dir,
                profile=profile,
                split=split,
                limit=limit,
                assets_dir=assets_dir,
                config_dir=config_dir,
                force=force,
            )
        if method == "R-prior":
            if not include_bayes or bh.get("R_prior") is None:
                return None
            return _make_bayes_job(
                key=key,
                cell=cell,
                pool_kind="native",
                method="R-prior",
                bayes_home=bh["home"],
                bayes_cfg=dict(bh["R_prior"]),
                out_dir=out_dir,
                profile=profile,
                split=split,
                limit=limit,
                assets_dir=assets_dir,
                config_dir=config_dir,
                force=force,
            )
        raise ValueError(f"Unsupported bench baseline method: {key}")

    if cell.startswith("temporal-") or cell.startswith("OOFA-"):
        domain = "temporal" if cell.startswith("temporal-") else "oofa"
        pool_kind = "temporal_dev" if domain == "temporal" else "oof_a"
        if method == "KF":
            cfg = resolve_config_spec("KF-nominal:default", spec)
            return _make_python_job(
                key=key,
                cell=cell,
                pool_kind=pool_kind,
                method="KF",
                cfg=cfg,
                out_dir=out_dir,
                profile=profile,
                split="dev",
                limit=limit,
                chunk_size=chunk_size,
                assets_dir=assets_dir,
                config_dir=config_dir,
                force=force,
            )
        if method == "best_VB":
            scope = _candidate_scope_for_key(key, domain, spec, baselines_reg)
            return _make_best_vb_job(
                key=key,
                cell=cell,
                pool_kind=pool_kind,
                candidate_names=scope,
                spec=spec,
                out_dir=out_dir,
                profile=profile,
                split="dev",
                limit=limit,
                chunk_size=chunk_size,
                assets_dir=assets_dir,
                config_dir=config_dir,
                force=force,
            )
        if method == "GPB1":
            if not include_bayes:
                return None
            return _make_bayes_job(
                key=key,
                cell=cell,
                pool_kind=pool_kind,
                method="GPB1",
                bayes_home="GENERIC",
                bayes_cfg=dict(spec["gpb1"]),
                out_dir=out_dir,
                profile=profile,
                split="dev",
                limit=limit,
                assets_dir=assets_dir,
                config_dir=config_dir,
                force=force,
            )
    raise ValueError(f"Unsupported baseline key: {key}")


def plan_baselines(
    *,
    suites: tuple[str, ...] = (),
    exp_path: str | Path | None = None,
    profile: str = "paper-core",
    out_dir: str | Path | None = None,
    split: str = "dev",
    cells: tuple[str, ...] | None = None,
    configs: tuple[str, ...] | None = None,
    limit: int | None = None,
    chunk_size: int = 256,
    include_expensive_bayes: bool = False,
    include_bayes: bool = True,
    vb_tuned_variant: str = "new",
    assets_dir: str | Path | None = None,
    config_dir: str | Path | None = None,
    force: bool = False,
) -> tuple[list[dict[str, Any]], Path]:
    """Expand suites (or an experiment YAML) into an ordered, deduplicated list of baseline jobs."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile} (expected one of {sorted(PROFILES)})")
    if split not in ("dev", "confirm"):
        raise ValueError(f"Unknown split: {split} (expected 'dev' or 'confirm')")
    if vb_tuned_variant not in ("new", "legacy"):
        raise ValueError(f"Unknown vb_tuned_variant: {vb_tuned_variant}")

    prof = PROFILES[profile]
    eff_limit = prof["limit"] if limit is None else int(limit)
    eff_expensive = bool(include_expensive_bayes or prof["include_expensive_bayes"])
    out_root = check_forbidden(
        Path(out_dir).expanduser().resolve() if out_dir is not None else default_baselines_dir()
    )
    assets_str = str(Path(assets_dir).expanduser().resolve()) if assets_dir is not None else None
    cfg_str = str(Path(config_dir).expanduser().resolve()) if config_dir is not None else None

    spec = load_pool54_spec(config_dir)
    baselines_reg = load_registry("baselines", config_dir=config_dir)["baselines"]

    cell_filter = set(cells) if cells else None
    cfg_filter = set(configs) if configs else None
    if cfg_filter:
        # Accept either config_id, slug, or method name (e.g. KF, VB_tuned)
        expanded_cfg = set(cfg_filter)
        for item in list(cfg_filter):
            expanded_cfg.add(config_slug(item))
        cfg_filter = expanded_cfg

    jobs: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def add(job: dict[str, Any] | None) -> None:
        if job is None or job["key"] in seen_keys:
            return
        if cell_filter is not None and job["cell"] not in cell_filter:
            return
        if cfg_filter is not None:
            tokens = {job["method"], job["key"]}
            if job.get("config_id"):
                tokens.add(job["config_id"])
                tokens.add(config_slug(job["config_id"]))
            if not (tokens & cfg_filter):
                return
        seen_keys.add(job["key"])
        jobs.append(job)

    if exp_path is not None:
        exp = load_experiment(exp_path)
        for cell_keys in exp.get("compare", {}).get("baselines", {}).values():
            for key in cell_keys:
                add(
                    _job_for_registry_key(
                        key,
                        spec=spec,
                        baselines_reg=baselines_reg,
                        out_dir=out_root,
                        profile=profile,
                        split=split,
                        limit=eff_limit,
                        chunk_size=chunk_size,
                        include_bayes=include_bayes,
                        vb_tuned_variant=vb_tuned_variant,
                        assets_dir=assets_str,
                        config_dir=cfg_str,
                        force=force,
                    )
                )

    expanded_suites: list[str] = []
    for s in suites:
        if s == "all":
            expanded_suites.extend(["bench", "prior54", "temporal", "oofa"])
            if prof["include_bench54"]:
                expanded_suites.append("bench54")
        else:
            expanded_suites.append(s)

    for suite in dict.fromkeys(expanded_suites):
        if suite == "bench":
            methods = ["KF", "VB_default", "VB_tuned"]
            if include_bayes:
                methods.append("GPB1")
                if eff_expensive:
                    methods.extend(["R-gen", "R-prior"])
            for bench in BENCHES:
                for meth in methods:
                    add(
                        _job_for_registry_key(
                            f"{bench}/{meth}",
                            spec=spec,
                            baselines_reg=baselines_reg,
                            out_dir=out_root,
                            profile=profile,
                            split=split,
                            limit=eff_limit,
                            chunk_size=chunk_size,
                            include_bayes=include_bayes,
                            vb_tuned_variant=vb_tuned_variant,
                            assets_dir=assets_str,
                            config_dir=cfg_str,
                            force=force,
                        )
                    )
        elif suite == "bench54":
            for bench in BENCHES:
                for entry in spec["pool54"]:
                    slug = entry["slug"]
                    add(
                        _make_python_job(
                            key=f"{bench}/pool54/{slug}",
                            cell=bench,
                            pool_kind="native",
                            method=slug,
                            cfg=resolve_config_spec(entry["id"], spec),
                            out_dir=out_root,
                            profile=profile,
                            split=split,
                            limit=eff_limit,
                            chunk_size=chunk_size,
                            assets_dir=assets_str,
                            config_dir=cfg_str,
                            force=force,
                        )
                    )
        elif suite == "prior54":
            for fam in PRIOR_FAMILIES:
                for entry in spec["pool54"]:
                    slug = entry["slug"]
                    add(
                        _make_python_job(
                            key=f"prior54/{fam}/{slug}",
                            cell=f"prior-{fam}",
                            pool_kind="prior",
                            method=slug,
                            cfg=resolve_config_spec(entry["id"], spec),
                            out_dir=out_root,
                            profile=profile,
                            split="dev",
                            limit=eff_limit,
                            chunk_size=chunk_size,
                            assets_dir=assets_str,
                            config_dir=cfg_str,
                            force=force,
                        )
                    )
        elif suite in ("temporal", "oofa"):
            prefix = "temporal-" if suite == "temporal" else "OOFA-"
            cells_in_reg = sorted({k.split("/")[0] for k in baselines_reg if k.startswith(prefix)})
            methods = ["KF", "best_VB"] + (["GPB1"] if include_bayes else [])
            for cell in cells_in_reg:
                for meth in methods:
                    add(
                        _job_for_registry_key(
                            f"{cell}/{meth}",
                            spec=spec,
                            baselines_reg=baselines_reg,
                            out_dir=out_root,
                            profile=profile,
                            split="dev",
                            limit=eff_limit,
                            chunk_size=chunk_size,
                            include_bayes=include_bayes,
                            vb_tuned_variant=vb_tuned_variant,
                            assets_dir=assets_str,
                            config_dir=cfg_str,
                            force=force,
                        )
                    )
        else:
            raise ValueError(f"Unknown baseline suite: {suite}")

    return jobs, out_root


def run_baselines(
    jobs: list[dict[str, Any]],
    out_dir: Path,
    *,
    workers: int = 1,
    force: bool = False,
    quiet: bool = False,
) -> list[dict[str, Any]]:
    """Run planned baseline jobs with atomic writes, spawn multiprocessing, and resume."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    for env_key in _THREAD_ENV_KEYS:
        os.environ[env_key] = "1"

    out_dir = check_forbidden(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    previous = [completed_baseline(j, force=force) for j in jobs]
    reused = [r for r in previous if r is not None]
    pending = [
        dict(j, force=True) if force else j
        for j, r in zip(jobs, previous, strict=True)
        if r is None
    ]

    begin = time.monotonic()
    computed: list[dict[str, Any]] = []

    if pending:
        eff_workers = min(workers, len(pending))
        if eff_workers == 1:
            for idx, job in enumerate(pending, start=1):
                res = _execute_job(job)
                computed.append(res)
                if not quiet and (idx <= 2 or idx % 20 == 0 or idx == len(pending)):
                    _emit_progress(idx, len(pending), len(reused), eff_workers, begin)
        else:
            with ProcessPoolExecutor(
                max_workers=eff_workers, mp_context=get_context("spawn")
            ) as executor:
                futures = {executor.submit(_execute_job, j): j for j in pending}
                for idx, future in enumerate(as_completed(futures), start=1):
                    computed.append(future.result())
                    if not quiet and (idx <= 2 or idx % 20 == 0 or idx == len(pending)):
                        _emit_progress(idx, len(pending), len(reused), eff_workers, begin)
    else:
        eff_workers = 0

    all_records = sorted(reused + computed, key=lambda r: r["key"])
    elapsed = time.monotonic() - begin
    summary = {
        "status": "completed",
        "total": len(all_records),
        "computed": len(computed),
        "reused": len(reused),
        "workers": eff_workers,
        "pids": sorted({int(r["pid"]) for r in computed}) if computed else [],
        "elapsed_s": elapsed,
        "utc8": stamp(),
    }
    write_json(out_dir / "events/baselines.json", summary)
    return all_records


def _emit_progress(done: int, total: int, reused: int, workers: int, begin: float) -> None:
    elapsed = max(time.monotonic() - begin, 1e-9)
    payload = {
        "status": "running",
        "done": done,
        "total": total,
        "reused": reused,
        "workers": workers,
        "elapsed_s": round(elapsed, 2),
        "items_per_s": round(done / elapsed, 3),
        "eta_s": round(elapsed * (total - done) / done, 2),
    }
    print(json.dumps(payload), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m policykf_bench baselines",
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--suite",
        nargs="+",
        choices=SUITES,
        default=[],
        help="Baseline suites to compute (bench, bench54, prior54, temporal, oofa, all)",
    )
    parser.add_argument(
        "--exp",
        type=Path,
        help="Experiment YAML; compute all compare.baselines keys referenced by the experiment",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        default="paper-core",
        help="Preset scale: quick (n=64), paper-core (default, full without R-gen/R-prior), paper-full",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output baselines directory (default: $POLICYKF_BASELINES_DIR, $POLICYKF_DATA/baselines, or outputs/baselines)",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        help="Optional override for pool data directory (default: $POLICYKF_ASSETS)",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "confirm"),
        default="dev",
        help="Native B1-B8 pool split for bench/bench54 suites (default: dev)",
    )
    parser.add_argument(
        "--cells",
        nargs="+",
        help="Optional pool cell filter (e.g. B1 B2 or prior-F1 prior-F2)",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        help="Optional method/config filter (e.g. KF VB_tuned AORKF@YH16:default)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Override trajectory count per pool (default: 64 for quick, full pool otherwise)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        help="Trajectories per batched NumPy call (default: 256)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, max(1, (os.cpu_count() or 2) - 1)),
        help="Worker process count for parallel spawn execution",
    )
    parser.add_argument(
        "--include-expensive-bayes",
        action="store_true",
        help="Include expensive R-gen and R-prior Bayesian references even outside paper-full",
    )
    parser.add_argument(
        "--no-bayes",
        action="store_true",
        help="Skip Numba Bayesian reference baselines (GPB1/R-gen/R-prior)",
    )
    parser.add_argument(
        "--vb-tuned-variant",
        choices=("new", "legacy"),
        default="new",
        help="Config variant for B1-B8 VB_tuned: 'new' (paper main table, default) or 'legacy' (historical dev .npy)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if verified artifacts already exist",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned baseline jobs without running filters or creating directories",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress periodic progress JSON lines",
    )
    args = parser.parse_args(argv)

    if not args.suite and args.exp is None:
        parser.error("specify --suite (e.g. bench prior54) and/or --exp PATH")

    jobs, out_root = plan_baselines(
        suites=tuple(args.suite),
        exp_path=args.exp,
        profile=args.profile,
        out_dir=args.out,
        split=args.split,
        cells=tuple(args.cells) if args.cells else None,
        configs=tuple(args.configs) if args.configs else None,
        limit=args.limit,
        chunk_size=args.chunk_size,
        include_expensive_bayes=args.include_expensive_bayes,
        include_bayes=not args.no_bayes,
        vb_tuned_variant=args.vb_tuned_variant,
        assets_dir=args.assets_dir,
        force=args.force,
    )

    if args.dry_run:
        reused = 0
        for j in jobs:
            try:
                if completed_baseline(j, force=args.force) is not None:
                    reused += 1
            except ValueError:
                pass
        print(
            json.dumps(
                {
                    "profile": args.profile,
                    "profile_description": PROFILES[args.profile]["description"],
                    "suites": list(args.suite),
                    "exp": str(args.exp) if args.exp else None,
                    "split": args.split,
                    "output": str(out_root),
                    "total_jobs": len(jobs),
                    "already_completed": reused,
                    "pending": len(jobs) - reused,
                    "keys": [j["key"] for j in jobs],
                    "writes": False,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    records = run_baselines(
        jobs, out_root, workers=args.workers, force=args.force, quiet=args.quiet
    )
    n_reused = sum(1 for r in records if r.get("reused"))
    print(
        json.dumps(
            {
                "status": "completed",
                "output": str(out_root),
                "total": len(records),
                "computed": len(records) - n_reused,
                "reused": n_reused,
            },
            ensure_ascii=False,
        ),
        file=sys.stderr if args.quiet else sys.stdout,
    )
    return 0


__all__ = [
    "BENCHES",
    "PRIOR_FAMILIES",
    "PROFILES",
    "SUITES",
    "completed_baseline",
    "config_slug",
    "get_pool54_configs",
    "load_pool54_spec",
    "main",
    "plan_baselines",
    "resolve_config_spec",
    "run_baselines",
]
