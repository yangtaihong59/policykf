"""Evaluate frozen CT7 parameters once, then audit and summarize four paired runs."""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from policykf.core.checkpoint import load_payload, sha256_file
from policykf_bench.metrics import fixed_errors, nees
from policykf_bench.radar import BASELINES, FAMILIES, STEPS, N, metrics
from policykf_bench.stats import seed_summary
from policykf_bench.tune.radar import FAMS, MODEL, SEED, atomic, score

TIERS = ("default", "joint", "family")
ORACLES = {"T*": "median_m", "T_armse": "armse_m"}
SEEDS = ("s1", "s2", "s3", "s4")
METRICS = (
    "median_m",
    "mean_m",
    "divergent",
    "median_norm",
    "mean_norm",
    "armse_m",
    "over100",
    "nonfinite",
    "nees",
    "invalid_nees",
)
PARAMS = ("q", "r", "gate", "gama", "N", "v1", "v2", "tao", "forgetting")


def read(p):
    return json.loads(p.read_text())


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def audit_tuning(directory, out):
    meta = read(directory / "manifest.json")
    check(
        meta["seed"] == SEED
        and meta["families"] == list(FAMS)
        and meta["n"] == 64
        and meta["steps"] == STEPS,
        "tuning population",
    )
    check(meta["sha256"] == sha256_file(directory / "tuning.npz"), "tuning sha")
    frozen = read(directory / "frozen.json")
    best, curves = [], []
    for method in BASELINES:
        for family in ("joint", *FAMS):
            key = f"{method}-{family}"
            item = read(directory / f"{key}.json")
            chosen = item["chosen"]
            path = directory / f"{key}.npz"
            check(
                item["complete"]
                and item["sha256"] == sha256_file(path)
                and frozen[key] == chosen["params"],
                key,
            )
            ref = (
                meta["reference"] if family == "joint" else [meta["reference"][FAMS.index(family)]]
            )
            with np.load(path) as saved:
                for row in item["selection"]:
                    ep = saved["t" + str(row["trial"])]
                    check(ep.shape == (len(ref), 64, STEPS) and score(ep, ref) == row["value"], key)
            check(item["tpe"] + item["local"] <= 600 and len(item["selection"]) == 5, key)
            ids = dict(method=method, family=family)
            current, base = float("inf"), None
            for row in item["records"]:
                if row["phase"] != "screen":
                    current = min(current, float(row["value"]))
                    if row["trial"] == 0:
                        base = row["value"]
                curves.append(
                    dict(
                        **ids,
                        **{k: v for k, v in row.items() if k != "params"},
                        best_full=current,
                        **{k: row["params"].get(k) for k in PARAMS},
                    )
                )
            check(base is not None and chosen["lo"] <= 0 <= chosen["hi"], key)
            best.append(
                dict(
                    **ids,
                    seed=SEED,
                    sampler=item["sampler_seed"],
                    bootstrap=item["bootstrap_seed"],
                    tpe=item["tpe"],
                    local=item["local"],
                    default=base,
                    minimum=current,
                    selected=chosen["value"],
                    trial=chosen["trial"],
                    **{k: chosen["params"].get(k) for k in PARAMS},
                )
            )
    table(out / "parameters.csv", best)
    table(out / "trials.csv", curves)
    return frozen


def source(k, suffix):
    src = k / ("eval" + suffix)
    info = read(src / "manifest.json")
    ckpt = k / ("train" + suffix) / "epoch_200.pt"
    payload = load_payload(ckpt)
    check(
        info["updates"] == payload["updates"] == 6400
        and info["checkpoint_sha256"] == sha256_file(ckpt),
        ckpt,
    )
    check(
        (info["n"], info["steps"], info["seed"], info["clean_seed"])
        == (N, STEPS, 2026121313, 2026121314),
        src,
    )
    cfg = payload["config"]
    check(
        len({SEED, cfg["seed"], cfg["recipe"]["val"]["seed"], info["seed"], info["clean_seed"]})
        == 5,
        src,
    )
    return src, info, cfg


def raw(src, meta, family):
    path = src / (family + ".npz")
    check(meta["files"][family] == sha256_file(path), path)
    return np.load(path)


def evaluate(family, k, out, frozen, meta):
    start = time.monotonic()
    with raw(k / "eval", meta, family) as data:
        z, x0, P0, truth = [data[key] for key in ("z", "x0", "P0", "truth")]
        ref = data["variance"]
    with np.load(k / "r3-tune/tuning.npz") as d:
        prior = {a.tobytes() for a in d["z"][:, :4]}
    check(not any(a.tobytes() in prior for a in z[:, :4]), family)
    arrays = {}
    for tier in TIERS[1:]:
        label = "joint" if tier == "joint" else ("F9" if family == "clean" else family)
        for method, fn in BASELINES.items():
            params = frozen[f"{method}-{label}"].copy()
            m = replace(MODEL, Q0=MODEL.Q0 * params.pop("q"), R0=MODEL.R0 * params.pop("r"))
            result = fn(m, z, x0, P0=P0, **params)
            err = (result.x - truth)[..., m.pos]
            e2 = fixed_errors(np.square(err).sum(-1), np.isfinite(result.x).all((1, 2)))
            check(e2.shape == ref.shape == (N, STEPS), family)
            prefix = tier + "_" + method
            arrays[prefix + "_err2"] = e2
            arrays[prefix + "_nees"] = nees(err, result.P[..., :6:2, :6:2])
    path = out / (family + ".npz")
    with path.with_suffix(".tmp").open("wb") as fp:
        np.savez(fp, **arrays)
    path.with_suffix(".tmp").replace(path)
    return sha256_file(path), os.getpid(), time.monotonic() - start


def run_eval(k, out, workers):
    frozen = audit_tuning(k / "r3-tune", out)
    _, meta, _ = source(k, "")
    digest = sha256_file(k / "r3-tune/frozen.json")
    start = time.monotonic()
    completed = {}
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        futures = {pool.submit(evaluate, f, k, out, frozen, meta): f for f in FAMILIES}
        for job in as_completed(futures):
            f = futures[job]
            completed[f] = job.result()
            elapsed = time.monotonic() - start
            n = len(completed)
            print(
                f"{f} {n}/{len(FAMILIES)} workers={workers} observed={len({v[1] for v in completed.values()})} elapsed={elapsed:.2f} rate={n / elapsed:.2f}/s eta={elapsed * (len(FAMILIES) / n - 1):.2f}s failures=0",
                flush=True,
            )
    check(
        len({v[1] for v in completed.values()}) >= 2
        and digest == sha256_file(k / "r3-tune/frozen.json"),
        out,
    )
    atomic(
        out / "manifest.json",
        dict(frozen=digest, source=meta, files={f: completed[f][0] for f in FAMILIES}),
    )


def summary(arrays, variance):
    ep, values = arrays
    return dict(**metrics(ep, variance, values), armse_m=np.sqrt(ep.mean(0)).mean())


def paired(rmse, baseline):
    return dict(
        wins=int((rmse < baseline).sum()),
        ties=int((rmse == baseline).sum()),
        losses=int((rmse > baseline).sum()),
    )


def collect(family, sources, tuned, meta):
    arrays = {}
    with raw(tuned, meta, family) as data:
        for tier in TIERS[1:]:
            for m in BASELINES:
                arrays[tier, m] = tuple(data[f"{tier}_{m}_{key}"] for key in ("err2", "nees"))
    for seed, (src, info, _) in zip(SEEDS, sources, strict=True):
        with raw(src, info, family) as data:
            if seed == "s1":
                shared = {
                    key: data[key]
                    for key in data.files
                    if not key.startswith("PolicyKF_")
                    and key
                    not in (
                        "guard_changed",
                        "lam",
                        "alpha",
                        "s",
                        "log_gamma",
                        "b",
                        "recursive_nees",
                    )
                }
                for m in BASELINES:
                    arrays["default", m] = tuple(shared[m + "_" + key] for key in ("err2", "nees"))
            else:
                for key, a in shared.items():
                    check(a.tobytes() == data[key].tobytes(), (seed, family, key))
            arrays["policy", seed] = data["PolicyKF_err2"], data["PolicyKF_nees"]
    variance = shared["variance"]
    check(variance.shape == (N, STEPS) and np.all(variance > 0), family)
    for key, (ep, vals) in arrays.items():
        check(ep.shape == vals.shape == variance.shape, (family, key))
        check(not np.isnan(ep).any() and np.all(ep >= 0), (family, key))
    choices = []
    for label, metric in ORACLES.items():
        tier, m = min(
            ((t, m) for t in TIERS[1:] for m in BASELINES),
            key=lambda a: summary(arrays[a], variance)[metric],
        )
        arrays["posthoc", label] = arrays[tier, m]
        choices.append(dict(family=family, label=label, metric=metric, tier=tier, method=m))
    return variance, arrays, choices, os.getpid()


def combine(values, keys):
    result = {}
    for key in keys:
        a = [v[key] for v in values]
        if np.isfinite(a).all():
            stats = seed_summary(a)
        else:
            stats = dict(mean=np.inf, std=np.nan, min=min(a), max=max(a))
        for name in ("mean", "std", "min", "max"):
            result[f"{key}_{name}"] = stats[name]
    return result


def summarize(k, out, workers):
    check(all((k / f"DONE-{s}").is_file() for s in SEEDS[1:]), "waiting for seeds")
    sources = [source(k, s) for s in ("", "-s2", "-s3", "-s4")]
    seeds = [cfg["seed"] for _, _, cfg in sources]
    check(len(set(seeds)) == 4, "train seeds")
    tuned = k / "r3-eval"
    meta = read(tuned / "manifest.json")
    check(
        meta["source"] == sources[0][1]
        and meta["frozen"] == sha256_file(k / "r3-tune/frozen.json"),
        "paired run",
    )
    base = sources[0][2]
    for _, _, cfg in sources:
        check(
            cfg["model"] == base["model"] and cfg["recipe"] == base["recipe"],
            "configuration mismatch",
        )
    results, counts, policies, pairs, picks, clean, wide = [], [], [], [], [], [], []
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        jobs = [pool.submit(collect, f, sources, tuned, meta) for f in FAMILIES]
        cells = [job.result() for job in jobs]
    pids = sorted({v[3] for v in cells})
    check(len(pids) > 1, "serial")
    pooled = (
        np.concatenate([c[0] for c in cells[:-1]]),
        {
            key: tuple(np.concatenate([c[1][key][j] for c in cells[:-1]]) for j in (0, 1))
            for key in cells[0][1]
        },
        [],
        0,
    )
    for f, (variance, arrays, choices, _) in zip(
        (*FAMILIES, "all15"), [*cells, pooled], strict=True
    ):
        picks.extend(choices)
        scores = {key: summary(a, variance) for key, a in arrays.items()}
        rms = {key: np.sqrt(a[0].mean(1)) for key, a in arrays.items()}
        n = len(variance)
        for (tier, m), row in scores.items():
            results.append(
                dict(
                    family=f,
                    tier=tier,
                    method=m if tier != "policy" else "PolicyKF",
                    seed=m if tier == "policy" else "",
                    **row,
                )
            )
            if tier == "policy":
                continue
            group = []
            for seed in SEEDS:
                comp = paired(rms["policy", seed], rms[tier, m])
                check(sum(comp.values()) == n, f)
                group.append(comp)
                counts.append(dict(family=f, tier=tier, method=m, seed=seed, n=n, **comp))
            pairs.append(dict(family=f, tier=tier, method=m, n=n, **combine(group, group[0])))
        policies.append(
            dict(family=f, n=n, **combine([scores["policy", s] for s in SEEDS], METRICS))
        )
        for m in (*BASELINES, "PolicyKF"):
            keys = SEEDS if m == "PolicyKF" else TIERS
            values = [scores["policy", s] if m == "PolicyKF" else scores[s, m] for s in keys]
            row = dict(family=f, method=m, n=n)
            for label in (*TIERS, *SEEDS):
                for metric in ("median_m", "mean_m", "divergent", "armse_m"):
                    row[f"{label}_{metric}"] = (
                        values[keys.index(label)][metric] if label in keys else ""
                    )
            for metric in ("median_m", "mean_m", "divergent", "armse_m"):
                for stat in ("mean", "std", "min", "max"):
                    col = f"{metric}_{stat}"
                    row["policy_" + col] = policies[-1][col] if m == "PolicyKF" else ""
            wide.append(row)
        if f == "clean":
            for s in SEEDS:
                a = scores["policy", s]
                for m in ("EKF", "CKF"):
                    b = scores["default", m]
                    clean.append(
                        dict(
                            seed=s,
                            reference=m,
                            mean_m=a["mean_m"],
                            median_m=a["median_m"],
                            mean_pct=100 * (a["mean_m"] / b["mean_m"] - 1),
                            median_pct=100 * (a["median_m"] / b["median_m"] - 1),
                            divergent=a["divergent"],
                            **paired(rms["policy", s], rms["default", m]),
                        )
                    )
    for name, rows in dict(
        metrics=results,
        summary=wide,
        paired=counts,
        policy_stats=policies,
        paired_stats=pairs,
        posthoc=picks,
        clean=clean,
    ).items():
        table(out / (name + ".csv"), rows)
    atomic(
        out / "audit.json",
        dict(
            training_seeds=seeds,
            checkpoints=[info["checkpoint_sha256"] for _, info, _ in sources],
            pids=pids,
            files_checked=len(FAMILIES) * 5,
            paired=True,
            frozen=meta["frozen"],
        ),
    )
    print(read(out / "audit.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("evaluate", "summary"))
    p.add_argument("--keep", type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    args = p.parse_args()
    check(
        2 <= args.workers <= min(len(FAMILIES), len(os.sched_getaffinity(0)))
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "CPU workers",
    )
    out = args.keep / ("r3-eval" if args.stage == "evaluate" else "r3-tables")
    if args.stage == "summary":
        check(all((args.keep / f"DONE-{s}").is_file() for s in SEEDS[1:]), "waiting for seeds")
    out.mkdir(exist_ok=False)
    (run_eval if args.stage == "evaluate" else summarize)(args.keep, out, args.workers)


if __name__ == "__main__":
    main()
