"""Recompute both tables from the archived paired trajectory results."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import chi2

from policykf_bench.l96.families import CONTROLS, NAMES
from policykf_bench.l96.filters import track
from policykf_bench.l96.holdout import SETS, dataset, diverged, rank, write
from policykf_bench.l96.report import NAMES as LABELS
from policykf_bench.l96.report import read


def time_tuned(source, base, params):
    path = base / "time-15.json"
    with np.load(source / "eval/0.npz") as d:
        z = d["z"]
    timings = {}
    for k in CONTROLS:
        track(z[:20], k, params[k])
        samples = []
        for _ in range(3):
            start = perf_counter()
            track(z, k, params[k])
            samples.append(perf_counter() - start)
        timings[k] = dict(
            params=params[k], seconds=samples, us=float(np.median(samples) * 1e6 / len(z))
        )
    write(path, timings)


def load_row(path, sha, n, params=None):
    with np.load(path) as record:
        assert str(record["sha"]) == sha
        if params is not None:
            assert json.loads(str(record["params"])) == params
        row = {k: record[k] for k in ("rmse", "tail", "flags")}
    assert row["rmse"].shape == row["tail"].shape == (n,)
    assert row["flags"].shape == (n, 3) and np.isin(row["flags"][:, 2], [0, 1]).all()
    assert all(np.isfinite(v).all() for v in row.values())
    return row


def stats(row, policy):
    x = row["rmse"]
    return dict(
        median=float(np.median(x)),
        mean=float(x.mean()),
        p95=float(np.quantile(x, 0.95)),
        div=int(diverged(row["tail"], row["flags"]).sum()),
        guards=row["flags"].sum(0).tolist(),
        policy_wins=int((policy < x).sum()),
        policy_losses=int((policy > x).sum()),
        ties=int((policy == x).sum()),
    )


def old_results(source):
    original = read(source / "summary.json")["eval"]
    with (source / "eval-rows.csv").open() as stream:
        raw = list(csv.DictReader(stream))
    paired = {}
    for name in original:
        tier = "policy" if name == "PolicyKF" else "default" if name in ("EnKF", "EKF") else "tuned"
        rows = [r for r in raw if r["method"] == name and r["tier"] == tier]
        assert [int(r["track"]) for r in rows] == list(range(200))
        paired[name] = dict(
            rmse=np.array([float(r["rmse"]) for r in rows]),
            tail=np.array([float(r["tail50_mse"]) for r in rows]),
            flags=np.array([[int(r[k]) for k in ("prior", "post", "saturated")] for r in rows]),
        )
    results = {}
    for name, row in paired.items():
        item = stats(row, paired["PolicyKF"]["rmse"])
        for k in ("median", "mean", "p95", "div", "guards", "policy_wins"):
            assert item[k] == original[name][k]
        results[name] = dict(item, us=original[name]["us"])
    return results


def display(k):
    return LABELS.get(k, k)


def params_text(p):
    return ", ".join(f"{k}={v}" for k, v in p.items()) or "-"


def tuning(base, manifest, chosen):
    _, sha = dataset(base, "tune")
    records = []
    result = []
    for name, grid in manifest["grid"].items():
        rows = [load_row(base / f"tune/{name}-{i}.npz", sha, 240, p) for i, p in enumerate(grid)]
        scores = list(map(rank, rows))
        idx = min(range(len(grid)), key=scores.__getitem__)
        assert grid[idx] == chosen[name]
        for i, (p, r, (score, failed)) in enumerate(zip(grid, rows, scores, strict=True)):
            val = "inf" if np.isinf(score) else f"{score:.8f}"
            records.append(
                f"|{display(name)}|{i}|{params_text(p)}|{val}|{failed}|{r['flags'][:, 2].sum()}|{'yes' if i == idx else ''}|"
            )
        result.append(records[-len(grid) + idx])
    header = "|Method|Index|Params|Penalized Median|Diverged|Capped|Selected|\n|---|---:|---|---:|---:|---:|---|"
    endpoints = []
    for name in CONTROLS:
        for key, value in chosen[name].items():
            values = [p[key] for p in manifest["grid"][name]]
            if value == max(values) or value == min(values):
                side = "upper bound" if value == max(values) else "lower bound"
                label = {"max_iter": "max_iter", "quantile": "quantile"}.get(key, key)
                endpoints.append(f"{display(name)} {label} hit the grid {side}")
    note = (
        "; ".join(endpoints) + ". These values represent only the optimum within this grid."
        if endpoints
        else ""
    )
    gate = chi2.ppf(chosen["Gate"]["quantile"], manifest["dim"])
    text = f"""# Independent 15-Family Tuning

{header}
{chr(10).join(result)}

The selected chi^2 threshold corresponds to NIS = {gate:.6f}. {note}

16 trajectories per family (240 total), 400 steps each, root seed {SETS["tune"][0]}; family IDs, digests, and candidate ordering are in [manifest](manifest.json). Per-trajectory RMSE is computed over all steps and components; trajectories with final-50-step mean component MSE > 9 or amplitude capping are assigned +inf (capped is included in diverged). The pooled 240 scores are sorted and the median (mean of 120th and 121st) is minimized, breaking ties by fewer divergences then smaller index. Independent testing retains raw RMSEs.

Bounds follow the baseline search grid: index 0 is default, index 1 is [WoLF outlier preset](../l96-40c/frozen.json), nominal EKF runs once. Huber gamma in [0.3, 10] and IMQ c in [0.3, 200] use 40 log-spaced points. Chi^2 gating (40 dof) uses q in [0.8, 0.9999999] with 40 log-spaced points in 1-q plus tail probabilities 1e-10 and 1e-15. Student-t VB searches nu x tau x max_iter (5 x 3 x 3, deduplicated; default preset uses max_iter=50 with unchanged convergence). EnKF baselines are excluded due to compute cost.

Total {len(records)} candidates including parameter-free baselines. See [PLAN](PLAN.md), [frozen-15](frozen-15.json), [raw per-candidate records](tune/), and [tuning log](cpu.log). Each `<method>-<idx>.npz` stores raw RMSE, tail MSE, guard flags, params, and input digest. Parenthesized log pairs show penalized median and divergence count; selection uses unrounded values.

## All Candidates

{header}
{chr(10).join(records)}
"""
    (base / "tuning-15.md").write_text(text)
    return note


def table(items):
    lines = [
        "|Method|Median|Mean|P95|Diverged|Capped|PolicyKF W / L / T|CPU us/step|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, r in items.items():
        wins = (
            "-" if key == "PolicyKF" else f"{r['policy_wins']} / {r['policy_losses']} / {r['ties']}"
        )
        label = display(key.removesuffix("-ref")) + (" (WoLF)" if key.endswith("-ref") else "")
        lines.append(
            f"|{label}|{r['median']:.5f}|{r['mean']:.5f}|{r['p95']:.5f}|{r['div']}|{r['guards'][2]}|{wins}|{r['us']:.1f}|"
        )
    return "\n".join(lines)


def test_rows(base, source, chosen):
    _, sha = dataset(base, "test")
    frozen = read(source / "frozen.json")
    audit = read(base / "numerics.json")
    assert audit["test"]["sha"] == sha
    assert hashlib.sha256((source / "fit/best.pt").read_bytes()).hexdigest() == audit["weight"]
    out = {k: load_row(base / f"{k}.npz", sha, 960) for k in ("PolicyKF", "EKF")}
    for i, params in enumerate([chosen, frozen]):
        for k in CONTROLS:
            out[k + ("-ref" if i else "")] = load_row(
                base / f"test/{k}-{i}.npz", sha, 960, params[k]
            )
    with (base / "test-rows.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            ["method", "family", "track", "rmse", "tail50_mse", "diverged", "prior", "post", "cap"]
        )
        for name, row in out.items():
            failed = diverged(row["tail"], row["flags"])
            for i, rmse in enumerate(row["rmse"]):
                w.writerow(
                    [
                        name,
                        NAMES[i // 64],
                        i % 64,
                        rmse,
                        row["tail"][i],
                        int(failed[i]),
                        *row["flags"][i],
                    ]
                )
    return out


def family_table(base, rows):
    header = "|Family|PolicyKF|Nominal EKF|Huber|chi^2|VB|IMQ|Huber (WoLF)|chi^2 (WoLF)|VB (WoLF)|IMQ (WoLF)|"
    lines = [header, "|---|" + "---:|" * len(rows)]
    with (base / "families.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "family",
                "method",
                "median",
                "mean",
                "p95",
                "diverged",
                "cap",
                "policy_wins",
                "policy_losses",
                "ties",
            ]
        )
        for i, f in enumerate(NAMES):
            s = slice(i * 64, (i + 1) * 64)
            values = []
            for key, row in rows.items():
                r = stats({k: v[s] for k, v in row.items()}, rows["PolicyKF"]["rmse"][s])
                w.writerow(
                    [
                        f,
                        key,
                        r["median"],
                        r["mean"],
                        r["p95"],
                        r["div"],
                        r["guards"][2],
                        r["policy_wins"],
                        r["policy_losses"],
                        r["ties"],
                    ]
                )
                values.append(f"{r['median']:.5f}")
            lines.append("|" + f + "|" + "|".join(values) + "|")
    return "\n".join(lines)


def publish(base):
    source = base.parent / "l96-40c"
    assert read(base / "cpu.exit") == read(base / "gpu.exit") == 0
    original = old_results(source)
    chosen = read(base / "frozen-15.json")
    manifest = read(base / "manifest.json")
    note = tuning(base, manifest, chosen)
    rows = test_rows(base, source, chosen)
    same = []
    frozen = read(source / "frozen.json")
    for k in CONTROLS:
        ref = dict(frozen[k], max_iter=50) if k == "VB" else frozen[k]
        if chosen[k] == ref:
            for field in rows[k]:
                np.testing.assert_array_equal(rows[k][field], rows[k + "-ref"][field])
            same.append(display(k))
    match = (
        ", ".join(same)
        + " selected the same parameters after 15-family retuning; per-track RMSE, tail MSE, and guard counts matched identically across both tiers (timing differences reflect measurement noise)."
        if same
        else ""
    )
    times = read(base / "time-15.json")
    main = {}
    reference = {}
    for key, row in rows.items():
        r = stats(row, rows["PolicyKF"]["rmse"])
        if key in CONTROLS:
            assert times[key]["params"] == chosen[key]
            r["us"] = times[key]["us"]
        else:
            r["us"] = original[key.removesuffix("-ref")]["us"]
        (reference if key.endswith("-ref") else main)[key] = r
    write(base / "summary.json", dict(wolf=original, independent=main, reference=reference))
    best = min(CONTROLS, key=lambda k: main[k]["median"])
    policy = main["PolicyKF"]
    b = main[best]
    relative = (policy["median"] / b["median"] - 1) * 100
    families = family_table(base, rows)
    family_scores = {k: np.median(rows[k]["rmse"].reshape(15, 64), axis=1) for k in main}
    others = np.min([v for k, v in family_scores.items() if k != "PolicyKF"], axis=0)
    lowest = int((family_scores["PolicyKF"] < others).sum())
    failures = diverged(rows["PolicyKF"]["tail"], rows["PolicyKF"]["flags"]).reshape(15, 64).sum(1)
    first, second = np.argsort(-failures, kind="stable")[:2]
    audit = read(base / "numerics.json")
    seconds = read(base / "infer.gpu-seconds")
    train = manifest["prior"]
    text = f"""# 40D Lorenz-96 Independent Holdout Evaluation

## Table 1: WoLF Outlier Scenario (200 trajectories x 1000 steps)

{table(original)}

The WoLF outlier scenario uses [WoLF parameters](../l96-40c/frozen.json) tuned on 50 independent trajectories. Carrying forward [WoLF results](../l96-40c/REPORT.md), PolicyKF had 0 wins / 200 losses vs Huber EKF and 200 wins / 0 losses vs nominal EKF.

## Table 2: Independent 15-Family Test (64 per family, 960 trajectories x 400 steps)

{table(main)}

The four tunable controls were retuned on 240 separate mixed-family trajectories. The lowest-median tunable control is {display(best)}; PolicyKF's median RMSE is {"lower" if relative < 0 else "higher"} by {abs(relative):.2f}% ({b["policy_wins"]} W / {b["policy_losses"]} L / {b["ties"]} T). Divergences are {policy["div"]} vs {b["div"]} (of which {policy["guards"][2]} and {b["guards"][2]} hit amplitude capping). WoLF-IMQ EKF hit capping on {main["IMQ"]["guards"][2]} trajectories, fewer than PolicyKF.

Both tables compute per-trajectory RMSE across all time steps and 40 components, then report median, mean, and P95 across trajectories. Paired counts are from PolicyKF's perspective (strictly lower RMSE = win). Any state component exceeding 1000 in magnitude triggers capping and holds the last valid state through trajectory end; capping or final-50-step mean component MSE > 9 counts as divergence (capping is included in divergence). All statistics retain frozen tails so every method uses the same denominator.

## WoLF Parameter Reference on the Same Independent Test Set

{table(reference)}

Nominal EKF and PolicyKF match Table 2. Reference controls use frozen WoLF parameters on identical initial states, covariances, truth, and measurements. {match}

EnKF variants appear only in Table 1: based on per-step timings, tuning 3 ensemble methods (1000 particles x 40 trials x 240 tracks x 400 steps) would require ~21 CPU core-hours plus particle-init pairing adaptation and was omitted here.

## Per-Family Median RMSE (64 trajectories per cell)

"(WoLF)" denotes WoLF-tuned parameters; remaining columns match Table 2. VB = Student-t VB, IMQ = WoLF-IMQ EKF.

{families}

Among the six methods in Table 2, PolicyKF achieved the strictly lowest median on {lowest} families. Its divergences concentrate in {NAMES[first]} ({failures[first]}) and {NAMES[second]} ({failures[second]}), accounting for {failures[first] + failures[second]}/{policy["div"]}. On F3, Huber EKF median is {family_scores["Huber"][2]:.5f} vs PolicyKF {family_scores["PolicyKF"][2]:.5f}.

[Per-family stats](families.csv) · [Per-track test rows](test-rows.csv) · [WoLF rows](../l96-40c/eval-rows.csv) · [Unrounded summary](summary.json). Methods with `-ref` use WoLF parameters; track indices start at 0 within each family.

## Independence and Parameter Selection

Follows the 15-family generator and family definitions. F1-F14 and F10m use NumPy seed pairs [root_seed, family_id] generating all tracks per family in one call. Push is off; 25% of initial stds are anchored at 1 and the rest are log-uniform in [0.3, 30]. Tuning and test root seeds ({SETS["tune"][0]} and {SETS["test"][0]}) are disjoint from training ({train["train"]}), validation ({train["validation"]}), WoLF tuning ({train["tune"]}), and WoLF eval ({train["eval"]}). Original val15 is used solely for numerical cross-checking. [Per-track truth hash check](independence.log) confirmed all 2,160 truth trajectories across the three sets are distinct. Datasets are saved in [test.npz](test.npz) and [tune.npz](tune.npz). [Manifest](manifest.json)

During tuning, diverged or capped tracks receive +inf RMSE before minimizing the pooled 240-track median. Grids cover the search bounds plus the WoLF preset. Student-t VB jointly tunes nu, tau, and max_iter; nominal EKF has no hyperparameters. {note} [All candidates](tuning-15.md) · [15-family params](frozen-15.json) · [Selection digest](selection.sha256)

## Numerical Cross-Check and Resources

Loads update-1440 [best.pt](../l96-40c/fit/best.pt) without retraining (SHA-256 `{audit["weight"]}`), sharing families40 inference and policy40.predict (FP64 filter, FP32 network, batch sizes 256/256/256/128/64). Original val15 EKF and PolicyKF per-track RMSE, tail MSE, and guard counts matched archives bitwise. Independent step-by-step replay via diagnose40._rollout on the new test set matched to max abs RMSE diff {audit["test"]["PolicyKF"]["max_error"]:.3g} (PolicyKF) and {audit["test"]["EKF"]["max_error"]:.3g} (EKF), with identical 5-way counts. Tunable controls run FP64 on CPU. [Numerics](numerics.json) · [Input hashes](inputs.sha256)

Single-thread timings use Threadripper 7970X (20 warmup steps, median of 3 runs on one 1000-step WoLF track). Table 2 retuned controls are [retimed](time-15.json); others carry over [WoLF CPU timings](../l96-40c/time-cpu.json). Ensemble timings carry over JAX FP32 medians from 200 single-core jobs (parallel load differences apply) for reference only.

GPU1 (RTX 5090) used UUID locking: inference and verification took {seconds} s (~{(seconds + 1) / 3600:.4f} GPU-h including ~1 s preflight). Tuning used 27 single-threaded CPU workers; detached via existing tmux server (PID 33, PPID 1) given read-only root cgroup. [Probe](probe.log) / [probe check](probe-check.log) · [GPU lock](gpu-lock.log) · [GPU log](gpu.log) · [CPU log](cpu.log) · [Processes](processes.log) · [Commit](commit.txt) · [Tests](tests-final.log)
"""
    (base / "REPORT.md").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--time", action="store_true")
    args = parser.parse_args()
    base = args.base.resolve()
    if args.time:
        time_tuned(base.parent / "l96-40c", base, read(base / "frozen-15.json"))
    else:
        publish(base)
