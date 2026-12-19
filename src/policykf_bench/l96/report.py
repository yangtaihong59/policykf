"""Verify frozen trials, reduce paired full-length predictions, and render section 5."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from policykf_bench.l96.compare import TRIALS
from policykf_bench.l96.filters import DEFAULT

NAMES = {
    "IMQ": "WoLF-IMQ EKF",
    "Huber": "Huber EKF",
    "VB": "Student-t VB",
    "Gate": "χ² EKF",
    "AP": "WoLF AP-EnKF",
    "PP": "WoLF PP-EnKF",
    "HubEnKF": "Hub-EnKF",
    "EKF": "Nominal EKF",
}


def read(path):
    return json.loads(path.read_text())


def reduce_split(base, split):
    clean = split == "clean"
    n = 50 if clean else 200
    truth = np.stack([np.load(base / split / f"{i}.npz")["x"] for i in range(n)])
    assert truth.shape == (n, 1000, 40)
    methods = [("default", name) for name in DEFAULT if not clean or name == "EKF"]
    if not clean:
        methods += [("tuned", name) for name, p in DEFAULT.items() if p]
    methods.append(("policy", "PolicyKF"))
    scores = {}
    counts = {}
    divs = {}
    with (base / f"{split}-rows.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method",
                "tier",
                "track",
                "rmse",
                "tail50_mse",
                "diverged",
                "prior",
                "post",
                "saturated",
            ]
        )
        for tier, name in methods:
            key = (tier, name)
            values = []
            flags = []
            div = 0
            for i in range(n):
                if tier == "policy":
                    file = base / "policy" / f"{split}-{i}.npz"
                else:
                    file = base / "controls" / f"{'clean' if clean else tier}-{name}-{i}.npz"
                with np.load(file) as data:
                    pred, flag = data["pred"], data["flags"]
                assert pred.shape == (1000, 40) and np.isfinite(pred).all()
                assert flag.shape == (3,) and flag[2] in (0, 1)
                mse = np.square(pred - truth[i]).mean(1)
                rmse = np.sqrt(mse.mean())
                tail = mse[-50:].mean()
                bad = int(tail > 9 or flag[2])
                div += bad
                w.writerow([name, tier, i, rmse, tail, bad, *flag])
                values.append(rmse)
                flags.append(flag)
            scores[key] = np.array(values)
            counts[key] = np.sum(flags, axis=0)
            divs[key] = div
    return scores, counts, divs


def label(key):
    tier, name = key
    return NAMES.get(name, name) + (
        " (tuned)" if tier == "tuned" else " (default)" if DEFAULT.get(name) else ""
    )


def table(scores, counts, divs):
    ekf = ("default", "EKF")
    best = min((k for k in scores if k[0] == "tuned"), key=lambda k: np.median(scores[k]))
    out = "|Method|Median|Mean|P95|Diverged|Beats Best Tuned|Beats EKF|\n|---|---:|---:|---:|---:|---:|---:|\n"
    guards = "|Method|Prior Guard|Post Guard|Amplitude Freeze|\n|---|---:|---:|---:|\n"
    for key, s in scores.items():
        win = lambda other: "-" if key == other else str(int((s < scores[other]).sum()))
        out += f"|{label(key)}|{np.median(s):.5f}|{s.mean():.5f}|{np.quantile(s, 0.95):.5f}|{divs[key]}|{win(best)}|{win(ekf)}|\n"
        guards += f"|{label(key)}|{'|'.join(map(str, counts[key]))}|\n"
    pol = scores["policy", "PolicyKF"]
    summary = (
        f"PolicyKF achieved a median trajectory RMSE of {np.median(pol):.5f}, "
        f"compared with the lowest-median tuned baseline {NAMES[best[1]]} ({np.median(scores[best]):.5f}). "
        f"Across 200 paired trajectories, PolicyKF beat that baseline on {sum(pol < scores[best])} "
        f"and nominal EKF on {sum(pol < scores[ekf])} trajectories, "
        f"with {divs['policy', 'PolicyKF']} divergences."
    )
    return out, guards, summary


def tuning(base):
    frozen = read(base / "frozen.json")
    lines = (
        "|Method|Default Params|Tuned Params|Tuning Median (Default -> Best)|\n|---|---|---|---:|\n"
    )
    for name, p in DEFAULT.items():
        if not p:
            continue
        trials = [read(base / "trials" / f"{name}-{i}.json") for i in range(TRIALS)]
        for i, t in enumerate(trials):
            assert t["trial"] == i and t["method"] == name and len(t["values"]) == 50
            assert np.median(t["values"]) == t["median"] and np.isfinite(t["values"]).all()
        best = min(trials, key=lambda t: t["median"])
        assert best["params"] == frozen[name] and trials[0]["params"] == p
        fmt = lambda d: ", ".join(f"{k}={v:.8g}" for k, v in d.items())
        lines += f"|{NAMES[name]}|{fmt(p)}|{fmt(frozen[name])}|{trials[0]['median']:.6f} -> {best['median']:.6f}|\n"
    return lines


def training(base):
    import matplotlib.pyplot as plt

    log = [json.loads(s) for s in (base / "fit/progress.jsonl").read_text().splitlines()]
    done = read(base / "fit/DONE")
    rows = list({r["update"]: r for r in log}.values())
    assert [r["update"] for r in rows] == list(range(1, done["steps"] + 1))
    assert all(
        sum(r["hist"].values()) == 2048
        and np.isfinite([r["loss"], *r["norms"]]).all()
        and not any(r["counts"][-2:])
        for r in rows
    )
    vals = [r for r in rows if "val" in r]
    assert len(vals) == done["steps"] // 32
    assert all(np.isfinite(r["val"]) and not any(r["val_counts"][-2:]) for r in vals)
    best = min((r for r in vals if r["update"] % 160 == 0 or r == vals[-1]), key=lambda r: r["val"])
    ckpt = torch.load(base / "fit/best.pt", map_location="cpu", weights_only=True)
    assert ckpt["val"] == best["val"] == done["best"] and ckpt["update"] == best["update"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, layout="constrained")
    for ax, key, records, color in zip(axes, ["loss", "val"], [rows, vals], ["#00766c", "#b14419"]):
        ax.plot([r["update"] for r in records], [r[key] for r in records], color=color, lw=1.0)
        ax.set_ylabel("Training loss" if key == "loss" else "Validation loss")
        ax.grid(alpha=0.18)
        if min(r[key] for r in records) > 0:
            ax.set_yscale("log")
    axes[1].scatter(
        [best["update"]],
        [best["val"]],
        c="black",
        label=f"Selected update {best['update']}",
        zorder=5,
    )
    axes[1].legend()
    axes[2].plot(
        [r["update"] for r in vals],
        [100 * r["val_counts"][3] / 896 for r in vals],
        color="#493277",
        label="Validation",
        lw=1.5,
    )
    axes[2].plot(
        [r["update"] for r in rows],
        [100 * r["counts"][3] / 2048 for r in rows],
        color="#00766c",
        alpha=0.5,
        label="Training",
        lw=0.8,
    )
    axes[2].set_ylim(-3, 103)
    axes[2].set_ylabel("Frozen tracks (%)")
    axes[2].legend(loc="best")
    axes[2].set_xlabel("AdamW update")
    axes[2].grid(alpha=0.18)
    fig.savefig(base / "loss.png", dpi=150)
    return rows, done, best


def speed(base):
    cpu, gpu = [read(base / f"time-{name}.json") for name in ("cpu", "cuda")]
    tab = "|Method|CPU 1-thread us/step|GPU traj-steps/s|\n|---|---:|---:|\n"
    for name, record in cpu.items():
        tab += f"|{NAMES.get(name, name)}|{record['us']:.2f}|{1.0e6 / gpu[name]['us']:.0f}|\n"
    return tab


def report(base):
    for stage in ("timing", "controls", "fit", "policy"):
        assert (base / stage / "DONE").exists()
    scores, counts, divs = reduce_split(base, "eval")
    main, guards, summary = table(scores, counts, divs)
    clean, clean_counts, clean_div = reduce_split(base, "clean")
    a, b = clean.values()
    cost = (
        f"On the independent clean split, nominal EKF and PolicyKF achieved median RMSEs of "
        f"{np.median(a):.5f} and {np.median(b):.5f}, a relative change of "
        f"{np.median(b) - np.median(a):+.5f} ({100 * (np.median(b) / np.median(a) - 1):+.2f}%). "
        f"Means were {a.mean():.5f} and {b.mean():.5f}, with {list(clean_div.values())[0]} and "
        f"{list(clean_div.values())[1]} divergences, respectively."
    )
    rows, done, best = training(base)
    n = done["steps"]
    totals = np.sum([r["counts"] for r in rows], axis=0)
    truth = sum(r["truth_frozen"] for r in rows)
    pilot = read(base / "timing/budget.json")
    measured = [json.loads(s) for s in (base / "timing/progress.jsonl").read_text().splitlines()]
    assert len(measured) == 23
    infer = int((base / "infer.gpu-seconds").read_text())
    total = (done["seconds"] + infer + sum(r["seconds"] for r in measured)) / 3600
    settings = """State dimension is 40 (standard Lorenz-96 setting), with outlier corruption matching the WoLF paper. Following Eq. (23) of Duran-Martin et al., the periodic-boundary drift is (x_{i+1} - x_{i-2}) x_{i-1} - x_i + 8 + eps_i, where eps_i is i.i.d. standard Gaussian per step and dimension, shared across the four RK4 stages with step size 0.05. The first truth frame is standard Gaussian; filters predict before assimilating the first frame. With H=I, each component receives independent standard Gaussian noise and is independently replaced by 100 with probability 0.001. The evaluation set contains 200 trajectories of 1000 steps each; an additional 50 uncontaminated trajectories measure clean-regime cost.

EKF variants and PolicyKF start at zero mean and P_0 = I, using the exact RK4 tangent with Q = 0.05^2 I and R = I. Ensemble methods use 1000 standard-Gaussian initial particles shared across trajectories together with PRNG keys. Seven tunable baselines run 40 TPE trials each on an independent 50-trajectory tuning set, minimizing median trajectory RMSE. Nominal EKF and plain EnKF each run once.

Per-trajectory RMSE is the square root of the mean squared error over all steps and components. Normalized by unit observation variance, a trajectory is counted as diverged if its final-50-step mean component MSE exceeds 9 or it hits amplitude freeze. Paired win counts count trajectories with strictly lower RMSE. "Best Tuned" refers to the tuned baseline with the lowest evaluation median."""
    setup = (
        f"PolicyKF uses W32-L2 with one shared inflation and calibration block across all 40 states "
        f"(248 input features, 45,300 parameters). It is trained with the shortened recipe for {n} updates "
        f"(batch 2048, horizon 400, TBPTT 100), selecting the checkpoint at update {best['update']} by "
        f"lowest total validation loss. During training and validation, trajectories whose state magnitude "
        f"exceeds 1000 freeze loss accumulation; during evaluation they hold the last valid estimate while "
        f"continuing error accounting."
    )
    params = tuning(base)
    sec = f"""
## 5  40D Lorenz-96

**{summary}** {cost}

### Paired Main Table

{main}
{settings}

[Per-trajectory eval](l96-40/eval-rows.csv) · [Clean split](l96-40/clean-rows.csv) · [Control predictions](l96-40/controls/) · [PolicyKF predictions](l96-40/policy/)

### Sampling and Tuning

Each trajectory is generated with SeedSequence([seed, zero_based_track]). Eval seed 2026121363 has 7,990 replacements across 8M components across 7,829 contaminated steps; preview 2026121364, tuning 2026121365, clean 2026121366. Author ensemble classes run in an isolated JAX FP32 environment (Hub-EnKF uses the verified uninflated version from Section 1); EKF variants run in NumPy FP64. Huber and VB cap at 50 iterations, and VB shares nu across both degrees of freedom.

{params}
Trial 0 uses default parameters; the first 10 trials are startup. Log-scale search ranges: IMQ c in [0.3, 200], ensemble threshold in [1, 150], Huber gamma in [0.3, 10], nu in [2.01, 500], tau in [0.1, 500]. The chi^2 quantile (40 dof) is searched linearly in [0.8, 0.9999999]. Evaluation predictions are computed only after freezing tuned parameters. [Trials](l96-40/trials/) · [Frozen params](l96-40/frozen.json) · [Preview](l96-40/preview/preview.png)

### Numerical Guards

Explicit covariance updates use Joseph form with symmetrization. Prior and posterior floors are 10^-9 * max(1, tr(P)/40); diagonal jitter of that floor is added only when spectral lower bounds cannot guarantee satisfaction. Loss Cholesky runs after guarding and is reused by single-block calibration. Ensemble baselines update particles directly and check sample covariance singular values when needed. All methods cap state magnitude at 1000, holding the previous valid estimate and marking divergence. Training ground truth uses the same freeze without dropping or redrawing trajectories. Guard counts below are accumulated over eval tracks (freeze counted per track).

{guards}
Clean-split guard counts (prior, post, freeze): nominal EKF {list(map(int, list(clean_counts.values())[0]))}, PolicyKF {list(map(int, list(clean_counts.values())[1]))}. Across {n * 2048} training trajectories: truth overflow {truth}, filter freeze {totals[3]} (may overlap), prior guards {totals[1]}, post guards {totals[2]}, zero recursion or loss Cholesky failures.

CPU replay verified both pilot batches by re-integrating the first 40 forcing components on the 40D ring. Track 28 of batch 2 retained F13 contamination (steps 83-106, scale 1454.82), froze at 0-based step 92, and remained finite across all 400 steps for states, loss, and gradients. Batch 3 prefetch encountered an F10 truth overflow, after which unified truth guarding was added and timing restarted. [Replay](l96-40/replay-final.log) · [Batch 3](l96-40/truth-check.log) · [Pilot](l96-40/pilot.log)

### Training and Compute

{setup} Inputs consist of 40 whitened innovations, 1 log-NIS, two 40D log-variance vectors, 83 previous actions, 40 compensated observation diffs, and 4 evidence features. Training seed 2026121361 mixes the 15 primary families (90% total) plus 10% componentwise replacement, with process contamination acting on forcing. Initial std is log-uniform in [0.3, 30] with 25% anchored at 1. Push probability is 3%, masking labels for the subsequent 20 steps. Network runs in FP32, filter and loss in FP64, backward scaled by 2^-40 with per-group grad norms restored in FP64 and clipped to 1. AdamW starts at lr 0.001, wd 0.01; cosine horizon was initially 2880 and shortened to {n} after update 512 while preserving current lr. Validation uses seed 2026311102 (14 families x 64 tracks, no push), evaluated every 32 updates, checkpointing every 5 epochs and at the end; tuning set is never used for selection.

At update 96, all 896 validation tracks hit amplitude freeze. For the selected checkpoint, {best["val_counts"][3]} validation tracks hit freeze, with {best["val_counts"][0]} / 358,400 trajectory steps contributing to loss. Because freezing drops subsequent loss terms, validation loss should be read alongside the freeze ratio; evaluation metrics include all time steps.

![Training and validation loss and freeze ratio](l96-40/loss.png)

Local RTX 5090 GPU1 (eae26106), CUDA Graph, 4x512 microbatch accumulation. After 3 warmup steps, 20 timed updates averaged {pilot["mean"]:.4f} s ({pilot["hours"]:.3f} GPU-h for 6400 updates), rounded to 2880 updates under an 8-hour cap with 5% margin. The first 512 updates (including validation) took 5138.20 s (projected 8.03 h), so training resumed from update 512 with preserved optimizer/stream/selection state and shortened schedule to {n} updates. Formal training took {done["seconds"] / 3600:.4f} GPU-h (mean {np.mean([r["seconds"] for r in rows]):.4f} s/update, validation {sum(r.get("val_seconds", 0.0) for r in rows):.1f} s); paired inference and GPU timing took {infer} s. Including the 23 budget-timing updates, total compute is {total:.4f} GPU-h (excluding dev probes and aborted pilots). Because a single seed exceeded 4 hours, one seed was run.

CPU timing uses AMD Ryzen Threadripper 7970X pinned to 1 core / 1 thread, median of 3 runs after 20 warmup steps with tuned parameters (CPU: 1 track x 1000 steps; GPU: 200 tracks x 100 steps, device-resident inputs).

{speed(base)}
[Timing details](l96-40/timing/progress.jsonl) · [Train log](l96-40/fit/progress.jsonl) · [Weights](l96-40/fit/best.pt) · [CPU](l96-40/time-cpu.json) · [GPU](l96-40/time-cuda.json) · [Identity check](l96-40/identity-final.log) · [Tests](l96-40/tests.log)
"""
    paper = f"""
## 40D Lorenz-96 Robust State Estimation

{settings}

{setup}

**Table 2: Full-horizon state estimation error and paired wins on 40D Lorenz-96 (200 trajectories)**

{main}
{summary} {cost}

**Table 3: Hyperparameter selection on the independent tuning set**

{params}
"""
    (base / "section5.md").write_text(sec)
    (base / "paper40.md").write_text(paper)
    print(summary, cost, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    report(p.parse_args().base)
