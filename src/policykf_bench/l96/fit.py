"""Budget-gated push03-v1 training. Resume only completed, atomically saved epochs."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from policykf.datagen.data import val_families
from policykf.datagen.noise import FAMILY_IDS
from policykf_bench.l96.budget import MICRO, Update, draw
from policykf_bench.l96.lorenz import training
from policykf_bench.l96.model import (
    CAP,
    SEED,
    WINDOW,
    D,
    T,
    chunk,
    initial,
    loss_terms,
    prepare,
    run_window,
)

VAL_SEED = 2026311102
EPOCH_SIZE = 32


def validation():
    parts = []
    for f in val_families("balanced_persistence_f10m_v1"):
        _, d = training(VAL_SEED, FAMILY_IDS[f], 64, dim=D, cap=CAP, family=f)
        d["push_t"].fill(-1)
        parts.append(d)
    return {k: torch.from_numpy(np.concatenate([a[k] for a in parts])) for k in parts[0]}


@torch.no_grad()
def evaluate(net, data):
    net.eval()
    n = len(data["z"])
    data = prepare({k: v.cuda() for k, v in data.items()})
    total = 0.0
    stats = torch.zeros(6, device="cuda", dtype=torch.long)
    for j in range(0, n, 256):
        d = {k: v[j : j + 256] for k, v in data.items()}
        state = initial(net, d)
        for t in range(0, T, WINDOW):
            sub = chunk(d, t)
            state, rows = run_window(net, state, sub)
            term, counts = loss_terms(rows, sub)
            total = total + term * len(d["z"]) / n
            stats += counts
            del rows
    net.train()
    counts = stats.tolist()
    if any(counts[-2:]) or not total.isfinite():
        raise FloatingPointError((counts, total))
    return total.item(), counts


def plan(summary):
    if summary["timed"] < 20 or summary["hours"] > 24:
        raise ValueError("training not authorized by budget")
    if summary["hours"] <= 8:
        return 6400
    # Whole epochs, including 5% headroom for validation, checkpoints and timing drift.
    return int(0.95 * 28800 / summary["mean"] / EPOCH_SIZE) * EPOCH_SIZE


def save(path, data):
    tmp = path.with_suffix(".partial")
    torch.save(data, tmp)
    tmp.replace(path)


def fit(out, seed, steps, resume):
    out.mkdir(exist_ok=resume, parents=True)
    start = time.perf_counter()
    runner = Update(seed, steps)
    val = validation()
    offset = 0
    best = float("inf")
    elapsed = 0.0
    if resume:
        last = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        assert seed == last["seed"] and last["update"] < steps <= last["steps"]
        runner.net.load_state_dict(last["net"])
        runner.opt.load_state_dict(last["optimizer"])
        runner.sched.load_state_dict(last["scheduler"])
        offset, best, elapsed = last["update"], last["best"], last["elapsed"]
        if steps < last["steps"]:
            # The recursive cosine schedule keeps the current LR at the
            # checkpoint, and reaches zero at the revised final update.
            runner.sched.T_max = steps
            print(
                "replanned",
                last["steps"],
                steps,
                offset,
                runner.opt.param_groups[0]["lr"],
                flush=True,
            )
    print(
        dict(seed=seed, steps=steps, offset=offset, val=len(val["z"]), val_seed=VAL_SEED),
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=1) as pool, (out / "progress.jsonl").open("a") as log:
        pending = pool.submit(draw, seed, offset)
        for i in range(offset, steps):
            tick = time.perf_counter()
            cpu, gen, hist = pending.result()
            if i + 1 < steps:
                pending = pool.submit(draw, seed, i + 1)
            d = prepare({k: v.cuda(non_blocking=True) for k, v in cpu.items()})
            if runner.graph is None:
                runner.capture({k: v[:MICRO] for k, v in d.items()})
            row = runner.update(d)
            del d
            row.update(
                update=i + 1,
                seconds=time.perf_counter() - tick,
                generation=gen,
                hist=hist,
                truth_frozen=int((~cpu["valid"][:, -1]).sum()),
            )
            del cpu
            if (i + 1) % EPOCH_SIZE == 0:
                before = time.perf_counter()
                v, counts = evaluate(runner.net, val)
                row.update(val=v, val_counts=counts, val_seconds=time.perf_counter() - before)
                ckpt = dict(
                    net=runner.net.state_dict(),
                    config=runner.net.config(),
                    seed=seed,
                    steps=steps,
                    update=i + 1,
                    val=v,
                )
                if (i + 1) % (5 * EPOCH_SIZE) == 0 or i + 1 == steps:
                    save(out / f"update-{i + 1}.pt", ckpt)
                    if v < best:
                        best = v
                        save(out / "best.pt", ckpt)
                save(
                    out / "last.pt",
                    dict(
                        **ckpt,
                        optimizer=runner.opt.state_dict(),
                        scheduler=runner.sched.state_dict(),
                        best=best,
                        elapsed=elapsed + time.perf_counter() - start,
                    ),
                )
            row["elapsed"] = elapsed + time.perf_counter() - start
            print(json.dumps(row), file=log, flush=True)
            print(json.dumps(row), flush=True)
    assert (out / "best.pt").is_file()
    (out / "DONE").write_text(
        json.dumps(dict(steps=steps, best=best, seconds=elapsed + time.perf_counter() - start))
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("timing", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--shorten-to", type=int)
    a = p.parse_args()
    assert (a.timing / "DONE").exists() and not (a.out / "DONE").exists()
    steps = plan(json.loads((a.timing / "budget.json").read_text()))
    if a.shorten_to is not None:
        assert a.resume and 0 < a.shorten_to <= steps and a.shorten_to % EPOCH_SIZE == 0
        steps = a.shorten_to
    with torch.cuda.stream(torch.cuda.Stream()):
        fit(a.out, a.seed, steps, a.resume)
