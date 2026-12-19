"""Screen stability fixes on the original validation split, then gate the full run."""

import argparse
import gc
import json
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from policykf_bench.l96.budget import MICRO, Update, draw
from policykf_bench.l96.diagnose import Actions, score
from policykf_bench.l96.fit import save, validation
from policykf_bench.l96.model import SEED, prepare

VARIANTS = {
    "abc": dict(mode="detach", scaled=True, robust=True),
    "short_bc": dict(mode="short", scaled=True, robust=True),
    "bc": dict(mode="full", scaled=True, robust=True),
    "ac": dict(mode="detach", scaled=False, robust=True),
    "ab": dict(mode="detach", scaled=True, robust=False),
}
SCREEN_STEPS = 128
CHECK = 160
PATIENCE = 5
LEAKY_STEPS = 1440


def key(m):
    return m["cap"], m["median"]


def passes(m, nominal):
    c, r = key(m)
    c0, r0 = key(nominal)
    return (c < c0 and 10 * c <= 9 * c0 and r <= r0) or (c <= c0 and r <= 0.95 * r0)


def period(rows):
    mean = float(np.mean([r["seconds"] for r in rows[3:]]))
    val = float(np.mean([r["val_seconds"] for r in rows if "val_seconds" in r]))
    return min(6400, int(0.92 * 28800 / (CHECK * mean + val)) * CHECK)


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def select(base):
    nominal = read(base / "diagnosis/nominal-all.json")
    eligible = []
    results = []
    for name in VARIANTS:
        path = base / name
        result = read(path / "complete.json")
        assert result["steps"] == SCREEN_STEPS and result["seconds"] < 2400
        rows = records(path / "progress.jsonl")
        assert [r["update"] for r in rows] == list(range(1, SCREEN_STEPS + 1))
        assert [r["update"] for r in rows if "val" in r] == list(range(32, SCREEN_STEPS + 1, 32))
        for row in rows:
            if "val" in row:
                item = dict(name=name, update=row["update"], **row["val"])
                results.append(item)
                if passes(item, nominal):
                    eligible.append(item)
    winner = min(eligible, key=lambda r: (*key(r), r["update"]), default=None)
    steps = period(records(base / winner["name"] / "progress.jsonl")) if winner else 0
    return dict(nominal=nominal, candidates=results, winner=winner, planned=steps)


def improves(metrics, best, cap_limit=None):
    if cap_limit is None:
        return best is None or key(metrics) < key(best)
    return metrics["cap"] <= cap_limit and (best is None or metrics["median"] < best["median"])


def train(out, name, steps, val, formal, *, cap_limit=None):
    start = time.perf_counter()
    out.mkdir()
    torch.cuda.reset_peak_memory_stats()
    opts = VARIANTS[name] if cap_limit is None else dict(VARIANTS["short_bc"], leaky_bias=True)
    runner = Update(SEED, steps, **opts)
    interval = CHECK if formal else 32
    best = None
    stale = 0
    print(dict(name=name, seed=SEED, planned=steps, interval=interval, **opts), flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool, (out / "progress.jsonl").open("x") as log:
        pending = pool.submit(draw, SEED, 0)
        for i in range(1, steps + 1):
            tick = time.perf_counter()
            cpu, gen, hist = pending.result()
            if i < steps:
                pending = pool.submit(draw, SEED, i)
            d = prepare({k: v.cuda(non_blocking=True) for k, v in cpu.items()})
            if runner.graph is None:
                runner.capture({k: v[:MICRO] for k, v in d.items()})
            row = runner.update(d)
            row.update(
                update=i,
                name=name,
                seconds=time.perf_counter() - tick,
                generation=gen,
                hist=hist,
                truth_frozen=int((~cpu["valid"][:, -1]).sum()),
            )
            del d, cpu
            if i % interval == 0:
                before = time.perf_counter()
                metrics, tracks = score(runner.net.eval(), val)
                runner.net.train()
                row.update(val=metrics, val_seconds=time.perf_counter() - before)
                np.savez(out / f"val-{i}.npz", **tracks)
                ckpt = dict(
                    net=runner.net.state_dict(),
                    config=runner.net.config(),
                    seed=SEED,
                    steps=steps,
                    update=i,
                    val=metrics,
                    name=name,
                    options=opts,
                )
                save(out / f"update-{i}.pt", ckpt)
                if improves(metrics, best, cap_limit):
                    best = dict(update=i, **metrics)
                    save(out / "best.pt", ckpt)
                    stale = 0
                else:
                    stale += 1
                row["stale"] = stale
                if formal:
                    save(
                        out / "last.pt",
                        dict(
                            **ckpt,
                            optimizer=runner.opt.state_dict(),
                            scheduler=runner.sched.state_dict(),
                            best=best,
                            stale=stale,
                            elapsed=time.perf_counter() - start,
                        ),
                    )
            row["elapsed"] = time.perf_counter() - start
            line = json.dumps(row, allow_nan=False)
            print(line, file=log, flush=True)
            print(line, flush=True)
            if formal and stale >= PATIENCE:
                break
    result = dict(
        name=name,
        planned=steps,
        steps=i,
        best=best,
        seconds=time.perf_counter() - start,
        early_stop_v1=formal and stale >= PATIENCE,
    )
    if cap_limit is not None:
        result["cap_limit"] = cap_limit
    write(out / ("DONE" if formal and best is not None else "complete.json"), result)
    print(json.dumps(result), flush=True)


def main(base, formal, leaky=False):
    start = time.monotonic()
    if leaky:
        if (base / "fit").exists() or (base / "nominal.json").exists():
            raise FileExistsError(base)
        signal.alarm(14340)
    val = prepare({k: v.cuda() for k, v in validation().items()})
    if leaky:
        nominal, tracks = score(Actions(None), val)
        write(base / "nominal.json", nominal)
        np.savez(base / "nominal.npz", **tracks)
        print("nominal", nominal, flush=True)
        if nominal["cap"] != 39 or len(tracks["rmse"]) != 896:
            raise ValueError("nominal validation differs from the registered reference")
        train(base / "fit", "leaky_short_bc", LEAKY_STEPS, val, True, cap_limit=nominal["cap"] + 2)
    elif formal:
        selection = select(base)
        if selection != read(base / "selection.json") or not selection["winner"]:
            raise ValueError("formal training requires a verified validation win")
        assert 0 < selection["planned"] <= 6400
        signal.alarm(int(28770 - (time.monotonic() - start)))
        train(base / "fit", selection["winner"]["name"], selection["planned"], val, True)
    else:
        if (base / "selection.json").exists():
            raise FileExistsError(base / "selection.json")
        for name in VARIANTS:
            seconds = min(2370, int(8970 - (time.monotonic() - start)))
            if seconds < 1:
                raise TimeoutError("screening budget")
            signal.alarm(seconds)
            train(base / name, name, SCREEN_STEPS, val, False)
            gc.collect()
            torch.cuda.empty_cache()
        selection = select(base)
        write(base / "selection.json", selection)
        write(base / "screen-time.json", dict(seconds=time.monotonic() - start))
        print("winner", selection["winner"], "formal updates", selection["planned"], flush=True)
    signal.alarm(0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--formal", action="store_true")
    mode.add_argument("--leaky", action="store_true", help="run the registered third round")
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args.base, args.formal, args.leaky)
