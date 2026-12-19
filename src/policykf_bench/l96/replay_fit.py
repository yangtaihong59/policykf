"""Replay missing snapshots under the original schedule, checking against the retained log."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from policykf_bench.l96.budget import MICRO, Update, draw
from policykf_bench.l96.fit import evaluate, save, validation
from policykf_bench.l96.model import SEED, prepare


def replay(old, out):
    out.mkdir()
    history = [json.loads(line) for line in (old / "progress.jsonl").read_text().splitlines()]
    anchor = torch.load(old / "update-160.pt", weights_only=True, map_location="cpu")
    runner = Update(SEED, anchor["steps"])
    val = validation()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(draw, SEED, 0)
        for i, ref in enumerate(history[:192]):
            assert ref["update"] == i + 1
            cpu, _, hist = pending.result()
            if i + 1 < 192:
                pending = pool.submit(draw, SEED, i + 1)
            data = prepare({k: v.cuda(non_blocking=True) for k, v in cpu.items()})
            if runner.graph is None:
                runner.capture({k: v[:MICRO] for k, v in data.items()})
            row = runner.update(data)
            del data, cpu
            row.update(update=i + 1, hist=hist)
            if "val" in ref:
                row["val"], row["val_counts"] = evaluate(runner.net, val)
            if i + 1 == anchor["update"]:
                row["anchor_exact"] = all(
                    torch.equal(v.cpu(), anchor["net"][k])
                    for k, v in runner.net.state_dict().items()
                )
            diff = [
                k
                for k in row
                if k in ref
                and k not in ("peak_GB", "forward_backward", "optimizer")
                and ref[k] != row[k]
            ]
            print(json.dumps(dict(**row, diff=diff)), flush=True)
            if "val" in ref:
                save(
                    out / f"update-{i + 1}.pt",
                    dict(
                        net=runner.net.state_dict(),
                        config=runner.net.config(),
                        update=i + 1,
                        seed=SEED,
                        val=row["val"],
                    ),
                )
            if diff or not row.get("anchor_exact", True):
                raise ValueError(f"replay mismatch at {i + 1}: {diff}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        replay(args.old, args.out)
