"""Use the third-round evaluation path and cross-check every holdout trajectory."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from policykf_bench.l96.diagnose import Actions, _rollout
from policykf_bench.l96.families import datasets, fingerprint, paired_predictions, summarize
from policykf_bench.l96.holdout import SETS, dataset, groups, save, write
from policykf_bench.l96.policy import load


@torch.no_grad()
def check(agent, batches, mse, counts):
    # Independent per-step accumulation from the checkpoint selection implementation.
    flags, scores = [], []
    for g in batches:
        for j in range(0, len(g["z"]), 256):
            d = {k: v[j : j + 256].cuda() for k, v in g.items()}
            status, rmse, _ = _rollout(agent, d, False)
            flags.append(status.sum(1))
            scores.append(rmse)
    ref = torch.cat(scores).cpu().numpy()
    np.testing.assert_array_equal(torch.cat(flags).cpu().numpy(), counts)
    actual = mse.mean(1).sqrt().cpu().numpy()
    np.testing.assert_allclose(actual, ref, rtol=1e-12, atol=0.0)
    return float(abs(actual - ref).max())


def evaluate(base):
    # Paper numbers were generated on a single RTX 5090; audit logs the actual device without pinning a GPU index.
    assert torch.cuda.device_count() >= 1
    props = torch.cuda.get_device_properties(0)
    uuid = f"GPU-{props.uuid}"
    source = base.parent / "l96-40c"
    weight = hashlib.sha256((source / "fit/best.pt").read_bytes()).hexdigest()
    assert weight == json.loads((source / "audit.json").read_text())["best_sha256"]
    net = load(source, "cuda")
    assert net.leaky_bias and not net.training
    audit = dict(uuid=uuid, device=props.name, weight=weight, torch=torch.__version__)
    for split in ("val15", "test"):
        if split == "val15":
            batches = list(datasets())
        else:
            data, sha = dataset(base, split)
            batches = groups(data, SETS[split][1])
            assert fingerprint(batches) == sha
        audit[split] = {"sha": fingerprint(batches)}
        for name, agent in (("EKF", Actions(None)), ("PolicyKF", net)):
            mse, counts = paired_predictions(agent, batches)
            row = summarize(mse.cpu().numpy(), counts[:, 1:4])
            if split == "val15":
                with np.load(source / f"val15-{name}.npz") as old:
                    assert old["sha"] == audit[split]["sha"]
                    for key in row:
                        np.testing.assert_array_equal(row[key], old[key])
                diff = 0.0
            else:
                diff = check(agent, batches, mse, counts)
                save(base / f"{name}.npz", **row, sha=sha, length=counts[:, 0])
            audit[split][name] = dict(n=len(counts), counts=counts.sum(0).tolist(), max_error=diff)
            print(split, name, audit[split][name], flush=True)
    write(base / "numerics.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    evaluate(parser.parse_args().base.resolve())
