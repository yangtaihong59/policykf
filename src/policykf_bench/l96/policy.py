"""Paired 40-D PolicyKF inference on a validation-selected checkpoint."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from policykf.core.net import net_from_config
from policykf_bench.l96.model import D, initial, step
from policykf_bench.l96.splits import SPLITS


def load(base, device):
    assert (base / "fit/DONE").exists()
    best = torch.load(base / "fit/best.pt", map_location="cpu", weights_only=True)
    net = net_from_config(best["config"])
    net.load_state_dict(best["net"])
    print("validation selection", best["seed"], best["update"], best["val"], flush=True)
    return net.to(device).eval()


@torch.no_grad()
def predict(net, z, *, init=None):
    n = len(z)
    if init is None:
        init = dict(x0=z.new_zeros(n, D), var0=z.new_ones(n, 1))
    state = initial(net, init)
    eye = torch.eye(D, dtype=z.dtype, device=z.device)
    estimates = []
    counts = torch.zeros((n, 5), device=z.device, dtype=torch.long)
    for y in z.unbind(1):
        state, row = step(net, state, y, eye)
        estimates.append(row[0])
        counts.add_(row[-1])
    return torch.stack(estimates, 1), counts


def data(base, split):
    return torch.from_numpy(
        np.stack([np.load(base / split / f"{i}.npz")["z"] for i in range(SPLITS[split][1])])
    )


def evaluate(base):
    dest = base / "policy"
    dest.mkdir()
    net = load(base, "cuda")
    predict(net, data(base, "preview").cuda()[:, :25])
    rows = {}
    for split in ("eval", "clean"):
        z = data(base, split).cuda()
        torch.cuda.synchronize()
        start = time.perf_counter()
        pred, counts = predict(net, z)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert not counts[:, 4].any() and pred.isfinite().all()
        rows[split] = dict(seconds=elapsed, flags=counts.sum(0).tolist())
        for i, (x, c) in enumerate(zip(pred.cpu().numpy(), counts.cpu().numpy())):
            np.savez(dest / f"{split}-{i}.npz", pred=x, flags=c[1:4])
        print(split, rows[split], flush=True)
    (dest / "DONE").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    evaluate(p.parse_args().base)
