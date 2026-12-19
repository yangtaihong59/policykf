"""Reconstruct the failing pilot's forcing, initial error, labels and noise in a 40-D ring."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from policykf_bench.l96.lorenz import TRAIN_SEED, rk4, training
from policykf_bench.l96.model import (
    WINDOW,
    D,
    T,
    chunk,
    clip,
    initial,
    loss_terms,
    model,
    prepare,
    run_window,
)


def pilot_data(keep, i):
    families, d = training(TRAIN_SEED, i, 32, return_forcing=True)
    forcing = d.pop("forcing")[:, :, :D]
    with np.load(keep / f"train-preview-{i}.npz") as old:
        np.testing.assert_array_equal(families, old["family"])
        for k, v in d.items():
            np.testing.assert_array_equal(v, old[k])
    d = {k: (v[..., :D].copy() if v.shape[-1] == 100 else v) for k, v in d.items()}
    x = d["x_true"]
    noise = d["z"] - x
    for t in range(1, T):
        x[:, t] = rk4(x[:, t - 1], forcing[:, t])
    d["z"] = np.where(
        (families == "replacement")[:, None, None] & d["meas_contam"], 100.0, x + noise
    )
    d["push"] *= np.linalg.norm(training_push(keep, i), axis=1, keepdims=True) / np.linalg.norm(
        d["push"], axis=1, keepdims=True
    )
    return families, d


def training_push(keep, i):
    with np.load(keep / f"train-preview-{i}.npz") as old:
        return old["push"]


def replay(keep):
    torch.manual_seed(TRAIN_SEED)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    print(net.config(), sum(p.numel() for p in net.parameters()))
    for i in range(2):
        f, arr = pilot_data(keep, i)
        if i:
            assert f[27] == "F13"
            arr = {k: v[27:28] for k, v in arr.items()}
            print(f[27], arr["r_scale"][0, 83:107, 0], arr["push_t"])
        d = prepare({k: torch.from_numpy(v) for k, v in arr.items()})
        state = initial(net, d)
        opt.zero_grad()
        stats = []
        value = 0.0
        for start in range(0, T, WINDOW):
            sub = chunk(d, start)
            state, rows = run_window(net, state, sub)
            loss, n = loss_terms(rows, sub)
            assert all(v.isfinite().all() for v in (*state, *rows, loss))
            loss.backward()
            value += loss.item()
            stats.append(n)
            if i:
                for t in range(WINDOW):
                    print(
                        start + t,
                        float(rows[0][0, t].detach().abs().max()),
                        float(torch.linalg.eigvalsh(rows[1][0, t].detach()).min()),
                        rows[-1][0, t].tolist(),
                    )
            del rows, loss
        counts = torch.stack(stats).sum(0).tolist()
        assert counts[-2:] == [0, 0]
        print(json.dumps(dict(batch=i, loss=value, counts=counts, grad_norm=clip(net))))
        opt.step()
        assert all(v.isfinite().all() for v in net.parameters())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keep", type=Path)
    replay(p.parse_args().keep)
