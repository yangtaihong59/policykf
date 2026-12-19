"""Paired, closed-loop action interventions on the fixed 40-D validation set."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from policykf.core.net import NetOut, net_from_config
from policykf.datagen.data import val_families
from policykf.train.loop import CAL_PREFIXES
from policykf.train.loss import nll_value
from policykf_bench.l96.fit import validation
from policykf_bench.l96.lorenz import rk4
from policykf_bench.l96.model import (
    CAP,
    GRAD_SCALE,
    SEED,
    D,
    T,
    chunk,
    diag,
    initial,
    loss_terms,
    model,
    prepare,
    run_window,
    step,
)

FAMILIES = val_families("balanced_persistence_f10m_v1")
HEADS = ("lam", "alpha", "b", "s")


class Actions:
    """Turn omitted actions into identity before accumulation and recurrent feedback."""

    def __init__(self, net, keep=()):
        self.net = net
        self.keep = keep
        self.bias_clip = 50.0 if net is None else net.bias_clip
        self.leaky_bias = net is not None and net.leaky_bias

    def init_hidden(self, batch, device):
        if self.net is None:
            return torch.zeros(batch, 0, device=device)
        return self.net.init_hidden(batch, device)

    def __call__(self, feat, h):
        if self.net is None:
            zero = lambda width: feat.new_zeros(len(feat), width)
            return NetOut(zero(D), zero(1), zero(D), zero(2), zero(1)), h
        a, h = self.net(feat, h)
        fields = ("log_lam", "log_alpha", "db_tilde", "log_s")
        return replace(
            a,
            **{
                k: torch.zeros_like(getattr(a, k))
                for k, name in zip(fields, HEADS)
                if name not in self.keep
            },
        ), h


@torch.no_grad()
def _rollout(net, data, details):
    state = initial(net, data)
    eye = torch.eye(D, dtype=data["z"].dtype, device=state[0].device)
    mse, flags, actions = [], [], []
    for z, truth in zip(data["z"].unbind(1), data["x_true"].unbind(1)):
        state, row = step(net, state, z, eye)
        mse.append((row[0] - truth).square().mean(-1))
        flags.append(row[-1])
        if details:
            actions.append(
                torch.cat(
                    (
                        row[2].exp().amin(-1, True),
                        row[3].exp(),
                        state[4].abs().amax(-1, True),
                        row[4],
                    ),
                    -1,
                )
            )
    return (
        torch.stack(flags, 1),
        torch.stack(mse, 1).mean(1).sqrt(),
        torch.stack(actions, 1) if details else None,
    )


@torch.no_grad()
def score(net, data, *, details=False):
    """Retain the original validation batch shapes. Include frozen tails in RMSE."""
    parts = [
        _rollout(net, {k: v[j : j + 256] for k, v in data.items()}, details)
        for j in range(0, len(data["z"]), 256)
    ]
    flags, errors, actions = zip(*parts)
    status = torch.cat(flags)
    counts = status.sum((0, 1)).tolist()
    rmse = torch.cat(errors).cpu().numpy()
    if counts[-1] or not np.isfinite(rmse).all() or not data["valid"].all():
        raise FloatingPointError(counts)
    live = status[:, :, 0]
    length = live.sum(1).cpu().numpy()
    assert (status[:, :, 3].sum(1) == (live.sum(1) < T).long()).all()
    metrics = dict(
        cap=counts[3],
        median=float(np.median(rmse)),
        counts=counts,
        families=dict(zip(FAMILIES, (length < T).reshape(len(FAMILIES), 64).sum(1).tolist())),
    )
    if details:
        a = torch.cat(actions)
        metrics.update(
            first=int((length == 0).sum()),
            median_live=float(np.median(length)),
            action_medians=a[live].median(0).values.tolist(),
            early_b=[
                float(a[:, t, 2][live[:, t]].median()) if live[:, t].any() else None
                for t in (9, 49, 99, 199, 399)
            ],
        )
    return metrics, dict(length=length, rmse=rmse)


def gradients(net, data, mode, robust):
    """Compare two disjoint, family-balanced halves on exactly the same first window."""
    grads = []
    contributions = []
    for parity in range(2):
        d = {k: v[parity::2] for k, v in data.items()}
        net.zero_grad(set_to_none=True)
        part = chunk(d, 0)
        _, rows = run_window(net, initial(net, d), part, mode=mode)
        value, counts = loss_terms(rows, part, robust=robust)
        if any(counts[-2:].tolist()) or not value.isfinite():
            raise FloatingPointError(counts)
        (value * GRAD_SCALE).backward()
        g = (
            torch.cat(
                [
                    p.grad.flatten()
                    for k, p in net.named_parameters()
                    if not k.startswith(CAL_PREFIXES)
                ]
            ).double()
            / GRAD_SCALE
        )
        if not g.isfinite().all():
            raise FloatingPointError("gradient probe")
        grads.append(g)
        with torch.no_grad():
            x, P, _, _, _, lg, flags = rows
            L = torch.linalg.cholesky(P)
            e = part["x_true"] - x
            m = torch.linalg.solve_triangular(L, e[..., None], upper=False).square().sum((-1, -2))
            ld = 2.0 * diag(L).log().sum(-1)
            cal = nll_value(
                m * (-lg[..., 0]).exp(), ld + D * lg[..., 0], D, "robust" if robust else "gaussian"
            )
            mse = e.square().log1p().sum(-1) if robust else e.square().sum(-1) / 100
            losses = torch.stack(
                (mse, cal * part["cal_weight"][:, None], nll_value(m, ld, D, "robust")), -1
            )
            contributions.append((losses * flags[..., :1]).sum(1))
        del rows, value, x, P, lg, flags
    a, b = grads
    terms = torch.cat(contributions)
    sums = terms.sum(0)
    return dict(
        mode=mode,
        robust=robust,
        norms=[a.norm().item(), b.norm().item()],
        cosine=float(torch.dot(a, b) / (a.norm() * b.norm())),
        mean_terms=terms.mean(0).tolist(),
        top9_share=(terms.topk(9, dim=0).values.sum(0) / sums).tolist(),
    )


def diagnose(old, base):
    out = base / "diagnosis"
    out.mkdir()
    torch.manual_seed(SEED)
    data = prepare({k: v.cuda() for k, v in validation().items()})
    first = rk4(data["x0"]).abs().amax(1) > CAP
    assert len(first) == 896 and data["valid"].all()
    reference = None
    for label, path in [
        ("nominal", None),
        ("init", None),
        ("32", base / "replay/update-32.pt"),
        ("192", base / "replay/update-192.pt"),
        ("last", old / "fit/last.pt"),
    ]:
        net = None if label == "nominal" else model().cuda().eval()
        cases = {"all": HEADS}
        if path:
            ckpt = torch.load(path, weights_only=True, map_location="cpu")
            label = str(ckpt["update"])
            net = net_from_config(ckpt["config"]).cuda().eval()
            net.load_state_dict(ckpt["net"])
            for name in HEADS:
                cases[f"only_{name}"] = (name,)
                cases[f"no_{name}"] = tuple(h for h in HEADS if h != name)
        for case, keep in cases.items():
            policy = net if case == "all" and net is not None else Actions(net, keep)
            metrics, rows = score(policy, data, details=True)
            assert np.all(rows["length"][first.cpu().numpy()] == 0)
            if net is None:
                reference = rows
            if label == "init":
                for k in rows:
                    np.testing.assert_array_equal(reference[k], rows[k])
            key = f"{label}-{case}"
            np.savez(out / f"{key}.npz", **rows)
            (out / f"{key}.json").write_text(json.dumps(metrics, indent=2))
            print(key, json.dumps(metrics), flush=True)
        if net is not None:
            results = [
                gradients(net, data, mode, robust)
                for mode, robust in (
                    ("full", False),
                    ("short", False),
                    ("detach", False),
                    ("detach", True),
                )
            ]
            (out / f"{label}-grad.json").write_text(json.dumps(results, indent=2))
            print(label, results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("base", type=Path)
    args = p.parse_args()
    diagnose(args.old, args.base)
