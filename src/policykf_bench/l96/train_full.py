"""Full-covariance Lorenz-96 PolicyKF training and computational budget measurement."""

import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
import torch

from policykf.core.features import (
    evidence_features,
    evidence_init,
    evidence_threshold,
    evidence_update,
)
from policykf.core.net import PolicyKFNet
from policykf.train.loop import CAL_PREFIXES, push_label_weight
from policykf.train.loss import LossWeights, policykf_loss
from policykf_bench.l96.lorenz import DT, TRAIN_SEED, D, rk4, training


def initial(net, d):
    x = d["x0"]
    B = len(x)
    zeros = lambda n: x.new_zeros((B, n))
    return (
        x,
        d["var0"][..., None] * torch.eye(D, device=x.device, dtype=x.dtype),
        net.init_hidden(B, x.device),
        zeros(2),
        zeros(D),
        evidence_init(B, D, x.device),
        zeros(2 * D + 3),
        None,
    )


def window(net, state, d, start, length, guard=False):
    x, P, h, s, b, ev, prev, zprev = state
    I = torch.eye(D, dtype=x.dtype, device=x.device)
    rows = []
    for t in range(start, start + length):
        z = d["z"][:, t]
        xp, J = rk4(x, tangent=True)
        q, r = s.exp().split(1, dim=-1)
        prior = J @ P @ J.mT + I * (DT**2 * q[..., None])
        S = prior + r[..., None] * I
        nu = z - xp
        L = torch.linalg.cholesky(S)
        u = torch.linalg.solve_triangular(L, nu.unsqueeze(-1), upper=False).squeeze(-1)
        nis = u.square().sum(-1, keepdim=True)
        ev = evidence_update(ev, nis, evidence_threshold(D))
        dz = torch.zeros_like(z) if zprev is None else nu - (zprev - x)
        feat = torch.cat(
            (
                u.asinh(),
                nis.log1p(),
                S.diagonal(dim1=-2, dim2=-1).log(),
                prior.diagonal(dim1=-2, dim2=-1).log(),
                prev,
                dz,
                evidence_features(ev),
            ),
            -1,
        )
        a, h = net(feat.float(), h)
        al = a.log_alpha.double().clamp_min(0.0)
        ll = a.log_lam.double()
        s = s + (a.log_s.double() - s) / 20.0
        b = (b + a.db_tilde.double()).clamp(-net.bias_clip, net.bias_clip)
        A = prior * al.exp()[..., None]
        R = (s[:, 1:] - ll).exp()
        if guard:
            diag = A.diagonal(dim1=-2, dim2=-1)
            bound = (nu - b).square() / 100**2 - diag
            change = (bound > s[:, 1:].exp()) & (bound > R)
            R = torch.where(change, bound, R)
            ll = torch.where(change, s[:, 1:] - R.log(), ll)
        K = torch.linalg.solve(A + torch.diag_embed(R), A).mT
        x = xp + (K @ (nu - b).unsqueeze(-1)).squeeze(-1)
        # P+ = K R for identity observations.
        P = K * R[:, None, :]
        P = (P + P.mT) * 0.5
        prev = torch.cat((ll, al, b, s), -1)
        zprev = z
        rows.append((x, P, ll.exp(), ll, al, s.exp(), a.log_gamma.double()))
        if "push_t" in d:
            hit = d["push_t"] == t
            x = x + hit[:, None] * d["push"]
            P = P * torch.where(hit, d["shrink"], 1.0)[:, None, None]
    state = (x, P, h, s, b, ev, prev, zprev)
    fields = ("x", "P", "lam_act", "log_lam", "log_alpha", "s", "log_gamma")
    return tuple(v.detach() for v in state), SimpleNamespace(
        **{k: torch.stack(col, 1) for k, col in zip(fields, zip(*rows))}
    )


def backward(net, d, scale=1.0, cal_scale=1.0):
    state = initial(net, d)
    labels = push_label_weight(d, 20)
    total = 0.0
    for t in range(0, 400, 100):
        state, out = window(net, state, d, t, 100)
        subset = {
            k: d[k][:, t : t + 100]
            for k in ("x_true", "q_scale", "r_scale", "meas_contam", "proc_contam")
        }
        loss, parts = policykf_loss(
            out,
            subset,
            LossWeights(cal=cal_scale),
            nll="robust",
            mse_reference=100.0,
            cal_mask=d["cal_mask"],
            label_weight=labels[:, t : t + 100],
            blocks=[0] * D,
        )
        (scale * loss).backward()
        total += parts["total"]
        del out, loss
    return total * scale


def pilot(batch):
    torch.manual_seed(TRAIN_SEED)
    net = PolicyKFNet(32, lorenz=True, feature_p_ref_diag=(1.0,) * D).cuda()
    groups = [
        [p for n, p in net.named_parameters() if n.startswith(CAL_PREFIXES) == flag]
        for flag in (True, False)
    ]
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    print(
        torch.cuda.get_device_name(),
        sum(p.numel() for p in net.parameters()),
        net.gru.input_size,
        flush=True,
    )
    for i in range(3):
        f, arr = training(TRAIN_SEED, i, batch)
        d = {k: torch.from_numpy(v).cuda() for k, v in arr.items()}
        torch.cuda.synchronize()
        t = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = backward(net, d)
        norms = [
            float(torch.nn.utils.clip_grad_norm_(g, 1.0, error_if_nonfinite=True)) for g in groups
        ]
        if not np.isfinite(loss):
            raise ValueError("nonfinite training loss")
        opt.step()
        torch.cuda.synchronize()
        sec = time.perf_counter() - t
        print(
            json.dumps(
                dict(
                    i=i,
                    batch=batch,
                    T=400,
                    seconds=sec,
                    loss=loss,
                    norms=norms,
                    families=sorted(set(f)),
                    GB=torch.cuda.max_memory_allocated() / 1e9,
                    hours=sec * 6400 * (2048 / batch) / 3600,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-batch", type=int, choices=(8, 16, 32, 64), required=True)
    pilot(parser.parse_args().pilot_batch)
