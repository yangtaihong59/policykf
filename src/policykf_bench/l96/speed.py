"""Single-thread CPU timing and FP64 batched GPU throughput, same paired inputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.stats import chi2

from policykf_bench.l96.filters import track
from policykf_bench.l96.lorenz import DT, rk4
from policykf_bench.l96.model import CAP, D, diag, protect
from policykf_bench.l96.policy import data, load, predict


def robust(x, P, y, method, p, I):
    hub = method == "Huber"
    if hub:
        root = torch.linalg.cholesky(P.flip(-1, -2)).flip(-1, -2)
    else:
        nu, tau = p["nu"], p["tau"]
        precision = torch.linalg.inv(P)
    A, r, previous = P, torch.ones_like(x), x
    lower = torch.full_like(x[:, :1], DT**2)
    active = torch.ones_like(lower, dtype=torch.bool)
    post = P
    for _ in range(50):
        K = torch.linalg.solve(A + torch.diag_embed(r), A).mT
        U = I - K
        xt = torch.where(active, x + (K @ (y - x)[..., None])[..., 0], previous)
        candidate, _ = protect(
            U @ A @ U.mT + (K * r[:, None, :]) @ K.mT,
            1.0 / (1.0 / lower + 1.0 / r.amin(-1, True)),
            I,
        )
        post = torch.where(active[..., None], candidate, post)
        active = active & (
            (xt - previous).norm(dim=-1, keepdim=True) > 1.0e-16 * xt.norm(dim=-1, keepdim=True)
        )
        if not active.any():
            break
        previous = xt
        dx = (xt - x)[..., None]
        residual = y - xt
        if hub:
            gain = (
                torch.linalg.solve_triangular(root, dx, upper=True).abs() / p["gamma"]
            ).clamp_min(1.0)
            A = (root * gain.mT) @ root.mT
            r = (residual.abs() / p["gamma"]).clamp_min(1.0)
        else:
            scatter = post + dx @ dx.mT
            ksi = (nu + D) / (nu + (scatter * precision.mT).sum((-1, -2))[:, None])
            r = ((nu + (residual.square() + diag(post)).sum(-1, True)) / (nu + D)).expand_as(x)
            prior = (tau * P + ksi[..., None] * scatter) / (tau + 1.0)
            precision = torch.linalg.inv(prior)
            A = prior / ksi[..., None]
            lower = DT**2 * tau / (tau + 1.0) / ksi
    return xt, post


def batched(z, method, p):
    I = torch.eye(D, device=z.device, dtype=z.dtype)
    x = torch.zeros_like(z[:, 0])
    P = I.expand(len(x), D, D)
    lower = torch.full_like(x[:, :1], DT**2)
    live = torch.ones_like(lower, dtype=torch.bool)
    limit = chi2.ppf(p["quantile"], D) if method == "Gate" else None
    hist = []
    for y in z.unbind(1):
        xp, J = rk4(x, tangent=True)
        live = live & (xp.abs().amax(-1, True) <= CAP)
        xp = torch.where(live, xp, x)
        J = torch.where(live[..., None], J, I)
        prior, _ = protect(J @ P @ J.mT + DT**2 * I, lower, I)
        if method in ("Huber", "VB"):
            xt, post = robust(xp, prior, y, method, p, I)
        else:
            v = (y - xp)[..., None]
            r = 1.0 + v.square().sum(1) / p["c"] ** 2 if method == "IMQ" else torch.ones_like(lower)
            S = prior + I * r[..., None]
            K = torch.linalg.solve(S, prior).mT
            if limit is not None:
                keep = (v.mT @ torch.linalg.solve(S, v)) <= limit
                K = torch.where(keep, K, 0.0)
            xt = xp + (K @ v)[..., 0]
            U = I - K
            post, _ = protect(
                U @ prior @ U.mT + (K * r[..., None]) @ K.mT, 1.0 / (1.0 / lower + 1.0 / r), I
            )
        live = live & (xt.abs().amax(-1, True) <= CAP)
        x = torch.where(live, xt, x)
        P = torch.where(live[..., None], post, P)
        hist.append(x)
    return torch.stack(hist, 1)


@torch.no_grad()
def measure(base, device):
    torch.set_num_threads(1)
    net = load(base, device)
    params = json.loads((base / "frozen.json").read_text())
    z = data(base, "eval").to(device)
    z = z[:, :100].contiguous() if device == "cuda" else z[:1]
    batch, steps = z.shape[:2]
    result = {}
    for method in ("EKF", "IMQ", "Huber", "Gate", "VB", "PolicyKF"):

        def timed(y):
            if method == "PolicyKF":
                return predict(net, y)[0]
            if device == "cuda":
                return batched(y, method, params[method])
            return torch.from_numpy(track(y[0].numpy(), method, params[method])[0])[None]

        timed(z[:, :20])
        times = []
        for _ in range(3):
            if device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            x = timed(z)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(perf_counter() - start)
        assert x.isfinite().all()
        tier = "default" if method == "EKF" else "tuned"
        folder = (
            base / "controls" / f"{tier}-{method}-0.npz"
            if method != "PolicyKF"
            else base / "policy/eval-0.npz"
        )
        ref = np.load(folder)["pred"][:steps]
        err = float(np.max(abs(x[0].cpu().numpy() - ref)))
        np.testing.assert_allclose(x[0, :20].cpu().numpy(), ref[:20], atol=2.0e-4, rtol=2.0e-4)
        result[method] = dict(
            batch=batch,
            steps=steps,
            seconds=times,
            us=float(np.median(times) * 1.0e6 / batch / steps),
            max_error=err,
        )
        print(method, result[method], flush=True)
    (base / f"time-{device}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("device", choices=("cpu", "cuda"))
    a = p.parse_args()
    measure(a.base, a.device)
