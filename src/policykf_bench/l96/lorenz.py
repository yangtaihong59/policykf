"""ICML 2024 §4.3. One forcing vector per RK4 interval, shared by its four stages."""

import numpy as np
import torch

from policykf.datagen.data import train_mix
from policykf.datagen.model import TrackModel
from policykf.datagen.noise import noisegen, noiseset

D, DT, STEPS = 100, 0.05, 1000
SEED = 2026121353
TRAIN_SEED = 2026121351
MIX = {f: 0.9 * p for f, p in train_mix("balanced_persistence_f10m_v1").items()}
MIX["replacement"] = 0.1


def rk4(x, noise=0.0, *, tangent=False):
    """Exact derivative of the discrete RK4 map with respect to x (when requested)."""
    xp = torch if isinstance(x, torch.Tensor) else np
    if tangent:
        I = (
            torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
            if xp is torch
            else np.eye(x.shape[-1])
        )

    def rhs(y, J):
        a = xp.roll(y, -1, -1) - xp.roll(y, 2, -1)
        b = xp.roll(y, 1, -1)
        v = a * b - y + 8.0 + noise
        if not tangent:
            return v, 0.0
        G = (
            (xp.roll(J, -1, -2) - xp.roll(J, 2, -2)) * b[..., None]
            + xp.roll(J, 1, -2) * a[..., None]
            - J
        )
        return v, G

    J0 = I if tangent else 0.0
    a, A = rhs(x, J0)
    b, B = rhs(x + DT / 2 * a, J0 + DT / 2 * A)
    c, C = rhs(x + DT / 2 * b, J0 + DT / 2 * B)
    d, E = rhs(x + DT * c, J0 + DT * C)
    y = x + (DT / 6) * (a + 2 * b + 2 * c + d)
    return (y, I + (DT / 6) * (A + 2 * B + 2 * C + E)) if tangent else y


def simulate(rng, forcing, *, valid=None, cap=None):
    x = np.empty_like(forcing)
    x[:, 0] = rng.standard_normal(x[:, 0].shape)
    for t in range(1, x.shape[1]):
        predicted = rk4(x[:, t - 1], forcing[:, t])
        if valid is not None:
            valid[:, t] = valid[:, t - 1] & (np.abs(predicted).max(axis=-1) <= cap)
            predicted = np.where(valid[:, t, None], predicted, x[:, t - 1])
        x[:, t] = predicted
    if not np.isfinite(x).all():
        raise FloatingPointError("nonfinite Lorenz truth")
    return x


def evaluation(i, seed=SEED, *, dim=D, clean=False):
    rng = np.random.default_rng([seed, i])
    x = simulate(rng, rng.standard_normal((1, STEPS, dim)))[0]
    y = x + rng.standard_normal(x.shape)
    mask = rng.random(x.shape) < (0.0 if clean else 0.001)
    return dict(x=x, z=np.where(mask, 100.0, y), mask=mask)


def training(seed, index, batch, steps=400, *, dim=D, return_forcing=False, cap=None, family=None):
    """15-family prior plus exact replacement. Process noise acts on the forcing."""
    rng = np.random.default_rng([seed, index])
    I = np.eye(dim)
    model = TrackModel(I, I, I, I, I, np.zeros(dim), DT, dim, dim)
    families = (
        rng.choice(list(MIX), size=batch, p=list(MIX.values()))
        if family is None
        else np.full(batch, family)
    )
    w = np.empty((batch, steps, dim))
    out = {k: np.empty_like(w) for k in ("z", "q_scale", "r_scale")}
    out["meas_contam"] = np.empty(w.shape, bool)
    out["proc_contam"] = np.empty(w.shape[:2], bool)
    for f in np.unique(families):
        ids = families == f
        n = int(ids.sum())
        specs = [noiseset("F9" if f == "replacement" else f, rng, model, steps) for _ in range(n)]
        sample = noisegen(specs, model, steps, n, rng)
        w[ids] = sample.w
        out["z"][ids] = sample.v
        for key in ("q_scale", "r_scale", "meas_contam", "proc_contam"):
            out[key][ids] = getattr(sample, key)
    if cap is not None:
        out["valid"] = np.ones((batch, steps), dtype=bool)
    out["x_true"] = simulate(rng, w, valid=out.get("valid"), cap=cap)
    out["z"] += out["x_true"]
    ids = families == "replacement"
    mask = rng.random(out["z"][ids].shape) < 0.001
    out["z"][ids] = np.where(mask, 100.0, out["z"][ids])
    out["meas_contam"][ids] = mask
    out["cal_mask"] = families != "F5"
    # Isotropic P0, with the nominal unit standard deviation as anchor.
    sigma = np.exp(rng.uniform(np.log(0.3), np.log(30.0), (batch, 1)))
    sigma[rng.permutation(batch)[: batch // 4]] = 1.0
    out["var0"] = sigma**2
    out["x0"] = out["x_true"][:, 0] + sigma * rng.standard_normal((batch, dim))
    out["push_t"] = np.where(rng.random(batch) < 0.03, rng.integers(50, 351, batch), -1)
    u = rng.standard_normal((batch, dim))
    out["push"] = (
        u
        / np.linalg.norm(u, axis=1, keepdims=True)
        * np.exp(rng.uniform(np.log(2.0), np.log(20.0), (batch, 1)))
    )
    out["shrink"] = np.where(
        rng.random(batch) < 0.5, np.exp(rng.uniform(np.log(0.01), 0.0, batch)), 1.0
    )
    if return_forcing:
        out["forcing"] = w
    return families, out
