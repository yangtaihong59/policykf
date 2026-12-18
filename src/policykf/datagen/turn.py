"""Discrete coordinated turn in SI units. Horizontal velocity rotates counterclockwise."""

import numpy as np
import torch


def turn(x, dt, *, jacobian=False):
    """Exact deterministic map with constant angular rate on one interval."""
    xp = torch if isinstance(x, torch.Tensor) else np
    px, u, py, v, z, w, omega = (x[..., i] for i in range(7))
    t = dt * omega
    s, c = xp.sin(t), xp.cos(t)
    small = abs(t) < 1.0e-3
    safe = xp.where(small, xp.ones_like(t), t)
    t2 = t * t
    # Keep both branches finite: autograd also visits unselected divisions.
    a = dt * xp.where(small, 1 + t2 * (-1 / 6 + t2 / 120), s / safe)
    b = dt * xp.where(small, t * (1 / 2 + t2 * (-1 / 24 + t2 / 720)), (1 - c) / safe)
    y = xp.stack(
        (
            px + a * u - b * v,
            c * u - s * v,
            py + b * u + a * v,
            s * u + c * v,
            z + dt * w,
            w,
            omega,
        ),
        -1,
    )
    if not jacobian:
        return y
    da = dt**2 * xp.where(small, t * (-1 / 3 + t2 / 30), (t * c - s) / (safe * safe))
    db = dt**2 * xp.where(small, 1 / 2 + t2 * (-1 / 8 + t2 / 144), (t * s + c - 1) / (safe * safe))
    o, i = xp.zeros_like(t), xp.ones_like(t)
    J = xp.stack(
        (
            i,
            a,
            o,
            -b,
            o,
            o,
            da * u - db * v,
            o,
            c,
            o,
            -s,
            o,
            o,
            -dt * y[..., 3],
            o,
            b,
            i,
            a,
            o,
            o,
            db * u + da * v,
            o,
            s,
            o,
            c,
            o,
            o,
            dt * y[..., 1],
            o,
            o,
            o,
            o,
            i,
            dt * i,
            o,
            o,
            o,
            o,
            o,
            o,
            i,
            o,
            o,
            o,
            o,
            o,
            o,
            o,
            i,
        ),
        -1,
    ).reshape(*x.shape[:-1], 7, 7)
    return y, J


def simulate_turn(x0, dt, noise):
    """Batch scan in a rotating frame: integrate velocity kicks after undoing rotation."""

    def previous(a, initial):
        return np.concatenate((np.full_like(a[:, :1], initial), a[:, :-1]), 1)

    out = np.empty_like(noise)
    out[..., 6] = x0[6] + noise[..., 6].cumsum(1)
    angle = dt * previous(out[..., 6], x0[6])
    rotation = np.exp(1j * angle.cumsum(1))
    kick = noise[..., 1] + 1j * noise[..., 3]
    v0 = x0[1] + 1j * x0[3]
    v = rotation * (v0 + (kick * rotation.conj()).cumsum(1))
    displacement = dt * np.sinc(angle / (2 * np.pi)) * np.exp(0.5j * angle) * previous(v, v0)
    out[..., 0] = x0[0] + (displacement.real + noise[..., 0]).cumsum(1)
    out[..., 2] = x0[2] + (displacement.imag + noise[..., 2]).cumsum(1)
    out[..., 1], out[..., 3] = v.real, v.imag
    out[..., 5] = x0[5] + noise[..., 5].cumsum(1)
    out[..., 4] = x0[4] + (dt * previous(out[..., 5], x0[5]) + noise[..., 4]).cumsum(1)
    return out


def visible(x):
    """Require above-horizon geometry at every observation, before filtering."""
    h2 = x[..., 0] ** 2 + x[..., 2] ** 2
    z = x[..., 4]
    r2 = h2 + z * z
    return ((h2 >= 300**2) & (r2 >= 500**2) & (r2 <= 25000**2) & (z >= 0) & (z <= 15000)).all(1)
