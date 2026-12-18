"""Observation charts shared by NumPy simulation, classical updates and Torch recursion."""

from __future__ import annotations

import math
from enum import Enum

import numpy as np
import torch


def wrap(angle):
    """Principal difference in (-π, π], including the negative endpoint."""
    return math.pi - ((math.pi - angle) % math.tau)


def _stack(values):
    if isinstance(values[0], torch.Tensor):
        return torch.stack(values, dim=-1)
    return np.stack(values, axis=-1)


class Measurement(Enum):
    RADAR = "radar"
    LINEAR = "linear"
    RANGE_BEARING = "range_bearing"

    def h(self, x, H):
        if self is Measurement.LINEAR:
            return x @ H.T
        px, py = x[..., 0], x[..., 2]
        xp = torch if isinstance(x, torch.Tensor) else np
        if self is Measurement.RADAR:
            h = xp.hypot(px, py)
            return _stack((xp.hypot(h, x[..., 4]), xp.arctan2(py, px), xp.arctan2(x[..., 4], h)))
        return _stack((xp.hypot(px, py), xp.arctan2(py, px)))

    def jacobian(self, x, H):
        if self is Measurement.LINEAR:
            return H
        px, py = x[..., 0], x[..., 2]
        r2 = px * px + py * py
        if (
            not (
                isinstance(x, torch.Tensor)
                and x.is_cuda
                and torch.cuda.is_current_stream_capturing()
            )
            and (r2 < 1.0e-12).any()
        ):
            raise ValueError("range-bearing Jacobian undefined at the station")
        if self is Measurement.RADAR:
            z = x[..., 4]
            h, d2 = r2**0.5, r2 + z * z
            d, o = d2**0.5, z * 0
            return _stack(
                (
                    px / d,
                    o,
                    py / d,
                    o,
                    z / d,
                    o,
                    o,
                    -py / r2,
                    o,
                    px / r2,
                    o,
                    o,
                    o,
                    o,
                    -px * z / (h * d2),
                    o,
                    -py * z / (h * d2),
                    o,
                    h / d2,
                    o,
                    o,
                )
            ).reshape(*x.shape[:-1], 3, 7)
        r = r2**0.5
        zero = px * 0
        return _stack((px / r, zero, py / r, zero, -py / r2, zero, px / r2, zero)).reshape(
            *x.shape[:-1], 2, 4
        )

    def residual(self, diff):
        if self is Measurement.LINEAR:
            return diff
        if self is Measurement.RADAR:
            return _stack((diff[..., 0], wrap(diff[..., 1]), diff[..., 2]))
        return _stack((diff[..., 0], wrap(diff[..., 1])))

    def linearize(self, x, H, z):
        """Return the fixed tangent and pseudo-observation for one KF/IRLS/VB step."""
        if self is Measurement.LINEAR:
            return H, z
        J = self.jacobian(x, H)
        return J, (J @ x[..., None])[..., 0] + self.residual(z - self.h(x, H))
