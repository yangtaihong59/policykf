"""Linear constant-velocity tracking model (aligned with SSM/AORKF benchmark examples).

State x = [px, py, vx, vy] (m, m, m/s, m/s), measurement z = [px, py] (m).
All matrices are FP64; batch dimension is the leading axis, and this module describes the shared
single-trajectory model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from policykf.datagen.measurement import Measurement


@dataclass(frozen=True)
class TrackModel:
    """Constant-velocity 2D tracking model.

    Attributes:
        F: [nx, nx] state transition matrix.
        H: [nz, nx] linear measurement matrix (used only to extract position in polar scenarios).
        Q0: [nx, nx] nominal process noise covariance.
        R0: [nz, nz] nominal measurement noise covariance.
        P0: [nx, nx] initial estimation error covariance.
        x0: [nx] true initial state (prior to the first measurement step).
        T: sampling period in seconds (note: not sequence length).
        nx: state dimension.
        nz: measurement dimension.
    """

    F: np.ndarray
    H: np.ndarray
    Q0: np.ndarray
    R0: np.ndarray
    P0: np.ndarray
    x0: np.ndarray
    T: float
    nx: int
    nz: int
    measurement: Measurement = Measurement.LINEAR

    @property
    def blocks(self):
        if self.measurement is Measurement.RADAR:
            return (0, 1, 0, 1, 0, 1, 2)
        return tuple(int(i in self.vel) for i in range(self.nx))

    @property
    def pos(self):
        if self.measurement is Measurement.RADAR:
            return (0, 2, 4)
        return (0, 2) if self.measurement is Measurement.RANGE_BEARING else (0, 1)

    @property
    def vel(self):
        if self.measurement is Measurement.RADAR:
            return (1, 3, 5)
        return (1, 3) if self.measurement is Measurement.RANGE_BEARING else (2, 3)


def trackset(
    q: float = 0.5,
    r: float = 100.0,
    T: float = 1.0,
    *,
    polar: dict | None = None,
    radar: dict | None = None,
) -> TrackModel:
    """Build the linear tracking model from the paper benchmark specification.

    Args:
        q: process noise power spectral density, Q0 = q * [T^3/3 * I, T^2/2 * I; T^2/2 * I, T * I].
        r: linear measurement or range noise variance (m^2).
        polar: optional dict with x0=[px, vx, py, vy] and sigma_theta (rad).
        T: sampling period (s).

    Returns:
        TrackModel with x0 = [0, 0, 10, 10] and P0 = diag(1e4, 1e4, 100, 100).
    """
    if radar is not None:
        if polar is not None:
            raise ValueError("choose one sensor")
        return radar_model(q, r, T, **radar)
    I2 = np.eye(2, dtype=np.float64)
    O2 = np.zeros((2, 2), dtype=np.float64)
    F = np.block([[I2, T * I2], [O2, I2]])
    H = np.block([[I2, O2]])
    Q0 = q * np.block([[T**3 / 3 * I2, T**2 / 2 * I2], [T**2 / 2 * I2, T * I2]])
    R0 = r * I2
    P0 = np.diag([1e4, 1e4, 100.0, 100.0])
    x0 = np.array([0.0, 0.0, 10.0, 10.0])
    measurement = Measurement.LINEAR
    if polar is not None:
        # Interleave the same Cartesian CV process. H now selects position only.
        order = [0, 2, 1, 3]
        F, Q0, P0 = (a[np.ix_(order, order)] for a in (F, Q0, P0))
        H = H[:, order]
        x0 = np.asarray(polar["x0"], dtype=np.float64)
        sigma = polar["sigma_theta"]
        if (
            x0.shape != (4,)
            or not np.isfinite(x0).all()
            or not np.isfinite(sigma)
            or sigma <= 0
            or r <= 0
            or np.hypot(x0[0], x0[2]) < 1.0e-6
        ):
            raise ValueError("invalid range-bearing configuration")
        R0[1, 1] = sigma**2
        measurement = Measurement.RANGE_BEARING
    return TrackModel(
        measurement=measurement,
        F=F.astype(np.float64),
        H=H.astype(np.float64),
        Q0=Q0.astype(np.float64),
        R0=R0.astype(np.float64),
        P0=P0.astype(np.float64),
        x0=x0.astype(np.float64),
        T=float(T),
        nx=4,
        nz=2,
    )


def radar_model(q=0.2, r=2500.0, T=2.0, *, omega_deg=3.0, diffusion_deg=0.007, angle_deg=0.1):
    """Arasaratnam et al. (2010) §VIII. F stores the zero-rate CV matrix (and dt)."""
    if (
        not np.isfinite([q, r, T, omega_deg, diffusion_deg, angle_deg]).all()
        or min(q, r, T, diffusion_deg, angle_deg) <= 0
    ):
        raise ValueError("invalid CT parameters")
    F = np.eye(7)
    F[[0, 2, 4], [1, 3, 5]] = T
    Q = np.zeros_like(F)
    Q[:6, :6] = q * np.kron(np.eye(3), [[T**3 / 3, T**2 / 2], [T**2 / 2, T]])
    Q[6, 6] = np.deg2rad(diffusion_deg) ** 2 * T
    R = np.diag([r] + [np.deg2rad(angle_deg) ** 2] * 2)
    P = np.diag([100.0**2, 10.0**2] * 3 + [np.deg2rad(0.5) ** 2])
    x = np.array([1000.0, 0.0, 2650.0, 150.0, 200.0, 0.0, np.deg2rad(omega_deg)])
    return TrackModel(F, np.eye(7)[[0, 2, 4]], Q, R, P, x, T, 7, 3, Measurement.RADAR)
