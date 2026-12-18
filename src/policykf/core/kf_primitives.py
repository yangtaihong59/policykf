"""Linear Kalman primitives and minimal Torch matrix facade (FP64).

This module is a minimal reproduction of the subset of the author's prior internal navigation library
used by this repository: ``matrix_ops`` (Torch backend only), ``KFState``, ``kfcreate``, ``kfpredict``,
``kfupdate``, and ``pconstrain``. Formulas, operation order, and dtypes match the original implementation
line-for-line, producing bit-identical outputs for identical inputs (verified pre-release across CPU/CUDA,
both SPD solvers, and with/without active masks).

Two SPD solver implementations (``solve_spd``), selected via ``spd_solver`` (defaults to env var
``POLICYKF_SPD_SOLVER``, otherwise ``"triangular"``):

- ``"triangular"`` (default): ``torch.linalg.cholesky_ex`` factorization + two ``solve_triangular`` calls;
  no host sync, compatible with CUDA graph capture (forward and backward).
- ``"cholesky_solve"``: same factorization + ``torch.cholesky_solve``; performs internal host sync on CUDA
  batches and cannot be captured in a CUDA graph; kept only for bit-exact reproduction of pre-2026-09-26 results.

Deferred error checking (``defer_errors=True``): each ``solve_spd`` appends ``info`` to a pending device-tensor
queue (no host sync); callers query device flags via ``pending_errors()`` and synchronize once via ``check_errors()``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch

Array = Any
SpdSolver = Literal["triangular", "cholesky_solve"]
SPD_SOLVERS: tuple[str, ...] = ("triangular", "cholesky_solve")
DEFAULT_SPD_SOLVER: SpdSolver = "triangular"
SPD_SOLVER_ENV = "POLICYKF_SPD_SOLVER"
_PENDING_COMPACT = 64


def default_spd_solver() -> SpdSolver:
    """Return default SPD solver from ``POLICYKF_SPD_SOLVER`` env var, else ``"triangular"``; raise on invalid value."""
    value = os.environ.get(SPD_SOLVER_ENV, "").strip()
    if not value:
        return DEFAULT_SPD_SOLVER
    if value not in SPD_SOLVERS:
        raise ValueError(f"{SPD_SOLVER_ENV} must be one of {SPD_SOLVERS}, got {value!r}")
    return value  # type: ignore[return-value]


class TorchOps:
    """FP64 Torch matrix facade bound to a batch shape and device (only methods used by this repo)."""

    name = "torch"

    def __init__(
        self,
        batch_shape: tuple[int, ...],
        *,
        device: str | Any | None = None,
        spd_solver: SpdSolver | None = None,
        defer_errors: bool = False,
    ) -> None:
        self.batch_shape = tuple(int(value) for value in batch_shape)
        self.batch_ndim = len(self.batch_shape)
        self.is_batched = self.batch_ndim > 0
        if spd_solver is None:
            spd_solver = default_spd_solver()
        if spd_solver not in SPD_SOLVERS:
            raise ValueError(f"spd_solver must be one of {SPD_SOLVERS}, got {spd_solver!r}")
        resolved = torch.device("cpu" if device is None else device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Torch CUDA backend requested on {resolved}, but CUDA is unavailable")
        self.device = resolved
        self.compile_steps = False
        self.spd_solver: SpdSolver = spd_solver
        self.defer_errors = bool(defer_errors)
        self._pending: dict[str, list[Array]] = {}

    # ------------------------------------------------------------------ construction & elementwise

    def asarray(self, value: Any) -> Array:
        if isinstance(value, torch.Tensor):
            return value.to(dtype=torch.float64, device=self.device)
        return torch.as_tensor(value, dtype=torch.float64, device=self.device)

    def zeros(self, shape: tuple[int, ...]) -> Array:
        return torch.zeros(self.batch_shape + shape, dtype=torch.float64, device=self.device)

    def eye(self, n: int) -> Array:
        return torch.eye(n, dtype=torch.float64, device=self.device).expand(self.batch_shape + (n, n)).clone()

    def ones_like(self, value: Array) -> Array:
        return torch.ones_like(value)

    def cat(self, values: Sequence[Array], axis: int = -1) -> Array:
        return torch.cat(tuple(values), dim=axis)

    def diag(self, value: Array) -> Array:
        return torch.diag_embed(value)

    def diagonal(self, value: Array) -> Array:
        return torch.diagonal(value, dim1=-2, dim2=-1)

    def sqrt(self, value: Array) -> Array:
        return torch.sqrt(value)

    # ------------------------------------------------------------------ matrix ops

    def T(self, value: Array) -> Array:
        """Transpose only the last two dimensions."""
        return value.swapaxes(-1, -2)

    def mv(self, matrix: Array, vector: Array) -> Array:
        """Matrix-vector product with implicit broadcasting over leading batch axes."""
        return (matrix @ vector[..., None])[..., 0]

    def symmetrize(self, matrix: Array) -> Array:
        return 0.5 * (matrix + self.T(matrix))

    def where(self, mask: Array, new: Array, old: Array) -> Array:
        """Select elements after expanding a batch mask to logical dimensions."""
        expanded = mask
        while expanded.ndim < new.ndim:
            expanded = expanded[..., None]
        return self._where(expanded, new, old)

    def _where(self, mask: Array, new: Array, old: Array) -> Array:
        return torch.where(mask, new, old)

    def solve_spd(self, matrix: Array, rhs: Array) -> tuple[Array, Array]:
        """Solve SPD system ``matrix @ x = rhs``; return ``(x, info)`` (0 = success, nonzero = failure, no raise/fallback)."""
        if matrix.shape[-1] == 1:
            diagonal = matrix[..., 0, 0]
            valid = torch.isfinite(diagonal) & (diagonal > 0.0)
            safe = torch.where(valid, diagonal, torch.ones_like(diagonal))
            solution, info = rhs / safe[..., None, None], (~valid).to(dtype=torch.int32)
        else:
            factor, info = torch.linalg.cholesky_ex(self.symmetrize(matrix), upper=False, check_errors=False)
            if self.spd_solver == "cholesky_solve":
                solution = torch.cholesky_solve(rhs, factor, upper=False)
            else:
                lower = torch.linalg.solve_triangular(factor, rhs, upper=False)
                solution = torch.linalg.solve_triangular(factor.mT, lower, upper=True)
        if self.defer_errors:
            self.record_error("solve_spd", info)
        return solution, info

    # ------------------------------------------------------------------ deferred error checking

    def record_error(self, label: str, status: Array) -> None:
        """Record status codes (0 = success, nonzero = failure, any shape) under ``label`` without host sync."""
        queue = self._pending.setdefault(label, [])
        queue.append(status.reshape(-1))
        if len(queue) >= _PENDING_COMPACT:
            queue[:] = [torch.cat(queue).ne(0).any().reshape(1).to(torch.int32)]

    def pending_errors(self) -> dict[str, Array]:
        """Return ``{label: 0-D bool device tensor}`` for failures since last ``clear_errors()`` (readable only after replay during capture)."""
        return {label: torch.cat(queue).ne(0).any() for label, queue in self._pending.items() if queue}

    def clear_errors(self) -> None:
        self._pending.clear()

    def check_errors(self, labels: Sequence[str] | None = None, *, clear: bool = True) -> None:
        """Synchronize once to check pending flags; raise ``torch.linalg.LinAlgError`` on any failure."""
        pending = self.pending_errors()
        if clear:
            self.clear_errors()
        selected = [label for label in pending if labels is None or label in labels]
        if not selected:
            return
        flags = torch.stack([pending[label] for label in selected]).cpu().tolist()
        failed = [label for label, bad in zip(selected, flags, strict=True) if bad]
        if failed:
            raise torch.linalg.LinAlgError(f"deferred linear-algebra failure (status != 0) in: {', '.join(failed)}")


MatrixOps = TorchOps


def matrix_ops(
    backend: str,
    batch_shape: tuple[int, ...],
    *,
    device: str | Any | None = None,
    compile_steps: bool = False,
    spd_solver: SpdSolver | None = None,
    defer_errors: bool = False,
) -> TorchOps:
    """Create a Torch facade; only ``backend="torch"`` and ``compile_steps=False`` are supported (no torch.compile steps)."""
    if backend != "torch":
        raise ValueError(f"only the torch backend is provided, got {backend!r}")
    if compile_steps:
        raise ValueError("compile_steps=True is not supported; use policykf accel paths instead")
    return TorchOps(tuple(batch_shape), device=device, spd_solver=spd_solver, defer_errors=defer_errors)


# ---------------------------------------------------------------------- Kalman primitives


@dataclass(frozen=True)
class KFState:
    """Transparent n-D Kalman state; Qt is continuous noise, while discrete Qd is passed explicitly at predict time."""

    Qt: Array
    Rk: Array
    Pxk: Array
    Hk: Array
    Phikk_1: Array
    xk: Array
    Pmin: Array
    Pmax: Array


@dataclass(frozen=True)
class KFDiagnostics:
    """Raw measurement-update intermediates; entries with active=False were not applied."""

    innovation: Array
    S: Array
    K: Array
    status: Array
    active: Array


def kfcreate(
    m: TorchOps, x0: Array, P0: Array, *,
    Qt: Array | None = None, H: Array | None = None, R: Array | None = None,
    Pmin: Array | None = None, Pmax: Array | None = None,
) -> KFState:
    """Build an n-D KF from native matrices. Inputs may omit leading batch axes (broadcast to m.batch_shape); Pmin/Pmax bound variances."""
    x0 = m.asarray(x0)
    if x0.ndim < 1 or x0.shape[-1] < 1:
        raise ValueError("x0 must be a nonempty state vector")
    n = int(x0.shape[-1])

    def matrix(value, shape, name):
        array = m.asarray(value)
        if tuple(array.shape) not in (shape, (*m.batch_shape, *shape)):
            raise ValueError(f"{name} must have logical shape {shape}, optionally preceded by {m.batch_shape}")
        return m.zeros(shape) + array

    x0, P0 = matrix(x0, (n,), "x0"), matrix(P0, (n, n), "P0")
    if (H is None) != (R is None):
        raise ValueError("provide H and R together")
    if H is not None:
        H = m.asarray(H)
        if H.ndim < 2 or H.shape[-2] < 1:
            raise ValueError("H must have at least one measurement row")
    q = m.zeros((n, n)) if Qt is None else matrix(Qt, (n, n), "Qt")
    h = m.zeros((0, n)) if H is None else matrix(H, (int(H.shape[-2]), n), "H")
    r = m.zeros((0, 0)) if R is None else matrix(R, (h.shape[-2], h.shape[-2]), "R")
    return KFState(
        Qt=q, Rk=r, Pxk=P0, Hk=h, Phikk_1=m.eye(n), xk=x0,
        Pmin=m.zeros((n,)) if Pmin is None else matrix(Pmin, (n,), "Pmin"),
        Pmax=m.zeros((n,)) + float("inf") if Pmax is None else matrix(Pmax, (n,), "Pmax"),
    )


def kfpredict(m: TorchOps, kf: KFState, Phi: Array, Qd: Array) -> KFState:
    """Predict x = Phi x, P = Phi P Phi^T + Qd, where Qd is the discrete process-noise covariance for this step."""
    return replace(kf, Phikk_1=Phi, xk=m.mv(Phi, kf.xk), Pxk=Phi @ kf.Pxk @ m.T(Phi) + Qd)


def pconstrain(m: TorchOps, Pxk: Array, Pmin: Array, Pmax: Array) -> Array:
    """Clamp covariance diagonal per state (PSINS convention) and proportionally rescale off-diagonal correlations."""
    diagonal = m.diagonal(Pxk)
    constrained = m._where(diagonal < Pmin, Pmin, diagonal)
    high = constrained > Pmax
    ratio = m.sqrt(
        m._where(high, Pmax, m.ones_like(constrained))
        / m._where(high, constrained, m.ones_like(constrained))
    )
    corrected = Pxk + m.diag(constrained - diagonal)
    return corrected * ratio[..., :, None] * ratio[..., None, :]


def kfupdate(
    m: TorchOps,
    kf: KFState,
    yk: Array,
    active: Array,
    *,
    Hk: Array | None = None,
    Rk: Array | None = None,
    diagnostics: bool = False,
) -> tuple[KFState, Array | KFDiagnostics]:
    """Measurement update; returns SPD status by default, or innovation, S, K, and status when diagnostics=True."""
    measurement = kf.Hk if Hk is None else Hk
    noise = kf.Rk if Rk is None else Rk
    if measurement.shape[-2] == 0:
        raise ValueError("kfupdate needs a nonempty measurement model Hk/Rk")
    PHt = kf.Pxk @ m.T(measurement)
    Sk = measurement @ PHt + noise
    solved, info = m.solve_spd(Sk, m.T(PHt))
    Kk = m.T(solved)
    innovation = yk - m.mv(measurement, kf.xk)
    xk = kf.xk + m.mv(Kk, innovation)
    Pxk = kf.Pxk - Kk @ Sk @ m.T(Kk)
    Pxk = pconstrain(m, m.symmetrize(Pxk), kf.Pmin, kf.Pmax)
    return (
        replace(
            kf,
            Hk=measurement,
            Rk=noise,
            xk=m.where(active, xk, kf.xk),
            Pxk=m.where(active, Pxk, kf.Pxk),
        ),
        KFDiagnostics(innovation, Sk, Kk, info, active) if diagnostics else info,
    )


__all__ = [
    "DEFAULT_SPD_SOLVER", "KFDiagnostics", "KFState", "MatrixOps", "SPD_SOLVERS", "SPD_SOLVER_ENV", "TorchOps",
    "default_spd_solver", "kfcreate", "kfpredict", "kfupdate", "matrix_ops", "pconstrain",
]
