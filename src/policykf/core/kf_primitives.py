"""Linear Kalman primitives and minimal Torch matrix facade (FP64).

Provides ``TorchOps``, ``KFState``, ``kfcreate``, ``kfpredict``, and ``kfupdate``.
Deferred error checking (``defer_errors=True``): each ``solve_spd`` appends ``info`` to a pending device-tensor
queue (no host sync); callers query device flags via ``pending_errors()`` and synchronize once via ``check_errors()``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

Array = Any
_PENDING_COMPACT = 64


class TorchOps:
    """FP64 Torch matrix facade bound to a batch shape and device."""

    def __init__(
        self,
        batch_shape: tuple[int, ...],
        *,
        device: str | Any | None = None,
        defer_errors: bool = False,
    ) -> None:
        self.batch_shape = tuple(int(value) for value in batch_shape)
        resolved = torch.device("cpu" if device is None else device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"Torch CUDA backend requested on {resolved}, but CUDA is unavailable"
            )
        self.device = resolved
        self.defer_errors = bool(defer_errors)
        self._pending: dict[str, list[Array]] = {}

    def asarray(self, value: Any) -> Array:
        if isinstance(value, torch.Tensor):
            return value.to(dtype=torch.float64, device=self.device)
        return torch.as_tensor(value, dtype=torch.float64, device=self.device)

    def zeros(self, shape: tuple[int, ...]) -> Array:
        return torch.zeros(self.batch_shape + shape, dtype=torch.float64, device=self.device)

    def cat(self, values: Sequence[Array], axis: int = -1) -> Array:
        return torch.cat(tuple(values), dim=axis)

    def diag(self, value: Array) -> Array:
        return torch.diag_embed(value)

    def diagonal(self, value: Array) -> Array:
        return torch.diagonal(value, dim1=-2, dim2=-1)

    def T(self, value: Array) -> Array:
        """Transpose only the last two dimensions."""
        return value.swapaxes(-1, -2)

    def mv(self, matrix: Array, vector: Array) -> Array:
        """Matrix-vector product with implicit broadcasting over leading batch axes."""
        return (matrix @ vector[..., None])[..., 0]

    def symmetrize(self, matrix: Array) -> Array:
        return 0.5 * (matrix + self.T(matrix))

    def solve_spd(self, matrix: Array, rhs: Array) -> tuple[Array, Array]:
        """Solve SPD system ``matrix @ x = rhs``; return ``(x, info)`` (0 = success, nonzero = failure)."""
        if matrix.shape[-1] == 1:
            diagonal = matrix[..., 0, 0]
            valid = torch.isfinite(diagonal) & (diagonal > 0.0)
            safe = torch.where(valid, diagonal, torch.ones_like(diagonal))
            solution, info = rhs / safe[..., None, None], (~valid).to(dtype=torch.int32)
        else:
            factor, info = torch.linalg.cholesky_ex(
                self.symmetrize(matrix), upper=False, check_errors=False
            )
            lower = torch.linalg.solve_triangular(factor, rhs, upper=False)
            solution = torch.linalg.solve_triangular(factor.mT, lower, upper=True)
        if self.defer_errors:
            self.record_error("solve_spd", info)
        return solution, info

    def record_error(self, label: str, status: Array) -> None:
        """Record status codes (0 = success, nonzero = failure) under ``label`` without host sync."""
        queue = self._pending.setdefault(label, [])
        queue.append(status.reshape(-1))
        if len(queue) >= _PENDING_COMPACT:
            queue[:] = [torch.cat(queue).ne(0).any().reshape(1).to(torch.int32)]

    def pending_errors(self) -> dict[str, Array]:
        """Return ``{label: 0-D bool device tensor}`` for failures since last ``clear_errors()``."""
        return {
            label: torch.cat(queue).ne(0).any() for label, queue in self._pending.items() if queue
        }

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
            raise torch.linalg.LinAlgError(
                f"deferred linear-algebra failure (status != 0) in: {', '.join(failed)}"
            )


@dataclass(frozen=True)
class KFState:
    """Linear Kalman filter state (mean xk and covariance Pxk)."""

    xk: Array
    Pxk: Array


def kfcreate(m: TorchOps, x0: Array, P0: Array) -> KFState:
    """Create a batched KFState from initial mean x0 and covariance P0."""
    x0 = m.asarray(x0)
    n = int(x0.shape[-1])
    return KFState(xk=m.zeros((n,)) + x0, Pxk=m.zeros((n, n)) + m.asarray(P0))


def kfpredict(m: TorchOps, kf: KFState, Phi: Array, Qd: Array) -> KFState:
    """Predict x = Phi x, P = Phi P Phi^T + Qd."""
    return KFState(xk=m.mv(Phi, kf.xk), Pxk=Phi @ kf.Pxk @ m.T(Phi) + Qd)


def kfupdate(m: TorchOps, kf: KFState, yk: Array, *, Hk: Array, Rk: Array) -> tuple[KFState, Array]:
    """Measurement update returning (posterior KFState, Cholesky status code)."""
    PHt = kf.Pxk @ m.T(Hk)
    Sk = Hk @ PHt + Rk
    solved, info = m.solve_spd(Sk, m.T(PHt))
    Kk = m.T(solved)
    xk = kf.xk + m.mv(Kk, yk - m.mv(Hk, kf.xk))
    Pxk = m.symmetrize(kf.Pxk - Kk @ Sk @ m.T(Kk))
    diag = m.diagonal(Pxk)
    Pxk = Pxk + m.diag(torch.where(diag < 0.0, -diag, torch.zeros_like(diag)))
    return KFState(xk=xk, Pxk=Pxk), info


__all__ = ["KFState", "TorchOps", "kfcreate", "kfpredict", "kfupdate"]
