"""Shared result dataclass and batched linear algebra utilities for baselines.

Conventions (aligned with policykf.datagen.sim):
    z[:, k] corresponds to t = k+1 in the paper MATLAB loops; filters start from (x0_hat, P0)
    and apply time update then measurement update with z[:, k], producing posteriors x[:, k], P[:, k].
    Vectors are row vectors [B, n] (transpose of MATLAB column vectors); matrices are [B, n, n]
    or shared [n, n]; MATLAB ``A*B`` -> ``A @ B``, ``A.*B`` -> ``A * B``,
    ``A*inv(B)`` -> ``mrdivide(A, B)``, ``inv(A)*B`` -> ``np.linalg.solve(A, B)``. All FP64.

Fixed-point iterations within a step match MATLAB per-trajectory convergence semantics: once a
trajectory hits ``break``, all its quantities are frozen while remaining trajectories continue,
matching sequential per-trajectory MATLAB runs.

Backend (Phase B B1, 2026-09-26): utilities accept both NumPy arrays and Torch tensors. The NumPy
branch keeps original calls verbatim (bitwise identical for Phase A); the Torch branch supports
tensor inputs for the shared ``*_update`` functions. Dimensions, batch size, and device are
inferred from inputs.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np


def _tt(a):
    """Return the torch module if a is a Torch tensor, else None (without forcing torch import)."""
    torch = sys.modules.get("torch")
    return torch if torch is not None and isinstance(a, torch.Tensor) else None


@dataclass
class BaselineResult:
    """Baseline filter output.

    Attributes:
        x: [B, T, nx] posterior state estimates.
        P: [B, T, nx, nx] posterior covariances.
        diag: method-specific diagnostics (lambda weights, bias estimates, estimated Q/R, etc.) with leading shape [B, T, ...].
    """

    x: np.ndarray
    P: np.ndarray
    diag: dict[str, np.ndarray] = field(default_factory=dict)


def mT(A: np.ndarray) -> np.ndarray:
    """Matrix transpose on the last two axes (MATLAB ``A'``)."""
    if _tt(A) is not None:
        return A.transpose(-1, -2)
    return np.swapaxes(A, -1, -2)


def mv(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Matrix-vector product: A [..., m, n] @ x [..., n] -> [..., m]."""
    return (A @ x[..., None])[..., 0]


def outer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Outer product a * b^T: [..., m] x [..., n] -> [..., m, n]."""
    return a[..., :, None] * b[..., None, :]


def inv(A: np.ndarray) -> np.ndarray:
    """Batched matrix inverse; returns Inf for exactly singular samples (matching MATLAB ``inv``)."""
    torch = _tt(A)
    if torch is not None:
        Ai, info = torch.linalg.inv_ex(A)
        return torch.where((info != 0)[..., None, None], torch.full_like(Ai, float("inf")), Ai)
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        A = np.asarray(A)
        out = np.empty(np.broadcast_shapes(A.shape))
        for idx in np.ndindex(A.shape[:-2]):
            try:
                out[idx] = np.linalg.inv(A[idx])
            except np.linalg.LinAlgError:
                out[idx] = np.inf
        return out


def solve(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """MATLAB ``inv(A)*B``; falls back to inv(A) @ B on singular samples (propagating Inf/NaN like MATLAB)."""
    torch = _tt(A)
    if torch is not None:
        X, info = torch.linalg.solve_ex(A, B)      # Mark singular samples NaN without host sync
        return torch.where((info != 0)[..., None, None], torch.full_like(X, float("nan")), X)
    try:
        return np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        with np.errstate(invalid="ignore", over="ignore"):
            return inv(A) @ B


def mrdivide(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """MATLAB ``A*inv(B)`` via solve: (B^T \\ A^T)^T."""
    return mT(solve(mT(B), mT(A)))


def trace(A: np.ndarray) -> np.ndarray:
    """Matrix trace over the last two axes."""
    if _tt(A) is not None:
        return A.diagonal(dim1=-2, dim2=-1).sum(-1)
    return np.trace(A, axis1=-2, axis2=-1)


def norm(x: np.ndarray) -> np.ndarray:
    """Vector L2 norm over the last axis."""
    if _tt(x) is not None:
        return (x * x).sum(-1).sqrt()
    return np.sqrt(np.sum(x * x, axis=-1))


def utchol(P: np.ndarray) -> np.ndarray:
    """Batched upper-triangular square root C * C^T = P, matching policykf.datagen.noise.utchol (J * chol(J P J) * J)."""
    torch = _tt(P)
    if torch is not None:
        L, info = torch.linalg.cholesky_ex(P.flip(-1, -2))
        C = L.flip(-1, -2)
        bad = info != 0
        if bool(bad.any()):                  # Non-PD fallback: elementwise utchol.m on CPU
            idx = torch.nonzero(bad, as_tuple=True)
            Pb = P[idx].detach().cpu().numpy()
            fix = np.stack([_utchol_loop(Pb[i]) for i in range(Pb.shape[0])])
            C = C.clone()
            C[idx] = torch.as_tensor(fix, dtype=P.dtype, device=P.device)
        return C
    J = np.eye(P.shape[-1])[::-1]
    try:
        return J @ np.linalg.cholesky(J @ P @ J) @ J
    except np.linalg.LinAlgError:
        P = np.asarray(P)
        out = np.empty(P.shape)
        for idx in np.ndindex(P.shape[:-2]):
            out[idx] = _utchol_loop(P[idx])
        return out


def _utchol_loop(P: np.ndarray) -> np.ndarray:
    """Original elementwise utchol.m algorithm (sqrt(max(0, sigma)) when non-PD), used only if cholesky fails."""
    m = P.shape[0]
    C = np.zeros((m, m))
    for j in range(m - 1, -1, -1):
        for i in range(j, -1, -1):
            sigma = P[i, j] - np.dot(C[i, j + 1:], C[j, j + 1:])
            if i == j:
                C[i, j] = np.sqrt(max(0.0, sigma))
            elif C[j, j] == 0:
                C[i, j] = 0.0
            else:
                C[i, j] = sigma / C[j, j]
    return C


def keep(active: np.ndarray, new: np.ndarray, old: np.ndarray) -> np.ndarray:
    """Take new for still-iterating trajectories and preserve old for converged (broken-out) trajectories."""
    torch = _tt(new)
    if torch is not None:
        m = active.reshape(active.shape + (1,) * (new.ndim - active.ndim))
        return torch.where(m, new, old)
    m = active.reshape(active.shape + (1,) * (np.ndim(new) - active.ndim))
    return np.where(m, new, old)


def bcast(A: np.ndarray, B: int) -> np.ndarray:
    """Broadcast shared matrix [n, n] to a [B, n, n] copy; copy if already batched."""
    if _tt(A) is not None:
        return A.expand((B,) + tuple(A.shape[-2:])).clone()
    A = np.asarray(A, dtype=np.float64)
    return np.array(np.broadcast_to(A, (B,) + A.shape[-2:]))


# ---------------------------------------------------------------------------
# Backend-agnostic elementwise/construction helpers (NumPy branch calls np.*)
# ---------------------------------------------------------------------------


def where(c, a, b):
    """np.where / torch.where; a and b may be Python scalars."""
    torch = next((t for t in (_tt(c), _tt(a), _tt(b)) if t is not None), None)
    if torch is not None:
        return torch.where(c, a, b)
    return np.where(c, a, b)


def exp(x):
    return x.exp() if _tt(x) is not None else np.exp(x)


def sqrt(x):
    return x.sqrt() if _tt(x) is not None else np.sqrt(x)


def absv(x):
    return x.abs() if _tt(x) is not None else np.abs(x)


def maximum(x, lo: float):
    """Elementwise max(x, scalar)."""
    return x.clamp_min(lo) if _tt(x) is not None else np.maximum(x, lo)


def ones(like, shape: tuple[int, ...]):
    """All-ones array/tensor matching like's backend, device, and dtype (float64 for NumPy)."""
    torch = _tt(like)
    if torch is not None:
        return torch.ones(shape, dtype=like.dtype, device=like.device)
    return np.ones(shape)


def zeros(like, shape: tuple[int, ...]):
    torch = _tt(like)
    if torch is not None:
        return torch.zeros(shape, dtype=like.dtype, device=like.device)
    return np.zeros(shape)


def full(like, shape: tuple[int, ...], value: float):
    torch = _tt(like)
    if torch is not None:
        return torch.full(shape, float(value), dtype=like.dtype, device=like.device)
    return np.full(shape, value)


def diagonal(A):
    """Diagonal over the last two axes [..., n]."""
    if _tt(A) is not None:
        return A.diagonal(dim1=-2, dim2=-1)
    return np.diagonal(A, axis1=-2, axis2=-1)


def stack(xs, axis: int):
    torch = _tt(xs[0])
    return torch.stack(list(xs), dim=axis) if torch is not None else np.stack(xs, axis=axis)


def cat(xs, axis: int):
    torch = next((t for t in map(_tt, xs) if t is not None), None)
    return torch.cat(list(xs), dim=axis) if torch is not None else np.concatenate(xs, axis=axis)


def any_(x) -> bool:
    return bool(x.any())


def project(H, x):
    """Keep row-vector BLAS for constant H, support per-trajectory Jacobians."""
    return x @ H.T if H.ndim == 2 else mv(H, x)


def predict(x, P, F, Q, measurement):
    from policykf.datagen.measurement import Measurement
    from policykf.datagen.turn import turn

    if measurement is Measurement.RADAR:
        prior, J = turn(x, F[0,1], jacobian=True)
        return prior, J @ P @ mT(J) + Q
    return x @ F.T, F @ P @ F.T + Q
