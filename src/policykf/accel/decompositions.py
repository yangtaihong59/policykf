"""Small-matrix decompositions for TorchInductor fusion; scoped to a local backend without mutating global tables."""

from __future__ import annotations

import torch

SMALL_N = 4  # Max order to unroll for Cholesky / triangular solve (nx=4, nz=2)
SMALL_BMM = 16  # Unroll batched matmul when k <= 16 and n*m <= 256
MM_K_NARROW, MM_N_NARROW = 64, 8  # mm: K <= 64 and N <= 8 (head projections [B,64]x[64,<=8])
MM_K_THIN, MM_N_THIN = 8, 256  # or K <= 8 and N <= 256 (head backward [B,<=8]x[<=8,64])

_aten = torch.ops.aten


def _small_cholesky_ex(A: torch.Tensor, upper: bool = False, check_errors: bool = False):
    n = A.shape[-1]
    if upper or check_errors or n > SMALL_N or A.shape[-2] != n:
        return NotImplemented
    L = [[None] * n for _ in range(n)]
    bad = []
    for j in range(n):
        piv = A[..., j, j]
        for k in range(j):
            piv = piv - L[j][k] * L[j][k]
        bad.append(~(piv > 0))  # Non-positive or NaN: leading principal minor of this order failed
        d = torch.sqrt(piv)
        L[j][j] = d
        for i in range(j + 1, n):
            t = A[..., i, j]
            for k in range(j):
                t = t - L[i][k] * L[j][k]
            L[i][j] = t / d
    zero = torch.zeros_like(A[..., 0, 0])
    Lm = torch.stack(
        [torch.stack([L[i][j] if j <= i else zero for j in range(n)], dim=-1) for i in range(n)],
        dim=-2,
    )
    info = torch.zeros(A.shape[:-2], dtype=torch.int32, device=A.device)
    for j in reversed(range(n)):  # LAPACK convention: 1-based index of first failing order
        info = torch.where(bad[j], torch.full_like(info, j + 1), info)
    return Lm, info


def _small_solve_triangular(
    A: torch.Tensor, B: torch.Tensor, *, upper: bool, left: bool = True, unitriangular: bool = False
):
    n = A.shape[-1]
    if n > SMALL_N or A.shape[-2] != n:
        return NotImplemented
    if not left:  # X A = B <=> A^T X^T = B^T
        Xt = _small_solve_triangular(
            A.mT, B.mT, upper=not upper, left=True, unitriangular=unitriangular
        )
        return Xt.mT
    order = range(n - 1, -1, -1) if upper else range(n)
    x: list = [None] * n
    for i in order:
        t = B[..., i, :]
        ks = range(i + 1, n) if upper else range(i)
        for k in ks:
            t = t - A[..., i, k, None] * x[k]
        x[i] = t if unitriangular else t / A[..., i, i, None]
    return torch.stack(x, dim=-2)


def _small_bmm(a: torch.Tensor, b: torch.Tensor):
    n, k, m = a.shape[-2], a.shape[-1], b.shape[-1]
    if k > SMALL_BMM or n * m > SMALL_BMM * SMALL_BMM:
        return NotImplemented
    return (a[..., :, :, None] * b[..., None, :, :]).sum(dim=-2)


def _mm_small(b: torch.Tensor) -> bool:
    k, n = b.shape
    return (k <= MM_K_NARROW and n <= MM_N_NARROW) or (k <= MM_K_THIN and n <= MM_N_THIN)


def _small_mm(a: torch.Tensor, b: torch.Tensor):
    if not _mm_small(b):
        return NotImplemented
    return (a[:, :, None] * b[None, :, :]).sum(dim=1)


def _small_addmm(bias: torch.Tensor, a: torch.Tensor, b: torch.Tensor, beta=1, alpha=1):
    if beta != 1 or alpha != 1 or not _mm_small(b):
        return NotImplemented
    return bias + (a[:, :, None] * b[None, :, :]).sum(dim=1)


@torch.library.custom_op("policykf_accel::cat", mutates_args=())
def _cat_realized(xs: list[torch.Tensor], dim: int) -> torch.Tensor:
    """Identical to torch.cat; registered as an opaque op so Inductor materializes each input before concatenating."""
    return torch.cat(xs, dim)


@_cat_realized.register_fake
def _(xs: list[torch.Tensor], dim: int) -> torch.Tensor:
    return torch.cat(xs, dim)


CAT_REALIZE_MIN = 3  # Multi-input cats with >= 3 inputs including FP64 use opaque concatenation


def _small_cat(tensors, dim: int = 0):
    """Route multi-way cats containing FP64 inputs to opaque concatenation.

    By default Inductor fuses <= 8-way cats with their producers into a single kernel using piecewise where-selects
    per output element; under SIMT every lane evaluates all branches, repeating FP64 asinh/log1p/log (~1/64 throughput
    on consumer GPUs) ~25x (~29 us per step measured). Materializing inputs first then copying preserves exact math."""
    ts = list(tensors)
    if len(ts) < CAT_REALIZE_MIN or not any(t.dtype == torch.float64 for t in ts):
        return NotImplemented
    if any(t.device.type != "cuda" for t in ts):
        return NotImplemented
    return torch.ops.policykf_accel.cat(ts, dim)


def _chain(mine, fallback):
    """Try small-matrix unrolling first; fall back to Inductor's default decomposition (if any), else keep original op."""

    def fn(*args, **kwargs):
        r = mine(*args, **kwargs)
        if r is NotImplemented and fallback is not None:
            r = fallback(*args, **kwargs)
        return r

    return fn


def small_decompositions() -> dict:
    """Inductor default decomposition table augmented with this module's small-matrix unrollings (for FusedStep compile_fx)."""
    from torch._inductor.decomposition import select_decomp_table

    table = dict(select_decomp_table())
    for op, mine in (
        (_aten.linalg_cholesky_ex.default, _small_cholesky_ex),
        (_aten.linalg_solve_triangular.default, _small_solve_triangular),
        (_aten.bmm.default, _small_bmm),
        (_aten.mm.default, _small_mm),
        (_aten.addmm.default, _small_addmm),
        (_aten.cat.default, _small_cat),
    ):
        table[op] = _chain(mine, table.get(op))
    return table


def backend():
    """torch.compile backend: default Inductor options + small-matrix decomposition table."""
    from torch._inductor import list_mode_options
    from torch._inductor.compile_fx import compile_fx

    patches = dict(list_mode_options("default"))
    patches.pop("triton.cudagraphs", None)  # CUDA graph capture is owned by outer accel.graphed
    table = small_decompositions()

    def backend(gm, example_inputs):
        # AOTAutograd cache keys omit custom decomposition tables: disable it to avoid hitting stale entries
        # compiled without these decompositions (Inductor FX graph cache keys on post-decomp graphs and stays active).
        with torch._functorch.config.patch(enable_autograd_cache=False):
            return compile_fx(gm, example_inputs, config_patches=patches, decompositions=table)

    return backend
