"""Deterministic device recurrences with explicit PTX rounding; forbids fusing the two AR roundings into an FMA."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _div64(a, b):
    return tl.inline_asm_elementwise(
        "div.rn.f64 $0, $1, $2;",
        constraints="=d,d,d",
        args=[a, b],
        dtype=tl.float64,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _markov(
    UQ,
    UR,
    AGE,
    A,
    L,
    IP,
    IM,
    P,
    M,
    OP,
    OM,
    B: tl.constexpr,
    T: tl.constexpr,
    UQS: tl.constexpr,
    UQT: tl.constexpr,
    URS: tl.constexpr,
    URT: tl.constexpr,
    AGS: tl.constexpr,
    AGT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < B
    a = tl.load(A + i, mask, other=0.1)
    length = tl.load(L + i, mask, other=2.0)
    one = tl.full((BLOCK,), 1.0, tl.float64)
    keep = one - _div64(one, length)
    enter = _div64(_div64(a, one - a), length)
    pp = tl.load(IP + i, mask, other=0).to(tl.int1)
    mp = tl.load(IM + i, mask, other=0).to(tl.int1)
    for t in range(T):
        birth = tl.load(AGE + i * AGS + t * AGT, mask, other=0) == 0
        uq = tl.load(UQ + i * UQS + t * UQT, mask, other=0.0)
        ur = tl.load(UR + i * URS + t * URT, mask, other=0.0)
        pp = uq < tl.where(birth, a, tl.where(pp, keep, enter))
        mp = ur < tl.where(birth, a, tl.where(mp, keep, enter))
        tl.store(P + i * T + t, pp, mask)
        tl.store(M + i * T + t, mp, mask)
    tl.store(OP + i, pp, mask)
    tl.store(OM + i, mp, mask)


@triton.jit
def _ar(
    AR,
    AGE,
    E,
    IV,
    V,
    OV,
    B: tl.constexpr,
    T: tl.constexpr,
    AS: tl.constexpr,
    AT: tl.constexpr,
    GS: tl.constexpr,
    GT: tl.constexpr,
    ES: tl.constexpr,
    ET: tl.constexpr,
    EC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < B * 2
    b = i // 2
    c = i % 2
    vk = tl.load(IV + i, mask, other=0.0)
    zero = tl.full((BLOCK,), 0.0, tl.float64)
    for t in range(T):
        a = tl.load(AR + b * AS + t * AT, mask, other=0.0)
        birth = tl.load(AGE + b * GS + t * GT, mask, other=0) == 0
        prev = tl.where(birth, zero, vk)
        e = tl.load(E + b * ES + t * ET + c * EC, mask, other=0.0)
        vk = tl.inline_asm_elementwise(
            "{ .reg .f64 tmp; mul.rn.f64 tmp, $1, $2; add.rn.f64 $0, tmp, $3; }",
            constraints="=d,d,d,d",
            args=[a, prev, e],
            dtype=tl.float64,
            is_pure=True,
            pack=1,
        )
        tl.store(V + b * T * 2 + t * 2 + c, vk, mask)
    tl.store(OV + i, vk, mask)


def markov_cuda(
    up: torch.Tensor,
    um: torch.Tensor,
    age: torch.Tensor,
    a: torch.Tensor,
    length: torch.Tensor,
    pp: torch.Tensor,
    mp: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    B, T = up.shape
    p = torch.empty((B, T), device=up.device, dtype=torch.bool)
    m = torch.empty_like(p)
    op = torch.empty_like(pp)
    om = torch.empty_like(mp)
    _markov[(triton.cdiv(B, 32),)](
        up,
        um,
        age,
        a,
        length,
        pp,
        mp,
        p,
        m,
        op,
        om,
        B,
        T,
        *up.stride(),
        *um.stride(),
        *age.stride(),
        32,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return p, m, op, om


def ar_cuda(
    ar: torch.Tensor, age: torch.Tensor, e: torch.Tensor, vk: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, _ = e.shape
    v = torch.empty((B, T, 2), device=e.device, dtype=e.dtype)
    ov = torch.empty_like(vk)
    _ar[(triton.cdiv(B * 2, 32),)](
        ar,
        age,
        e,
        vk,
        v,
        ov,
        B,
        T,
        *ar.stride(),
        *age.stride(),
        *e.stride(),
        32,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return v, ov
