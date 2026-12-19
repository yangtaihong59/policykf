"""Reusable alignment test harness for comparing Python baselines against Octave/C references.

Two verification layers:
1. Small static fixtures (``tests/matlab_compare/fixtures/``): step-by-step comparison of
   ``(x, P, diag)`` under explicit numerical tiers (bitwise, tight rollout, or teacher-forced
   one-step for rounding-amplifying filters such as ASTF/new_stkf).
2. Local full-pool verification (opt-in via ``POLICYKF_POOL54_REF_DIR``): compares Python
   baseline ``err2_pos`` arrays against locally stored Octave/C reference shards across
   trajectories and families, checking finite masks, per-step relative errors, population
   ARMSE, and exact divergence counts.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from policykf.datagen.model import TrackModel
from policykf_bench.baselines import (
    BaselineResult,
    aorkf_run,
    apivbkf_1_run,
    apivbkf_run,
    hkf_run,
    ivbkf_run,
    kf_run,
    mckf_run,
    mixture_stkf_run,
    new_ssmkf_1_run,
    new_stkf_run,
    nuv_am_run,
    nuv_em_run,
    rstkf_fixed_run,
    sl_ghsst_run,
    sl_ghvg_run,
    ssmkf_1_run,
    ssmkf_2_run,
    st_ghsst_run,
    st_ghvg_run,
    stkf_yh12_run,
    swrkf_run,
    swvakf_run,
    vbakf_pr_run,
    vg_ghsst_run,
    vg_ghvg_run,
)
from policykf_bench.metrics import fixed_errors, position_metrics

RTOL_DEFAULT = 1e-6
ATOL_DEFAULT = 1e-9


class AlignmentTier(str, Enum):
    """Numerical alignment tier reflecting filter contraction properties."""

    BITWISE = "bitwise"
    TIGHT = "tight"
    UNSTABLE = "unstable"


@dataclass(frozen=True)
class MethodAlignmentSpec:
    """Alignment contract for one baseline algorithm family."""

    key: str
    tier: AlignmentTier
    runner: Callable[..., BaselineResult] | None
    param_adapter: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    rtol: float = RTOL_DEFAULT
    atol: float = ATOL_DEFAULT
    armse_rtol: float = 1e-6
    err2_rtol: float = 1e-6
    notes: str = ""


@dataclass(frozen=True)
class PoolComparisonReport:
    """Summary of Python vs reference comparison on one (config, family) slice."""

    config_id: str
    family: str
    n_traj: int
    tier: AlignmentTier
    finite_match: bool
    n_finite_py: int
    n_finite_ref: int
    n_div_py: int
    n_div_ref: int
    armse_py: float
    armse_ref: float
    armse_rel_diff: float
    max_rel_err2: float
    median_rel_err2: float
    passed: bool
    failures: tuple[str, ...] = field(default_factory=tuple)


def _adapt_identity(params: dict[str, Any]) -> dict[str, Any]:
    return dict(params)


# Registry of all 26 distinct algorithm kernels used in the 54-config baseline pool.
POOL54_ALGORITHMS: dict[str, MethodAlignmentSpec] = {
    "KF-nominal": MethodAlignmentSpec(
        key="KF-nominal",
        tier=AlignmentTier.BITWISE,
        runner=kf_run,
        param_adapter=_adapt_identity,
        rtol=0.0,
        atol=0.0,
        armse_rtol=1e-14,
        err2_rtol=1e-14,
        notes="Closed-form linear KF; bitwise/near-bitwise identical to Octave kf.m.",
    ),
    "Huber-KF": MethodAlignmentSpec(
        key="Huber-KF",
        tier=AlignmentTier.TIGHT,
        runner=hkf_run,
        param_adapter=_adapt_identity,
    ),
    "IVBKF": MethodAlignmentSpec(
        key="IVBKF",
        tier=AlignmentTier.TIGHT,
        runner=ivbkf_run,
        param_adapter=_adapt_identity,
    ),
    "SSMKF": MethodAlignmentSpec(
        key="SSMKF",
        tier=AlignmentTier.TIGHT,
        runner=ssmkf_1_run,
        param_adapter=_adapt_identity,
    ),
    "SSMKF-S": MethodAlignmentSpec(
        key="SSMKF-S",
        tier=AlignmentTier.TIGHT,
        runner=new_ssmkf_1_run,
        param_adapter=_adapt_identity,
    ),
    "AORKF": MethodAlignmentSpec(
        key="AORKF",
        tier=AlignmentTier.TIGHT,
        runner=aorkf_run,
        param_adapter=_adapt_identity,
    ),
    "MORKF": MethodAlignmentSpec(
        key="MORKF",
        tier=AlignmentTier.TIGHT,
        runner=ssmkf_2_run,
        param_adapter=_adapt_identity,
    ),
    "SWRKF": MethodAlignmentSpec(
        key="SWRKF",
        tier=AlignmentTier.TIGHT,
        runner=swrkf_run,
        param_adapter=_adapt_identity,
    ),
    "RSTKF@YH10": MethodAlignmentSpec(
        key="RSTKF@YH10",
        tier=AlignmentTier.TIGHT,
        runner=apivbkf_1_run,
        param_adapter=_adapt_identity,
        notes="State-first update with early stop (apivbkf_1.m).",
    ),
    "ASTF": MethodAlignmentSpec(
        key="ASTF",
        tier=AlignmentTier.UNSTABLE,
        runner=new_stkf_run,
        param_adapter=_adapt_identity,
        notes=(
            "Unsymmetrized Student-t covariance scaling amplifies 1e-16 rounding diffs over long "
            "horizons; validated via teacher-forced one-step parity and median per-step error."
        ),
    ),
    "RSTKF@YH07": MethodAlignmentSpec(
        key="RSTKF@YH07",
        tier=AlignmentTier.TIGHT,
        runner=apivbkf_run,
        param_adapter=_adapt_identity,
        notes="Weight-first fixed-N RSTKF (algorithmically identical to RSTKF_adaptive@YH09).",
    ),
    "RSTKF_adaptive": MethodAlignmentSpec(
        key="RSTKF_adaptive",
        tier=AlignmentTier.TIGHT,
        runner=apivbkf_run,
        param_adapter=_adapt_identity,
        notes="Weight-first fixed-N RSTKF (YH09 apivbkf.m).",
    ),
    "RSTKF_fixed": MethodAlignmentSpec(
        key="RSTKF_fixed",
        tier=AlignmentTier.TIGHT,
        runner=rstkf_fixed_run,
        param_adapter=_adapt_identity,
        notes="Fixed-prior Student-t VB filter (YH09 ivbkf.m).",
    ),
    "STKF": MethodAlignmentSpec(
        key="STKF",
        tier=AlignmentTier.TIGHT,
        runner=stkf_yh12_run,
        param_adapter=_adapt_identity,
        notes="Gamma-dof adaptive Student-t VB filter (YH12 aprwvivbkf.m).",
    ),
    "mixture_STKF": MethodAlignmentSpec(
        key="mixture_STKF",
        tier=AlignmentTier.TIGHT,
        runner=mixture_stkf_run,
        param_adapter=_adapt_identity,
        notes="12-component heavy-tailed mixture Student-t filter (YH12 apivbstf.m).",
    ),
    "sl_ghsst": MethodAlignmentSpec(
        key="sl_ghsst",
        tier=AlignmentTier.TIGHT,
        runner=sl_ghsst_run,
        param_adapter=_adapt_identity,
        notes="Slash process + GH skew Student-t measurement GSM filter (YH07 ikf_sl_ghsst.m).",
    ),
    "sl_ghvg": MethodAlignmentSpec(
        key="sl_ghvg",
        tier=AlignmentTier.TIGHT,
        runner=sl_ghvg_run,
        param_adapter=_adapt_identity,
        notes="Slash process + GH Variance-Gamma measurement GSM filter (YH07 ikf_sl_ghvg.m).",
    ),
    "st_ghsst": MethodAlignmentSpec(
        key="st_ghsst",
        tier=AlignmentTier.TIGHT,
        runner=st_ghsst_run,
        param_adapter=_adapt_identity,
        notes="Student-t process + GH skew Student-t measurement GSM filter (YH07 ikf_st_ghsst.m).",
    ),
    "st_ghvg": MethodAlignmentSpec(
        key="st_ghvg",
        tier=AlignmentTier.TIGHT,
        runner=st_ghvg_run,
        param_adapter=_adapt_identity,
        notes="Student-t process + GH Variance-Gamma measurement GSM filter (YH07 ikf_st_ghvg.m).",
    ),
    "vg_ghsst": MethodAlignmentSpec(
        key="vg_ghsst",
        tier=AlignmentTier.TIGHT,
        runner=vg_ghsst_run,
        param_adapter=_adapt_identity,
        notes="Variance-Gamma process + GH skew Student-t measurement GSM filter (YH07 ikf_vg_ghsst.m).",
    ),
    "vg_ghvg": MethodAlignmentSpec(
        key="vg_ghvg",
        tier=AlignmentTier.TIGHT,
        runner=vg_ghvg_run,
        param_adapter=_adapt_identity,
        notes="Variance-Gamma process + GH Variance-Gamma measurement GSM filter (YH07 ikf_vg_ghvg.m).",
    ),
    "VBAKF-PR": MethodAlignmentSpec(
        key="VBAKF-PR",
        tier=AlignmentTier.TIGHT,
        runner=vbakf_pr_run,
        param_adapter=_adapt_identity,
        notes="Inverse-Wishart adaptive Q/R VB filter (YH20 aprivbkf.m).",
    ),
    "SWVAKF": MethodAlignmentSpec(
        key="SWVAKF",
        tier=AlignmentTier.UNSTABLE,
        runner=swvakf_run,
        param_adapter=_adapt_identity,
        notes=(
            "Sliding-window variational adaptive KF (YH17 new_aprivbkf.m). Unsymmetrized "
            "backward-smoother Q/P recursion amplifies 1-ULP rounding exponentially over long "
            "horizons (confirmed identically across Octave 6.4 vs 10.3); validated via T=100 "
            "rollout, teacher-forced one-step parity, and median per-step error."
        ),
    ),
    "NUV-OIKF": MethodAlignmentSpec(
        key="NUV-OIKF",
        tier=AlignmentTier.TIGHT,
        runner=nuv_am_run,
        param_adapter=_adapt_identity,
        notes="Model-based NUV alternating minimization (AM) filter.",
    ),
    "NUV-OIKF-EM": MethodAlignmentSpec(
        key="NUV-OIKF-EM",
        tier=AlignmentTier.TIGHT,
        runner=nuv_em_run,
        param_adapter=_adapt_identity,
        notes="Model-based NUV expectation-maximization (EM) filter.",
    ),
    "MCKF": MethodAlignmentSpec(
        key="MCKF",
        tier=AlignmentTier.TIGHT,
        runner=mckf_run,
        param_adapter=_adapt_identity,
        notes="Maximum correntropy Kalman filter (centered weighted normal equations).",
    ),
}


def resolve_algorithm_key(config_entry: dict[str, Any]) -> str:
    """Map one entry from pool54 configs.json to its key in POOL54_ALGORITHMS."""
    name = config_entry["method"]["name"]
    if name == "RSTKF":
        home = config_entry.get("home")
        if home == "YH10":
            return "RSTKF@YH10"
        if home == "YH07":
            return "RSTKF@YH07"
    return name


def is_spd(P: np.ndarray) -> np.ndarray:
    """Return boolean mask over leading dims indicating finite, symmetric-PD matrices."""
    ok = np.isfinite(P).all(axis=(-1, -2))
    S = np.where(ok[..., None, None], 0.5 * (P + np.swapaxes(P, -1, -2)), np.eye(P.shape[-1]))
    return ok & (np.linalg.eigvalsh(S)[..., 0] > 0)


def assert_rollout_aligned(
    res: BaselineResult,
    ref_x: np.ndarray,
    ref_P: np.ndarray,
    *,
    tier: AlignmentTier = AlignmentTier.TIGHT,
    rtol: float = RTOL_DEFAULT,
    atol: float = ATOL_DEFAULT,
    ref_diag: dict[str, np.ndarray] | None = None,
) -> None:
    """Assert full-horizon (x, P, diag) agreement under the requested alignment tier."""
    if tier is AlignmentTier.BITWISE:
        np.testing.assert_array_equal(res.x, ref_x, err_msg="x (bitwise)")
        np.testing.assert_array_equal(res.P, ref_P, err_msg="P (bitwise)")
    else:
        np.testing.assert_allclose(res.x, ref_x, rtol=rtol, atol=atol, err_msg="x")
        np.testing.assert_allclose(res.P, ref_P, rtol=rtol, atol=atol, err_msg="P")
    if ref_diag:
        for dkey, ref_val in ref_diag.items():
            if tier is AlignmentTier.BITWISE:
                np.testing.assert_array_equal(res.diag[dkey], ref_val, err_msg=f"diag[{dkey}]")
            else:
                np.testing.assert_allclose(
                    res.diag[dkey], ref_val, rtol=rtol, atol=atol, err_msg=f"diag[{dkey}]"
                )


def assert_teacher_forced_aligned(
    step_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    x0_hat: np.ndarray,
    P0: np.ndarray,
    z: np.ndarray,
    ref_x: np.ndarray,
    ref_P: np.ndarray,
    *,
    rtol: float = RTOL_DEFAULT,
    atol: float = ATOL_DEFAULT,
    require_all_steps: bool = True,
) -> int:
    """Teacher-forced one-step alignment: feed reference (x_{k-1}, P_{k-1}) at every SPD step.

    ``step_fn(x_prev [B',nx], P_prev [B',nx,nx], z_k [B',nz]) -> (x_k, P_k)``.
    Returns total number of checked (trajectory, step) points.
    """
    B, T, nx = ref_x.shape
    x_in = np.concatenate([x0_hat[:, None], ref_x[:, :-1]], axis=1)
    P0_b = np.broadcast_to(P0, (B, nx, nx))[:, None]
    P_in = np.concatenate([P0_b, ref_P[:, :-1]], axis=1)
    valid = is_spd(P_in)
    assert valid[:, 0].all(), "Reference initial covariance must be SPD"
    checked = 0
    for k in range(T):
        sel = valid[:, k]
        if not sel.any():
            continue
        x1, P1 = step_fn(x_in[sel, k], P_in[sel, k], z[sel, k])
        np.testing.assert_allclose(x1, ref_x[sel, k], rtol=rtol, atol=atol, err_msg=f"x k={k}")
        np.testing.assert_allclose(P1, ref_P[sel, k], rtol=rtol, atol=atol, err_msg=f"P k={k}")
        checked += int(sel.sum())
    if require_all_steps:
        assert checked == B * T
    else:
        assert checked > B * T // 2
    return checked


def compute_err2(res: BaselineResult, x_true: np.ndarray) -> np.ndarray:
    """Convert BaselineResult to fixed-denominator [B, T] squared position errors."""
    fin = (
        np.isfinite(res.x).all((1, 2))
        & np.isfinite(res.P).all((1, 2, 3))
        & np.isreal(res.x).all((1, 2))
        & np.isreal(res.P).all((1, 2, 3))
    )
    err2 = np.square(np.real(res.x)[..., :2] - x_true[..., :2]).sum(-1)
    return fixed_errors(err2, fin)


def compare_pool_err2(
    config_id: str,
    family: str,
    py_err2: np.ndarray,
    ref_err2: np.ndarray,
    spec: MethodAlignmentSpec,
) -> PoolComparisonReport:
    """Evaluate Python vs reference [B, T] err2_pos against tier-specific alignment rules."""
    assert py_err2.shape == ref_err2.shape, (py_err2.shape, ref_err2.shape)
    n_traj = int(py_err2.shape[0])
    fin_py = np.isfinite(py_err2).all(axis=1)
    fin_ref = np.isfinite(ref_err2).all(axis=1)
    fin_match = bool((fin_py == fin_ref).all())

    pm_py = position_metrics(py_err2, fin_py)
    pm_ref = position_metrics(ref_err2, fin_ref)
    armse_py = float(pm_py["armse_m"])
    armse_ref = float(pm_ref["armse_m"])
    n_div_py = int(pm_py["n_divergent"])
    n_div_ref = int(pm_ref["n_divergent"])

    both = fin_py & fin_ref
    if both.any():
        rel = np.abs(py_err2[both] - ref_err2[both]) / np.maximum(np.abs(ref_err2[both]), 1e-12)
        max_rel = float(rel.max())
        med_rel = float(np.median(rel))
    else:
        max_rel = 0.0
        med_rel = 0.0

    if np.isfinite(armse_py) and np.isfinite(armse_ref):
        armse_rel = abs(armse_py - armse_ref) / max(abs(armse_ref), 1e-12)
    elif np.isinf(armse_py) and np.isinf(armse_ref):
        armse_rel = 0.0
    else:
        armse_rel = float("inf")

    failures: list[str] = []
    if spec.tier in (AlignmentTier.BITWISE, AlignmentTier.TIGHT):
        if not fin_match:
            failures.append(f"finite mismatch: py={int(fin_py.sum())} vs ref={int(fin_ref.sum())}")
        if n_div_py != n_div_ref:
            failures.append(f"divergent mismatch: py={n_div_py} vs ref={n_div_ref}")
        if max_rel > spec.err2_rtol:
            failures.append(f"max_rel_err2={max_rel:.3e} > {spec.err2_rtol:.1e}")
        if armse_rel > spec.armse_rtol:
            failures.append(
                f"armse_rel={armse_rel:.3e} > {spec.armse_rtol:.1e} "
                f"(py={armse_py:.6f}, ref={armse_ref:.6f})"
            )
    else:
        # Unstable/rounding-amplifying tier (e.g., ASTF/new_stkf): require median step agreement
        if med_rel > 1e-6:
            failures.append(f"median_rel_err2={med_rel:.3e} > 1e-6")

    return PoolComparisonReport(
        config_id=config_id,
        family=family,
        n_traj=n_traj,
        tier=spec.tier,
        finite_match=fin_match,
        n_finite_py=int(fin_py.sum()),
        n_finite_ref=int(fin_ref.sum()),
        n_div_py=n_div_py,
        n_div_ref=n_div_ref,
        armse_py=armse_py,
        armse_ref=armse_ref,
        armse_rel_diff=armse_rel,
        max_rel_err2=max_rel,
        median_rel_err2=med_rel,
        passed=not failures,
        failures=tuple(failures),
    )


def load_pool54_configs(ref_root: Path) -> list[dict[str, Any]]:
    """Load the 54 frozen pool54 baseline configs from a local reference directory."""
    path = ref_root / "code/pool54/configs.json"
    entries = json.loads(path.read_text(encoding="utf-8"))
    return [c for c in entries if c.get("pool54")]


def load_pool54_family_data(
    ref_root: Path, family: str, limit: int | None = None
) -> tuple[TrackModel, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load (model, z, x0_hat, x_true, P0_filter) for one of the 15 training-prior families."""
    path = ref_root / f"artifacts/data/{family}.npz"
    with np.load(path, allow_pickle=False) as d:
        sl = slice(None, limit)
        z = np.asarray(d["z"][sl], dtype=np.float64)
        x0_hat = np.asarray(d["x0_hat"][sl], dtype=np.float64)
        x_true = np.asarray(d["x_true"][sl], dtype=np.float64)
        P0f = np.asarray(d["P0_filter"][sl], dtype=np.float64)
        model = TrackModel(
            F=np.asarray(d["F"], dtype=np.float64),
            H=np.asarray(d["H"], dtype=np.float64),
            Q0=np.asarray(d["Q0"], dtype=np.float64),
            R0=np.asarray(d["R0"], dtype=np.float64),
            P0=np.asarray(d["P0"], dtype=np.float64),
            x0=np.asarray(d["x0"], dtype=np.float64),
            T=1.0,
            nx=4,
            nz=2,
        )
    return model, z, x0_hat, x_true, P0f


def load_pool54_ref_err2(
    ref_root: Path, config_id: str, family: str, limit: int | None = None
) -> np.ndarray:
    """Concatenate reference err2_pos shards from derived/pool54/<cfg>/prior-<family>/."""
    slug = config_id.replace("@", "-").replace(":", "_")
    folder = ref_root / "derived/pool54" / slug / f"prior-{family}"
    shards = sorted(folder.glob("*.npz"))
    if not shards:
        raise FileNotFoundError(f"No reference shards in {folder}")
    chunks = []
    seen = 0
    for sp in shards:
        with np.load(sp, allow_pickle=False) as a:
            arr = np.asarray(a["err2_pos"], dtype=np.float64)
        chunks.append(arr)
        seen += arr.shape[0]
        if limit is not None and seen >= limit:
            break
    out = np.concatenate(chunks, axis=0)
    return out[:limit] if limit is not None else out
