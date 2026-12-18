"""Noise family generators and per-step ground-truth labels (design v1 §3.3, §4).

Two-step workflow:

    spec = noiseset(family, rng, model, T)        # draw per-trajectory family parameters (JSON-serializable)
    nr   = noisegen(spec, model, T, B, rng)       # realize B noise sequences and labels from spec

Time convention:
    Step index k = 0..T-1 corresponds to t = k+1 in the paper MATLAB loops. Process noise w[:, k]
    advances the previous state to x_true[:, k], and measurement perturbation v[:, k] is added to
    H * x_true[:, k]. Cosine slow-drift is written uniformly as c0 + c1 * cos(pi * (k+1) / T),
    matching cos(pi * t / ts) in the papers bitwise.

Covariance convention (labels record the exact covariance used to generate each step):
    Q_true[k] = Dq^{1/2} * Q0 * Dq^{1/2}, Dq = diag(q_scale[:, k, :]), q_scale shape [B, T, nx],
    scaling per state component; except for the multi-outlier paper (independent x/y axis outliers),
    all nx entries at a given step are equal.
    R_true[k] = Dr^{1/2} * Rb * Dr^{1/2}, Dr = diag(r_scale[:, k, :]); Rb = R0, except in inaccurate-Q/R
    paper benchmarks where Rb = R0^{1/2} * C(rho) * R0^{1/2}, with rho recorded in r_corr[B].
    Colored families (F6, H2, F10+F6, paper colored): v_k = a * v_{k-1} + e_k, v_{-1} = 0; r_scale and
    meas_contam describe the driving noise e_k, and AR coefficients are stored in ar_coef[B].
    Skewed family F8: outlier steps follow Huang's skew_noise.m, sampling
    y = Delta * u + Lambda^{-1/2} * utchol(R0) * eps, u = |sqrt(r1 / lambda) * n|,
    lambda_i ~ Gamma(nu/2, scale=2/nu), r1 = 20; r_scale stores 1/lambda_i and meas_contam is True;
    the random skew term Delta * u is not included in bias_true.
    bias_true is deterministic bias (F5/H3/paper time-varying bias), already included in v.

Labels:
    meas_contam [B,T,nz] bool  whether that channel drew an outlier (or skewed) component at this step
    proc_contam [B,T]    bool  whether any process noise group drew an outlier component at this step
    family_id   [B]      int   F1..F10->1..10, H1..H3->11..13, F11->14, H4->15, F12->16, papers->21..30

Rate-switching families (2026-09-25, design-v1.md §4.1; purely additive, leaves F1-F10/H1-H3 untouched):
    F11  Trajectory split into 2-3 segments (each >= 60 steps, uniform cut points); each segment draws
         independent p_seg (40% zero, 60% log-uniform in [0.002, 0.2]), kappa log-uniform in [50, 2000],
         and active side uniform over meas/proc/both.
         params = {"segments": ((start, p_meas, p_proc, kappa), ...), "sides": (...)}.
    H4   Held-out: fixed "first 0.75T clean, last 0.25T dense p=0.15" or reverse (50/50), kappa
         log-uniform in [500, 2000], dense side uniform over meas/proc/both; same params format as F11
         plus "order".
    Process and measurement draw independently per segment (even when side == "both"); labels as usual.

Wide-range slow-drift family (2026-09-26, design-v1.md §4 v9; purely additive, leaves F7 untouched):
    F12  Same form as F7: Q_k = (c0 + c1 * cos(pi * (k+1) / T)) * Q0, independent R; c0 log-uniform in
         [0.05, 100] (covering P_SWVB Q scale ~60 and R scale 0.05), c1/c0 in [0, 0.5]; family_id 16.
         Same params keys as F7 (cq0, cq1, cr0, cr1); included in mix v3 training.
    ``mean_contam_rate(spec, model, T)`` computes time-averaged scheduled contamination rates
    (p_meas, p_proc) for any spec (for optional prior-rate input §4.1) without consuming RNG draws.

Implementation notes:
    Each spec is lowered to canonical parameters (piecewise contamination p/kappa, cosine scales, bias,
    AR, skew), then stacked into [B, T, ...] arrays for vectorized realization; the only time loop is
    the AR recurrence (no loop over B). Bitwise reproducible for a given (spec, seed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from policykf.datagen.model import TrackModel

FAMILY_IDS: dict[str, int] = {
    **{f"F{i}": i for i in range(1, 11)},
    "H1": 11,
    "H2": 12,
    "H3": 13,
    "F11": 14,
    "H4": 15,
    "F12": 16,
    "F10m": 19,
    "F13": 17,  # Persistent contamination; added independently without altering legacy streams
    "F14": 18,  # Q/R scale step
    "P_KL": 21,
    "P_SSMFW": 22,
    "P_AORKF": 23,
    "P_MULTI": 24,
    "P_GST": 25,
    "P_COLORED": 26,
    "P_INACCQR": 27,
    "P_SWVB": 28,
    "P_SWT": 29,
    "P_BIAS": 30,
}
TRAIN_FAMILIES: tuple[str, ...] = tuple(f"F{i}" for i in range(1, 11))
HELDOUT_FAMILIES: tuple[str, ...] = ("H1", "H2", "H3")
# Rate-switching families (design-v1.md §4.1): F11 enters mix v2 training; H4 is eval-only. Kept out of
# the two tuples above so default training mix, val set, and legacy eval set remain bitwise identical.
RATE_SWITCH_FAMILIES: tuple[str, ...] = ("F11", "H4")
F11_MIN_SEG = 60
F11_P_ZERO = 0.40
F11_P_RANGE = (0.002, 0.2)
F11_KAPPA_RANGE = (50.0, 2000.0)
H4_DENSE_P = 0.15
H4_DENSE_FRAC = 0.25
H4_KAPPA_RANGE = (500.0, 2000.0)
# Wide-range slow-drift family (design-v1.md §4 v9): F12 enters mix v3 training; kept out of TRAIN_FAMILIES.
SLOWVAR_FAMILIES: tuple[str, ...] = ("F12",)
F12_C0_RANGE = (0.05, 100.0)
F12_C1_FRAC = (0.0, 0.5)
SIDES = ("meas", "proc", "both")

SKEW_R1 = 20.0  # Scale r1 for the positive half-normal term in skew_noise.m

_PAPER_ROOT = "papers/huang_yulong_papers_and_code"


@dataclass(frozen=True)
class NoiseSpec:
    """Noise mechanism and sampled parameters for a single trajectory.

    Attributes:
        family: "F1".."F10", held-out "H1".."H3", or paper benchmark "P_<paper>".
        params: sampled concrete parameters; contains only Python scalars, strings, tuples, dicts, and None.
    """

    family: str
    params: dict


@dataclass(frozen=True)
class NoiseRealization:
    """Noise realization and per-step labels for B trajectories (see module docstring for conventions)."""

    w: np.ndarray            # [B,T,nx] process noise
    v: np.ndarray            # [B,T,nz] measurement perturbation (including AR, skew, and bias)
    meas_contam: np.ndarray  # [B,T,nz] bool
    proc_contam: np.ndarray  # [B,T] bool
    q_scale: np.ndarray      # [B,T,nx] Q_true = Dq^{1/2} Q0 Dq^{1/2}
    r_scale: np.ndarray      # [B,T,nz] R_true = Dr^{1/2} Rb Dr^{1/2}
    bias_true: np.ndarray    # [B,T,nz]
    family_id: np.ndarray    # [B] int64
    ar_coef: np.ndarray      # [B] colored-noise AR coefficient (0 for white)
    r_corr: np.ndarray       # [B] measurement channel correlation rho for off-diagonal Rb (default 0)
    skew_precision: np.ndarray | None = None  # F8 Gamma precision; omitted by default
    skew_shift: np.ndarray | None = None      # F8 delta*u on outlier channels only; omitted by default


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------


def utchol(P: np.ndarray) -> np.ndarray:
    """Upper-triangular square root C satisfying C * C^T = P (Grewal & Andrews utchol.m convention)."""
    J = np.eye(P.shape[0])[::-1]
    return J @ np.linalg.cholesky(J @ P @ J) @ J


def _logu(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def _u(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def _sign(rng: np.random.Generator) -> float:
    return 1.0 if rng.random() < 0.5 else -1.0


def _sigma_r(model: TrackModel) -> np.ndarray:
    return np.sqrt(np.diag(model.R0))


# ---------------------------------------------------------------------------
# Within-family parameter sampling (design §4 ranges)
# ---------------------------------------------------------------------------


def _draw_mix(rng: np.random.Generator) -> dict:
    """F1/F2: p in [0.01, 0.20], kappa log-uniform in [50, 2000]."""
    return {"p": _u(rng, 0.01, 0.20), "kappa": _logu(rng, 50.0, 2000.0)}


def _draw_segments(rng: np.random.Generator, T: int) -> dict:
    """F4 one side: 3-4 segments, min length T//10, p in [0, 0.3], kappa log-uniform in [50, 1000]."""
    nseg = int(rng.integers(3, 5))
    m = T // 10
    cuts = np.sort(rng.integers(0, T - nseg * m + 1, size=nseg - 1))
    starts = (0,) + tuple(int(c + (j + 1) * m) for j, c in enumerate(cuts))
    p = tuple(_u(rng, 0.0, 0.3) for _ in range(nseg))
    kappa = tuple(_logu(rng, 50.0, 1000.0) for _ in range(nseg))
    return {"starts": starts, "p": p, "kappa": kappa}


def _draw_bias(rng: np.random.Generator, model: TrackModel, T: int) -> dict:
    """F5: step or ramp bias with 1-3 switches; first segment is zero, subsequent segments draw
    independent magnitude in [0.5, 5]*sigma_R and sign per channel.

    First segment is zero because a constant-velocity model observes position only: a constant bias
    present from step 0 is unobservable from position, whereas bias changes are identifiable via the
    dynamics prior (revised 2026-09-25).
    """
    sig = _sigma_r(model)
    mode = "step" if rng.random() < 0.5 else "ramp"
    ramp_len = int(rng.integers(5, 41)) if mode == "ramp" else 1
    nsw = int(rng.integers(1, 4))
    gap = ramp_len + 10  # Keep at least 10 constant steps between consecutive switches
    lo = int(0.05 * T)
    while nsw > 1 and int(0.9 * T) - nsw * gap < 0:
        nsw -= 1
    avail = int(0.9 * T) - nsw * gap
    if avail < 0:
        raise ValueError(f"T={T} is too short to place bias switches")
    u = np.sort(rng.integers(0, avail + 1, size=nsw))
    switch = tuple(int(lo + uj + j * gap) for j, uj in enumerate(u))
    levels = ((0.0,) * len(sig),) + tuple(
        tuple(float(_sign(rng) * _u(rng, 0.5, 5.0) * s) for s in sig) for _ in range(nsw)
    )
    return {"mode": mode, "ramp_len": ramp_len, "switch": switch, "levels": levels}


def _draw_cos(rng: np.random.Generator) -> dict:
    """F7 one side: c0 log-uniform in [0.1, 10], c1/c0 in [0, 0.5]."""
    c0 = _logu(rng, 0.1, 10.0)
    return {"c0": c0, "c1": c0 * _u(rng, 0.0, 0.5)}


def _draw_cos_wide(rng: np.random.Generator) -> dict:
    """F12 one side: c0 log-uniform in F12_C0_RANGE, c1/c0 in F12_C1_FRAC (same form as F7, wider range)."""
    c0 = _logu(rng, *F12_C0_RANGE)
    return {"c0": c0, "c1": c0 * _u(rng, *F12_C1_FRAC)}


def _seg_rates(side: str, p: float) -> tuple[float, float]:
    """Map active side to (p_meas, p_proc)."""
    return (p if side in ("meas", "both") else 0.0, p if side in ("proc", "both") else 0.0)


def _draw_rate_switch(rng: np.random.Generator, T: int, m=F11_MIN_SEG) -> dict:
    """F11: 2-3 segments of length >= F11_MIN_SEG; per-segment p_seg (40% zero), kappa, and side."""
    if T < 2 * m:
        raise ValueError(f"F11 requires T >= {2 * m}, got T={T}")
    nseg = int(rng.integers(2, min(3, T // m) + 1))
    cuts = np.sort(rng.integers(0, T - nseg * m + 1, size=nseg - 1))
    starts = (0,) + tuple(int(c + (j + 1) * m) for j, c in enumerate(cuts))
    segs, sides = [], []
    for st in starts:
        p = 0.0 if rng.random() < F11_P_ZERO else _logu(rng, *F11_P_RANGE)
        kappa = _logu(rng, *F11_KAPPA_RANGE)
        side = SIDES[int(rng.integers(0, 3))]
        pm, pp = _seg_rates(side, p)
        segs.append((int(st), pm, pp, kappa))
        sides.append(side)
    return {"segments": tuple(segs), "sides": tuple(sides)}


def _draw_h4(rng: np.random.Generator, T: int) -> dict:
    """H4: first 0.75T clean and last 0.25T dense p=0.15 (or reversed, 50/50); kappa log-uniform in [500, 2000]."""
    cut = int(round((1.0 - H4_DENSE_FRAC) * T))
    order = "clean_first" if rng.random() < 0.5 else "dense_first"
    kappa = _logu(rng, *H4_KAPPA_RANGE)
    side = SIDES[int(rng.integers(0, 3))]
    pm, pp = _seg_rates(side, H4_DENSE_P)
    dense_len = T - cut
    if order == "clean_first":
        segs = ((0, 0.0, 0.0, kappa), (cut, pm, pp, kappa))
        sides = ("none", side)
    else:
        segs = ((0, pm, pp, kappa), (dense_len, 0.0, 0.0, kappa))
        sides = (side, "none")
    return {"segments": segs, "sides": sides, "order": order}


def noiseset(family: str, rng: np.random.Generator, model: TrackModel, T: int,
             *, iid_only: bool = False) -> NoiseSpec:
    """Sample one parameter set within the given family per design §4.

    Args:
        family: "F1".."F12" or "H1".."H4"; use paper_specs() for paper benchmarks.
        rng: random number generator.
        model: tracking model; sigma_R = sqrt(diag(R0)) scales bias and skew amplitudes.
        T: sequence length for segment boundaries.

    Returns:
        NoiseSpec with JSON-serializable params.
    """
    if family == "F10m":
        base = noiseset("F10", rng, model, T, iid_only=True)
        return NoiseSpec("F10m", base.params)
    if iid_only:
        if family != "F10":
            raise ValueError("iid_only is only valid for the no-combo sub-family of F10")
        return NoiseSpec("F10", {"proc": _draw_mix(rng), "meas": _draw_mix(rng),
                                 "combo": "none", "extra": {}})
    if family in ("F13", "F14"):
        return _draw_temporal_spec(family, rng, T)
    sig = _sigma_r(model)
    nz = model.nz
    if family in ("F1", "F2"):
        params = _draw_mix(rng)
    elif family == "F3":
        mixes = [_draw_mix(rng) for _ in range(nz)]
        params = {"p": tuple(m["p"] for m in mixes), "kappa": tuple(m["kappa"] for m in mixes)}
    elif family == "F4":
        params = {"proc": _draw_segments(rng, T), "meas": _draw_segments(rng, T)}
    elif family == "F5":
        params = _draw_bias(rng, model, T)
    elif family == "F6":
        params = {"a": _u(rng, 0.2, 0.8), **_draw_mix(rng)}
    elif family == "F7":
        q, r = _draw_cos(rng), _draw_cos(rng)
        params = {"cq0": q["c0"], "cq1": q["c1"], "cr0": r["c0"], "cr1": r["c1"]}
    elif family == "F8":
        params = {
            "p": _u(rng, 0.05, 0.20),
            "delta": tuple(float(_sign(rng) * _u(rng, 0.0, 3.0) * s) for s in sig),
            "nu": _u(rng, 3.0, 10.0),
        }
    elif family == "F9":
        params = {}
    elif family == "F10":
        combo = ("F5", "F6", "F7")[int(rng.integers(0, 3))]
        proc, meas = _draw_mix(rng), _draw_mix(rng)
        if combo == "F5":
            extra = _draw_bias(rng, model, T)
        elif combo == "F6":
            extra = {"a": _u(rng, 0.2, 0.8)}
        else:
            q, r = _draw_cos(rng), _draw_cos(rng)
            extra = {"cq0": q["c0"], "cq1": q["c1"], "cr0": r["c0"], "cr1": r["c1"]}
        params = {"proc": proc, "meas": meas, "combo": combo, "extra": extra}
    elif family == "H1":
        side = "meas" if rng.random() < 0.5 else "proc"
        params = {"side": side, "p": _u(rng, 0.2, 0.3), "kappa": _logu(rng, 2000.0, 5000.0)}
    elif family == "H2":
        params = {"a": _u(rng, 0.8, 0.95), **_draw_mix(rng)}
    elif family == "H3":
        period = int(rng.integers(40, 201))
        params = {
            "period": period,
            "amp": tuple(float(_sign(rng) * _u(rng, 0.5, 5.0) * s) for s in sig),
            # Phase is restricted to period/4 or 3*period/4 so the triangle wave is exactly zero at k=0
            # (initial bias is unobservable; see _draw_bias).
            "phase": tuple(
                float(period * (0.25 if rng.random() < 0.5 else 0.75)) for _ in range(nz)
            ),
        }
    elif family == "F11":
        params = _draw_rate_switch(rng, T, 16 if model.nx == 7 else F11_MIN_SEG)
    elif family == "H4":
        params = _draw_h4(rng, T)
    elif family == "F12":
        q, r = _draw_cos_wide(rng), _draw_cos_wide(rng)
        params = {"cq0": q["c0"], "cq1": q["c1"], "cr0": r["c0"], "cr1": r["c1"]}
    else:
        raise ValueError(f"Unknown noise family {family!r}; use paper_specs() for paper benchmarks")
    return NoiseSpec(family=family, params=params)


# ---------------------------------------------------------------------------
# Paper benchmark specs (design §4 "paper suite", values taken from MATLAB source)
# ---------------------------------------------------------------------------


def _side(starts: tuple, p: tuple, kappa: tuple, joint: tuple | None = None) -> dict:
    """Piecewise contamination spec: p/kappa are tuples per segment (one entry per noise group)."""
    if joint is None:
        joint = tuple(True for _ in starts)
    return {"starts": starts, "p": p, "kappa": kappa, "joint": joint}


def _stationary(p: float, kappa: float) -> dict:
    return _side((0,), ((p,),), ((kappa,),))


_CLEAN = _side((0,), ((0.0,),), ((1.0,),))

PAPER_EVAL_T: dict[str, int] = {
    "P_KL": 100,
    "P_SSMFW": 200,
    "P_AORKF": 200,
    "P_MULTI": 1000,
    "P_GST": 400,
    "P_COLORED": 100,
    "P_INACCQR": 1000,
    "P_SWVB": 1000,
    "P_SWT": 1000,
    "P_BIAS": 1000,
}


def _paper(family: str, T: int, T_paper: int, source: str, note: str, **canon: Any) -> NoiseSpec:
    params = {"T": int(T), "T_paper": int(T_paper), "source": source, "model_note": note}
    params.update(canon)
    return NoiseSpec(family=family, params=params)


def paper_specs(T: int | None = None) -> dict[str, NoiseSpec]:
    """Paper benchmark specifications.

    Process/measurement contamination multipliers, probabilities, cosine scales, and biases match the
    author MATLAB code; multipliers apply to this model's Q0/R0 (q=0.5, r=100). Differences between
    each paper's model and this model are noted in params["model_note"].

    Args:
        T: when None, uses PAPER_EVAL_T horizons (paper horizon capped at 1000); when an integer,
           builds segments for that length for all specs except P_MULTI. P_MULTI requires T=1000
           and noisegen raises ValueError otherwise.

    Returns:
        {family: NoiseSpec}, where params["T"] is the constructed horizon and must match generation T.
    """
    specs: dict[str, NoiseSpec] = {}

    def TL(name: str) -> int:
        return PAPER_EVAL_T[name] if T is None else int(T)

    n = TL("P_KL")
    specs["P_KL"] = _paper(
        "P_KL", n, 100,
        f"{_PAPER_ROOT}/A_Novel_KullbackLeibler_Divergence_Minimization-Based_Adaptive_"
        "Students_t-Filter/main.m:21-24,100-111",
        "Paper uses q=1, P0=diag(100,100,100,100), ts=100; multipliers applied to this model's Q0/R0",
        proc=_stationary(0.05, 1000.0), meas=_stationary(0.05, 1000.0),
    )
    n = TL("P_SSMFW")
    specs["P_SSMFW"] = _paper(
        "P_SSMFW", n, 200,
        f"{_PAPER_ROOT}/MatlabcodesforthepaperANovelOutlier-RobustKalmanFilteringFramework"
        "basedonStatisticalSimilarityMeasure/main_data.m:13,21-24",
        "Paper uses q=1, ts=200; multipliers applied to this model's Q0/R0",
        proc=_stationary(0.05, 100.0), meas=_stationary(0.05, 500.0),
    )
    n = TL("P_AORKF")
    specs["P_AORKF"] = _paper(
        "P_AORKF", n, 200,
        f"{_PAPER_ROOT}/CodeonStatisticalSimilarityMeasureSSM-basedAdaptiveRobustKF/Code on "
        "Statistical Similarity MeasureSSM-based Adaptive Robust KF/main.m:73-98",
        "Matches this model (q=0.5, r=100, P0=diag(1e4,1e4,100,100), ts=200)",
        proc=_stationary(0.05, 1000.0), meas=_stationary(0.10, 1000.0),
    )
    half = 500
    specs["P_MULTI"] = _paper(
        "P_MULTI", 1000, 1000,
        f"{_PAPER_ROOT}/AdemocodeforthepaperAnovelmultiple-outlier-robustKalmanfilter/Demo code "
        "for the paper ''A novel multiple-outlier-robust Kalman filter''/main.m:94-170",
        "Paper uses q=1; joint process/measurement outliers for first 500 steps, independent x/y-axis outliers for last 500 steps; fixed T=1000",
        proc=_side((0, half), ((0.03, 0.03), (0.03, 0.10)), ((300.0, 300.0), (300.0, 400.0)),
                   (True, False)),
        meas=_side((0, half), ((0.03, 0.03), (0.03, 0.10)), ((500.0, 500.0), (500.0, 300.0)),
                   (True, False)),
        proc_groups=(0, 1, 0, 1), meas_groups=(0, 1), T_required=1000,
    )
    n = TL("P_GST")
    q4 = (0, n // 4, n // 2, 3 * n // 4)
    specs["P_GST"] = _paper(
        "P_GST", n, 400,
        f"{_PAPER_ROOT}/MatlabCodesforthepaperAnovelrobustGaussian-Studentstmixturedistribution"
        "basedKalmanfilter/Matlab Codes for the paper ``A novel robust Gaussian-Student's t "
        "mixture distribution based Kalman filter''/main.m:20-28,68-110",
        "Paper uses scalar model F=0.5, Q0=R0=100, x0=100, P0=1000, ts=400; 4 equal segments, "
        "multipliers applied to this model's Q0/R0",
        proc=_side(q4, ((0.0,), (0.01,), (0.05,), (0.0,)), ((1000.0,),) * 4),
        meas=_side(q4, ((0.0,), (0.01,), (0.05,), (0.0,)), ((100.0,),) * 4),
    )
    n = TL("P_COLORED")
    specs["P_COLORED"] = _paper(
        "P_COLORED", n, 100,
        f"{_PAPER_ROOT}/Robust_Gaussian_Approximate_Filter_and_Smoother_with_Colored_Heavy-Tailed_"
        "Measurement_Noise_Huang_Yulong/Acta_Automatica_Sinica_MATLAB/main.m:18-35,97-110",
        "Paper uses 5-state nonlinear tracking (range Cr=10 m, bearing), ts=100; here AR coef 0.5 and "
        "driving noise 95% N(0,R0)+5% N(0,100R0) are applied to this linear model; paper draws initial "
        "v from the mixture, here v_{-1}=0",
        proc=_CLEAN, meas=_stationary(0.05, 100.0), ar=0.5,
    )
    n = TL("P_INACCQR")
    specs["P_INACCQR"] = _paper(
        "P_INACCQR", n, 1000,
        f"{_PAPER_ROOT}/MatlabcodeforthepaperANovelAdaptiveKalmanFilterwithInaccurateProcessand"
        "MeasurementNoiseCovarianceMatrices/Matlab code for the paper 'A Novel Adaptive Kalman "
        "Filter with Inaccurate Process and Measurement Noise Covariance Matrices'/main.m:13-18,"
        "64-66",
        "Paper uses q=1, R1=100*[1 0.5;0.5 1], x0=[100,100,10,10], P0=diag(100); scales applied to "
        "this model's Q0 and R0 with correlation rho=0.5",
        proc=_CLEAN, meas=_CLEAN, qcos=(6.5, 0.5), rcos=(0.1, 0.05), r_corr=0.5,
    )
    n = TL("P_SWVB")
    specs["P_SWVB"] = _paper(
        "P_SWVB", n, 1000,
        f"{_PAPER_ROOT}/ImplementationcodesforthepaperASlideWindowVariationalAdaptiveKalman"
        "Filter/main.m:13-18,24,55-57",
        "Paper uses q=1, Q_s=10, cos(0.5*2*pi*t/ts)=cos(pi*t/ts), R1 corr 0.5, x0=[100,100,10,10]; "
        "scales applied to this model's Q0 and R0 with correlation rho=0.5",
        proc=_CLEAN, meas=_CLEAN, qcos=(65.0, 5.0), rcos=(0.1, 0.05), r_corr=0.5,
    )
    n = TL("P_SWT")
    specs["P_SWT"] = _paper(
        "P_SWT", n, 5000,
        f"{_PAPER_ROOT}/MatlabcodeofASlidingWindowVariationalOutlier-RobustKalmanFilterbasedon"
        "StudentstNoiseModelling/Matlab code of A Sliding Window Variational Outlier-Robust "
        "Kalman Filter based on Student's t Noise Modelling/main_data.m:22-33,43-58",
        "Matches this model (q=0.5, r=100); paper uses stationary contamination over ts=5000, evaluated up to 1000 steps",
        proc=_stationary(0.10, 100.0), meas=_stationary(0.10, 100.0),
    )
    n = TL("P_BIAS")
    s2 = int(math.ceil(n / 3)) - 1       # First step with t = k+1 >= n/3
    s3 = int(math.floor(2 * n / 3))      # First step with t = k+1 > 2n/3
    specs["P_BIAS"] = _paper(
        "P_BIAS", n, 10000,
        f"{_PAPER_ROOT}/MatlabcodeforthepaperANewRobustKalmanFilterwithAdaptiveEstimateofTime-"
        "VaryingMeasurementBias/main.m:10-19,55-72",
        "Paper uses scalar model F=0.5, Q=100, R0=100, Nk=10000; here process noise uses this model's Q0, "
        "measurement is 90% N(0,R0)+10% N(0,100R0) plus bias 10->30->10 m (three equal thirds), evaluated up to 1000 steps",
        proc=_CLEAN, meas=_stationary(0.10, 100.0),
        bias={"starts": (s2, s3), "levels": ((10.0, 10.0), (30.0, 30.0), (10.0, 10.0)),
              "ramp_len": 1},
    )
    return specs


# ---------------------------------------------------------------------------
# spec -> canonical parameters -> [B, T, ...] schedules
# ---------------------------------------------------------------------------


def _canon(spec: NoiseSpec, model: TrackModel, T: int) -> dict:
    """Lower any family's params into canonical parameters (piecewise contamination, cosine scales, bias, AR, skew)."""
    f, p = spec.family, spec.params
    nx, nz = model.nx, model.nz
    c: dict[str, Any] = {
        "proc": _CLEAN, "meas": _CLEAN,
        "proc_groups": (0,) * nx, "meas_groups": (0,) * nz,
        "qcos": (1.0, 0.0), "rcos": (1.0, 0.0),
        "bias": None, "tri": None, "ar": 0.0, "skew": None, "r_corr": 0.0,
    }

    def bias_of(b: dict) -> dict:
        return {"starts": b["switch"], "levels": b["levels"], "ramp_len": b["ramp_len"]}

    if f.startswith("P_"):
        if int(p["T"]) != T:
            raise ValueError(f"{f} was built for T={p['T']} and cannot be used with T={T}")
        if "T_required" in p and int(p["T_required"]) != T:
            raise ValueError(f"{f} requires T={p['T_required']}, got T={T}")
        c.update({k: v for k, v in p.items() if k in c})
    elif f == "F1":
        c["meas"] = _stationary(p["p"], p["kappa"])
    elif f == "F2":
        c["proc"] = _stationary(p["p"], p["kappa"])
    elif f == "F3":
        c["meas"] = _side((0,), (tuple(p["p"]),), (tuple(p["kappa"]),), (False,))
        c["meas_groups"] = tuple(range(nz))
    elif f == "F4":
        for side in ("proc", "meas"):
            s = p[side]
            c[side] = _side(s["starts"], tuple((x,) for x in s["p"]),
                            tuple((x,) for x in s["kappa"]))
    elif f == "F5":
        c["bias"] = bias_of(p)
    elif f in ("F6", "H2"):
        c["meas"], c["ar"] = _stationary(p["p"], p["kappa"]), p["a"]
    elif f in ("F7", "F12"):
        c["qcos"], c["rcos"] = (p["cq0"], p["cq1"]), (p["cr0"], p["cr1"])
    elif f == "F8":
        c["meas"] = _stationary(p["p"], 1.0)
        c["skew"] = {"delta": p["delta"], "nu": p["nu"]}
    elif f == "F9":
        pass
    elif f in ("F10", "F10m"):
        c["proc"] = _stationary(p["proc"]["p"], p["proc"]["kappa"])
        c["meas"] = _stationary(p["meas"]["p"], p["meas"]["kappa"])
        e = p["extra"]
        if p["combo"] == "none":
            pass
        elif p["combo"] == "F5":
            c["bias"] = bias_of(e)
        elif p["combo"] == "F6":
            c["ar"] = e["a"]
        elif p["combo"] == "F7":
            c["qcos"], c["rcos"] = (e["cq0"], e["cq1"]), (e["cr0"], e["cr1"])
        else:
            raise ValueError(f"Unknown F10 combo {p['combo']!r}")
    elif f == "H1":
        c[p["side"]] = _stationary(p["p"], p["kappa"])
    elif f == "H3":
        c["tri"] = {"period": p["period"], "amp": p["amp"], "phase": p["phase"]}
    elif f in RATE_SWITCH_FAMILIES:
        segs = p["segments"]
        starts = tuple(int(s[0]) for s in segs)
        # Process and measurement use separate segment schedules sharing kappa; inactive side has p = 0.
        c["meas"] = _side(starts, tuple((float(s[1]),) for s in segs),
                          tuple((float(s[3]),) for s in segs))
        c["proc"] = _side(starts, tuple((float(s[2]),) for s in segs),
                          tuple((float(s[3]),) for s in segs))
    else:
        raise ValueError(f"Unknown noise family {f!r}")
    return c


def _pad(rows: list, fill: float, dtype: type = np.float64) -> np.ndarray:
    """Pad variable-length per-trajectory sequences to a [B, S, ...] array using fill."""
    S = max(len(r) for r in rows)
    out = []
    for r in rows:
        a = np.asarray(r, dtype=dtype)
        pad = np.full((S - len(r),) + a.shape[1:], fill, dtype=dtype)
        out.append(np.concatenate([a, pad], axis=0))
    return np.stack(out)


def _sidesched(sides: list[dict], T: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Piecewise contamination -> per-step (p [B,T,G], kappa [B,T,G], joint [B,T])."""
    starts = _pad([s["starts"] for s in sides], fill=T, dtype=np.int64)       # [B,S]
    p = _pad([s["p"] for s in sides], fill=0.0)                                # [B,S,G]
    kappa = _pad([s["kappa"] for s in sides], fill=1.0)
    joint = _pad([s["joint"] for s in sides], fill=True, dtype=bool)           # [B,S]
    k = np.arange(T)
    seg = (starts[:, None, :] <= k[None, :, None]).sum(-1) - 1                 # [B,T]
    p_k = np.take_along_axis(p, seg[:, :, None], axis=1)
    kappa_k = np.take_along_axis(kappa, seg[:, :, None], axis=1)
    joint_k = np.take_along_axis(joint, seg, axis=1)
    return p_k, kappa_k, joint_k


def _cossched(cs: list[tuple], T: int) -> np.ndarray:
    """c0 + c1 * cos(pi * (k+1) / T) -> [B,T]."""
    c = np.asarray(cs, dtype=np.float64)
    ang = np.cos(np.pi * np.arange(1, T + 1, dtype=np.float64) / T)
    return c[:, 0:1] + c[:, 1:2] * ang[None, :]


def _biassched(canons: list[dict], T: int, nz: int) -> np.ndarray:
    """Piecewise step/ramp bias + triangle-wave bias -> [B,T,nz].

    Triangle wave b = A * (4 * |frac((k + phi) / P) - 0.5| - 1), giving b = A when k + phi == 0 (mod P).
    """
    B = len(canons)
    k = np.arange(T, dtype=np.float64)
    zero = {"starts": (), "levels": ((0.0,) * nz,), "ramp_len": 1}
    bs = [c["bias"] or zero for c in canons]
    levels = [tuple(b["levels"]) for b in bs]
    S = max(len(lv) for lv in levels)
    levels = np.stack([np.asarray(lv + (lv[-1],) * (S - len(lv)), dtype=np.float64)
                       for lv in levels])                                       # [B,S,nz]
    starts = np.asarray([tuple(b["starts"]) + (T,) * (S - len(b["levels"])) for b in bs],
                        dtype=np.float64).reshape(B, S - 1)                   # [B,S-1]
    ramp = np.asarray([max(int(b["ramp_len"]), 1) for b in bs], dtype=np.float64)
    frac = np.clip((k[None, :, None] - starts[:, None, :] + 1.0) / ramp[:, None, None], 0.0, 1.0)
    step = np.diff(levels, axis=1)                                             # [B,S-1,nz]
    bias = levels[:, None, 0, :] + np.einsum("bts,bsn->btn", frac, step)
    tri_amp = np.zeros((B, nz))
    tri_phase = np.zeros((B, nz))
    tri_period = np.ones(B)
    for i, c in enumerate(canons):
        if c["tri"] is not None:
            tri_amp[i], tri_phase[i] = c["tri"]["amp"], c["tri"]["phase"]
            tri_period[i] = c["tri"]["period"]
    phase = np.mod((k[None, :, None] + tri_phase[:, None, :]) / tri_period[:, None, None], 1.0)
    return bias + tri_amp[:, None, :] * (4.0 * np.abs(phase - 0.5) - 1.0)


def _mixdraw(
    rng: np.random.Generator, p: np.ndarray, kappa: np.ndarray, joint: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian-mixture component selection: draws kappa*cov with prob p; joint steps share one draw across groups."""
    u = rng.random(p.shape)
    u = np.where(joint[..., None], u[..., :1], u)
    contam = u < p
    return contam, np.where(contam, kappa, 1.0)


def mean_contam_rate(spec: NoiseSpec, model: TrackModel, T: int) -> tuple[float, float]:
    """Time-averaged scheduled contamination rate (p_meas, p_proc): averages per-step rates over groups, then over T.

    Depends only on spec and consumes no RNG draws. Uniform across F1-F10, H families, paper benchmarks,
    and F11 (length-weighted average for piecewise families); families without contamination (F5, F7, F9,
    F12, H3) return (0, 0). F8's skewed component is counted on the measurement side with rate p.
    """
    if spec.family == "F13":
        p, side = spec.params["p"], spec.params["side"]
        return (p if side in ("meas", "both") else 0.,
                p if side in ("proc", "both") else 0.)
    if spec.family == "F14":
        return 0., 0.
    c = _canon(spec, model, T)
    rp = _sidesched([c["meas"]], T)[0]
    qp = _sidesched([c["proc"]], T)[0]
    return float(rp.mean()), float(qp.mean())


def noisegen(
    spec: NoiseSpec | list[NoiseSpec] | tuple[NoiseSpec, ...],
    model: TrackModel,
    T: int,
    B: int,
    rng: np.random.Generator,
    *, with_latents: bool = False,
) -> NoiseRealization:
    """Generate B length-T process/measurement noise realizations and per-step labels from spec.

    Args:
        spec: a single NoiseSpec (shared by all B trajectories) or a length-B sequence from one family.
        model: tracking model.
        T: sequence length.
        B: number of trajectories.
        rng: random number generator; draw order is fixed so (spec, seed) is bitwise reproducible.

    Returns:
        NoiseRealization (see module docstring for conventions).
    """
    specs = [spec] * B if isinstance(spec, NoiseSpec) else list(spec)
    if len(specs) != B:
        raise ValueError(f"Number of specs ({len(specs)}) does not match B={B}")
    family = specs[0].family
    if any(s.family != family for s in specs):
        raise ValueError("A batch can only contain a single noise family")
    if family in ("F13", "F14"):
        return _generate_temporal_noise(specs, model, T, rng)
    nx, nz = model.nx, model.nz
    canons = [_canon(s, model, T) for s in specs]
    qgroups = np.asarray(canons[0]["proc_groups"], dtype=np.int64)
    rgroups = np.asarray(canons[0]["meas_groups"], dtype=np.int64)
    skew = canons[0]["skew"] is not None

    # Schedules: per-step contamination probability, multiplier, and slow-drift scales (deterministic).
    qp, qk, qj = _sidesched([c["proc"] for c in canons], T)
    rp, rk, rj = _sidesched([c["meas"] for c in canons], T)
    qc = _cossched([c["qcos"] for c in canons], T)
    rc = _cossched([c["rcos"] for c in canons], T)
    bias = _biassched(canons, T, nz)
    ar = np.asarray([float(c["ar"]) for c in canons])
    rho = np.asarray([float(c["r_corr"]) for c in canons])

    # Process noise: w_k = Dq^{1/2} * utchol(Q0) * eps
    pcontam, pscale = _mixdraw(rng, qp, qk, qj)                           # [B,T,Gq]
    q_scale = qc[:, :, None] * pscale[:, :, qgroups]                       # [B,T,nx]
    proc_contam = pcontam.any(axis=-1)
    w = np.sqrt(q_scale) * (rng.standard_normal((B, T, nx)) @ utchol(model.Q0).T)

    # Measurement driving noise: e_k = Dr^{1/2} * utchol(Rb) * eps, where Rb may carry correlation rho
    mcontam, mscale = _mixdraw(rng, rp, rk, rj)                           # [B,T,Gr]
    meas_contam = mcontam[:, :, rgroups]
    r_scale = rc[:, :, None] * mscale[:, :, rgroups]                       # [B,T,nz]
    sr = np.sqrt(np.diag(model.R0))
    rhos, irho = np.unique(rho, return_inverse=True)                      # Typically a single value
    Lr = np.stack([utchol(sr[:, None] * ((1.0 - r) * np.eye(nz) + r) * sr[None, :])
                   for r in rhos])[irho]                                   # [B,nz,nz]
    eps = np.einsum("bij,btj->bti", Lr, rng.standard_normal((B, T, nz)))
    e = np.sqrt(r_scale) * eps

    skew_precision = skew_shift = None
    # Skewed heavy-tailed (skew_noise.m): outlier steps draw e = Delta * u + Lambda^{-1/2} * utchol(R0) * eps
    if skew:
        delta = np.asarray([c["skew"]["delta"] for c in canons], dtype=np.float64)  # [B,nz]
        nu = np.asarray([c["skew"]["nu"] for c in canons], dtype=np.float64)[:, None, None]
        lam = rng.gamma(nu / 2.0, 2.0 / nu, size=(B, T, nz))
        u = np.abs(np.sqrt(SKEW_R1 / lam) * rng.standard_normal((B, T, nz)))
        e_skew = delta[:, None, :] * u + np.sqrt(rc[:, :, None] / lam) * eps
        e = np.where(meas_contam, e_skew, e)
        r_scale = np.where(meas_contam, rc[:, :, None] / lam, r_scale)
        if with_latents:
            skew_precision = lam.copy()
            skew_shift = np.where(meas_contam, delta[:, None, :] * u, 0.0)

    # Colored measurement noise: v_k = a * v_{k-1} + e_k, v_{-1} = 0 (only time loop)
    if np.any(ar != 0.0):
        v = np.empty_like(e)
        vk = np.zeros((B, nz))
        for k in range(T):
            vk = ar[:, None] * vk + e[:, k]
            v[:, k] = vk
    else:
        v = e.copy()
    v = v + bias

    return NoiseRealization(
        w=w,
        v=v,
        meas_contam=meas_contam,
        proc_contam=proc_contam,
        q_scale=q_scale,
        r_scale=r_scale,
        bias_true=bias,
        family_id=np.full(B, FAMILY_IDS[family], dtype=np.int64),
        ar_coef=ar,
        r_corr=rho,
        skew_precision=skew_precision, skew_shift=skew_shift,
    )


# F13/F14: original persistence generation formulas, consolidated here with internal helper names.
def _temporal_log_uniform(rng, low, high):
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def _draw_temporal_spec(family, rng, T):
    if family == "F13":
        return NoiseSpec(
            family,
            {
                "p": float(rng.uniform(0.02, 0.2)),
                "length": _temporal_log_uniform(rng, 2, 40),
                "kappa": _temporal_log_uniform(rng, 50, 2000),
                "side": str(rng.choice(["meas", "proc", "both"], p=[0.75, 0.125, 0.125])),
            },
        )
    if family != "F14" or T < 20:
        raise ValueError("F14 scale step requires at least 20 steps")
    mode = str(rng.choice(["q", "r", "async"]))
    # Two distinct time slots with no rejection resampling; Q-first / R-first equally likely.
    cuts = [int(rng.integers(T // 5, 2 * T // 5)), int(rng.integers(3 * T // 5, 4 * T // 5))]
    rng.shuffle(cuts)
    q, r = [_temporal_log_uniform(rng, 2, 32) for _ in range(2)]
    qlevels = (1.0, q) if rng.random() < 0.5 else (q, 1.0)
    rlevels = (1.0, r) if rng.random() < 0.5 else (r, 1.0)
    return NoiseSpec(
        family,
        {
            "mode": mode,
            "q_cut": cuts[0],
            "r_cut": cuts[1],
            "q_levels": qlevels if mode != "r" else (1.0, 1.0),
            "r_levels": rlevels if mode != "q" else (1.0, 1.0),
        },
    )


def _temporal_markov_mask(rng, p, length, T):
    p, length = np.asarray(p), np.asarray(length)
    if np.any((p <= 0) | (p >= 1) | (length < 1) | (p / (1 - p) / length > 1)):
        raise ValueError("Invalid stationary Markov parameters")
    u = rng.random((len(p), T))
    mask = np.empty(u.shape, dtype=bool)
    mask[:, 0] = u[:, 0] < p
    for k in range(1, T):
        mask[:, k] = u[:, k] < np.where(mask[:, k - 1], 1 - 1 / length, p / (1 - p) / length)
    return mask


def _generate_temporal_noise(specs, model, T, rng):
    B, nx, nz = len(specs), model.nx, model.nz
    family = specs[0].family
    qs, rs = np.ones((B, T)), np.ones((B, T))
    pm, mm = np.zeros((B, T), dtype=bool), np.zeros((B, T), dtype=bool)
    if family == "F13":
        p = np.array([s.params["p"] for s in specs])
        length = np.array([s.params["length"] for s in specs])
        kappa = np.array([s.params["kappa"] for s in specs])[:, None]
        # Process and measurement use independent Markov chains; "both" does not share masks.
        pm = _temporal_markov_mask(rng, p, length, T)
        mm = _temporal_markov_mask(rng, p, length, T)
        pm &= np.array([s.params["side"] in ("proc", "both") for s in specs])[:, None]
        mm &= np.array([s.params["side"] in ("meas", "both") for s in specs])[:, None]
        qs, rs = np.where(pm, kappa, 1.0), np.where(mm, kappa, 1.0)
    elif family == "F14":
        t = np.arange(T)
        for dest, side in ((qs, "q"), (rs, "r")):
            cuts = np.array([s.params[f"{side}_cut"] for s in specs])[:, None]
            levels = np.array([s.params[f"{side}_levels"] for s in specs])
            dest[:] = np.where(t < cuts, levels[:, :1], levels[:, 1:])
    else:
        raise ValueError(f"Unknown temporal noise family {family}")
    q_scale = np.broadcast_to(qs[..., None], (B, T, nx)).copy()
    r_scale = np.broadcast_to(rs[..., None], (B, T, nz)).copy()
    return NoiseRealization(
        w=np.sqrt(q_scale) * (rng.standard_normal((B, T, nx)) @ utchol(model.Q0).T),
        v=np.sqrt(r_scale) * (rng.standard_normal((B, T, nz)) @ utchol(model.R0).T),
        meas_contam=np.broadcast_to(mm[..., None], (B, T, nz)).copy(),
        proc_contam=pm,
        q_scale=q_scale,
        r_scale=r_scale,
        bias_true=np.zeros((B, T, nz)),
        family_id=np.full(B, FAMILY_IDS[family], dtype=np.int64),
        ar_coef=np.zeros(B),
        r_corr=np.zeros(B),
    )
