"""Demo scenario generator: drawn waypoints -> centripetal Catmull-Rom smoothing -> arc-length
constant-speed resampling -> ground truth; noise card compositions, manual injections, and filter faults.

Scale and time conventions follow ``policykf.datagen.model.trackset()`` used in training (q=0.5,
r=100, T_s=1 s, P0=diag(1e4,1e4,100,100), x0=[0,0,10,10]) and ``policykf.datagen.sim.trajsim``:

    x_true[k] = F*x_true[k-1] + w[k] (x_true[-1] == x0), z[k] = H*x_true[k] + v[k], k = 0..T-1;
    x0_hat = x0 + chol(P0)*eps. Filters receive only (F, H, Q0, R0, P0, x0_hat, z) with nominal Q0/R0
    and never access ground truth.

Drawn mode: the sketch defines a baseline motion s_k (constant speed v along the spline, s_0 = x0),
with truth = s_k + d_k and deviation d_k = F*d_{k-1} + w_tilde_k. By default w_tilde retains only
process-shock steps (nominal process noise q=0.5 causes multi-kilometer random walk that drowns out
the sketch); enabling process_nominal sets w_tilde = w. Random CV mode: truth = F*x + w.

Noise cards can be freely combined in a fixed composition order (see COMPOSITION):
    Process: nominal -> cosine time-varying scale * shock (replaced by independent kappa-variance draw)
             * Student-t scale -> applied to truth;
    Measurement: nominal (with channel correlation rho_xy) -> cosine time-varying scale * outlier
                 (variance replaced by kappa*R, not added) * Student-t scale
                 -> temporal AR(1) (applied to driving noise so outliers trail off, matching training family F6)
                 -> range scaling -> additive offsets (bias step, ghost) -> manual injections (final layer).
Each component draws from an independent substream (SeedSequence([seed, tag, stream_id])), so toggling
one card does not alter draws of other cards. Formulas come from the repo generators
(F1/F2/F5/F6/F7 and P_AORKF in policykf.datagen.noise; O1/O2/O4/O5 in policykf/bayes_ref/oof.py).
"""

from __future__ import annotations

import copy
import hashlib
import math

import numpy as np

from policykf.datagen.model import trackset

MAX_T = 3000

TS = 1.0
TAG_NOISE = 0x44454D4F4E4F4953  # "DEMONOIS"
TAG_X0 = 0x44454D4F58304841  # "DEMOX0HA"
SPEC_VERSION = 2


def model():
    return trackset()


SIGMA_R = float(math.sqrt(trackset().R0[0, 0]))  # 10 m

# ---------------------------------------------------------------------------
# Centripetal Catmull-Rom spline and arc-length resampling
# ---------------------------------------------------------------------------


def _dedupe(points: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    keep = [points[0]]
    for p in points[1:]:
        if np.linalg.norm(p - keep[-1]) > tol:
            keep.append(p)
    return np.asarray(keep, dtype=np.float64)


def _segments(points: np.ndarray, alpha: float = 0.5) -> list[tuple]:
    """Per-segment (P0,P1,P2,P3,t0,t1,t2,t3); endpoints use mirrored phantom points P_{-1}=2P_0-P_1, P_n=2P_{n-1}-P_{n-2}."""
    ext = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    segs = []
    for i in range(1, len(ext) - 2):
        P = ext[i - 1 : i + 3]
        t = [0.0]
        for j in range(3):
            t.append(t[-1] + max(float(np.linalg.norm(P[j + 1] - P[j])), 1e-12) ** alpha)
        segs.append((*P, *t))
    return segs


def _eval(seg: tuple, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Barry-Goldman pyramid evaluation: position C(t) and derivative dC/dt (t in [t1, t2])."""
    P0, P1, P2, P3, t0, t1, t2, t3 = seg
    t = np.asarray(t, dtype=np.float64)[:, None]
    A1 = (t1 - t) / (t1 - t0) * P0 + (t - t0) / (t1 - t0) * P1
    A2 = (t2 - t) / (t2 - t1) * P1 + (t - t1) / (t2 - t1) * P2
    A3 = (t3 - t) / (t3 - t2) * P2 + (t - t2) / (t3 - t2) * P3
    dA1 = (P1 - P0) / (t1 - t0)
    dA2 = (P2 - P1) / (t2 - t1)
    dA3 = (P3 - P2) / (t3 - t2)
    B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
    B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
    dB1 = (A2 - A1) / (t2 - t0) + (t2 - t) / (t2 - t0) * dA1 + (t - t0) / (t2 - t0) * dA2
    dB2 = (A3 - A2) / (t3 - t1) + (t3 - t) / (t3 - t1) * dA2 + (t - t1) / (t3 - t1) * dA3
    C = (t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2
    dC = (B2 - B1) / (t2 - t1) + (t2 - t) / (t2 - t1) * dB1 + (t - t1) / (t2 - t1) * dB2
    return C, dC


def spline_dense(waypoints, step: float = 1.0) -> tuple[np.ndarray, np.ndarray, list]:
    """Dense sampling: returns global parameter u (segment index + fraction), positions [N,2], and segments."""
    pts = _dedupe(np.asarray(waypoints, dtype=np.float64).reshape(-1, 2))
    if len(pts) < 2:
        raise ValueError("At least two distinct waypoints are required")
    segs = _segments(pts)
    us, ps = [], []
    for i, seg in enumerate(segs):
        chord = float(np.linalg.norm(seg[2] - seg[1]))
        n = int(min(max(math.ceil(chord / step), 32), 20000))
        frac = np.linspace(0.0, 1.0, n + 1)[:-1] if i < len(segs) - 1 else np.linspace(0, 1, n + 1)
        t = seg[5] + frac * (seg[6] - seg[5])
        C, _ = _eval(seg, t)
        us.append(i + frac)
        ps.append(C)
    return np.concatenate(us), np.vstack(ps), segs


def _at(segs: list, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Global parameter u -> position and unit tangent."""
    idx = np.clip(np.floor(u).astype(int), 0, len(segs) - 1)
    pos = np.empty((len(u), 2))
    tan = np.empty((len(u), 2))
    for i in np.unique(idx):
        sel = idx == i
        seg = segs[i]
        t = seg[5] + (u[sel] - i) * (seg[6] - seg[5])
        C, dC = _eval(seg, t)
        pos[sel] = C
        tan[sel] = dC / np.maximum(np.linalg.norm(dC, axis=1, keepdims=True), 1e-300)
    return pos, tan


def drawn_base(waypoints, speed: float, ts: float = TS) -> np.ndarray:
    """Resample along the spline at constant speed by arc length: returns baseline states [T+1, 4] (row 0 is x0, t = k*T_s)."""
    if not (speed > 0):
        raise ValueError("Speed must be positive")
    u, p, segs = spline_dense(waypoints)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    L = float(cum[-1])
    T = int(math.floor(L / (speed * ts) + 1e-9))
    if T < 1:
        raise ValueError(
            f"Track is too short: total length {L:.1f} m < one sampling step {speed * ts:.1f} m"
        )
    s = np.arange(T + 1) * speed * ts
    j = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(cum) - 2)
    f = (s - cum[j]) / np.maximum(cum[j + 1] - cum[j], 1e-300)
    uk = u[j] + np.clip(f, 0.0, 1.0) * (u[j + 1] - u[j])
    pos, tan = _at(segs, uk)
    return np.hstack([pos, speed * tan])


def path_length(waypoints) -> float:
    _, p, _ = spline_dense(waypoints)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


# ---------------------------------------------------------------------------
# Noise cards, filter fault cards, and shortcut presets
# ---------------------------------------------------------------------------


def _num(default, lo, hi, label, unit="", integer=False, log=False, step=None, null=None):
    return dict(
        kind="num",
        default=default,
        min=lo,
        max=hi,
        label=label,
        unit=unit,
        integer=integer,
        log=log,
        step=step,
        null=null,
    )


def _choice(default, options, label):
    return dict(kind="choice", default=default, options=options, label=label)


_DIR = _choice(
    "random", [["random", "Random direction"], ["fixed", "Fixed direction"]], "Direction"
)
_ANGLE = _num(0.0, -180.0, 180.0, "Angle", "deg", step=5)
_T_MID = dict(integer=True, null="Track midpoint")

CARDS: dict[str, dict] = {
    "meas_outlier": dict(
        label="Measurement Outlier",
        desc="With probability p, replace step measurement noise variance by kappa*R (replacement, not additive)",
        source="policykf.datagen.noise F1; YH16 (P_AORKF) measurement side",
        params=dict(
            p=_num(0.10, 0.0, 0.5, "Outlier prob p", step=0.005),
            kappa=_num(1000.0, 1.0, 1e5, "Scale kappa", log=True),
        ),
    ),
    "proc_shock": dict(
        label="Process Shock",
        desc="With probability p, replace step process noise with independent kappa-variance draw; alters truth",
        source="policykf.datagen.noise F2; YH16 (P_AORKF) process side",
        params=dict(
            p=_num(0.02, 0.0, 0.5, "Shock prob p", step=0.005),
            kappa=_num(200.0, 1.0, 1e5, "Scale kappa", log=True),
        ),
    ),
    "student_t": dict(
        label="Student-t Noise",
        desc="Multiply step variance by 1/lam with lam ~ Gamma(nu/2, 2/nu); nu_proc=0 disables process side",
        source="policykf/bayes_ref/oof.py O1",
        params=dict(
            nu=_num(3.0, 0.5, 1000.0, "Meas nu", log=True),
            nu_proc=_num(0.0, 0.0, 1000.0, "Proc nu (0=off)", step=0.5),
        ),
    ),
    "ghost": dict(
        label="Ghost Burst",
        desc="Each step starts a k-step constant measurement offset with prob p_start (random direction per track)",
        source="policykf/bayes_ref/oof.py O5",
        params=dict(
            p_start=_num(0.02, 0.0, 0.5, "Burst prob", step=0.005),
            k=_num(5, 1, 500, "Duration", "steps", integer=True),
            amp=_num(100.0, 0.0, 5000.0, "Amplitude", "m", step=10),
        ),
    ),
    "correlated": dict(
        label="Correlated Noise",
        desc="Temporal: AR(1) v_k = rho_t*v_{k-1} + e_k on driving noise (outliers trail off); Channel: x/y correlation rho_xy in R",
        source="policykf.datagen.noise F6 (temporal pool C2); oof.py O2",
        params=dict(
            rho_t=_num(0.5, -0.99, 0.99, "Temporal AR(1) rho_t", step=0.01),
            rho_xy=_num(0.0, -0.99, 0.99, "Channel corr rho_xy", step=0.01),
        ),
    ),
    "time_varying": dict(
        label="Time-Varying Noise",
        desc="Cosine: scale Q, R by c0+c1*cos(pi*(k+1)/T); Range: scale measurement noise by (1+||p||/d0)",
        source="policykf.datagen.noise F7 (temporal pool C3a); oof.py O4",
        params=dict(
            form=_choice(
                "cos", [["cos", "Cosine modulation"], ["range", "Range-dependent"]], "Form"
            ),
            cq0=_num(3.0, 0.0, 100.0, "Q mean c_q0", step=0.1),
            cq1=_num(1.5, 0.0, 100.0, "Q amp c_q1", step=0.1),
            cr0=_num(0.3, 0.0, 100.0, "R mean c_r0", step=0.05),
            cr1=_num(0.15, 0.0, 100.0, "R amp c_r1", step=0.05),
            d0=_num(2000.0, 10.0, 1e6, "Range scale d0", "m", log=True),
        ),
    ),
    "bias_step": dict(
        label="Sensor Bias Step",
        desc="Add constant measurement bias of magnitude m*sigma_R from step k_s to the end",
        source="policykf.datagen.noise F5 (single step)",
        params=dict(
            t_s=_num(None, 0, MAX_T - 1, "Start step k_s", "step", **_T_MID),
            mag=_num(3.0, 0.0, 100.0, "Magnitude m", "x sigma_R", step=0.5),
            dir=_DIR,
            angle=_ANGLE,
        ),
    ),
}
FAULTS: dict[str, dict] = {
    "push_bias": dict(
        label="Estimate Push",
        desc="After measurement update at step k, push filter position estimate by m*sigma_R (truth and z unchanged)",
        source="Push P2",
        params=dict(
            t=_num(None, 0, MAX_T - 1, "Step k", "step", **_T_MID),
            m=_num(5.0, 1.0, 30.0, "Magnitude m", "x sigma_R", step=0.5),
            dir=_DIR,
            angle=_ANGLE,
        ),
    ),
    "push_overconf": dict(
        label="Overconfident Push",
        desc="Push filter estimate and scale its covariance P by c (wrong and overconfident)",
        source="Push P3",
        params=dict(
            t=_num(None, 0, MAX_T - 1, "Step k", "step", **_T_MID),
            m=_num(5.0, 1.0, 30.0, "Magnitude m", "x sigma_R", step=0.5),
            dir=_DIR,
            angle=_ANGLE,
            c=_num(0.01, 0.001, 1.0, "P scale c", log=True),
        ),
    ),
}
FAULT_ORDER = ("push_bias", "push_overconf")

# Shortcut presets: clicking replaces the corresponding card group (noise or faults); cards/params remain editable afterward.
SHORTCUTS: list[dict] = [
    dict(id="nominal", label="Nominal Gaussian (clean)", noise={}),
    dict(
        id="meas",
        label="Measurement Outliers (YH16 meas side)",
        noise={"meas_outlier": dict(p=0.10, kappa=1000.0)},
    ),
    dict(
        id="yh16",
        label="YH16 Two-Sided Outliers",
        noise={
            "meas_outlier": dict(p=0.10, kappa=1000.0),
            "proc_shock": dict(p=0.05, kappa=1000.0),
        },
    ),
    dict(
        id="c2a",
        label="Temporal C2a: AR(1) 0.5 + mild outliers",
        noise={"correlated": dict(rho_t=0.5, rho_xy=0.0), "meas_outlier": dict(p=0.01, kappa=50.0)},
    ),
    dict(
        id="c2c",
        label="Temporal C2c: AR(1) 0.5 + outliers",
        noise={
            "correlated": dict(rho_t=0.5, rho_xy=0.0),
            "meas_outlier": dict(p=0.10, kappa=1000.0),
        },
    ),
    dict(
        id="c3a",
        label="Cosine Time-Varying C3a",
        noise={"time_varying": dict(form="cos", cq0=3.0, cq1=1.5, cr0=0.3, cr1=0.15)},
    ),
    dict(id="o1a", label="OOF O1a: Student-t nu=3", noise={"student_t": dict(nu=3.0, nu_proc=0.0)}),
    dict(
        id="o1b",
        label="OOF O1b: Student-t nu=1.5 + proc t nu=3",
        noise={"student_t": dict(nu=1.5, nu_proc=3.0)},
    ),
    dict(
        id="o2a",
        label="OOF O2a: Channel corr 0.7 + outliers",
        noise={
            "correlated": dict(rho_t=0.0, rho_xy=0.7),
            "meas_outlier": dict(p=0.10, kappa=300.0),
        },
    ),
    dict(
        id="o4a",
        label="OOF O4a: Range-dependent R (d0=2000 m)",
        noise={"time_varying": dict(form="range", d0=2000.0)},
    ),
    dict(
        id="o5a", label="OOF O5a: Ghost bursts", noise={"ghost": dict(p_start=0.02, k=5, amp=100.0)}
    ),
    dict(
        id="o5b",
        label="OOF O5b: Strong ghost bursts",
        noise={"ghost": dict(p_start=0.02, k=20, amp=300.0)},
    ),
    dict(id="bias", label="Sensor Bias Step (3 sigma_R)", noise={"bias_step": dict(mag=3.0)}),
    dict(
        id="p2a", label="Filter Fault: Push 5 sigma_R (E8 P2a)", faults={"push_bias": dict(m=5.0)}
    ),
    dict(
        id="p2b", label="Filter Fault: Push 20 sigma_R (E8 P2b)", faults={"push_bias": dict(m=20.0)}
    ),
    dict(
        id="p3",
        label="Filter Fault: Push 5 sigma_R & P*0.01 (E8 P3)",
        faults={"push_overconf": dict(m=5.0, c=0.01)},
    ),
    dict(id="nofault", label="No Fault (clear faults)", faults={}),
]

# Composition order (documented in README and UI hints)
COMPOSITION = [
    "Process noise: nominal N(0,Q0) -> cosine time-varying scale * shock (independent kappa*Q0 draw) * t-scale 1/lam -> applied to truth"
    " (drawn mode retains only shock steps by default)",
    "Measurement noise: nominal N(0,R) (with channel corr rho_xy) -> cosine time-varying scale * outlier (variance scaled by kappa, replacement)"
    " * t-scale 1/lam",
    "-> temporal AR(1): v_k = rho_t*v_{k-1} + e_k (applied to driving noise so outliers trail off, matching training family F6)",
    "-> range scaling * (1+||p||/d0) -> additive offsets: bias step, ghost -> manual injections (final layer)",
    "Filter faults: affect only the filter, applied after measurement update at step k (truth and z unchanged; matches E8 hook)",
]

STREAM = dict(
    w=1,
    v=2,
    meas_mix=3,
    proc_mix=4,
    proc_alt=5,
    t_meas=6,
    t_proc=7,
    ghost=8,
    bias=9,
    fault0=10,
    fault1=11,
)


def _rng(seed: int, name: str) -> np.random.Generator:
    """Independent substream per component so toggling one card does not perturb other cards."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), TAG_NOISE, STREAM[name]]))


# ---------------------------------------------------------------------------
# Normalization and validation of JSON-serializable scenario specs
# ---------------------------------------------------------------------------

DEFAULT_SPEC = dict(
    version=SPEC_VERSION,
    mode="drawn",
    waypoints=[],
    speed=15.0,
    T=400,
    process_nominal=False,
    traj_seed=1,
    noise=dict(seed=20261102, cards={"meas_outlier": {}}),
    faults={},
    x0_seed=1,
    manual=[],
)

# v1 scenario file (single-preset) -> card composition (different random streams, digest no longer matches)
_V1 = {
    "clean": lambda p: {},
    "meas_outlier": lambda p: {"meas_outlier": p},
    "proc_shock": lambda p: {"proc_shock": p},
    "both_yh16": lambda p: {
        "meas_outlier": dict(p=p.get("p_meas", 0.1), kappa=p.get("k_meas", 1e3)),
        "proc_shock": dict(p=p.get("p_proc", 0.05), kappa=p.get("k_proc", 1e3)),
    },
    "student_t": lambda p: {"student_t": p},
    "ghost": lambda p: {"ghost": p},
    "corr_xy": lambda p: {
        "correlated": dict(rho_t=0.0, rho_xy=p.get("rho", 0.7)),
        "meas_outlier": dict(p=p.get("p", 0.1), kappa=p.get("kappa", 300.0)),
    },
    "corr_ar": lambda p: {
        "correlated": dict(rho_t=p.get("rho", 0.5), rho_xy=0.0),
        "meas_outlier": dict(p=p.get("p", 0.01), kappa=p.get("kappa", 50.0)),
    },
    "tv_cos": lambda p: {"time_varying": dict(form="cos", **p)},
    "tv_range": lambda p: {"time_varying": dict(form="range", **p)},
}


def _val(x, name: str, lo: float, hi: float, integer: bool = False) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} is not numeric: {x!r}") from e
    if not math.isfinite(v) or v < lo or v > hi:
        raise ValueError(f"{name}={v} out of range [{lo}, {hi}]")
    return int(round(v)) if integer else v


def _norm_card(name: str, defs: dict, given) -> dict:
    given = given or {}
    if not isinstance(given, dict):
        raise ValueError(f"Parameters for card {name} must be a dict")
    out = {}
    for key, d in defs["params"].items():
        v = given.get(key, d["default"])
        if d["kind"] == "choice":
            if v not in [o[0] for o in d["options"]]:
                raise ValueError(f"{defs['label']}.{d['label']} value {v!r} is not a valid option")
            out[key] = v
        elif v is None and d.get("null"):
            out[key] = None
        else:
            out[key] = _val(v, f"{defs['label']}.{d['label']}", d["min"], d["max"], d["integer"])
    if name == "time_varying" and (out["cq1"] > out["cq0"] or out["cr1"] > out["cr0"]):
        raise ValueError(
            "Time-varying noise: cosine amplitude c1 cannot exceed mean c0 (variance would become negative)"
        )
    return out


def normalize(spec: dict) -> dict:
    """Fill defaults and validate; returns a new dict without mutating input."""
    s = copy.deepcopy(DEFAULT_SPEC)
    warnings = []
    for k, v in (spec or {}).items():
        if k in s:
            s[k] = copy.deepcopy(v)
    if s["mode"] not in ("drawn", "random_cv"):
        raise ValueError(f"Unknown track mode {s['mode']!r}")
    s["speed"] = _val(s["speed"], "speed", 0.5, 200.0)
    s["T"] = _val(s["T"], "random track steps T", 10, MAX_T, True)
    s["process_nominal"] = bool(s["process_nominal"])
    for key in ("x0_seed", "traj_seed"):
        s[key] = _val(s[key], key, 0, 2**62, True)
    wp = s["waypoints"]
    if s["mode"] == "drawn":
        try:
            wp = [[float(a), float(b)] for a, b in wp]
        except (TypeError, ValueError) as e:
            raise ValueError("Waypoints must have format [[x, y], ...]") from e
        if len(wp) < 2 or not np.isfinite(np.asarray(wp)).all():
            raise ValueError("Drawn mode requires at least two finite waypoints")
        if max(abs(c) for p in wp for c in p) > 1e6:
            raise ValueError("Waypoint coordinates exceed +/-1e6 m")
    s["waypoints"] = wp
    noise = s["noise"] if isinstance(s["noise"], dict) else {}
    if "preset" in noise:  # v1 file
        conv = _V1.get(noise["preset"])
        if conv is None:
            raise ValueError(f"Unknown v1 noise preset {noise['preset']!r}")
        noise = dict(seed=noise.get("seed", 20261102), cards=conv(dict(noise.get("params") or {})))
        warnings.append(
            "v1 scenario file: single preset converted to card composition; random streams differ from v1"
        )
    cards = noise.get("cards", DEFAULT_SPEC["noise"]["cards"])
    if not isinstance(cards, dict):
        raise ValueError("noise.cards must be a {card_name: params} dict")
    bad = [k for k in cards if k not in CARDS]
    if bad:
        raise ValueError(f"Unknown noise card(s): {bad}")
    s["noise"] = dict(
        seed=_val(noise.get("seed", 20261102), "noise.seed", 0, 2**62, True),
        cards={k: _norm_card(k, CARDS[k], cards[k]) for k in CARDS if k in cards},
    )
    faults = s["faults"] or {}
    if not isinstance(faults, dict) or [k for k in faults if k not in FAULTS]:
        raise ValueError(f"Unknown filter fault(s): {list(faults)}")
    s["faults"] = {k: _norm_card(k, FAULTS[k], faults[k]) for k in FAULT_ORDER if k in faults}
    manual = []
    for i, item in enumerate(s["manual"] or []):
        kind = item.get("type")
        if kind == "outlier":
            manual.append(
                dict(
                    type=kind,
                    k=_val(item["k"], f"manual[{i}].k", 0, 10**7, True),
                    sigma=_val(item.get("sigma", 30.0), f"manual[{i}].sigma", 0.0, 1e4),
                    angle_deg=_val(item.get("angle_deg", 0.0), f"manual[{i}].angle_deg", -720, 720),
                )
            )
        elif kind == "bias":
            k0 = _val(item["k0"], f"manual[{i}].k0", 0, 10**7, True)
            k1 = _val(item["k1"], f"manual[{i}].k1", 0, 10**7, True)
            manual.append(
                dict(
                    type=kind,
                    k0=min(k0, k1),
                    k1=max(k0, k1),
                    bx_sigma=_val(item.get("bx_sigma", 3.0), f"manual[{i}].bx", -1e4, 1e4),
                    by_sigma=_val(item.get("by_sigma", 3.0), f"manual[{i}].by", -1e4, 1e4),
                )
            )
        elif kind == "shock":
            manual.append(
                dict(
                    type=kind,
                    k=_val(item["k"], f"manual[{i}].k", 0, 10**7, True),
                    dv=_val(item.get("dv", 10.0), f"manual[{i}].dv", -1e3, 1e3),
                    angle_deg=_val(
                        item.get("angle_deg", 90.0), f"manual[{i}].angle_deg", -720, 720
                    ),
                )
            )
        else:
            raise ValueError(f"Unknown manual injection type {kind!r}")
    s["manual"] = manual
    s["version"] = SPEC_VERSION
    if warnings:
        s["_warnings"] = warnings
    return s


def mc_spec(spec: dict, i: int) -> dict:
    """i-th Monte Carlo spec: shifts noise.seed by +i and x0_seed by +i; track and noise config unchanged. i=0 is the original scenario."""
    s = copy.deepcopy(spec)
    s["noise"] = dict(s["noise"], seed=int(s["noise"]["seed"]) + i)
    s["x0_seed"] = int(s["x0_seed"]) + i
    return s


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def _shock(vel: np.ndarray, item: dict) -> np.ndarray:
    """Maneuver shock: delta-v rotated by angle_deg (CCW positive) relative to current true velocity; modifies velocity only."""
    sp = float(np.linalg.norm(vel))
    head = vel / sp if sp > 1e-9 else np.array([1.0, 0.0])
    a = math.radians(item["angle_deg"])
    d = item["dv"] * np.array(
        [
            head[0] * math.cos(a) - head[1] * math.sin(a),
            head[0] * math.sin(a) + head[1] * math.cos(a),
        ]
    )
    return np.array([0.0, 0.0, d[0], d[1]])


def _resolve_t(value, T: int) -> int:
    return (T - 1) // 2 if value is None else int(value)


def _direction(card: dict, rng_factory) -> float:
    if card["dir"] == "random":
        return float(rng_factory().uniform(0.0, 2.0 * np.pi))
    return math.radians(card["angle"])


def digest(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    return h.hexdigest()[:16]


def generate(s: dict) -> dict:
    """Normalized spec -> truth, measurements, labels, and fault events (composition order in module docstring and COMPOSITION)."""
    m = model()
    F, H = m.F, m.H
    warnings = list(s.get("_warnings", []))
    if s["mode"] == "drawn":
        base = drawn_base(s["waypoints"], s["speed"])
        T = len(base) - 1
        if T > MAX_T:
            raise ValueError(
                f"Track has {T} steps, exceeding max {MAX_T}; shorten the track or increase speed"
            )
        if T < 10:
            raise ValueError(
                f"Track has only {T} steps (minimum 10); draw a longer track or decrease speed"
            )
        x0 = base[0].copy()
    else:
        base, T, x0 = None, s["T"], m.x0.copy()
    cards, seed = s["noise"]["cards"], s["noise"]["seed"]
    k1 = np.arange(1, T + 1, dtype=np.float64)
    tv = cards.get("time_varying")
    cosine = tv is not None and tv["form"] == "cos"
    st = cards.get("student_t")

    # ---- Process noise ----
    g = np.ones(T)
    shock = np.zeros(T, dtype=bool)
    if cosine:
        g = g * (tv["cq0"] + tv["cq1"] * np.cos(np.pi * k1 / T))
    if "proc_shock" in cards:
        ps = cards["proc_shock"]
        fired = _rng(seed, "proc_mix").random(T) < ps["p"]
        g = np.where(fired, g * ps["kappa"], g)
        shock |= fired
    if st and st["nu_proc"] > 0:
        lam_p = _rng(seed, "t_proc").gamma(st["nu_proc"] / 2, 2 / st["nu_proc"], size=T)
        g = g / lam_p
        shock |= (1.0 / lam_p) >= 10.0
    eta = np.where(
        shock[:, None],
        _rng(seed, "proc_alt").standard_normal((T, 4)),
        _rng(s["traj_seed"], "w").standard_normal((T, 4)),
    )
    w = np.sqrt(g)[:, None] * (eta @ np.linalg.cholesky(m.Q0).T)
    if base is not None and not s["process_nominal"]:
        w = w * shock[:, None]  # drawn mode: retain shock steps only

    shocks: dict[int, list] = {}
    for item in s["manual"]:
        if item["type"] == "shock":
            if item["k"] >= T:
                warnings.append(f"Maneuver shock step {item['k']} exceeds track length; ignored")
                continue
            shocks.setdefault(item["k"], []).append(item)
    truth = np.empty((T, 4))
    if base is None:
        x = x0.copy()
        for k in range(T):
            x = F @ x + w[k]
            for item in shocks.get(k, ()):
                x = x + _shock(x[2:], item)
            truth[k] = x
    else:
        d = np.zeros(4)
        for k in range(T):
            d = F @ d + w[k]
            for item in shocks.get(k, ()):
                d = d + _shock(base[k + 1, 2:] + d[2:], item)
            truth[k] = base[k + 1] + d

    # ---- Measurement noise ----
    corr = cards.get("correlated") or {}
    rho_t, rho_xy = corr.get("rho_t", 0.0), corr.get("rho_xy", 0.0)
    sr = np.sqrt(np.diag(m.R0))
    Lr = np.linalg.cholesky(sr[:, None] * np.array([[1.0, rho_xy], [rho_xy, 1.0]]) * sr[None, :])
    h = np.ones(T)
    outlier = np.zeros(T, dtype=bool)
    if cosine:
        h = h * (tv["cr0"] + tv["cr1"] * np.cos(np.pi * k1 / T))
    if "meas_outlier" in cards:
        mo = cards["meas_outlier"]
        fired = _rng(seed, "meas_mix").random(T) < mo["p"]
        h = np.where(fired, h * mo["kappa"], h)
        outlier |= fired
    if st:
        lam = _rng(seed, "t_meas").gamma(st["nu"] / 2, 2 / st["nu"], size=T)
        h = h / lam
        outlier |= (1.0 / lam) >= 10.0  # display highlight only: step variance inflated >= 10x
    e = np.sqrt(h)[:, None] * (_rng(seed, "v").standard_normal((T, 2)) @ Lr.T)
    if rho_t != 0.0:
        v = np.empty_like(e)
        vk = np.zeros(2)
        for k in range(T):
            vk = rho_t * vk + e[k]
            v[k] = vk
    else:
        v = e
    if tv is not None and tv["form"] == "range":
        v = v * (1.0 + np.linalg.norm(truth[:, :2], axis=1) / tv["d0"])[:, None]
    z = truth @ H.T + v

    # ---- Additive offsets ----
    bias = np.zeros(T, dtype=bool)
    if "bias_step" in cards:
        bs = cards["bias_step"]
        ks = _resolve_t(bs["t_s"], T)
        if ks >= T:
            warnings.append(f"Bias step start {ks} exceeds track length; ignored")
        else:
            a = _direction(bs, lambda: _rng(seed, "bias"))
            z[ks:] += bs["mag"] * SIGMA_R * np.array([math.cos(a), math.sin(a)])
            bias[ks:] = True
    ghost = np.zeros(T, dtype=bool)
    if "ghost" in cards:
        gh = cards["ghost"]
        r = _rng(seed, "ghost")
        phi = r.uniform(0.0, 2.0 * np.pi)
        u = r.random(T)
        left = 0
        for k in range(T):
            if left == 0 and u[k] < gh["p_start"]:
                left = int(gh["k"])
            ghost[k] = left > 0
            left = max(left - 1, 0)
        z += ghost[:, None] * (gh["amp"] * np.array([math.cos(phi), math.sin(phi)]))[None, :]
        outlier |= ghost

    # ---- Manual injections (final layer) ----
    manual_out = []
    for item in s["manual"]:
        if item["type"] == "outlier":
            if item["k"] >= T:
                warnings.append(
                    f"Measurement outlier step {item['k']} exceeds track length; ignored"
                )
                continue
            a = math.radians(item["angle_deg"])
            z[item["k"]] += item["sigma"] * SIGMA_R * np.array([math.cos(a), math.sin(a)])
            outlier[item["k"]] = True
            manual_out.append(item["k"])
        elif item["type"] == "bias":
            k0, kk = item["k0"], min(item["k1"], T - 1)
            if k0 >= T:
                warnings.append(f"Bias interval start {k0} exceeds track length; ignored")
                continue
            z[k0 : kk + 1] += np.array([item["bx_sigma"], item["by_sigma"]]) * SIGMA_R
            bias[k0 : kk + 1] = True

    # ---- Filter faults (affect only filter state, not truth or measurements) ----
    faults = []
    for i, name in enumerate(FAULT_ORDER):
        if name not in s["faults"]:
            continue
        f = s["faults"][name]
        t = _resolve_t(f["t"], T)
        if t >= T - 1:
            warnings.append(
                f"{FAULTS[name]['label']} step {t} is outside track (must be < {T - 1}); ignored"
            )
            continue
        a = _direction(f, lambda i=i: _rng(seed, f"fault{i}"))
        faults.append(
            dict(
                name=name,
                t=t,
                shift=(f["m"] * SIGMA_R * np.array([math.cos(a), math.sin(a)])).tolist(),
                scale=float(f.get("c", 1.0)),
            )
        )

    proc = shock.copy()
    for k in shocks:
        proc[k] = True
    fault_mask = np.zeros(T, dtype=bool)
    for f in faults:
        fault_mask[f["t"]] = True
    erng = np.random.default_rng(np.random.SeedSequence([s["x0_seed"], TAG_X0]))
    x0_hat = x0 + erng.standard_normal(4) @ np.linalg.cholesky(m.P0).T
    farr = np.array([[f["t"], *f["shift"], f["scale"]] for f in faults], dtype=np.float64)
    return dict(
        spec=s,
        T=T,
        Ts=TS,
        x0=x0,
        x0_hat=x0_hat,
        truth=truth,
        z=z,
        base=base,
        model=m,
        labels=dict(
            outlier=outlier,
            proc=proc,
            ghost=ghost,
            bias=bias,
            fault=fault_mask,
            manual_outlier=np.isin(np.arange(T), manual_out),
            manual_shock=np.isin(np.arange(T), list(shocks)),
        ),
        faults=faults,
        warnings=warnings,
        digest=digest(truth, z, x0_hat, farr),
        composition=composition(s, T),
    )


def build(spec: dict) -> dict:
    """Scenario spec -> scenario arrays (bit-for-bit reproducible for identical specs)."""
    return generate(normalize(spec))


def _fmt(v) -> str:
    return f"{v:g}"


def composition(s: dict, T: int | None = None) -> dict:
    """List currently active components in fixed composition order (for the top summary bar)."""
    c = s["noise"]["cards"]
    tv = c.get("time_varying")
    proc = [
        "nominal q"
        if (s["mode"] == "random_cv" or s["process_nominal"])
        else "drawn (shock steps only)"
    ]
    meas = [
        "nominal R"
        + (
            f" (channel corr rho_xy={_fmt(c['correlated']['rho_xy'])})"
            if c.get("correlated", {}).get("rho_xy")
            else ""
        )
    ]
    if tv and tv["form"] == "cos":
        proc.append(f"cos*({_fmt(tv['cq0'])}+{_fmt(tv['cq1'])}cos)")
        meas.append(f"cos*({_fmt(tv['cr0'])}+{_fmt(tv['cr1'])}cos)")
    if "proc_shock" in c:
        proc.append(
            f"shock(p={_fmt(c['proc_shock']['p'])}, kappa={_fmt(c['proc_shock']['kappa'])})"
        )
    if "meas_outlier" in c:
        meas.append(
            f"outlier(p={_fmt(c['meas_outlier']['p'])}, kappa={_fmt(c['meas_outlier']['kappa'])})"
        )
    if "student_t" in c:
        meas.append(f"t(nu={_fmt(c['student_t']['nu'])})")
        if c["student_t"]["nu_proc"] > 0:
            proc.append(f"t(nu={_fmt(c['student_t']['nu_proc'])})")
    if c.get("correlated", {}).get("rho_t"):
        meas.append(f"AR(1)(rho_t={_fmt(c['correlated']['rho_t'])})")
    if tv and tv["form"] == "range":
        meas.append(f"range*(1+||p||/{_fmt(tv['d0'])})")
    offs = []
    if "bias_step" in c:
        b = c["bias_step"]
        ks = ("midpoint" if T is None else _resolve_t(None, T)) if b["t_s"] is None else b["t_s"]
        offs.append(f"bias step(k_s={ks}, {_fmt(b['mag'])} sigma_R)")
    if "ghost" in c:
        gh = c["ghost"]
        offs.append(f"ghost({_fmt(gh['p_start'])}, {gh['k']} steps, {_fmt(gh['amp'])} m)")
    if s["manual"]:
        offs.append(f"manual ({len(s['manual'])})")
    faults = []
    for name, f in s["faults"].items():
        t = ("midpoint" if T is None else _resolve_t(None, T)) if f["t"] is None else f["t"]
        extra = f", P*{_fmt(f['c'])}" if "c" in f else ""
        faults.append(f"{FAULTS[name]['label']}(k={t}, {_fmt(f['m'])} sigma_R{extra})")
    parts = [f"Meas: {' -> '.join(meas)}", f"Proc: {' -> '.join(proc)}"]
    if offs:
        parts.append("Offsets: " + " + ".join(offs))
    if faults:
        parts.append("Faults: " + " + ".join(faults))
    return dict(meas=meas, proc=proc, offsets=offs, faults=faults, text="; ".join(parts))


def filter_input(sc: dict) -> dict:
    """All inputs passed to filters (matches bayes_ref.inputs whitelist) + fault events; excludes truth and labels."""
    m = sc["model"]
    return dict(
        F=m.F.tolist(),
        H=m.H.tolist(),
        Q0=m.Q0.tolist(),
        R0=m.R0.tolist(),
        P0=m.P0.tolist(),
        x0_hat=sc["x0_hat"].tolist(),
        z=sc["z"].tolist(),
        faults=[dict(t=f["t"], shift=f["shift"], scale=f["scale"]) for f in sc["faults"]],
    )


def public(sc: dict) -> dict:
    """JSON payload for the frontend (boolean masks compressed to step-index lists)."""
    lab = {k: np.flatnonzero(v).tolist() for k, v in sc["labels"].items()}
    m = sc["model"]
    spec = {k: v for k, v in sc["spec"].items() if not k.startswith("_")}
    return dict(
        spec=spec,
        T=sc["T"],
        Ts=sc["Ts"],
        digest=sc["digest"],
        warnings=sc["warnings"],
        x0=sc["x0"].tolist(),
        x0_hat=sc["x0_hat"].tolist(),
        truth=sc["truth"].tolist(),
        z=sc["z"].tolist(),
        base=None if sc["base"] is None else sc["base"][:, :2].tolist(),
        labels=lab,
        faults=sc["faults"],
        composition=sc["composition"],
        nominal=dict(
            q=float(m.Q0[2, 2] / TS),
            r=float(m.R0[0, 0]),
            sigma_r=SIGMA_R,
            Ts=TS,
            P0_diag=np.diag(m.P0).tolist(),
        ),
    )
