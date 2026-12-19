"""Benchmark home generative models (line-verified against original author .m scripts) and dev pool paths.

Each home's R-gen is represented as a per-step component table: at step t (0-based index k = t-1),
the noise pair (w_k, v_k) follows a finite Gaussian mixture sum_j pi_j N([0; mu_j], blkdiag(Q_j, R_j)),
independent across time. Tables store only population parameters (probabilities, multipliers, segment
rules) and never realized per-trajectory component labels.

Line numbers refer to original author scripts under the local archive (SHA-256 identical to the files
used when generating the original five home pools; see contract docs).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from policykf.paths import repo_root, resource_path
from policykf_bench.baselines.bayes_ref.inputs import FilterInput, sha256


def _project_root() -> Path:
    try:
        return repo_root()
    except FileNotFoundError:
        return Path.cwd()


PROJECT = _project_root()
PRODUCTION = resource_path(
    PROJECT
    / "outputs/transfers/matlab-return/20260929T001400-67061c35/open-data/production-20260928"
)
REGULAR_SEARCH = resource_path(PROJECT / "outputs/evaluations/regular_home_search_inputs_20260929")
OLD_ALIAS = {
    "YH10": "P_KL",
    "YH22": "P_SSMFW",
    "YH16": "P_AORKF",
    "YH13": "P_MULTI",
    "YH21": "P_SWT",
}
NEW_HOMES = ("YH02", "YH07", "YH09", "YH12", "YH15", "YH17", "YH20")


def _q0(q: float) -> np.ndarray:
    T = 1.0
    return (
        np.block(
            [[T**3 / 3 * np.eye(2), T**2 / 2 * np.eye(2)], [T**2 / 2 * np.eye(2), T * np.eye(2)]]
        )
        * q
    )


@dataclass(frozen=True)
class HypothesisTable:
    """Per-step finite Gaussian mixture component table (temporally independent).

    Attributes:
        Qb: [nq,4,4] process covariance bank.
        Rb: [nr,2,2] measurement covariance bank.
        hq, hr: [T,K] bank indices used by component j at each step (int64).
        hmu: [T,K,2] measurement noise component means (nonzero only for YH07 skew approximation).
        hlp: [T,K] component log-probabilities; -inf for padding slots.
    """

    Qb: np.ndarray
    Rb: np.ndarray
    hq: np.ndarray
    hr: np.ndarray
    hmu: np.ndarray
    hlp: np.ndarray

    @property
    def K(self) -> int:
        return int(self.hq.shape[1])


def _product_table(T: int, qopts, ropts) -> HypothesisTable:
    """Cartesian product of per-step [(prob, matrix)] lists of length T (independent process and measurement)."""
    Qs, Rs = [], []

    def idx(bank, M):
        for i, B in enumerate(bank):
            if B.shape == M.shape and np.array_equal(B, M):
                return i
        bank.append(M)
        return len(bank) - 1

    K = max(len(qopts[k]) * len(ropts[k]) for k in range(T))
    hq = np.zeros((T, K), dtype=np.int64)
    hr = np.zeros((T, K), dtype=np.int64)
    hlp = np.full((T, K), -np.inf)
    for k in range(T):
        j = 0
        for pq, Qm in qopts[k]:
            for pr, Rm in ropts[k]:
                hq[k, j], hr[k, j] = idx(Qs, Qm), idx(Rs, Rm)
                with np.errstate(divide="ignore"):  # p=0 components get -inf (impossible)
                    hlp[k, j] = np.log(pq) + np.log(pr)
                j += 1
    return HypothesisTable(np.stack(Qs), np.stack(Rs), hq, hr, np.zeros((T, K, 2)), hlp)


def _stationary(T, Q0, R0, pq_out, kq, pr_out, kr) -> HypothesisTable:
    q = [(1 - pq_out, Q0), (pq_out, kq * Q0)]
    r = [(1 - pr_out, R0), (pr_out, kr * R0)]
    return _product_table(T, [q] * T, [r] * T)


def _yh12(T, Q1, R1) -> HypothesisTable:
    qo, ro = [], []
    for t in range(1, T + 1):
        if t <= 300:
            cq, cr = 20.0, 10.0
        elif t <= 700:
            cq, cr = 50.0, 15.0
        else:
            cq, cr = 20.0, 10.0
        qo.append([(0.95, cq * Q1), (0.05, cq * 100.0 * Q1)])
        ro.append([(0.90, cr * R1), (0.10, cr * 100.0 * R1)])
    return _product_table(T, qo, ro)


def _yh13(T, Q0, R0) -> HypothesisTable:
    if T != 1000:
        raise ValueError("YH13 piecewise schedule requires ts=1000")
    U0, U1, U2, U3 = 300.0, 400.0, 500.0, 300.0
    p1, p2, p3 = 0.97, 0.97, 0.90
    xs = np.array([1.0, 0.0, 1.0, 0.0])  # x-axis block (1, 3)
    ys = 1.0 - xs
    qo, ro = [], []
    for t in range(1, T + 1):
        if t <= T // 2:
            qo.append([(p1, Q0), (1 - p1, U0 * Q0)])
            ro.append([(p2, R0), (1 - p2, U2 * R0)])
        else:
            q = []
            for px, gx in ((p1, 1.0), (1 - p1, U0)):
                for py, gy in ((p3, 1.0), (1 - p3, U1)):
                    # Scale same-axis entries of Q0 per axis (original lines 135-155 assign elementwise; cross-axis Q0 entries are 0).
                    s = gx * np.outer(xs, xs) + gy * np.outer(ys, ys)
                    q.append((px * py, Q0 * s))
            r = []
            for px, gx in ((p2, 1.0), (1 - p2, U2)):
                for py, gy in ((p3, 1.0), (1 - p3, U3)):
                    r.append((px * py, np.diag([gx * R0[0, 0], gy * R0[1, 1]])))
            qo.append(q)
            ro.append(r)
    return _product_table(T, qo, ro)


def _yh07(T, Q0, R0, gmm) -> HypothesisTable:
    """Process 90% N(0,Q0)+10% N(0,100Q0); independent measurement channels each approximated by 1D GMM (skew.py)."""
    w, mu, var = gmm
    K1 = len(w)
    Qb = np.stack([Q0, 100.0 * Q0])
    Rb, hq, hr, hmu, hlp = [], [], [], [], []
    for iq, pq in enumerate((0.9, 0.1)):
        for a in range(K1):
            for b in range(K1):
                hq.append(iq)
                hr.append(len(Rb))
                Rb.append(np.diag([var[a], var[b]]))
                hmu.append([mu[a], mu[b]])
                hlp.append(np.log(pq) + np.log(w[a]) + np.log(w[b]))
    return HypothesisTable(
        Qb,
        np.stack(Rb),
        np.tile(np.asarray(hq, dtype=np.int64)[None], (T, 1)),
        np.tile(np.asarray(hr, dtype=np.int64)[None], (T, 1)),
        np.tile(np.asarray(hmu, dtype=np.float64)[None], (T, 1, 1)),
        np.tile(np.asarray(hlp, dtype=np.float64)[None], (T, 1)),
    )


# Per-home specifications: nominal parameters (for input verification), R-gen builders, and author source line refs.
HOMES: dict[str, dict] = {
    "YH10": dict(
        alias="P_KL",
        T=100,
        q=1.0,
        r=100.0,
        P0=(100, 100, 100, 100),
        source="10_2019_KLD_Adaptive_Student_t/code/src/main.m",
        lines="Model 9-19; contam 22-25 (U1=U2=1000, p1=p2=0.95); truth init 39-41, "
        "est init 44; loop 93-114 (one rand each for test1/test2, block-scaled Q/R)",
        rgen=lambda T, Q0, R0: _stationary(T, Q0, R0, 0.05, 1000.0, 0.05, 1000.0),
        rprior="iid",
    ),
    "YH22": dict(
        alias="P_SSMFW",
        T=200,
        q=1.0,
        r=100.0,
        P0=(10000, 10000, 100, 100),
        source="22_2021_SSM_Robust_KF_Framework/code/src/main_data.m (init main_1.m 50-56)",
        lines="Model 9-19; contam 22-25 (U1=100, U2=500, p1=p2=0.95); gen 45-66 (test1 then "
        "randn(nx), then test2 and randn(nz)); est init main_1.m 50-55",
        rgen=lambda T, Q0, R0: _stationary(T, Q0, R0, 0.05, 100.0, 0.05, 500.0),
        rprior="iid",
    ),
    "YH16": dict(
        alias="P_AORKF",
        T=200,
        q=0.5,
        r=100.0,
        P0=(10000, 10000, 100, 100),
        source="16_2022_SSM_Adaptive_Robust_KF/code/src/Code on Statistical Similarity "
        "MeasureSSM-based Adaptive Robust KF/main.m",
        lines="Model 21-31; init 47-53; in-loop contam 73-76 (U1=U2=1000, p1=0.95, p2=0.90); "
        "gen 84-106",
        rgen=lambda T, Q0, R0: _stationary(T, Q0, R0, 0.05, 1000.0, 0.10, 1000.0),
        rprior="iid",
    ),
    "YH21": dict(
        alias="P_SWT",
        T=5000,
        q=0.5,
        r=100.0,
        P0=(10000, 10000, 100, 100),
        source="21_2022_Sliding_Window_Student_t_KF/code/src/Matlab code of A Sliding Window "
        "Variational Outlier-Robust Kalman Filter based on Student's t Noise "
        "Modelling/main_data.m (init main.m 41-47)",
        lines="Model & contam 19-33 (U1=U2=100, p1=p2=0.9); gen 46-71; est init main.m 41-46",
        rgen=lambda T, Q0, R0: _stationary(T, Q0, R0, 0.10, 100.0, 0.10, 100.0),
        rprior="iid",
    ),
    "YH09": dict(
        alias=None,
        T=100,
        q=1.0,
        r=100.0,
        P0=(10000, 10000, 100, 100),
        source="09_2017_Robust_Student_t_KF/code/src/RSTKF Matlab Code/main.m",
        lines="Model 8-19; contam 22-25 (U1=U2=100, p1=0.95, p2=0.90); truth init 39-40 (x=0), "
        "est init 44; gen 64-85",
        rgen=lambda T, Q0, R0: _stationary(T, Q0, R0, 0.05, 100.0, 0.10, 100.0),
        rprior="iid",
    ),
    "YH12": dict(
        alias=None,
        T=1000,
        q=0.1,
        r=10.0,
        P0=(10000, 10000, 100, 100),
        source="12_2021_Heavy_Tailed_Mixture_Cooperative/code/src/Demo code for the paper "
        "''A Novel Heavy-Tailed Mixture Distribution Based Robust Kalman Filter for "
        "Cooperative Localization''/main2.m",
        lines="Model 17-28 (qa=0.1, r=10, nominal Q1/R1); contam 42-45 (U1=U2=100, p1=0.95, "
        "p2=0.90); init 56-61; gen 92-129: Qt/Rt mixture scaled per segment by (20,10)/(50,15)/(20,10) "
        "for t in [1,300]/[301,700]/[701,1000] (109-120)",
        rgen=lambda T, Q0, R0: _yh12(T, Q0, R0),
        rprior="outside",
    ),
    "YH13": dict(
        alias="P_MULTI",
        T=1000,
        q=1.0,
        r=100.0,
        P0=(10000, 10000, 100, 100),
        source="13_2022_Multiple_Outlier_Robust_KF/code/src/Demo code for the paper ''A novel "
        "multiple-outlier-robust Kalman filter''/main.m",
        lines="Model 9-19; init 32-38; in-loop params 94-104 (U0=300, U1=400, U2=500, U3=300, "
        "p1=p2=0.97, p3=0.90); stage 1 t<=500 block-scaled 111-126; stage 2 t>=501 independent "
        "x/y-axis Q blocks and R diagonals 129-171; gen 174-181",
        rgen=lambda T, Q0, R0: _yh13(T, Q0, R0),
        rprior="outside",
    ),
    "YH07": dict(
        alias=None,
        T=100,
        q=0.1,
        r=10.0,
        P0=(100, 100, 100, 100),
        source="07_2019_Gaussian_Scale_Mixture_KF/code/src/Matlab codes for the paper "
        "``09-Robust Kalman Filters Based on Gaussian Scale Mixture Distributions With "
        "Application to Target Tracking''/main.m and skew_noise.m",
        lines="Model 8-20; p1=0.90 (23); init 36-41; gen 102-117: process Q0 if test1<=0.9 else "
        "100Q0 (105-110), meas skew_noise(diag([5;5]),R0,5) (113); skew_noise.m 1-17: "
        "lambda_i~gamrnd(nu/2,nu/2) (Octave statistics 1.7.7 2nd arg is scale), "
        "u=|diag(lambda^-1/2) n|, y=Delta*u+diag((10/lambda)^1/2) n'",
        rgen=None,  # Requires skew.gmm; see build_rgen
        rprior="outside",
    ),
}


def build_rgen(home: str, inp: FilterInput, T: int, *, skew_gmm=None) -> HypothesisTable:
    """Build the R-gen component table for a home and verify nominal inputs match author code.

    YH07 requires ``skew_gmm=(w, mu, var)`` (precomputed in the parent via ``skew.yh07_gmm(K)``).
    """
    spec = HOMES[home]
    check_nominal(home, inp)
    if home == "YH07":
        if skew_gmm is None:
            raise ValueError("YH07 requires skew noise GMM (skew.yh07_gmm)")
        return _yh07(T, inp.Q0, inp.R0, tuple(np.asarray(a, dtype=np.float64) for a in skew_gmm))
    return spec["rgen"](T, inp.Q0, inp.R0)


def deterministic_schedule(home: str, T: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic true Q_t, R_t schedules for YH17/YH20 (linear-Gaussian; KF is exact Bayes optimal).

    YH20 main.m 13-18, 65-66: Q=(6.5+0.5*cos(pi*t/ts))*Q1, R=(0.1+0.05*cos(pi*t/ts))*R1,
    q=1, R1=100*[1 .5; .5 1]; YH17 main.m 13-18, 27, 61-62: Q=Q_s*(6.5+0.5*cos(0.5*2*pi*t/ts))*Q1,
    Q_s=10, same R as YH20.
    """
    t = np.arange(1, T + 1, dtype=np.float64)
    c = np.cos(np.pi * t / T) if home == "YH20" else np.cos(0.5 * 2 * np.pi * t / T)
    Q1 = _q0(1.0)
    R1 = 100.0 * np.array([[1.0, 0.5], [0.5, 1.0]])
    qs = (6.5 + 0.5 * c) * (10.0 if home == "YH17" else 1.0)
    if home not in ("YH17", "YH20"):
        raise KeyError(home)
    return qs[:, None, None] * Q1, (0.1 + 0.05 * c)[:, None, None] * R1


def check_nominal(home: str, inp: FilterInput) -> None:
    """Assert input F/H/Q0/R0/P0 match author code constants (without inspecting any forbidden fields)."""
    spec = HOMES[home]
    F = np.block([[np.eye(2), np.eye(2)], [np.zeros((2, 2)), np.eye(2)]])
    H = np.hstack([np.eye(2), np.zeros((2, 2))])
    np.testing.assert_allclose(inp.F, F, rtol=0, atol=1e-15)
    np.testing.assert_allclose(inp.H, H, rtol=0, atol=1e-15)
    np.testing.assert_allclose(inp.Q0, _q0(spec["q"]), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(inp.R0, spec["r"] * np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(inp.P0, np.diag(spec["P0"]).astype(float), rtol=0, atol=1e-9)


def dev_paths(home: str, verify: bool = True) -> list[Path]:
    """Return the 256 NPZ paths of the dev search256 pool in fixed order, with optional per-file SHA-256 checks.

    Exposes the search pool only. selection1000 requires contract freeze; confirm pools are never read here.
    """
    if home in OLD_ALIAS:
        alias = OLD_ALIAS[home]
        manifest = json.loads((PRODUCTION / "manifest.json").read_text())
        rows = [r for r in manifest if r["home"] == alias and r["pool"] == "search"]
        rows.sort(key=lambda r: r["trajectory_id"])
        paths = [PRODUCTION / r["npz"] for r in rows]
        if verify:
            for p, r in zip(paths, rows, strict=True):
                if sha256(p) != r["npz_sha256"]:
                    raise ValueError(f"Dev pool input hash mismatch: {p}")
    elif home in NEW_HOMES:
        paths = []
        for i in range(256):
            d = REGULAR_SEARCH / "native" / home / f"{i:04d}"
            p = d / "input.npz"
            if verify:
                meta = json.loads((d / "result.json").read_text())
                if sha256(p) != meta["artifacts"]["input.npz"]:
                    raise ValueError(f"Dev pool input hash mismatch: {p}")
            paths.append(p)
    else:
        raise KeyError(home)
    if len(paths) != 256:
        raise ValueError(f"{home} dev pool expected 256 records, got {len(paths)}")
    for p in paths:
        if "confirm" in str(p).lower() or "/selection/" in str(p):
            raise PermissionError(f"Only dev pool is permitted at this stage: {p}")
    return paths


REGULAR_SELECTION = resource_path(PROJECT / "outputs/evaluations/regular_home_defaults_20260929")


def selection_paths(home: str, verify: bool = True, *, approved: bool = False) -> list[Path]:
    """Return the 1000 selection1000 paths in fixed order with optional per-file SHA-256 verification.

    Callable only after evaluation contract freeze (approved=True); confirm pools are never reachable.
    Old five homes read pool=="selection" from the production manifest sorted by trajectory_id
    (matching native_defaults_20260929/plan.json); new homes use 0000-0999.
    """
    if not approved:
        raise PermissionError("selection1000 may only be read after evaluation contract freeze")
    if home in OLD_ALIAS:
        alias = OLD_ALIAS[home]
        manifest = json.loads((PRODUCTION / "manifest.json").read_text())
        rows = sorted(
            (r for r in manifest if r["home"] == alias and r["pool"] == "selection"),
            key=lambda r: r["trajectory_id"],
        )
        paths = [PRODUCTION / r["npz"] for r in rows]
        if verify:
            for p, r in zip(paths, rows, strict=True):
                if sha256(p) != r["npz_sha256"]:
                    raise ValueError(f"Selection input hash mismatch: {p}")
    elif home in NEW_HOMES:
        paths = []
        for i in range(1000):
            d = REGULAR_SELECTION / "native" / home / f"{i:04d}"
            p = d / "input.npz"
            if verify:
                meta = json.loads((d / "result.json").read_text())
                if sha256(p) != meta["artifacts"]["input.npz"]:
                    raise ValueError(f"Selection input hash mismatch: {p}")
            paths.append(p)
    else:
        raise KeyError(home)
    if len(paths) != 1000:
        raise ValueError(f"{home} selection expected 1000 records, got {len(paths)}")
    for p in paths:
        if "confirm" in str(p).lower():
            raise PermissionError(f"Confirm pool is not readable: {p}")
    return paths


__all__ = [
    "HOMES",
    "HypothesisTable",
    "NEW_HOMES",
    "OLD_ALIAS",
    "build_rgen",
    "check_nominal",
    "deterministic_schedule",
    "dev_paths",
    "selection_paths",
]
