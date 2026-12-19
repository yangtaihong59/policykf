"""Native MAT reader and shared-draw formula verification for the five home benchmarks; never resamples loaded data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from policykf.paths import resource_path
from policykf_bench.baselines._common import _utchol_loop

T_HOME = {"P_KL": 100, "P_SSMFW": 200, "P_AORKF": 200, "P_MULTI": 1000, "P_SWT": 5000}


def read_native(path: str | Path, *, engine: str = "MATLAB") -> dict[str, np.ndarray]:
    """Read native arrays with an explicit engine authority check (defaults to MATLAB provenance)."""
    a = loadmat(resource_path(path), mat_dtype=True)
    home = str(a["home"][0])
    T = T_HOME[home]
    expected = {
        "x_true": (4, T),
        "z": (2, T),
        "x0": (4, 1),
        "x0_hat": (4, 1),
        "P0": (4, 4),
        "F": (4, 4),
        "H": (2, 4),
        "Q0": (4, 4),
        "R0": (2, 2),
        "Q": (4, 4, T),
        "R": (2, 2, T),
        "w": (4, T),
        "v": (2, T),
        "time": (1, T),
    }
    for key, shape in expected.items():
        v = a[key]
        if v.shape != shape or v.dtype != np.float64 or not np.isfinite(v).all():
            raise ValueError(f"{path}: invalid {key}: {v.shape} {v.dtype}")
    if engine not in ("MATLAB", "Octave 10.3.0"):
        raise ValueError("Unsupported native generation engine")
    actual = str(a["engine"][0])
    if not (actual.startswith("MATLAB ") if engine == "MATLAB" else actual == engine):
        raise ValueError(f"{engine} authority required")
    if not np.array_equal(a["time"][0], np.arange(1, T + 1)):
        raise ValueError("time indexing")
    out = {k: a[k].copy() for k in ("F", "H", "Q0", "R0", "P0", "t0", "time")}
    out.update(
        x_true=a["x_true"].T[None],
        z=a["z"].T[None],
        x0=a["x0"].T,
        x0_hat=a["x0_hat"].T,
        w=a["w"].T[None],
        v=a["v"].T[None],
        Q=a["Q"].transpose(2, 0, 1)[None],
        R=a["R"].transpose(2, 0, 1)[None],
    )
    # Events are derived directly from realized covariance ratios per channel without fabricated labels.
    out["q_scale"] = np.diagonal(out["Q"], axis1=-2, axis2=-1) / np.diag(out["Q0"])
    out["r_scale"] = np.diagonal(out["R"], axis1=-2, axis2=-1) / np.diag(out["R0"])
    out["q_event"] = out["q_scale"] != 1
    out["r_event"] = out["r_scale"] != 1
    return out


def replay_draws(home: str, a: dict) -> dict[str, np.ndarray]:
    """Verify Python formulas against recorded raw MATLAB U/G draws; does not claim NumPy RNG matches MATLAB."""
    u = iter(a["raw_u"].ravel())
    g = iter(a["raw_g"].ravel())

    def draw(n):
        return np.array([next(g) for _ in range(n)])

    x = a["x0"].ravel().copy()
    F, H, Q0, R0, P0 = (a[k] for k in ("F", "H", "Q0", "R0", "P0"))
    separate = home in ("P_SSMFW", "P_SWT")
    x0_hat = None if separate else x + _utchol_loop(P0) @ draw(4)
    X = []
    Z = []
    QA = []
    RA = []
    W = []
    V = []
    for t in range(T_HOME[home]):
        if home == "P_MULTI" and t >= 500:
            uqx, uqy, urx, ury = next(u), next(u), next(u), next(u)
            sq = np.array([1 if uqx <= 0.97 else 300, 1 if uqy <= 0.90 else 400] * 2)
            sr = np.array([1 if urx <= 0.97 else 500, 1 if ury <= 0.90 else 300])
            Q = Q0 * np.sqrt(sq[:, None] * sq[None, :])
            R = R0 * sr
        else:
            p1, p2, U1, U2 = {
                "P_KL": (0.95, 0.95, 1000, 1000),
                "P_SSMFW": (0.95, 0.95, 100, 500),
                "P_AORKF": (0.95, 0.90, 1000, 1000),
                "P_MULTI": (0.97, 0.97, 300, 500),
                "P_SWT": (0.9, 0.9, 100, 100),
            }[home]
            Q = Q0 * (1 if next(u) <= p1 else U1)
            R = R0 * (1 if next(u) <= p2 else U2)
        w = _utchol_loop(Q) @ draw(4)
        v = _utchol_loop(R) @ draw(2)
        x = F @ x + w
        z = H @ x + v
        X.append(x)
        Z.append(z)
        QA.append(Q)
        RA.append(R)
        W.append(w)
        V.append(v)
    if separate:
        x0_hat = a["x0"].ravel() + _utchol_loop(P0) @ draw(4)
    assert next(u, None) is None and next(g, None) is None
    return dict(
        x_true=np.array(X)[None],
        z=np.array(Z)[None],
        x0_hat=x0_hat[None],
        Q=np.array(QA)[None],
        R=np.array(RA)[None],
        w=np.array(W)[None],
        v=np.array(V)[None],
    )
