"""FP64 identity-observation EKF controls on the Lorenz-96 ring."""

import numpy as np
from scipy.stats import chi2

from policykf_bench.l96.lorenz import DT, rk4
from policykf_bench.l96.model import CAP, FLOOR, D

I = np.eye(D)
DEFAULT = {
    "EKF": {},
    "IMQ": {"c": 3.0},
    "Huber": {"gamma": 1.345},
    "Gate": {"quantile": 0.99},
    "VB": {"nu": 5.0, "tau": 4.0},
    "EnKF": {},
    "AP": {"c": 10.0},
    "PP": {"c": 10.0},
    "HubEnKF": {"c": 4.0},
}
ENSEMBLE = ("EnKF", "AP", "PP", "HubEnKF")


def protect(P, lower):
    P = 0.5 * (P + P.T)
    target = FLOOR * max(1.0, P.trace() / D)
    if lower < target:
        P += target * I
        return P, 1
    return P, 0


def joseph(x, y, A, r, lower):
    S = A + r * I
    K = np.linalg.solve(S, A).T
    U = I - K
    post, shift = protect(U @ A @ U.T + (K * r) @ K.T, 1.0 / (1.0 / lower + 1.0 / np.min(r)))
    return x + K @ (y - x), post, shift


def iterative(method, x, P, y, p):
    # Specialization of hkf_update / apivbkf_1_update to H=R=I.
    hub = method == "Huber"
    if hub:
        root = np.linalg.cholesky(P[::-1, ::-1])[::-1, ::-1]
    else:
        nu, tau = p["nu"], p["tau"]
        precision = np.linalg.inv(P)
    A, r, previous = P, 1.0, x
    lower = DT**2
    shifts = 0
    for _ in range(50 if hub else p.get("max_iter", 50)):
        xt, post, shift = joseph(x, y, A, r, lower)
        shifts += shift
        if np.linalg.norm(xt - previous) <= 1.0e-16 * np.linalg.norm(xt):
            break
        previous = xt
        dx = xt - x
        residual = y - xt
        if hub:
            gain = np.maximum(1.0, abs(np.linalg.solve(root, dx)) / p["gamma"])
            A = (root * gain) @ root.T
            r = np.maximum(1.0, abs(residual) / p["gamma"])
        else:
            scatter = post + np.outer(dx, dx)
            ksi = (nu + D) / (nu + np.sum(scatter * precision.T))
            r = (nu + residual @ residual + post.trace()) / (nu + D)
            prior = (tau * P + ksi * scatter) / (tau + 1.0)
            precision = np.linalg.inv(prior)
            A = prior / ksi
            lower = DT**2 * tau / (tau + 1.0) / ksi
    return xt, post, shifts


def track(z, method, p, *, x0=None, var0=1.0):
    x = np.zeros(D) if x0 is None else x0
    P = var0 * I
    flags = np.zeros(3, dtype=int)
    history = np.empty_like(z)
    threshold = chi2.ppf(p["quantile"], D) if method == "Gate" else None
    for t, y in enumerate(z):
        xp, J = rk4(x, tangent=True)
        if not np.max(abs(xp)) <= CAP:
            flags[2] = 1
            history[t:] = x
            break
        prior, changed = protect(J @ P @ J.T + DT**2 * I, DT**2)
        flags[0] += changed
        if method in ("Huber", "VB"):
            xt, post, n = iterative(method, xp, prior, y, p)
        else:
            v = y - xp
            if threshold is not None and v @ np.linalg.solve(prior + I, v) > threshold:
                xt, post, n = xp, prior, 0
            else:
                r = 1.0 + v @ v / p["c"] ** 2 if method == "IMQ" else 1.0
                xt, post, n = joseph(xp, y, prior, r, DT**2)
        flags[1] += n
        if not np.max(abs(xt)) <= CAP:
            flags[2] = 1
            history[t:] = x
            break
        history[t] = x = xt
        P = post
    if not np.isfinite(history).all() or not np.isfinite(P).all():
        raise FloatingPointError(method)
    return history, flags
