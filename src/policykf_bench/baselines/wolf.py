"""WoLF-EKF, Duran-Martin et al. (ICML 2024), Eqs. 16–18."""

import numpy as np

from policykf_bench.baselines._common import BaselineResult, bcast, mT, mv, predict, solve

# Author's online_mlp_training_run.py example. Eq. 17 has no universal c.
EXAMPLE_C = 3.0


def wolf_update(x, P, nu, H, R, c=EXAMPLE_C, *, md=False):
    """Fixed tangent and wrapped innovation. MD uses R, not HPH' + R."""
    if not np.isfinite(c) or c <= 0:
        raise ValueError("positive finite WoLF threshold required")
    v = solve(R, nu[..., None])[..., 0] if md else nu
    inverse_weight = 1.0 + (nu * v).sum(-1) / c**2
    effective = R * inverse_weight[..., None, None]
    HP = H @ P
    K = mT(solve(HP @ mT(H) + effective, HP))
    A = np.eye(P.shape[-1]) - K @ H
    return x + mv(K, nu), A @ P @ mT(A) + K @ effective @ mT(K)


def wolf_run(model, z, x0_hat, P0=None, *, c=EXAMPLE_C, md=False):
    obs = model.measurement
    x = np.asarray(x0_hat, dtype=np.float64)
    P = bcast(model.P0 if P0 is None else P0, len(z))
    xs = np.empty((*z.shape[:2], model.nx))
    Ps = np.empty((*xs.shape, model.nx))
    for t, y in enumerate(z.swapaxes(0, 1)):
        xp, Pp = predict(x, P, model.F, model.Q0, obs)
        nu = obs.residual(y - obs.h(xp, model.H))
        H = obs.jacobian(xp, model.H)
        x, P = wolf_update(xp, Pp, nu, H, model.R0, c, md=md)
        xs[:, t], Ps[:, t] = x, P
    return BaselineResult(x=xs, P=Ps)
