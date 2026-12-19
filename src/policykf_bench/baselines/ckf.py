"""Third-degree spherical-radial cubature for the additive-noise radar case."""

import numpy as np

from policykf.datagen.measurement import Measurement
from policykf.datagen.turn import turn
from policykf_bench.baselines._common import BaselineResult, bcast, mrdivide, mT, mv


def _points(x, P):
    a = mT(np.linalg.cholesky((P + mT(P)) * 0.5)) * np.sqrt(x.shape[-1])
    return x[:, None, :] + np.concatenate((a, -a), axis=1)


def ckf_run(model, z, x0_hat, *, P0=None):
    if model.measurement is not Measurement.RADAR:
        raise ValueError("expected radar")
    obs, x = model.measurement, x0_hat
    B, T, _ = z.shape
    P = bcast(model.P0 if P0 is None else P0, B)
    xs = np.empty((B, T, model.nx))
    Ps = np.empty((B, T, model.nx, model.nx))
    count = 2 * model.nx
    for k in range(T):
        f = turn(_points(x, P), model.T)
        prior = f.mean(1)
        df = f - prior[:, None]
        pred = mT(df) @ df / count + model.Q0
        points = _points(prior, pred)
        h = obs.h(points, model.H)
        # Unwrap all azimuths in the chart centered on the predicted position.
        ref = obs.h(prior, model.H)
        mean = ref + obs.residual(h - ref[:, None]).mean(1)
        dh = obs.residual(h - mean[:, None])
        S = mT(dh) @ dh / count + model.R0
        K = mrdivide(mT(points - prior[:, None]) @ dh / count, S)
        x = prior + mv(K, obs.residual(z[:, k] - mean))
        P = pred - K @ S @ mT(K)
        xs[:, k], Ps[:, k] = x, P
    return BaselineResult(xs, Ps)
