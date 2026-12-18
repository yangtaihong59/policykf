"""Pinned author classes in a separate JAX CPU environment. JSON-lines worker."""

import hashlib
import json
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

D = 40
N = 1000
ROOT = Path(sys.argv[1])
src = ROOT / "external/rebayes-mini"


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(path)
    return data


def load():
    checked(
        src / "rebayes_mini/methods/ensemble_kalman_filter.py",
        "832b034c8b8594f25e6577cf30056586ac2826bffddf5d6132b36fc556336a5c",
    )
    sys.path.append(str(src))
    from rebayes_mini import callbacks
    from rebayes_mini.methods import ensemble_kalman_filter as author

    old = checked(
        ROOT / "external/enkf-jan.py",
        "1f0fac984c2d50700c871ca18f3c6f4f36a56d4986af87b3e56d9e403dc655fe",
    )
    env = dict(jax=jax, jnp=jnp, partial=partial, callbacks=callbacks)
    exec(
        compile(
            old[
                old.index(b"class EnsembleKalmanFilter:") : old.index(
                    b"class EnsembleKalmanFilterInflation"
                )
            ]
            + old[old.index(b"class HubEnsemble") :],
            "<Jan EnKF>",
            "exec",
        ),
        env,
    )
    return dict(
        EnKF=author.EnsembleKalmanFilter,
        AP=author.WLEnsembleKalmanFilterHard,
        PP=author.WLEnsembleKalmanFilterSoft,
        HubEnKF=env["HubEnsembleKalmanFilter"],
    )


def drift(x, key, i):
    eps = jax.random.normal(key, (D,))

    def f(u):
        return (jnp.roll(u, -1) - jnp.roll(u, 2)) * jnp.roll(u, 1) - u + 8.0 + eps

    a = f(x)
    b = f(x + 0.025 * a)
    c = f(x + 0.025 * b)
    d = f(x + 0.05 * c)
    return x + (0.05 / 6) * (a + 2 * b + 2 * c + d)


def obs(x, key, i):
    return x + jax.random.normal(key, (D,))


def protect(X):
    # EnKF propagates particles. Test the symmetric sample covariance; if needed
    # restore missing variance along the empirical principal directions.
    mean = X.mean(0)
    E = X - mean
    P = E.T @ E / (N - 1)
    eig, V = jnp.linalg.eigh(0.5 * (P + P.T))
    target = 1.0e-9 * jnp.maximum(1.0, jnp.trace(P) / D)
    shift = eig[0] < target

    def repair():
        U, s, Vt = jnp.linalg.svd(E, full_matrices=False)
        return mean + (U * jnp.maximum(s, jnp.sqrt(target * (N - 1)))) @ Vt

    return jax.lax.cond(shift, repair, lambda: X), shift


@partial(jax.jit, static_argnums=0)
def run(method, key, y, c):
    agent = classes[method](drift, obs, N, *(() if method == "EnKF" else (c,)))
    a, b = jax.random.split(key)
    particles = agent.init_bel(a, D)

    def step(state, it):
        X, live = state
        i, z = it
        pred, meas = agent._predict_step(X, jax.random.fold_in(b, i), i)
        ok = live & (jnp.max(jnp.abs(pred)) <= 1000.0)
        prior, shift1 = protect(jnp.where(ok, pred, X))
        meas = jnp.where(shift1, meas + (prior - pred), meas)
        update = agent._update_step(prior, meas, z)
        valid = ok & (jnp.max(jnp.abs(update)) <= 1000.0)
        post, shift2 = protect(jnp.where(valid, update, X))
        X = jnp.where(valid, post, X)
        return (X, valid), (X.mean(0), jnp.stack((shift1 & ok, shift2 & valid, live & ~valid)))

    return jax.lax.scan(step, (particles, True), (jnp.arange(len(y)), y))[1]


if __name__ == "__main__":
    assert sys.flags.isolated and jax.default_backend() == "cpu" and not jax.config.jax_enable_x64
    classes = load()
    for line in sys.stdin:
        name, path, i, seed, params, dest = json.loads(line)
        with np.load(path) as d:
            y = jnp.asarray(d["z"], dtype=jnp.float32)
            x = d["x"]
        key = jax.random.fold_in(jax.random.PRNGKey(seed), i)
        begin = perf_counter()
        pred, flags = run(name, key, y, jnp.float32(params.get("c", 0)))
        pred = np.asarray(pred)
        flags = np.asarray(flags).sum(0)
        seconds = perf_counter() - begin
        assert pred.dtype == np.float32 and np.isfinite(pred).all()
        if dest:
            np.savez(dest, pred=pred, flags=flags, seconds=seconds)
        print(json.dumps(float(np.sqrt(np.mean((x - pred) ** 2)))), flush=True)
