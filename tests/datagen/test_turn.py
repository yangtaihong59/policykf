"""CT7 analytic Jacobians, native-channel simulation and filter integration."""

import numpy as np
import pytest
import torch

from policykf.core import PolicyKFNet, run
from policykf.core.net import net_from_config
from policykf.datagen.data import sample_batch
from policykf.datagen.measurement import wrap
from policykf.datagen.model import radar_model
from policykf.datagen.noise import NoiseSpec
from policykf.datagen.sim import trajsim
from policykf.datagen.turn import turn, visible
from policykf_bench.baselines import kf_run


@pytest.mark.parametrize("rate", [0.0, 1e-11, -1e-8, 0.00049, -0.00051, np.pi / 60, -0.15])
@pytest.mark.parametrize(
    "position", [(-1321.0, 0.0, 240.0), (1000.0, 2650.0, 200.0), (-35.0, -480.0, 6000.0)]
)
def test_jacobians(rate, position):
    m = radar_model()
    x = np.array([-1321.0, -35.0, 0.0, 143.0, 240.0, -5.0, rate])
    x[[0, 2, 4]] = position
    y, F = turn(x, m.T, jacobian=True)
    obs = m.measurement
    H = obs.jacobian(x, m.H)
    delta = np.diag([1.0e-3, 1.0e-4, 1.0e-3, 1.0e-4, 1.0e-3, 1.0e-4, 1.0e-6])
    dF = (turn(x + delta, m.T) - turn(x - delta, m.T)).T / (2 * delta.diagonal())
    dH = obs.residual(obs.h(x + delta, m.H) - obs.h(x - delta, m.H)).T / (2 * delta.diagonal())
    print(rate, "absmax F H", abs(F - dF).max(), abs(H - dH).max())
    np.testing.assert_allclose(F, dF, atol=2.0e-5, rtol=1.0e-6)
    np.testing.assert_allclose(H, dH, atol=1.0e-9)
    xt = torch.tensor(x, requires_grad=True)
    auto = torch.autograd.functional.jacobian(lambda a: turn(a, m.T), xt)
    np.testing.assert_allclose(auto.numpy(), F, atol=2.0e-7)
    if rate == 0:
        np.testing.assert_array_equal(y, m.F @ x)
        np.testing.assert_array_equal(F[:4, -1], [-286.0, -286.0, -70.0, -70.0])


def test_azimuth():
    m = radar_model()
    assert wrap(-np.pi) == np.pi
    np.testing.assert_allclose(
        m.measurement.residual(np.array([5.0, 2 * np.pi - 0.1, -4.0])), [5.0, -0.1, -4.0]
    )


def test_draw():
    m = radar_model()
    b = trajsim(m, NoiseSpec("F2", dict(p=0.2, kappa=1000.0)), 105, 48, np.random.default_rng(33))
    assert visible(b.x_true).all() and b.redraws.sum() > 0
    x = m.x0
    for k in range(105):
        x = turn(x, m.T) + b.noise.w[:, k]
        np.testing.assert_allclose(x, b.x_true[:, k], atol=1.0e-8)
    np.testing.assert_allclose(
        b.z, m.measurement.residual(m.measurement.h(b.x_true, m.H) + b.noise.v)
    )


def test_nominal():
    m = radar_model()
    b = sample_batch(
        m,
        40,
        105,
        193,
        0,
        0,
        mix="balanced_persistence_f10m_v1",
        p0_profile="random_p0_v1",
        push_prob=1.0,
    )
    assert b.push_offset.shape == (40, 3)
    net = net_from_config(PolicyKFNet(32, radar=True).config())
    with torch.no_grad():
        out = run(net, m, b.z, b.x0_hat, P0=b.P0_filter)
    ref = kf_run(m, b.z, b.x0_hat, P0=b.P0_filter)
    assert out.feat.shape[-1] == 32 and out.alpha.shape[-1] == 3
    np.testing.assert_allclose(out.x.numpy(), ref.x, atol=1.0e-7)
    np.testing.assert_allclose(out.P.numpy(), ref.P, atol=1.0e-7)


def test_ckf_and_baselines_at_cut():
    from policykf_bench.radar import BASELINES

    m = radar_model()
    # Points of one cubature set lie on both sides of ±π.
    x = np.array([[-2000.0, -10.0, 0.0, 0.0, 100.0, 0.0, 0.0]])
    z = m.measurement.h(turn(x, m.T), m.H)[:, None]
    shifted = z.copy()
    shifted[..., 1] -= 2 * np.pi
    for method in BASELINES.values():
        a, b = method(m, z, x), method(m, shifted, x)
        np.testing.assert_allclose(a.x, b.x, atol=1.0e-8)
        assert abs(a.x[0, 0, 2]) < 1.0e-5
        assert np.min(np.linalg.eigvalsh(a.P)) > 0


def test_metrics():
    from policykf_bench.radar import metrics

    a = np.full((4, 105), 100.0**2)
    a[1, -50:] = 150.0**2
    a[2, -50:] = 151.0**2
    a[3, 0] = 9999.0**2
    s = metrics(a, np.full_like(a, 50.0**2), np.ones_like(a))
    assert s["divergent"] == 1 and s["over100"] == 2
    assert s["mean_norm"] == pytest.approx(s["mean_m"] / 50.0)


def test_reference_scales():
    m = radar_model()
    x = m.x0[None, :]
    prior, F = turn(x, m.T, jacobian=True)
    P = (F @ m.P0 @ F.transpose(0, 2, 1) + m.Q0)[0]
    obs = m.measurement.h(prior, m.H)[:, None]
    r, az, el = m.R0.diagonal()
    h2 = prior[0, 0] ** 2 + prior[0, 2] ** 2
    v = (r + h2 * az + obs[0, 0, 0] ** 2 * el) / 3
    ref = np.array([100 * v, v / m.T**2] * 3 + [m.P0[6, 6]])
    out = run(PolicyKFNet(32, radar=True), m, obs, x)
    np.testing.assert_allclose(
        out.feat[0, 0, 7:14].detach().numpy(), np.log(P.diagonal() / ref), atol=1.0e-6
    )
