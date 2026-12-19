"""Range-bearing contracts, using only local synthetic draws."""

import math

import numpy as np
import pytest
import torch

from policykf.core import PolicyKFNet, RunConfig, run, train_push
from policykf.datagen.data import fixed_set, train_mix
from policykf.datagen.measurement import Measurement, wrap
from policykf.datagen.model import trackset
from policykf.datagen.noise import NoiseSpec
from policykf.datagen.sim import TrajBatch, trajsim
from policykf.train.loss import cal_loss, nll_terms
from policykf_bench.baselines import apivbkf_1_run, hkf_run, kf_run
from policykf_bench.polar_preview import BASELINES, MIX, score

M = trackset(r=36.0, polar={"x0": [-1800.0, -4.0, -300.0, 4.0], "sigma_theta": 0.02})
OBS = M.measurement


def test_cartesian_process_and_prior():
    base = trackset()
    for field in ("F", "Q0", "P0"):
        order = [0, 2, 1, 3]
        assert np.array_equal(getattr(M, field), getattr(base, field)[np.ix_(order, order)])
    assert M.blocks == (0, 1, 0, 1)
    push = train_push(torch.tensor([0]), torch.tensor([[3.0, 4.0]]), torch.ones(1), 2, 4, pos=M.pos)
    assert push.offset.tolist() == [[3.0, 0.0, 4.0, 0.0]]
    d = fixed_set(M, tuple(train_mix(MIX)), 4, 400, 118, p0_profile="random_p0_v1")
    assert len(np.unique(d.family_id)) == 15
    assert (np.hypot(d.x_true[..., 0], d.x_true[..., 2]) >= 100).all()
    assert (np.abs(d.z[..., 1]) <= np.pi).all()
    diag = d.P0_filter.diagonal(axis1=-2, axis2=-1)
    assert np.array_equal(diag[:, :2], diag[:, 2:])


def test_sim_and_serialization(tmp_path):
    batch = trajsim(M, NoiseSpec("F9", {}), 40, 3, np.random.default_rng(10))
    batch.save(tmp_path / "test.npz")
    b = TrajBatch.load(tmp_path / "test.npz")
    assert b.model.measurement is Measurement.RANGE_BEARING
    px, py = b.x_true[..., 0], b.x_true[..., 2]
    np.testing.assert_allclose(b.z[..., 0], np.hypot(px, py) + b.noise.v[..., 0])
    np.testing.assert_allclose(
        wrap(b.z[..., 1] - np.arctan2(py, px)), b.noise.v[..., 1], atol=2e-15
    )


def test_jacobian_and_wrap():
    angles = np.array([-3, -1, 1, 3]) * np.pi
    assert np.all(wrap(angles) == np.pi)
    assert torch.all(wrap(torch.from_numpy(angles)) == np.pi)
    with pytest.raises(ValueError, match="station"):
        OBS.jacobian(np.zeros((1, 4)), M.H)
    x = np.array([[300.0, 6.0, 400.0, 2.0], [-900.0, 1.0, -80.0, -3.0]])
    J = OBS.jacobian(x, M.H)
    for i, dx in enumerate(np.eye(4) * 1e-3):
        fd = (OBS.h(x + dx, M.H) - OBS.h(x - dx, M.H)) / 2e-3
        np.testing.assert_allclose(fd, J[..., i], atol=1e-9)
    tx = torch.from_numpy(x)
    torch.testing.assert_close(OBS.jacobian(tx, None), torch.from_numpy(J))


def test_identity_pref_calibration_and_backward():
    d = fixed_set(M, ("F9",), 6, 120, 119, p0_profile="random_p0_v1")
    net = PolicyKFNet(32)
    out = run(net, M, d.z, d.x0_hat, P0=d.P0_filter)
    ref = kf_run(M, d.z, d.x0_hat, P0=d.P0_filter)
    np.testing.assert_allclose(out.x.detach(), ref.x, atol=2e-9)
    np.testing.assert_allclose(out.P.detach(), ref.P, atol=2e-9)
    prior = d.x0_hat @ M.F.T
    var = (36 + 0.02**2 * np.square(prior[:, ::2]).sum(1)) / 2
    P = M.F @ d.P0_filter @ M.F.T + M.Q0
    expected = np.log(P.diagonal(axis1=-2, axis2=-1) / (var[:, None] * [100, 1, 100, 1]))
    np.testing.assert_allclose(out.feat[:, 0, 5:9].detach(), expected, atol=1e-6)
    with torch.no_grad():
        net.head_cal.bias.copy_(torch.tensor([0.4, -0.7]))
    out = run(net, M, d.z[:, :15], d.x0_hat, P0=d.P0_filter)
    truth = torch.from_numpy(d.x_true[:, :15])
    maha, ld = nll_terms(truth, out.x, out.P_rep)
    torch.testing.assert_close(cal_loss(truth, out, M.blocks), 0.5 * (maha + ld).sum(-1))
    (maha + ld).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


@pytest.mark.parametrize("method", list(BASELINES))
def test_crossing_branch_cut_and_batch(method):
    x = np.array([[-1000.0, 0.0, 0.1, 0.0], [-900.0, 0.0, -0.2, 0.0]])
    z = np.array([[[1000.0, -math.pi + 0.001]], [[900.0, math.pi - 0.001]]])
    f = BASELINES[method]
    ref = f(M, z, x)
    assert np.abs(ref.x[..., 2]).max() < 2
    assert ref.x[0, 0, 2] < 0 < ref.x[1, 0, 2]
    for i in range(2):
        one = f(M, z[i : i + 1], x[i : i + 1])
        np.testing.assert_allclose(one.x[0], ref.x[i], atol=1e-9)
    z[..., 1] += math.tau
    np.testing.assert_allclose(f(M, z, x).x, ref.x, atol=1e-9)
    out = run(PolicyKFNet(32).eval(), M, z, x, RunConfig(influence_cap=100.0))
    np.testing.assert_allclose(out.x.detach(), kf_run(M, z, x).x, atol=1e-9)


def test_robust_limits_gate_and_fixed_denominator():
    d = fixed_set(M, ("F9",), 4, 10, 7)
    args = (M, d.z, d.x0_hat)
    ref = kf_run(*args)
    for r in (
        hkf_run(*args, gama=np.inf),
        apivbkf_1_run(*args, v1=1.0e300, v2=1.0e300, tao=1.0e20),
    ):
        np.testing.assert_allclose(r.x, ref.x, atol=1e-9)
    d.z[:, 0, 0] += 1e5
    gated = BASELINES["Gate"](*args)
    np.testing.assert_allclose(gated.x[:, 0], d.x0_hat @ M.F.T)
    ref.x[0, 1, 0] = np.nan
    stats, err2, values = score(d.x_true, ref.x, ref.P)
    assert stats["n"] == 4 and stats["n_nonfinite"] == 1
    assert np.isinf(err2[0]).all() and np.isinf(values[0, 1])


def test_bias_corrected_innovation_wraps_again_and_guard_uses_radians():
    net = PolicyKFNet(32).eval()
    x = np.array([[-2000.0, 0.0, 0.0, 0.0]])
    z = np.array([[[2000.0, -0.001]]])
    # Raw bearing difference wraps to π - .001, negative bias crosses π again.
    with torch.no_grad():
        net.head_db.bias[1] = -0.5
        out = run(net, M, z, x, RunConfig(influence_cap=3.0))
    assert out.guard_changed[0, 0].tolist() == [False, True]
    corrected = z - out.b.numpy()
    prior = M.F @ M.P0 @ M.F.T + M.Q0
    H = OBS.jacobian(x, M.H)[0]
    nu = OBS.residual(corrected[0, 0] - OBS.h(x, M.H)[0])
    assert nu[1] < -3
    R = np.diag(np.maximum(M.R0.diagonal(), nu**2 / 9 - (H @ prior @ H.T).diagonal()))
    ref = kf_run(M, corrected, x, R=R)
    np.testing.assert_allclose(out.x, ref.x, atol=1.0e-10)
    np.testing.assert_allclose(out.P, ref.P, atol=1.0e-10)
