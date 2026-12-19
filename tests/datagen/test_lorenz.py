import numpy as np
import torch

from policykf.core.net import PolicyKFNet, net_from_config
from policykf_bench.l96.lorenz import MIX, D, evaluation, rk4
from policykf_bench.l96.track_full import track
from policykf_bench.l96.train_full import initial, window


def test_dynamics():
    x = torch.arange(8, dtype=torch.float64)
    y, J = rk4(x, tangent=True)
    torch.testing.assert_close(J, torch.func.jacrev(rk4)(x))
    np.testing.assert_allclose(y.numpy(), rk4(x.numpy()))
    np.testing.assert_array_equal(rk4(np.full(D, 8.0)), np.full(D, 8.0))


def test_data():
    assert len(MIX) == 16 and np.isclose(sum(MIX.values()), 1.0)
    a = evaluation(0, seed=11)
    assert a["x"].shape == (1000, D)
    assert np.array_equal(a["z"] == 100.0, a["mask"])
    assert np.isfinite(a["z"]).all()
    assert not np.array_equal(a["x"], evaluation(1, seed=11)["x"])


def test_identity():
    net = PolicyKFNet(32, lorenz=True, feature_p_ref_diag=(1.0,) * D)
    copy = net_from_config(net.config())
    copy.load_state_dict(net.state_dict())
    z = evaluation(0, seed=11)["z"][:12]
    d = dict(
        x0=torch.zeros((1, D), dtype=torch.float64),
        var0=torch.ones((1, 1), dtype=torch.float64),
        z=torch.from_numpy(z[None]),
    )
    _, out = window(copy, initial(copy, d), d, 0, len(z))
    np.testing.assert_allclose(out.x.detach().numpy()[0], track(z, "EKF"), atol=1e-11, rtol=1e-11)
    out.x.square().sum().backward()
    assert copy.head_lam.weight.grad.isfinite().all()
