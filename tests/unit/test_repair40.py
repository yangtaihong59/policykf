import math

import pytest
import torch

from policykf.core.net import net_from_config
from policykf.datagen.lorenz import training
from policykf.l96.diagnose import Actions
from policykf.l96.model import CAP, D, chunk, initial, loss_terms, model, prepare, run_window
from policykf.l96.repair import improves, key, passes, period


def sample():
    _, arrays = training(310, 7, 3, dim=D, cap=CAP, family="F9")
    arrays["x0"][:] = 0
    arrays["var0"][:] = 1
    arrays["push_t"][:] = -1
    data = prepare({k: torch.from_numpy(v) for k, v in arrays.items()})
    return data, {
        k: v[:, :12] if v.ndim >= 2 and v.shape[1] == 100 else v for k, v in chunk(data, 0).items()
    }


def test_scaled_actions_and_nominal():
    data, d = sample()
    net = model(scaled=True, robust=True)
    assert net_from_config(net.config()).config() == net.config()
    assert net.config()["lam_min"] == 0.001
    nominal = Actions(None)
    with torch.no_grad():
        _, x = run_window(net, initial(net, data), d)
        _, y = run_window(nominal, initial(nominal, data), d)
        for a, b in zip(x, y):
            assert torch.equal(a, b)
        net.head_alpha.bias.fill_(30)
        net.head_db.bias.fill_(30)
        state, rows = run_window(net, initial(net, data), d)
        assert torch.allclose(rows[3], torch.full_like(rows[3], math.log(100)))
        assert state[4].abs().max() == 3
        config = net.config()
        config["alpha_max"] = 101.0
        with pytest.raises(ValueError):
            net_from_config(config)


@pytest.mark.parametrize("mode", ["detach", "short", "full"])
def test_gradient_paths(mode):
    data, d = sample()
    torch.manual_seed(777)
    net = model()
    with torch.no_grad():
        net.head_db.weight.normal_(0, 0.001)
    state = initial(net, data)
    for v in state[:3]:
        v.requires_grad_()
    _, rows = run_window(net, state, d, mode=mode)
    with torch.no_grad():
        _, ref = run_window(net, state, d)
        assert all(torch.equal(a, b) for a, b in zip(rows, ref))
    rows[0][:, -1].sum().backward()
    for i, v in enumerate(state[:3]):
        assert bool(v.grad is not None and v.grad.abs().sum() > 0) == (
            mode == "full" or (mode == "detach" and i == 2)
        )
    assert net.head_db.weight.grad.norm() > 0


@pytest.mark.parametrize("robust", [False, True])
def test_freezes_accumulated_loss(robust):
    data, d = sample()
    net = model()
    d["z"][0, 3] = 1.0e9
    _, rows = run_window(net, initial(net, data), d, mode="detach")
    loss, counts = loss_terms(rows, d, robust=robust)
    assert counts[3] == 1 and not rows[-1][0, 3:, 0].any()
    changed = d["x_true"].clone()
    changed[0, 3:] += 900.0
    other, _ = loss_terms(rows, dict(d, x_true=changed), robust=robust)
    assert torch.equal(loss, other)
    loss.backward()
    assert all(p.grad.isfinite().all() for p in net.parameters())


def test_screen_contract():
    m = lambda c, r: dict(cap=c, median=r)
    nominal = m(20, 1)
    assert passes(m(18, 1), nominal) and passes(m(20, 0.95), nominal)
    assert not passes(m(19, 1), nominal)
    assert not passes(m(17, 1.01), nominal)
    assert not passes(m(21, 0.3), nominal)
    assert key(m(18, 1)) < key(m(19, 0.5))
    n = period([dict(seconds=10, val_seconds=3)] * 24)
    assert n % 160 == 0 and n * 10 + n / 160 * 3 < 28800


def test_leaky_bias_round_trip():
    data, d = sample()
    net = model(scaled=True, robust=True, leaky_bias=True)
    copy = net_from_config(net.config())
    assert copy.leaky_bias and "leaky_bias" not in model(scaled=True).config()
    with pytest.raises(ValueError):
        model(leaky_bias=True)
    with torch.no_grad():
        copy.head_db.bias.fill_(math.atanh(0.5))
        state, _ = run_window(copy, initial(copy, data), d, mode="short")
        expected = 0.5 * (1.0 - 0.9 ** d["z"].shape[1])
        torch.testing.assert_close(state[4], torch.full_like(state[4], expected))
        copy.head_db.bias.zero_()
        decayed, _ = run_window(copy, state, d, mode="short")
        torch.testing.assert_close(decayed[4], state[4] * 0.9 ** d["z"].shape[1])


def test_leaky_selection():
    m = lambda c, r: dict(cap=c, median=r)
    assert not improves(m(42, 0.2), None, 41)
    assert improves(m(41, 2), None, 41)
    assert improves(m(41, 1), m(35, 2), 41)
    assert not improves(m(30, 1), m(41, 1), 41)
    assert not improves(m(42, 0.1), m(40, 1), 41)


def test_paired_filter_initialization():
    from policykf.l96.filters import track
    from policykf.l96.policy import predict

    data, d = sample()
    data["x0"].fill_(0.3)
    data["var0"].fill_(3.5)
    x, flags = predict(Actions(None), d["z"], init=data)
    for i, z in enumerate(d["z"]):
        ref, guard = track(z.numpy(), "EKF", {}, x0=data["x0"][i].numpy(), var0=3.5)
        torch.testing.assert_close(x[i], torch.from_numpy(ref))
        torch.testing.assert_close(flags[i, 1:4], torch.from_numpy(guard))
