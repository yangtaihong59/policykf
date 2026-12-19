"""MA-UKF paper recursion, end-to-end gradients, and evidence of linear non-degeneracy."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from policykf.datagen.model import trackset
from policykf_bench.baselines.learned.ma_ukf import (
    MAUKFNet,
    NominalUTPolicy,
    ct_transition,
    load_checkpoint,
    ma_ukf_init,
    ma_ukf_run,
    ma_ukf_step,
    radar_observation,
    run,
    sigma_points,
    ukf_update,
)


def test_algorithm1_matches_numpy_scalar_reference():
    """Independent per-sigma-point NumPy accumulation reference: rules out transpose and mean/covariance weight mix-ups."""
    rng = np.random.default_rng(471)
    X, Z, z = rng.normal(size=(2, 9, 4)), rng.normal(size=(2, 9, 2)), rng.normal(size=(2, 2))
    wm, wc = rng.dirichlet(np.ones(9), 2), rng.dirichlet(np.ones(9), 2)
    Q, R = np.eye(4) * 0.3, np.eye(2) * 0.7
    x, P, _ = ukf_update(*(torch.tensor(a) for a in (X, Z, z, wm, wc, Q, R)))
    for b in range(2):
        xp, zp = (
            sum(wm[b, i] * X[b, i] for i in range(9)),
            sum(wm[b, i] * Z[b, i] for i in range(9)),
        )
        pp, ss, cross = Q.copy(), R.copy(), np.zeros((4, 2))
        for i in range(9):
            dx, dz = X[b, i] - xp, Z[b, i] - zp
            pp += wc[b, i] * np.outer(dx, dx)
            ss += wc[b, i] * np.outer(dz, dz)
            cross += wc[b, i] * np.outer(dx, dz)
        gain = cross @ np.linalg.inv(ss)
        np.testing.assert_allclose(x[b], xp + gain @ (z[b] - zp), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(P[b], pp - gain @ ss @ gain.T, rtol=1e-12, atol=1e-12)


def test_standard_matched_weights_are_linear_invariant_but_learned_weights_are_not():
    """Linear invariance holds for standard moment-matched UT weights, but not for arbitrary paper weights."""
    model = trackset()
    F, H, P, Q, R = (
        torch.tensor(a) for a in (model.F, model.H, model.P0[None], model.Q0, model.R0)
    )
    x0, z = torch.tensor([[100.0, -100.0, 5.0, -3.0]]), torch.tensor([[120.0, -90.0]])
    results = []
    for gamma in (3.0, 5.0, 17.0):
        wm = torch.full((1, 9), 1 / (2 * gamma), dtype=torch.float64)
        wm[:, 0] = 1 - 4 / gamma
        X = sigma_points(x0, P, gamma) @ F.T
        results.append(ukf_update(X, X @ H.T, z, wm, wm, Q, R))
    for x, p, _ in results[1:]:
        torch.testing.assert_close(x, results[0][0], atol=1e-11, rtol=1e-12)
        torch.testing.assert_close(p, results[0][1], atol=1e-10, rtol=1e-12)
    X = sigma_points(x0, P) @ F.T
    uniform = torch.full((1, 9), 1 / 9, dtype=torch.float64)
    skew = uniform.clone()
    skew[:, 1] += 0.08
    skew[:, 5] -= 0.08
    baseline = ukf_update(X, X @ H.T, z, uniform, uniform, Q, R)
    changed = ukf_update(X, X @ H.T, z, skew, uniform, Q, R)
    assert (changed[0] - baseline[0]).abs().max() > 0.1
    assert (changed[1] - baseline[1]).abs().max() > 1e-3
    cov = uniform.clone()
    cov[:, 0] += 0.08
    cov[:, 1:] -= 0.01  # Remains positive, normalized, and symmetric across +/- sigma-point pairs.
    changed = ukf_update(X, X @ H.T, z, uniform, cov, Q, R)
    assert (changed[0] - baseline[0]).abs().max() > 1e-3


def test_network_shapes_convexity_and_full_bptt():
    torch.manual_seed(42)
    net = MAUKFNet()
    x0 = torch.tensor(
        [[200.0, 12.0, 300.0, -4.0, 0.2], [-500.0, 8.0, 400.0, 10.0, -0.3]], dtype=torch.float64
    )
    state = ma_ukf_init(net, x0, torch.eye(5, dtype=torch.float64))
    losses = []
    for _ in range(4):
        truth = ct_transition(x0)
        z = radar_observation(truth) + torch.tensor([[2.0, 0.01], [-3.0, -0.02]])
        state, diag = ma_ukf_step(
            state,
            z,
            net,
            ct_transition,
            radar_observation,
            torch.eye(5) * 0.01,
            torch.diag(torch.tensor([25.0, 1e-4])),
        )
        for key in ("wm", "wc"):
            assert torch.all(diag[key] > 0)
            torch.testing.assert_close(diag[key].sum(-1), torch.ones(2, dtype=torch.float64))
        assert torch.linalg.eigvalsh(state.P).min() > 0
        losses.append(
            (state.x - truth).square().sum()
            + 0.01 * (diag["reconstruction"] - diag["proxy"]).square().sum()
        )
        x0 = truth
    sum(losses).backward()
    for name, parameter in net.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    assert net.mean_head.weight.grad.norm() > 0
    assert net.cov_head.weight.grad.norm() > 0
    assert net.recurrent_candidate.weight.grad.norm() > 0


def test_zero_turn_and_radar_follow_paper_equations():
    x = torch.tensor(
        [[100.0, 7.0, -200.0, 3.0, 0.0], [-100.0, 7.0, 200.0, 3.0, 1e-12]],
        dtype=torch.float64,
        requires_grad=True,
    )
    out = ct_transition(x)
    torch.testing.assert_close(out[:, 0], x[:, 0] + 0.1 * x[:, 1])
    torch.testing.assert_close(out[:, 2], x[:, 2] + 0.1 * x[:, 3])
    torch.testing.assert_close(radar_observation(x)[:, 1], torch.atan(x[:, 2] / x[:, 0]))
    out.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_adapter_batch_matches_individual_sequences_and_rejects_bad_dimensions():
    torch.manual_seed(217)
    # Use an FP64 network to isolate batch-splitting invariance; FP32 BLAS grouping rounding is not an algorithmic difference.
    net, model = MAUKFNet(nx=4).double(), trackset()
    obs = np.random.default_rng(2).normal(size=(2, 5, 2)) * 100
    x0 = np.zeros((2, 4))
    full = ma_ukf_run(net, model, obs, x0)
    assert full.x.shape == (2, 5, 4)
    assert full.P.shape == (2, 5, 4, 4)
    for b in range(2):
        one = ma_ukf_run(net, model, obs[b : b + 1], x0[b : b + 1])
        np.testing.assert_allclose(one.x[0], full.x[b], rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError, match="dimensions"):
        ma_ukf_run(MAUKFNet(nx=5), model, obs, x0)


@pytest.mark.parametrize("network_dtype", ["float32", "float64"])
def test_bench_contract_checkpoint_truth_independence_and_e8_timing(tmp_path, network_dtype):
    torch.manual_seed(9)
    net = MAUKFNet(nx=4).to(dtype=getattr(torch, network_dtype)).eval()
    checkpoint = tmp_path / "ma-ukf.pt"
    payload = dict(method="ma_ukf", net_config=net.config(), model_state=net.state_dict())
    if network_dtype == "float64":
        payload["network_dtype"] = network_dtype
    torch.save(payload, checkpoint)
    loaded = load_checkpoint(checkpoint)
    assert not loaded.training
    assert next(loaded.parameters()).dtype == getattr(torch, network_dtype)
    for a, b in zip(net.parameters(), loaded.parameters(), strict=True):
        assert torch.equal(a, b)
    model = trackset()
    batch = dict(
        model=model,
        z=np.full((2, 101, 2), 40.0),
        x0=np.zeros((2, 4)),
        P0_filter=np.stack((model.P0 * 0.5, model.P0 * 2)),
    )
    base = run(loaded, batch)
    fake_truth = run(loaded, dict(batch, truth=np.full((2, 101, 4), np.nan)))
    np.testing.assert_array_equal(base["x"], fake_truth["x"])
    shift = np.array([[50.0, -20.0], [-30.0, 10.0]])
    pushed = run(loaded, dict(batch, shift=shift, p_scale=0.25))
    np.testing.assert_array_equal(pushed["x"][:, :99], base["x"][:, :99])
    np.testing.assert_allclose(pushed["x"][:, 99, :2], base["x"][:, 99, :2] + shift)
    np.testing.assert_allclose(pushed["P"][:, 99], base["P"][:, 99] * 0.25)
    assert not np.array_equal(pushed["x"][:, 100], base["x"][:, 100])
    assert not np.array_equal(base["P"][:, 0], run(loaded, dict(batch, P0_filter=None))["P"][:, 0])


def test_fixed_standard_policy_is_bitwise_nominal_ukf():
    """Fixed policy bypasses softmax to inject standard signed UT weights; verifies the recursion pipeline only."""

    class FixedPolicy(MAUKFNet):
        def forward(self, proxy, h):
            wm = proxy.new_full((proxy.shape[0], 11), 1 / 6)
            wm[:, 0] = -2 / 3
            wc = wm.clone()
            wc[:, 0] += 2
            return wm, wc, h, torch.zeros_like(proxy)

    net = FixedPolicy()
    x = torch.tensor([[300.0, 10.0, 400.0, -5.0, 0.2]], dtype=torch.float64)
    P = torch.diag(torch.tensor([100.0, 25.0, 100.0, 25.0, 0.01], dtype=torch.float64))
    Q, R = P * 0.001, torch.diag(torch.tensor([25.0, 0.001], dtype=torch.float64))
    state = ma_ukf_init(net, x, P)
    reference_x, reference_P = x, P[None]
    for k in range(6):
        z = radar_observation(ct_transition(x)) + x.new_tensor([[k, 0.01]])
        state, _ = ma_ukf_step(state, z, net, ct_transition, radar_observation, Q, R)
        X = ct_transition(sigma_points(reference_x, reference_P))
        wm, wc, _, _ = net(z, state.h)
        reference_x, reference_P, _ = ukf_update(X, radar_observation(X), z, wm, wc, Q, R)
        assert torch.equal(state.x, reference_x)
        assert torch.equal(state.P, reference_P)


def test_nominal_checkpoint_and_optional_weight_storage_are_bitwise_equal(tmp_path):
    """Bench fixed-UT baseline matches manual signed weights; storage policy does not alter the recursion."""
    torch.manual_seed(17)
    net = NominalUTPolicy(nx=4, hidden=1, context=1).double()
    checkpoint = tmp_path / "nominal.pt"
    torch.save(
        dict(
            method="ma_ukf",
            policy="nominal_ut",
            network_dtype="float64",
            net_config=net.config(),
            model_state=net.state_dict(),
        ),
        checkpoint,
    )
    loaded = load_checkpoint(checkpoint)
    assert isinstance(loaded, NominalUTPolicy)
    wm, wc, _, _ = loaded(
        torch.ones((2, 2), dtype=torch.float64), torch.zeros((2, 1), dtype=torch.float64)
    )
    assert wm[0, 0] == 1 - 4 / 3
    assert wc[0, 0] == wm[0, 0] + 2
    torch.testing.assert_close(wm.sum(-1), torch.ones(2, dtype=torch.float64))
    torch.testing.assert_close(wc.sum(-1), torch.full((2,), 3.0, dtype=torch.float64))
    model = trackset()
    obs = np.arange(24, dtype=np.float64).reshape(2, 6, 2)
    initial = np.zeros((2, 4))
    retained = ma_ukf_run(loaded, model, obs, initial)
    compact = ma_ukf_run(loaded, model, obs, initial, retain_weights=False)
    np.testing.assert_array_equal(retained.x, compact.x)
    np.testing.assert_array_equal(retained.P, compact.P)
    assert compact.diag == {} and retained.diag["wm"].shape == (2, 6, 9)
    tensors = [torch.tensor(a) for a in (model.F, model.H, model.Q0, model.R0)]
    F, H, Q, R = tensors
    x = torch.tensor(initial)
    P = torch.tensor(model.P0).expand(2, 4, 4)
    for k in range(6):
        X = sigma_points(x, P) @ F.T
        x, P, _ = ukf_update(X, X @ H.T, torch.tensor(obs[:, k]), wm, wc, Q, R)
        np.testing.assert_array_equal(compact.x[:, k], x.numpy())
        np.testing.assert_array_equal(compact.P[:, k], P.numpy())


def test_standard_weights_equal_linear_kf_when_process_noise_is_zero():
    """Matches independent KF when Q=0; the paper's shared propagated sigma points do not include current-step process noise Q."""
    model = trackset()
    F, H, P, R = [
        torch.tensor(a, dtype=torch.float64) for a in (model.F, model.H, model.P0[None], model.R0)
    ]
    x, z = P.new_tensor([[100.0, -100.0, 5.0, -3.0]]), P.new_tensor([[120.0, -90.0]])
    wm = P.new_full((1, 9), 1 / 6)
    wm[:, 0] = -1 / 3
    wc = wm.clone()
    wc[:, 0] += 2
    X = sigma_points(x, P) @ F.T
    out = ukf_update(X, X @ H.T, z, wm, wc, torch.zeros_like(P), R)
    xp, pp = x @ F.T, F @ P @ F.T
    S = H @ pp @ H.T + R
    K = torch.linalg.solve(S, H @ pp).transpose(-1, -2)
    expected_x = xp + (K @ (z - xp @ H.T)[..., None]).squeeze(-1)
    expected_P = pp - K @ S @ K.transpose(-1, -2)
    torch.testing.assert_close(out[0], expected_x, rtol=1e-12, atol=1e-11)
    torch.testing.assert_close(out[1], expected_P, rtol=1e-12, atol=1e-10)


def test_end_to_end_directional_finite_difference():
    """Double-precision central finite differences covering all network parameters, proxy, and cross-step filter feedback."""
    torch.manual_seed(1701)
    net = MAUKFNet(hidden=6, context=4).double()
    x = torch.tensor([[300.0, 10.0, 400.0, -5.0, 0.2]], dtype=torch.float64)
    P = torch.diag(x.new_tensor([100.0, 25.0, 100.0, 25.0, 0.01]))
    Q, R = P * 0.001, torch.diag(x.new_tensor([25.0, 0.001]))
    obs = radar_observation(ct_transition(x)).detach().requires_grad_()

    def objective():
        state = ma_ukf_init(net, x, P)
        loss = x.new_zeros(())
        for k in range(3):
            state, d = ma_ukf_step(state, obs + k, net, ct_transition, radar_observation, Q, R)
            loss = loss + (state.x - x).square().mean() / 100
            loss = loss + 0.01 * (d["reconstruction"] - d["proxy"]).square().mean()
        return loss

    parameters = tuple(net.parameters()) + (obs,)
    directions = [torch.randn_like(p) for p in parameters]
    scale = sum(d.square().sum() for d in directions).sqrt()
    directions = [d / scale for d in directions]
    gradients = torch.autograd.grad(objective(), parameters)
    analytic = sum((g * d).sum() for g, d in zip(gradients, directions, strict=True))
    originals = [p.detach().clone() for p in parameters]
    values = []
    epsilon = 1e-5
    for sign in (1, -1):
        with torch.no_grad():
            for p, initial, direction in zip(parameters, originals, directions, strict=True):
                p.copy_(initial + sign * epsilon * direction)
        values.append(objective().detach())
    with torch.no_grad():
        for p, initial in zip(parameters, originals, strict=True):
            p.copy_(initial)
    numerical = (values[0] - values[1]) / (2 * epsilon)
    assert torch.isfinite(analytic) and torch.isfinite(numerical)
    torch.testing.assert_close(analytic, numerical, atol=2e-6, rtol=2e-5)
