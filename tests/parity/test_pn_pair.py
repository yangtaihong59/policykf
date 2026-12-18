"""Step-by-step parity between PolyNav forward (policykf.accel.pn_step) and the sole reference core.step; ``pytest -m polynav``.

Requires PolyNav (main e6c39cdc or newer, with its src/ on PYTHONPATH) and a C compiler; skips the entire module
with a reason if unavailable. Real checkpoint cases also require push03 files from the model registry and skip individually if missing.
See docs/reproduce.md for optional PolyNav parity verification.

Tolerances: identity action (zeroed heads) isolates pure FP64 KF and uses 1e-11/1e-10 (BLAS/Cholesky ordering
differs, so bitwise equality is not required); with nonzero small-weight networks, FP32 rounding feeds back into
the FP64 KF so short segments use 3e-5/3e-6 pointwise; for real push03 weights, use a per-field envelope
"<= ENVELOPE * Torch's own batch-shape perturbation" (see test_push03_stepwise); discrete quantities match strictly.
"""
from __future__ import annotations

import os
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from policykf.core.features import evidence_init
from policykf.core.net import PolicyKFNet
from policykf.core.run import make_consts
from policykf.core.state import RunConfig, State
from policykf.core.step import step as policykf_step

pytestmark = pytest.mark.polynav

try:
    import polynav as pn  # noqa: F401

    from policykf.accel import pn_step
    from policykf.accel.pn_net import small_weights
except Exception as error:  # noqa: BLE001 -- treat any import failure as unavailable with explicit reason
    pytest.skip(f"PolyNav unavailable ({type(error).__name__}: {error}); add PolyNav e6c39cdc+ "
                "src/ to PYTHONPATH and run pytest -m polynav", allow_module_level=True)

BACKEND = os.environ.get("POLICYKF_PN_BACKEND", "c")
EYE, ZERO = np.eye(2), np.zeros((2, 2))
TOY = SimpleNamespace(nx=4, nz=2, F=np.block([[EYE, EYE], [ZERO, EYE]]), H=np.block([EYE, ZERO]),
                      Q0=.5*np.block([[EYE/3., EYE/2.], [EYE/2., EYE]]), R0=100.*EYE,
                      P0=np.diag([1e4, 1e4, 100., 100.]))


def toy_data(batch, steps, seed=7):
    """Constant velocity + single 150 m measurement spike (same as the PolyNav example dataset)."""
    rng = np.random.default_rng(seed)
    t = np.arange(1., steps+1.)
    z = t[None, :, None]*np.array([10., 10.]) + rng.normal(0., 10., (batch, steps, 2))
    z[:, steps//2] += 150.
    x0 = np.zeros((batch, 4))
    x0[:, 2:4] = 10.
    return z, x0


def run_pn(nets, model, z, x0, P0=None, cap=None, candidate=None, pref_r0_scale=True):
    cfg = pn_step.configure(model, nets, influence_cap=cap, pref_r0_scale=pref_r0_scale)
    data = pn_step.dataset(z, x0, model.P0 if P0 is None else P0, candidate)
    with pn.precision.precision_policy("numpy2_explicit_v1"):
        return pn.run(pn_step.step, pn_step.init, data, cfg=cfg, backend=BACKEND,
                      _capture_state=True, progress=False)


def compare(observed, expected, name, identity=False, rtol=3e-5, atol=3e-6):
    if expected.dtype.kind in "biu":
        np.testing.assert_array_equal(observed, expected, err_msg=name)
    elif identity and name.split("@")[0] not in ("h", "feat"):
        np.testing.assert_allclose(observed, expected, rtol=1e-11, atol=1e-10, err_msg=name)
    else:
        np.testing.assert_allclose(observed, expected, rtol=rtol, atol=atol, err_msg=name)


def stepwise(actual, net, model, z, x0, P0, cap, pref_r0_scale, identity=False):
    """Compare all State and Out fields of core.step step-by-step (PN provides per-step state via _capture_state)."""
    B, steps = z.shape[:2]
    consts = make_consts(model, net, torch.as_tensor(x0), P0, pref_r0_scale)
    zeros = lambda n: torch.zeros(B, n, dtype=torch.float64)  # noqa: E731
    state = State(consts.kf0.xk, consts.kf0.Pxk, net.init_hidden(B, "cpu"), zeros(2), zeros(2),
                  evidence_init(B, 2, "cpu"), zeros(8), None)
    zt = torch.as_tensor(z)
    with torch.inference_mode():
        for k in range(steps):
            state, out = policykf_step(state, zt[:, k], net, consts, RunConfig(cap, pref_r0_scale))
            for field in fields(state):
                compare(getattr(actual.state_history[k], field.name),
                        getattr(state, field.name).numpy(), f"{field.name}@{k}", identity)
            for field in fields(out):
                expected = getattr(out, field.name)
                observed = actual.records[field.name][:, k]
                if expected is None:
                    assert not observed.any(), field.name
                    continue
                compare(observed, expected.numpy(), f"{field.name}@{k}", identity)


@pytest.mark.parametrize("width,cap,mask,identity", [
    (16, None, "all", False), (32, None, "all", False), (64, None, "all", False),
    (16, 2., "all", False), (16, None, "lam_only", False),
    (16, None, "s_only", False), (16, None, "all", True),
])
def test_small_weight_pair(width, cap, mask, identity, steps=24):
    """7 handoff cases for PolyNav: small weights, two trajectories, step-by-step parity on all state and outputs."""
    torch.set_num_threads(1)
    bank = small_weights(width, 1, identity=identity)
    net = PolicyKFNet(width, symgate=cap is not None,
                  actuator_mask=None if mask == "all" else mask).eval()
    net.load_state_dict({k: torch.from_numpy(v[0].copy()) for k, v in bank.items()})
    z, x0 = toy_data(2, steps)
    actual = run_pn([net], TOY, z, x0, cap=cap, pref_r0_scale=False)
    stepwise(actual, net, TOY, z, x0, None, cap, False, identity)


def _registered(width):
    from policykf.bench.model_adapter import load_checkpoint
    from policykf.bench.pools import get_model
    entry = get_model(f"W{width}-L2-resln-push03-2026311101")
    if not Path(entry["path_resolved"]).exists():
        pytest.skip(f"push03 checkpoint not present locally: {entry['path_resolved']}")
    return load_checkpoint(entry)


def _prior_batch(rows=4, steps=100):
    from policykf.bench.pools import get_pool
    from policykf.bench.rollout import load_batch
    pool = get_pool("prior-F2")
    if not Path(pool["path_resolved"]).exists():
        pytest.skip(f"dev pool prior-F2 not present locally: {pool['path_resolved']}")
    b = load_batch(pool, 0, rows)
    return b["model"], b["z"][:, :steps], b["x0"], b["P0_filter"]


def collect(net, model, z, x0, P0, cap):
    """Run core.step step-by-step and return {"state.<f>"/"<f>": [B,T,...]} (Torch CPU, batch shape = input)."""
    B, steps = z.shape[:2]
    consts = make_consts(model, net, torch.as_tensor(x0), P0, True)
    zeros = lambda n: torch.zeros(B, n, dtype=torch.float64)  # noqa: E731
    state = State(consts.kf0.xk, consts.kf0.Pxk, net.init_hidden(B, "cpu"), zeros(2), zeros(2),
                  evidence_init(B, 2, "cpu"), zeros(8), None)
    zt, hist = torch.as_tensor(z), {}
    with torch.inference_mode():
        for k in range(steps):
            state, out = policykf_step(state, zt[:, k], net, consts, RunConfig(cap, True))
            items = [("state." + f.name, getattr(state, f.name)) for f in fields(state)]
            items += [(f.name, getattr(out, f.name)) for f in fields(out)]
            for name, value in items:
                if value is not None:
                    hist.setdefault(name, []).append(value.numpy().copy())
    return {k: np.stack(v, axis=1) for k, v in hist.items()}


# Under real weights, FP32 rounding is amplified through feedback so pointwise 3e-5/3e-6 no longer holds
# (Torch itself exceeds it when changing batch shape).
# Criterion: per-field max|PN-Torch| <= ENVELOPE * max|Torch(B=1 per-traj)-Torch(B)|, or pointwise 3e-5/3e-6 passes;
# discrete quantities are strictly equal. Acceptance on 23 dev-pool cells x 3 widths measured median ratio ~1, max 5.8.
ENVELOPE = 8.0


@pytest.mark.parametrize("width", [16, 32, 64])
@pytest.mark.parametrize("cap", [None, 100.])
def test_push03_stepwise(width, cap):
    """Active push03 (seed 2026311101) on first 100 steps of prior-F2 with per-trajectory P0: step-by-step parity on all state and outputs."""
    torch.set_num_threads(1)
    net = _registered(width)
    model, z, x0, P0 = _prior_batch()
    actual = run_pn([net], model, z, x0, P0=P0, cap=cap)
    ref = collect(net, model, z, x0, P0, cap)
    rows = [collect(net, model, z[i:i+1], x0[i:i+1], P0[i:i+1], cap) for i in range(len(z))]
    pn_hist = {f"state.{k}": np.stack([np.asarray(getattr(s, k)) for s in actual.state_history], 1)
               for k in ("x", "P", "h", "log_s", "b", "evidence", "prev_out")}
    pn_hist.update({k: np.asarray(v) for k, v in actual.records.items()})
    for name, expected in ref.items():
        if name == "state.z_prev":
            continue
        observed = pn_hist[name]
        if expected.dtype.kind in "biu":
            np.testing.assert_array_equal(observed, expected, err_msg=name)
            continue
        d = np.abs(observed.astype(np.float64) - expected)
        pointwise = bool((d <= 3e-6 + 3e-5*np.abs(expected)).all())
        s_shape = np.abs(np.concatenate([r[name] for r in rows]) - expected).max()
        assert pointwise or d.max() <= ENVELOPE*s_shape, (
            f"{name}: max|PN-Torch|={d.max():.3g} > {ENVELOPE}*ref self-perturbation {s_shape:.3g}")


def test_multi_candidate_matches_single():
    """Multi-candidate (five interleaved seeds of the same width) matches single-candidate runs bitwise."""
    from policykf.bench.model_adapter import load_checkpoint
    from policykf.bench.pools import get_model
    nets = []
    for seed in (2026311101, 2026311201, 2026311301, 2026311401, 2026311501):
        entry = get_model(f"W16-L2-resln-push03-{seed}")
        if not Path(entry["path_resolved"]).exists():
            pytest.skip(f"push03 checkpoint not present locally: {entry['path_resolved']}")
        nets.append(load_checkpoint(entry))
    model, z, x0, P0 = _prior_batch(rows=10, steps=40)
    candidate = np.arange(10) % 5
    mixed = run_pn(nets, model, z, x0, P0=P0, cap=100., candidate=candidate)
    for c, net in enumerate(nets):
        rows = np.flatnonzero(candidate == c)
        single = run_pn([net], model, z[rows], x0[rows], P0=P0[rows], cap=100.)
        for name, value in single.records.items():
            np.testing.assert_array_equal(np.asarray(mixed.records[name])[rows], np.asarray(value),
                                          err_msg=f"candidate {c} {name}")


def _probe_init(cfg, x0):
    return pn.Struct(k=pn.copy(x0))


def _nees_probe(s, inputs, meas, cfg):
    # PolyNav inputs must be finite: non-finite samples are injected in-step via flags (e -> +inf, C -> NaN).
    e = pn.where(inputs.bad_e[0] > 0, float('inf'), inputs.e[0])
    C = pn.where(inputs.bad_C[0] > 0, float('nan'), inputs.C[0])
    pn.record(v=pn_step._nees(e, pn.reshape(C, (2, 2))))
    return s


def test_device_nees_definition_matches_metrics():
    """Device-side NEES matches bench/metrics.nees definition pointwise on SPD, non-SPD, singular, and non-finite inputs."""
    from policykf.bench.metrics import nees

    rng = np.random.default_rng(3)
    A = rng.normal(size=(64, 2, 2))
    C = A @ A.transpose(0, 2, 1) + 1e-3*np.eye(2)
    C[1] = [[1., 2.], [2., 1.]]            # Non-SPD
    C[2] = [[1., 1.], [1., 1.]]            # Singular
    e = rng.normal(size=(64, 2))
    bad_e, bad_C = np.zeros((64, 1, 2)), np.zeros((64, 1, 4))
    bad_C[3, 0, 0] = 1.                    # Non-finite covariance
    bad_e[4, 0, 1] = 1.                    # Non-finite error
    Cx, ex = C.copy(), e.copy()
    Cx[3, 0, 0], ex[4, 1] = np.nan, np.inf
    expected = nees(ex, Cx)
    data = pn.NavData(t=np.ones((64, 1)), t0=0., x0=np.zeros((64, 1)),
                      inputs={'e': e[:, None], 'C': C.reshape(64, 1, 4),
                              'bad_e': bad_e, 'bad_C': bad_C})
    with pn.precision.precision_policy("numpy2_explicit_v1"):
        r = pn.run(_nees_probe, _probe_init, data, backend=BACKEND,
                   progress=False)
    got = np.asarray(r.records['v'])[:, 0]
    assert not np.asarray(r.status).any()
    got = np.where(got < 0, np.inf, got)
    np.testing.assert_array_equal(np.isfinite(got), np.isfinite(expected))
    assert not np.isfinite(got[1:5]).any()
    ok = np.isfinite(expected)
    np.testing.assert_allclose(got[ok], expected[ok], rtol=1e-12, atol=0)


@pytest.mark.parametrize("cap", [100., 2.])
def test_eval_summary_matches_dense_metrics(cap):
    """Summary forward (err2/NEES history + device reduction) matches dense + bench metrics pointwise; cap=2 triggers guard."""
    from policykf.bench.metrics import consistency_arrays
    from policykf.bench.pools import get_pool
    from policykf.bench.rollout import load_batch

    torch.set_num_threads(1)
    net = _registered(16)
    pool = get_pool("prior-F4")
    b = load_batch(pool, 0, 16)
    z, truth = b["z"][:, :200], b["truth"][:, :200]
    s, _ = pn_step.run_summary([net], b["model"], z, b["x0"], truth, P0=b["P0_filter"],
                               influence_cap=cap, backend=BACKEND)
    rec, _ = pn_step.run([net], b["model"], z, b["x0"], P0=b["P0_filter"], influence_cap=cap,
                         backend=BACKEND)
    err2 = np.square(rec["x"][..., :2] - truth[..., :2]).sum(-1)
    np.testing.assert_array_equal(s["err2_pos"], err2)
    expected = consistency_arrays(rec["x"], rec["P"], rec["P_rep"], truth)
    np.testing.assert_array_equal(np.isfinite(s["nees"]), np.isfinite(expected))
    ok = np.isfinite(expected)
    np.testing.assert_allclose(s["nees"][ok], expected[ok], rtol=1e-12, atol=0)
    guard = rec["guard_changed"]
    np.testing.assert_array_equal(s["trigger_steps"], guard.any(-1).sum(1))
    np.testing.assert_array_equal(s["channel_hits"], guard.sum((1, 2)))
    assert s["finite"].all()
    if cap == 2.:
        assert s["channel_hits"].sum() > 0
