import json

import numpy as np
import pytest

from policykf.datagen.data import train_mix
from policykf_bench.datagen.ood_noise import CASES, generate_case


def test_cases_are_json_and_never_enter_training_mix():
    json.dumps(CASES)
    assert CASES
    assert all(name.startswith("O_") for name in CASES)
    assert set(CASES).isdisjoint(train_mix("v3"))


def test_reproducible_shapes_and_paired_initial_condition():
    a = generate_case("O_CLEAN", T=12, B=5, seed=17)
    b = generate_case("O_CLEAN", T=12, B=5, seed=17)
    c = generate_case("O_MARKOV_5_100", T=12, B=5, seed=17)
    assert np.array_equal(a.z, b.z)
    assert np.array_equal(a.x0_hat, c.x0_hat)
    assert a.x_true.shape == (5, 12, 4)
    assert a.noise.v.shape == (5, 12, 2)
    assert np.all(a.noise.family_id == -1)


def test_laplace_variance_matches_gaussian_mixture_target():
    out = generate_case("O_LAPLACE_100", T=80, B=1000, seed=9)
    target = 1.0 + 0.1 * (100.0 - 1.0)
    var = out.noise.v.var(axis=(0, 1))
    assert np.allclose(var, target * np.diag(out.model.R0), rtol=0.08)


@pytest.mark.parametrize("name,rho", [("O_PROC_AR_05", 0.5), ("O_PROC_AR_09", 0.9)])
def test_process_ar_has_stationary_variance_and_requested_lag1(name, rho):
    out = generate_case(name, T=100, B=600, seed=23)
    # Q0 is non-diagonal; inspect the velocity x-component for marginal stationary variance and temporal correlation.
    x = out.noise.w[..., 2]
    corr = np.corrcoef(x[:, :-1].ravel(), x[:, 1:].ravel())[0, 1]
    assert corr == pytest.approx(rho, abs=0.025)
    assert x.var() == pytest.approx(out.model.Q0[2, 2], rel=0.06)


def test_markov_run_length_and_rate_are_distinct_from_iid_control():
    out = generate_case("O_MARKOV_20_100", T=300, B=500, seed=31)
    m = out.noise.meas_contam[..., 0]
    starts = m & ~np.pad(m[:, :-1], ((0, 0), (1, 0)), constant_values=False)
    ends = m & ~np.pad(m[:, 1:], ((0, 0), (0, 1)), constant_values=False)
    # Boundary truncation introduces only a small downward bias.
    assert m.mean() == pytest.approx(0.1, abs=0.015)
    assert m.sum() / starts.sum() == pytest.approx(20.0, rel=0.16)
    assert starts.sum() == ends.sum()


def test_async_steps_and_negative_measurement_correlation():
    step = generate_case("O_ASYNC_STEP_16", T=12, B=3, seed=4).noise
    assert np.all(step.q_scale[:, :4] == 1.0)
    assert np.all(step.q_scale[:, 4:] == 16.0)
    assert np.all(step.r_scale[:, :8] == 1.0)
    assert np.all(step.r_scale[:, 8:] == 16.0)

    out = generate_case("O_MEAS_NEGCORR_09", T=100, B=800, seed=5)
    v = out.noise.v.reshape(-1, 2)
    assert np.corrcoef(v.T)[0, 1] == pytest.approx(-0.9, abs=0.015)
    assert np.allclose(v.var(0), np.diag(out.model.R0), rtol=0.04)


def test_invalid_case_and_size_fail_closed():
    with pytest.raises(ValueError, match="Unknown OOD case"):
        generate_case("F1", T=10, B=2, seed=0)
    with pytest.raises(ValueError, match="T >= 3"):
        generate_case("O_CLEAN", T=2, B=2, seed=0)
