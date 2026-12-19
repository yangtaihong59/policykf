"""Analytical degeneracies, oracle, paper trends, and covariance contracts for baselines (no MATLAB dependency).

Degeneracy: turning off robust/adaptive mechanisms (gamma->inf, nu->inf, inverse-Wishart prior strength->inf,
bias covariance 0, forgetting step 0), every baseline must agree with standard KF within 1e-10 on clean F9 data
(most bitwise identical).
Trends: on the P_KL eval set (same seed as policykf_bench.datagen.evalset, first 200 trajectories, T=100), compare
median RMSE_pos against KF-nominal; RSTKF and IVBKF directions follow the papers and upstream code behavior,
as noted in each test.
"""

from __future__ import annotations

import numpy as np
import pytest

from policykf.datagen.model import trackset
from policykf.datagen.noise import FAMILY_IDS, NoiseSpec, paper_specs, utchol
from policykf.datagen.sim import TrajBatch, trajsim
from policykf_bench.baselines import (
    BASELINES,
    aorkf_run,
    apivbkf_1_run,
    apivbkf_run,
    hkf_run,
    ivbkf_run,
    kf_oracle_run,
    kf_run,
    mckf_run,
    mixture_stkf_run,
    new_ssmkf_1_run,
    new_stkf_run,
    nuv_am_run,
    nuv_em_run,
    rstkf_fixed_run,
    sl_ghsst_run,
    sl_ghvg_run,
    ssmkf_1_run,
    ssmkf_2_run,
    st_ghsst_run,
    st_ghvg_run,
    stkf_yh12_run,
    swrkf_run,
    swvakf_run,
    vbakf_pr_run,
    vg_ghsst_run,
    vg_ghvg_run,
)
from policykf_bench.baselines._common import utchol as utchol_b
from policykf_bench.baselines.gsm import gsm_run
from policykf_bench.baselines.vakf import swvakf
from policykf_bench.datagen.evalset import DEFAULT_SEED

M = trackset()
BIG = 1e300  # nu, v -> inf: (nu+n)/(nu+gamma) is exactly 1 in FP64
TAO = 1e20  # Inverse-Wishart prior strength -> inf: pins E[P^-] and E[R] to nominal values


def _evalbatch(family: str, T: int, B: int) -> TrajBatch:
    """Reconstruct paper eval file (B=1000) in memory using policykf_bench.datagen.evalset RNG stream and take the first B trajectories."""
    ss = np.random.SeedSequence([DEFAULT_SEED, FAMILY_IDS[family], T])
    _, noise_ss = ss.spawn(2)
    tb = trajsim(M, paper_specs()[family], T, 1000, np.random.default_rng(noise_ss))
    n = tb.noise
    return TrajBatch(
        x_true=tb.x_true[:B],
        z=tb.z[:B],
        x0_hat=tb.x0_hat[:B],
        noise=type(n)(
            **{
                k: (None if getattr(n, k) is None else getattr(n, k)[:B])
                for k in n.__dataclass_fields__
            }
        ),
        spec=tb.spec,
        model=M,
    )


def _rmse_pos(x: np.ndarray, x_true: np.ndarray) -> np.ndarray:
    """Per-trajectory time-averaged RMSE_pos [B]."""
    return np.sqrt(np.mean(np.sum((x[..., :2] - x_true[..., :2]) ** 2, axis=-1), axis=1))


def _tail_rmse(x: np.ndarray, x_true: np.ndarray, n: int = 50) -> np.ndarray:
    return _rmse_pos(x[:, -n:], x_true[:, -n:])


@pytest.fixture(scope="module")
def clean() -> TrajBatch:
    return trajsim(M, NoiseSpec("F9", {}), 200, 32, np.random.default_rng(3))


@pytest.fixture(scope="module")
def p_kl() -> TrajBatch:
    return _evalbatch("P_KL", 100, 200)


@pytest.fixture(scope="module")
def p_kl_results(p_kl: TrajBatch) -> dict:
    with np.errstate(all="ignore"):
        return {name: fn(M, p_kl.z, p_kl.x0_hat) for name, fn in BASELINES.items()}


def test_batch_utchol_matches_noise_utchol():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((16, 4, 4))
    P = A @ np.swapaxes(A, -1, -2) + 0.1 * np.eye(4)
    C = utchol_b(P)
    for i in range(16):
        np.testing.assert_array_equal(C[i], utchol(P[i]))
    np.testing.assert_allclose(C @ np.swapaxes(C, -1, -2), P, rtol=1e-12, atol=1e-12)
    assert np.allclose(np.tril(C, -1), 0.0)


DEGENERATE = {
    "Huber γ→∞": lambda z, x0: hkf_run(M, z, x0, gama=np.inf),
    "SSMKF sqrt ν→∞": lambda z, x0: ssmkf_1_run(M, z, x0, v=BIG, flag=3),
    "SSMKF log ν→∞": lambda z, x0: ssmkf_1_run(M, z, x0, v=BIG, flag=2),
    "SSMKF exp σ→∞": lambda z, x0: ssmkf_1_run(M, z, x0, sigma=np.inf, flag=1),
    "SSMKF-S ν→∞": lambda z, x0: new_ssmkf_1_run(M, z, x0, v=BIG),
    "AORKF ν,τ→∞": lambda z, x0: aorkf_run(M, z, x0, v=BIG, tao_P=TAO, tao_R=TAO),
    # match_1 in new_stkf includes (v-2)*v1, which overflows at v=1e300; v=1e12 already keeps Student-t correction < 1e-11
    "new_stkf ν→∞ τ=λ=0": lambda z, x0: new_stkf_run(M, z, x0, v=1e12, tau=0.0, lambda_=0.0),
    "RSTKF ν,τ→∞": lambda z, x0: apivbkf_1_run(M, z, x0, v1=BIG, v2=BIG, tao=TAO),
    "RSTKF@YH07 ν,τ→∞": lambda z, x0: apivbkf_run(M, z, x0, v1=BIG, v2=BIG, tao=TAO),
    "RSTKF_fixed ν→∞": lambda z, x0: rstkf_fixed_run(M, z, x0, v1=BIG, v2=BIG),
    "VBAKF-PR τ→∞ ρ=1": lambda z, x0: vbakf_pr_run(M, z, x0, tao_P=TAO, tao_R=TAO, rou=1.0),
    "SWVAKF y0,u0→∞ ρ=1": lambda z, x0: swvakf_run(M, z, x0, y0=TAO, u0=TAO, rou=1.0),
    "STKF@YH12 a,c,τ→∞": lambda z, x0: stkf_yh12_run(
        M, z, x0, tao_P=TAO, tao_R=TAO, a=1e12, b=1.0, c=1e12, d=1.0
    ),
    "mixture_STKF M=1 v,π,u0→∞ ρ=1": lambda z, x0: mixture_stkf_run(
        M, z, x0, v1=BIG, v2=BIG, pik=TAO, u0=TAO, rou=1.0, q_scales=(1.0,)
    ),
    "IVBKF U=0 ν,t→∞": lambda z, x0: ivbkf_run(M, z, x0, v=BIG, Ukk=np.zeros((2, 2)), tkk=TAO),
    "SWRKF ω,ν,τ→∞": lambda z, x0: swrkf_run(M, z, x0, omega=BIG, nu=BIG, tao_Q=TAO, tao_R=TAO),
    "SSMKF-multi ν→∞": lambda z, x0: ssmkf_2_run(M, z, x0, v=BIG),
    "NUV-OIKF I=1": lambda z, x0: nuv_am_run(M, z, x0, I=1),
    "MCKF σ→∞": lambda z, x0: mckf_run(M, z, x0, sigma=np.inf),
    "sl_ghsst w,v,τ→∞": lambda z, x0: sl_ghsst_run(
        M, z, x0, w=1e12, v=1e12, tao1=TAO, tao2=TAO, beta2=0.0, sigma2=0.0
    ),
    "sl_ghvg w,v,τ→∞": lambda z, x0: sl_ghvg_run(
        M, z, x0, w=1e12, v=1e12, tao1=TAO, tao2=TAO, beta2=0.0, sigma2=0.0
    ),
    "st_ghsst w,v,τ→∞": lambda z, x0: st_ghsst_run(
        M, z, x0, w=1e12, v=1e12, tao1=TAO, tao2=TAO, beta2=0.0, sigma2=0.0
    ),
    "st_ghvg w,v,τ→∞": lambda z, x0: st_ghvg_run(
        M, z, x0, w=1e12, v=1e12, tao1=TAO, tao2=TAO, beta2=0.0, sigma2=0.0
    ),
    "vg_ghsst w,v,τ→∞": lambda z, x0: vg_ghsst_run(
        M, z, x0, w=1e12, v=1e12, tao1=TAO, tao2=TAO, beta2=0.0, sigma2=0.0
    ),
    "vg_ghvg w,v,τ→∞": lambda z, x0: vg_ghvg_run(
        M, z, x0, w=1e12, v=1e12, tao1=TAO, tao2=TAO, beta2=0.0, sigma2=0.0
    ),
}


@pytest.mark.parametrize("case", list(DEGENERATE))
def test_degenerates_to_kf(clean: TrajBatch, case: str):
    ref = kf_run(M, clean.z, clean.x0_hat)
    res = DEGENERATE[case](clean.z, clean.x0_hat)
    np.testing.assert_allclose(res.x, ref.x, rtol=1e-10, atol=1e-10)
    scale = np.abs(ref.P).max(axis=(-1, -2), keepdims=True)
    np.testing.assert_allclose(res.P / scale, ref.P / scale, rtol=1e-10, atol=1e-10)


def test_ssm_weights_identity_when_degenerate(clean: TrajBatch):
    res = ssmkf_1_run(M, clean.z, clean.x0_hat, v=BIG)
    assert np.all(res.diag["lamda1"] == 1.0) and np.all(res.diag["lamda2"] == 1.0)
    res = hkf_run(M, clean.z, clean.x0_hat, gama=np.inf)
    assert np.all(res.diag["Pu_x"] == 1.0) and np.all(res.diag["Pu_z"] == 1.0)


def test_oracle_equals_kf_on_clean(clean: TrajBatch):
    n = clean.noise
    ora = kf_oracle_run(M, clean.z, clean.x0_hat, n.q_scale, n.r_scale, n.bias_true, n.r_corr)
    ref = kf_run(M, clean.z, clean.x0_hat)
    np.testing.assert_array_equal(ora.x, ref.x)
    np.testing.assert_array_equal(ora.P, ref.P)


def test_oracle_removes_bias_on_p_bias():
    tb = _evalbatch("P_BIAS", 1000, 100)
    n = tb.noise
    ora = kf_oracle_run(M, tb.z, tb.x0_hat, n.q_scale, n.r_scale, n.bias_true, n.r_corr)
    nom = kf_run(M, tb.z, tb.x0_hat)
    r_ora = np.median(_rmse_pos(ora.x, tb.x_true))
    r_nom = np.median(_rmse_pos(nom.x, tb.x_true))
    assert r_ora < 0.5 * r_nom, (r_ora, r_nom)


ROBUST_BETTER_ON_P_KL = (
    "Huber-KF",
    "SSMKF",
    "SSMKF-S",
    "AORKF",
    "new_stkf",
    "SWRKF",
    "SSMKF-multi",
)


@pytest.mark.parametrize("name", ROBUST_BETTER_ON_P_KL)
def test_p_kl_better_than_nominal_kf(p_kl: TrajBatch, p_kl_results: dict, name: str):
    r = np.median(_rmse_pos(p_kl_results[name].x, p_kl.x_true))
    r_kf = np.median(_rmse_pos(p_kl_results["KF-nominal"].x, p_kl.x_true))
    assert r < r_kf, (name, r, r_kf)


@pytest.mark.parametrize("name", list(BASELINES))
def test_p_kl_finite_tail(p_kl: TrajBatch, p_kl_results: dict, name: str):
    """Final 50-step RMSE_pos is finite (divergence rate is reported separately)."""
    assert np.isfinite(_tail_rmse(p_kl_results[name].x, p_kl.x_true)).all()


def test_p_kl_rstkf_matches_paper_direction(p_kl: TrajBatch, p_kl_results: dict):
    """In KL paper Table IV (strong contamination U=1000, i.e., P_KL), RSTKF ARMSE_pos (90.70 m) is worse than KFTNCM (58.74 m);
    upstream apivbkf_1.m (tau_P=4) run via original main.m in Octave also gives 88.7 vs 58.7. The port must reproduce this direction."""
    r = np.median(_rmse_pos(p_kl_results["RSTKF"].x, p_kl.x_true))
    r_kf = np.median(_rmse_pos(p_kl_results["KF-nominal"].x, p_kl.x_true))
    assert r > r_kf


def test_ivbkf_on_own_paper_config():
    """IVBKF does not handle process outliers; on P_KL (5% x 1000 process), random-walk bias absorbs position error and diverges,
    matching upstream behavior (verified by EVAL_P_KL reference comparison). On its own paper config P_BIAS it must beat KF-nominal with finite tail."""
    tb = _evalbatch("P_BIAS", 1000, 100)
    res = ivbkf_run(M, tb.z, tb.x0_hat)
    nom = kf_run(M, tb.z, tb.x0_hat)
    assert np.median(_rmse_pos(res.x, tb.x_true)) < np.median(_rmse_pos(nom.x, tb.x_true))
    assert np.isfinite(_tail_rmse(res.x, tb.x_true)).all()
    # Note: the CV model observes only position, so constant bias is indistinguishable from position
    # (the paper uses a stable scalar F=0.5 model where it is observable); thus we only require finiteness, not convergence to 10/30 m.
    assert np.isfinite(res.diag["bias"]).all()


# new_stkf.m does not symmetrize its P update, so upstream relative asymmetry accumulates
# (reaching 1.07e-6 on EVAL_P_KL and 5.3e-10 on P_KL in MATLAB/Octave ref), contributing to its numerical defect; other baselines stay within 1e-8.
ASYM_TOL = {"new_stkf": 1e-5, "ASTF": 1e-5}


@pytest.mark.parametrize("name", list(BASELINES))
def test_covariance_symmetric_positive_definite(p_kl: TrajBatch, p_kl_results: dict, name: str):
    P = p_kl_results[name].P[:32]
    scale = np.abs(P).max(axis=(-1, -2), keepdims=True)
    asym = np.abs(P - np.swapaxes(P, -1, -2)) / scale
    assert asym.max() < ASYM_TOL.get(name, 1e-8), asym.max()
    eig = np.linalg.eigvalsh((P + np.swapaxes(P, -1, -2)) / 2)
    assert (eig > 0).all(), eig.min()


def test_registry_aliases_and_ivbkf_ukk_diag(clean: TrajBatch):
    """ASTF/MORKF aliases point to their canonical runners; IVBKF Ukk_diag matches Ukk=u*I."""
    assert BASELINES["ASTF"] is new_stkf_run
    assert BASELINES["MORKF"] is ssmkf_2_run
    assert BASELINES["RSTKF"] is apivbkf_1_run
    assert BASELINES["RSTKF@YH07"] is apivbkf_run
    assert BASELINES["RSTKF_adaptive"] is apivbkf_run
    assert BASELINES["RSTKF_fixed"] is rstkf_fixed_run
    assert BASELINES["STKF"] is stkf_yh12_run
    assert BASELINES["VBAKF-PR"] is vbakf_pr_run
    assert BASELINES["SWVAKF"] is swvakf_run
    assert BASELINES["NUV-OIKF"] is nuv_am_run
    assert BASELINES["NUV-OIKF-EM"] is nuv_em_run
    assert BASELINES["MCKF"] is mckf_run
    assert BASELINES["sl_ghsst"] is sl_ghsst_run
    assert BASELINES["sl_ghvg"] is sl_ghvg_run
    assert BASELINES["st_ghsst"] is st_ghsst_run
    assert BASELINES["st_ghvg"] is st_ghvg_run
    assert BASELINES["vg_ghsst"] is vg_ghsst_run
    assert BASELINES["vg_ghvg"] is vg_ghvg_run

    z, x0 = clean.z[:4, :20], clean.x0_hat[:4]
    a = ivbkf_run(M, z, x0, Ukk_diag=42.5)
    b = ivbkf_run(M, z, x0, Ukk=42.5 * np.eye(2))
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a.P, b.P)
    with pytest.raises(ValueError, match="Ukk_diag"):
        ivbkf_run(M, z, x0, Ukk=np.eye(2), Ukk_diag=1.0)


def test_modelbased_validation_failure_and_meas_outliers():
    """Model-based filters reject invalid params, propagate MCKF failures, and beat KF on measurement outliers."""
    rng = np.random.default_rng(11)
    tb = trajsim(M, NoiseSpec("F1", {"p": 0.1, "kappa": 500.0}), T=80, B=16, rng=rng)

    kf_r = np.median(_rmse_pos(kf_run(M, tb.z, tb.x0_hat).x, tb.x_true))
    for fn, kw in (
        (nuv_am_run, {"I": 9}),
        (nuv_em_run, {"I": 9}),
        (mckf_run, {"sigma": 20.0}),
    ):
        res = fn(M, tb.z, tb.x0_hat, **kw)
        assert np.isfinite(res.x).all() and np.isfinite(res.P).all()
        assert np.median(_rmse_pos(res.x, tb.x_true)) < kf_r

    # MCKF cap failure marks the trajectory NaN from the failing step onward without affecting healthy siblings
    z_small, x0_small = tb.z[:2, :10], tb.x0_hat[:2]
    res_cap = mckf_run(M, z_small, x0_small, sigma=2.0, tol=0.0, cap=1)
    assert res_cap.diag["failed"][:, 0].all()
    assert np.isnan(res_cap.x).all() and np.isnan(res_cap.P).all()

    # Parameter validation
    for bad_I in (0, -2, 1.5, True, np.inf):
        with pytest.raises(ValueError, match="I"):
            nuv_am_run(M, z_small, x0_small, I=bad_I)
        with pytest.raises(ValueError, match="I"):
            nuv_em_run(M, z_small, x0_small, I=bad_I)
    for bad_s in (0.0, -1.0, np.nan, True):
        with pytest.raises(ValueError, match="sigma"):
            mckf_run(M, z_small, x0_small, sigma=bad_s)
    with pytest.raises(ValueError, match="cap"):
        mckf_run(M, z_small, x0_small, cap=0)


def test_rstkf_and_vbakf_pr_validation_and_behavior(clean: TrajBatch):
    """Validate parameters, weight-first vs state-first distinction, and robustness/adaptation trends."""
    z_small, x0_small = clean.z[:2, :10], clean.x0_hat[:2]

    # Parameter validation
    for bad_n in (0, -1, 1.5, True, np.inf):
        with pytest.raises(ValueError, match="N"):
            apivbkf_run(M, z_small, x0_small, N=bad_n)
        with pytest.raises(ValueError, match="N"):
            rstkf_fixed_run(M, z_small, x0_small, N=bad_n)
        with pytest.raises(ValueError, match="N"):
            vbakf_pr_run(M, z_small, x0_small, N=bad_n)
    for bad_pos in (0.0, -3.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="v1"):
            apivbkf_run(M, z_small, x0_small, v1=bad_pos)
        with pytest.raises(ValueError, match="tao"):
            apivbkf_run(M, z_small, x0_small, tao=bad_pos)
        with pytest.raises(ValueError, match="v2"):
            rstkf_fixed_run(M, z_small, x0_small, v2=bad_pos)
        with pytest.raises(ValueError, match="tao_P"):
            vbakf_pr_run(M, z_small, x0_small, tao_P=bad_pos)
        with pytest.raises(ValueError, match="tao_R"):
            vbakf_pr_run(M, z_small, x0_small, tao_R=bad_pos)
    for bad_rou in (0.0, -0.1, 1.1, np.nan, True):
        with pytest.raises(ValueError, match="rou"):
            vbakf_pr_run(M, z_small, x0_small, rou=bad_rou)

    # Weight-first apivbkf_run differs from state-first apivbkf_1_run even at identical hyperparameters
    rng = np.random.default_rng(19)
    tb_out = trajsim(M, NoiseSpec("F1", {"p": 0.1, "kappa": 500.0}), T=80, B=16, rng=rng)
    res_wf = apivbkf_run(M, tb_out.z, tb_out.x0_hat, N=3, v1=5.0, v2=5.0, tao=5.0)
    res_sf = apivbkf_1_run(M, tb_out.z, tb_out.x0_hat, N=3, v1=5.0, v2=5.0, tao=5.0)
    assert np.max(np.abs(res_wf.x - res_sf.x)) > 1e-2

    # Heavy measurement outliers: both RSTKF variants beat nominal KF
    kf_out = np.median(_rmse_pos(kf_run(M, tb_out.z, tb_out.x0_hat).x, tb_out.x_true))
    for fn in (apivbkf_run, rstkf_fixed_run):
        res = fn(M, tb_out.z, tb_out.x0_hat)
        assert np.isfinite(res.x).all() and np.isfinite(res.P).all()
        assert np.median(_rmse_pos(res.x, tb_out.x_true)) < kf_out

    # Inflated stationary measurement noise: VBAKF-PR adapts R_hat upward and beats nominal KF
    tb_inf = trajsim(M, NoiseSpec("F1", {"p": 1.0, "kappa": 100.0}), T=120, B=16, rng=rng)
    res_va = vbakf_pr_run(M, tb_inf.z, tb_inf.x0_hat)
    kf_inf = np.median(_rmse_pos(kf_run(M, tb_inf.z, tb_inf.x0_hat).x, tb_inf.x_true))
    assert np.median(_rmse_pos(res_va.x, tb_inf.x_true)) < kf_inf
    mean_r_diag = np.mean(np.diagonal(res_va.diag["R_hat"][:, -20:], axis1=-2, axis2=-1))
    assert mean_r_diag > 10.0 * float(np.mean(np.diag(M.R0)))


def test_gsm_validation_and_behavior(clean: TrajBatch):
    """Validate GSM parameter bounds, unified vs thin entry parity, vector skew inputs, and outlier robustness."""
    z_small, x0_small = clean.z[:2, :10], clean.x0_hat[:2]

    # Unified dispatcher matches thin entrypoints bitwise
    for proc, meas, fn in (
        ("sl", "ghsst", sl_ghsst_run),
        ("sl", "ghvg", sl_ghvg_run),
        ("st", "ghsst", st_ghsst_run),
        ("st", "ghvg", st_ghvg_run),
        ("vg", "ghsst", vg_ghsst_run),
        ("vg", "ghvg", vg_ghvg_run),
    ):
        a = gsm_run(M, z_small, x0_small, process=proc, meas=meas)
        b = fn(M, z_small, x0_small)
        np.testing.assert_array_equal(a.x, b.x)
        np.testing.assert_array_equal(a.P, b.P)
        assert set(a.diag) == {"kasai", "lamda", "beta2"}
        assert a.diag["kasai"].shape == (2, 10)
        assert a.diag["lamda"].shape == (2, 10)
        assert a.diag["beta2"].shape == (2, 10, 2)

    # Scalar vs 1-D vs 2-D beta1/beta2 broadcasting equivalence
    r_sc = st_ghsst_run(M, z_small, x0_small, beta1=0.0, beta2=2.0, sigma1=0.05)
    r_1d = st_ghsst_run(
        M, z_small, x0_small, beta1=np.zeros(4), beta2=np.array([2.0, 2.0]), sigma1=0.05
    )
    r_2d = st_ghsst_run(
        M, z_small, x0_small, beta1=np.zeros((2, 4)), beta2=np.full((2, 2), 2.0), sigma1=0.05
    )
    np.testing.assert_array_equal(r_sc.x, r_1d.x)
    np.testing.assert_array_equal(r_sc.x, r_2d.x)
    np.testing.assert_array_equal(r_sc.P, r_1d.P)
    np.testing.assert_array_equal(r_sc.P, r_2d.P)

    # Parameter validation
    with pytest.raises(ValueError, match="process"):
        gsm_run(M, z_small, x0_small, process="bad", meas="ghsst")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="meas"):
        gsm_run(M, z_small, x0_small, process="sl", meas="bad")  # type: ignore[arg-type]
    for bad_n in (0, -1, 1.5, True, np.inf):
        with pytest.raises(ValueError, match="N"):
            sl_ghsst_run(M, z_small, x0_small, N=bad_n)
    for bad_pos in (0.0, -2.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="w"):
            vg_ghvg_run(M, z_small, x0_small, w=bad_pos)
        with pytest.raises(ValueError, match="v"):
            st_ghvg_run(M, z_small, x0_small, v=bad_pos)
        with pytest.raises(ValueError, match="tao1"):
            sl_ghvg_run(M, z_small, x0_small, tao1=bad_pos)
        with pytest.raises(ValueError, match="tao2"):
            vg_ghsst_run(M, z_small, x0_small, tao2=bad_pos)
    for bad_nn in (-0.1, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="sigma1"):
            sl_ghsst_run(M, z_small, x0_small, sigma1=bad_nn)
        with pytest.raises(ValueError, match="sigma2"):
            sl_ghsst_run(M, z_small, x0_small, sigma2=bad_nn)
    with pytest.raises(ValueError, match="beta2"):
        sl_ghsst_run(M, z_small, x0_small, beta2=np.zeros(3))
    with pytest.raises(ValueError, match="beta1"):
        sl_ghsst_run(M, z_small, x0_small, beta1=np.nan)

    # Heavy process outliers: all 6 GSM filters beat nominal KF
    rng = np.random.default_rng(23)
    tb_out = trajsim(M, NoiseSpec("F2", {"p": 0.1, "kappa": 500.0}), T=80, B=16, rng=rng)
    kf_out = np.median(_rmse_pos(kf_run(M, tb_out.z, tb_out.x0_hat).x, tb_out.x_true))
    for fn in (
        sl_ghsst_run,
        sl_ghvg_run,
        st_ghsst_run,
        st_ghvg_run,
        vg_ghsst_run,
        vg_ghvg_run,
    ):
        res = fn(M, tb_out.z, tb_out.x0_hat)
        assert np.isfinite(res.x).all() and np.isfinite(res.P).all()
        assert np.median(_rmse_pos(res.x, tb_out.x_true)) < kf_out


def test_swvakf_and_stkf_yh12_validation_and_behavior(clean: TrajBatch):
    """Validate parameters, SWVAKF window boundaries (T=1, T<=L+1, T>L+1), and robustness/adaptation trends."""
    z_small, x0_small = clean.z[:2, :10], clean.x0_hat[:2]

    # Parameter validation for SWVAKF
    for bad_l in (0, -2, 1.5, True, np.inf):
        with pytest.raises(ValueError, match="L"):
            swvakf_run(M, z_small, x0_small, L=bad_l)
    for bad_rou in (0.0, -0.1, 1.1, np.nan, True):
        with pytest.raises(ValueError, match="rou"):
            swvakf_run(M, z_small, x0_small, rou=bad_rou)
    for bad_dof in (-1.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="y0"):
            swvakf_run(M, z_small, x0_small, y0=bad_dof)
        with pytest.raises(ValueError, match="u0"):
            swvakf_run(M, z_small, x0_small, u0=bad_dof)
    with pytest.raises(ValueError, match="t"):
        swvakf(
            x0_small,
            np.broadcast_to(M.P0, (2, 4, 4)).copy(),
            np.zeros((2, 0, 4)),
            np.zeros((2, 0, 4, 4)),
            np.zeros(2),
            np.zeros((2, 4, 4)),
            np.zeros(2),
            np.zeros((2, 2, 2)),
            M.F,
            M.H,
            z_small[:, :1],
            np.broadcast_to(M.Q0, (2, 4, 4)).copy(),
            np.broadcast_to(M.R0, (2, 2, 2)).copy(),
            t=0,
        )

    # Parameter validation for STKF@YH12
    for bad_n in (0, -1, 1.5, True, np.inf):
        with pytest.raises(ValueError, match="N"):
            stkf_yh12_run(M, z_small, x0_small, N=bad_n)
    for pname in ("tao_P", "tao_R", "a", "b", "c", "d"):
        for bad_pos in (0.0, -2.0, np.nan, np.inf, True):
            with pytest.raises(ValueError, match=pname):
                stkf_yh12_run(M, z_small, x0_small, **{pname: bad_pos})

    # SWVAKF horizon boundary tests: T=1 matches nominal KF bitwise; T<=L+1 and T>L+1 and L=1 stay finite
    kf_1 = kf_run(M, clean.z[:4, :1], clean.x0_hat[:4])
    sw_1 = swvakf_run(M, clean.z[:4, :1], clean.x0_hat[:4], L=5)
    np.testing.assert_array_equal(sw_1.x, kf_1.x)
    np.testing.assert_array_equal(sw_1.P, kf_1.P)
    np.testing.assert_array_equal(sw_1.diag["Q"][:, 0], np.broadcast_to(M.Q0, (4, 4, 4)))
    np.testing.assert_array_equal(sw_1.diag["R"][:, 0], np.broadcast_to(M.R0, (4, 2, 2)))
    np.testing.assert_array_equal(sw_1.diag["y"], np.zeros((4, 1)))
    np.testing.assert_array_equal(sw_1.diag["u"], np.zeros((4, 1)))

    for L_val, T_val in ((5, 4), (5, 6), (5, 12), (1, 8)):
        res = swvakf_run(M, clean.z[:4, :T_val], clean.x0_hat[:4], L=L_val)
        assert res.x.shape == (4, T_val, 4)
        assert np.isfinite(res.x).all() and np.isfinite(res.P).all()
        assert np.isfinite(res.diag["Q"]).all() and np.isfinite(res.diag["R"]).all()
        # Verify y and u accumulation matches M = min(t - 1, L)
        rou = 1.0 - np.exp(-4.0)
        y_exp = 0.0
        u_exp = 0.0
        for k in range(T_val):
            t = k + 1
            if t >= 2:
                m_win = (t - 1) if t <= L_val + 1 else L_val
                y_exp = rou * y_exp + m_win
                u_exp = rou * u_exp + m_win + 1
            np.testing.assert_allclose(res.diag["y"][:, k], y_exp, rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(res.diag["u"][:, k], u_exp, rtol=1e-14, atol=1e-14)

    # Smoothly time-varying inflated measurement noise (F7): SWVAKF adapts R upward and beats nominal KF
    rng = np.random.default_rng(29)
    tb_tv = trajsim(
        M, NoiseSpec("F7", {"cq0": 0.2, "cq1": 0.1, "cr0": 10.0, "cr1": 3.0}), T=120, B=16, rng=rng
    )
    res_sw = swvakf_run(M, tb_tv.z, tb_tv.x0_hat)
    kf_tv = np.median(_rmse_pos(kf_run(M, tb_tv.z, tb_tv.x0_hat).x, tb_tv.x_true))
    assert np.median(_rmse_pos(res_sw.x, tb_tv.x_true)) < kf_tv
    mean_r_diag = np.mean(np.diagonal(res_sw.diag["R"][:, -20:], axis1=-2, axis2=-1))
    assert mean_r_diag > 5.0 * float(np.mean(np.diag(M.R0)))

    # Heavy measurement outliers: STKF@YH12 beats nominal KF and keeps dof/weights finite and positive
    tb_out = trajsim(M, NoiseSpec("F1", {"p": 0.1, "kappa": 500.0}), T=80, B=16, rng=rng)
    res_st = stkf_yh12_run(M, tb_out.z, tb_out.x0_hat)
    kf_out = np.median(_rmse_pos(kf_run(M, tb_out.z, tb_out.x0_hat).x, tb_out.x_true))
    assert np.isfinite(res_st.x).all() and np.isfinite(res_st.P).all()
    assert np.median(_rmse_pos(res_st.x, tb_out.x_true)) < kf_out
    for dkey in ("kasai", "lamda", "w", "v"):
        assert np.isfinite(res_st.diag[dkey]).all() and (res_st.diag[dkey] > 0.0).all()


def test_mixture_stkf_contracts_and_trends(clean: TrajBatch):
    """Registry, parameter validation, Q-stack equivalence, simplex invariants, and stress trends."""
    assert BASELINES["mixture_STKF"] is mixture_stkf_run

    z_small = clean.z[:2, :5]
    x0_small = clean.x0_hat[:2]

    # Parameter validation
    for bad_n in (0, -1, 1.5, True, np.inf):
        with pytest.raises(ValueError, match="N"):
            mixture_stkf_run(M, z_small, x0_small, N=bad_n)
    for pname in ("v1", "v2", "pik", "u0", "alpha0"):
        for bad_pos in (0.0, -2.0, np.nan, np.inf, True):
            with pytest.raises(ValueError, match=pname):
                mixture_stkf_run(M, z_small, x0_small, **{pname: bad_pos})
    for bad_rou in (0.0, -0.5, 1.01, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="rou"):
            mixture_stkf_run(M, z_small, x0_small, rou=bad_rou)
    for bad_scales in ((), (1.0, 0.0), (1.0, -5.0), (1.0, np.inf)):
        with pytest.raises(ValueError, match="q_scales"):
            mixture_stkf_run(M, z_small, x0_small, q_scales=bad_scales)
    with pytest.raises(ValueError, match="Q"):
        mixture_stkf_run(M, z_small, x0_small, Q=np.zeros((2, 3, 3)))

    # Explicit 3D Q stack matches q_scales bitwise
    scales = (1.0, 4.0, 16.0)
    res_sc = mixture_stkf_run(M, z_small, x0_small, q_scales=scales)
    res_q3 = mixture_stkf_run(M, z_small, x0_small, Q=np.stack([s * M.Q0 for s in scales], axis=0))
    np.testing.assert_array_equal(res_sc.x, res_q3.x)
    np.testing.assert_array_equal(res_sc.P, res_q3.P)
    np.testing.assert_array_equal(res_sc.diag["weights"], res_q3.diag["weights"])

    # Simplex and positive-parameter invariants with batched P0
    P0_batch = np.stack([M.P0, 2.0 * M.P0], axis=0)
    res_b = mixture_stkf_run(M, z_small, x0_small, P0=P0_batch)
    assert res_b.diag["weights"].shape == (2, 5, 12)
    assert np.isfinite(res_b.diag["weights"]).all() and (res_b.diag["weights"] >= 0.0).all()
    np.testing.assert_allclose(res_b.diag["weights"].sum(axis=-1), 1.0, rtol=1e-13, atol=1e-13)
    assert (res_b.diag["alpha"] > 0.0).all() and (res_b.diag["u"] > 0.0).all()

    # Large pik + extreme measurement spike remains finite and valid on simplex
    z_spike = clean.z[:4, :40].copy()
    z_spike[:, 15] += 1e4
    res_hi = mixture_stkf_run(M, z_spike, clean.x0_hat[:4], pik=100.0)
    assert np.isfinite(res_hi.x).all() and np.isfinite(res_hi.P).all()
    np.testing.assert_allclose(res_hi.diag["weights"].sum(axis=-1), 1.0, rtol=1e-13, atol=1e-13)

    # Heavy measurement outliers: mixture_STKF beats nominal KF
    rng = np.random.default_rng(31)
    tb_out = trajsim(M, NoiseSpec("F1", {"p": 0.1, "kappa": 500.0}), T=80, B=16, rng=rng)
    res_mix = mixture_stkf_run(M, tb_out.z, tb_out.x0_hat)
    kf_out = np.median(_rmse_pos(kf_run(M, tb_out.z, tb_out.x0_hat).x, tb_out.x_true))
    assert np.isfinite(res_mix.x).all() and np.isfinite(res_mix.P).all()
    assert np.median(_rmse_pos(res_mix.x, tb_out.x_true)) < kf_out
