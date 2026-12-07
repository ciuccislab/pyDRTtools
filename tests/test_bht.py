"""Bayesian Hilbert transform: distances, hyperparameters, runner and public API."""

import logging
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import EXAMPLE, ROOT, zarc_entry, zarc_impedance
from scipy import integrate
from scipy.stats import multivariate_normal, norm

from pyDRTtools import BHT, api, bht_run, rbf_kernels, run_warnings, spectrum
from pyDRTtools.exceptions import CancelledByCallback, EISInputError, OptionError
from pyDRTtools.io import export_metadata

LOG2 = np.log(2.0)
# The stratified Monte Carlo JSD stays within 6e-5 of quadrature for every width ratio tested.
ABS_TOL = 1e-4
# Required agreement on overlapping Gaussians.
OVERLAP_TOL = 5e-4


def _jsd(mu_P, var_P, mu_Q, var_Q):
    mu_P, mu_Q = np.atleast_1d(np.asarray(mu_P, float)), np.atleast_1d(np.asarray(mu_Q, float))
    return BHT.compute_JSD(mu_P, np.diag(np.atleast_1d(var_P)), mu_Q, np.diag(np.atleast_1d(var_Q)))


def _zarc_entry(n=12):
    return zarc_entry(np.logspace(-1.0, 3.0, n), elements=((50.0, 1e-2, 0.8),))


def _example_entry(every=8):
    df = pd.read_csv(EXAMPLE).iloc[::every]
    return api.EIS_object(df["Freq"].to_numpy(), df["Real"].to_numpy(), df["Imag"].to_numpy())


def _scores_equal(first, second):
    assert list(first) == list(second)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name], err_msg=name)


def _fail_first(monkeypatch, failures=1):
    """Fail the first ``failures`` estimations, then delegate; return the branch of every call."""
    real, seen = BHT.HT_single_est, []

    def estimate(*args, **kwargs):
        seen.append(args[6]["branch"])
        if len(seen) <= failures:
            raise RuntimeError("planned failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(BHT, "HT_single_est", estimate)
    return seen


# The warning of a run whose real-part fit failed.
FAILED = "BHT HT estimation failed; real: RuntimeError: planned failure"


# --------------------------------------------------------------------------- Jensen-Shannon distance


def _scalar_quadpack_reference(mu_P, sigma_P, mu_Q, sigma_Q):
    """Divergence integrand over x with breakpoints around both centres."""

    def integrand(x):
        log_p, log_q = norm.logpdf(x, mu_P, sigma_P), norm.logpdf(x, mu_Q, sigma_Q)
        log_m = np.logaddexp(log_p, log_q) - LOG2
        return 0.5 * (np.exp(log_p) * (log_p - log_m) + np.exp(log_q) * (log_q - log_m))

    radii = (-9.0, -3.0, -1.0, 0.0, 1.0, 3.0, 9.0)
    points = sorted({mu_P + k * sigma_P for k in radii} | {mu_Q + k * sigma_Q for k in radii})
    return sum(
        integrate.quad(integrand, a, b, epsabs=1e-14, epsrel=1e-12, limit=200)[0]
        for a, b in zip(points[:-1], points[1:])
    )


# narrow-in-wide, equal-width and shifted pairs against N(0, 1)
MU_P, SIGMA_P = np.array([[o, r] for r in (0.02, 0.1, 1.0) for o in (0.0, 1.0, 8.0, 25.0)]).T
MU_Q, SIGMA_Q = np.zeros(MU_P.size), np.ones(MU_P.size)
JSD_REF = np.array([_scalar_quadpack_reference(*args) for args in zip(MU_P, SIGMA_P, MU_Q, SIGMA_Q)])


def test_jsd_matches_quadpack_componentwise_and_vectorized():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vectorized = _jsd(MU_P, SIGMA_P**2, MU_Q, SIGMA_Q**2)
        single = [_jsd(*args)[0] for args in zip(MU_P, SIGMA_P**2, MU_Q, SIGMA_Q**2)]
    np.testing.assert_allclose(vectorized, JSD_REF, rtol=0.0, atol=ABS_TOL)
    np.testing.assert_array_equal(vectorized, single)
    # A narrow Gaussian centred in a wide one; a 150-node Gauss-Hermite rule gave 0.6688.
    assert _jsd(0.0, 0.02**2, 0.0, 1.0)[0] == pytest.approx(0.6056189788514331, abs=ABS_TOL)


def test_jsd_matches_quadrature_on_overlapping_gaussians():
    rng = np.random.default_rng(11)
    mu_P = rng.uniform(-3.0, 3.0, 60)
    sigma_P = np.exp(rng.uniform(np.log(1 / 3), np.log(3.0), 60))
    expected = np.array([_scalar_quadpack_reference(m, s, 0.0, 1.0) for m, s in zip(mu_P, sigma_P)])
    np.testing.assert_allclose(_jsd(mu_P, sigma_P**2, np.zeros(60), np.ones(60)), expected, rtol=0.0, atol=OVERLAP_TOL)
    # Identical Gaussians: the log density ratio is exactly zero at every draw.
    assert _jsd(0.3, 2.0, 0.3, 2.0)[0] == 0.0


def test_jsd_is_finite_and_bounded_across_extreme_variance_ratios():
    ratios = np.logspace(-100.0, 100.0, 201)
    for offset in (0.0, 1.0, 1e3):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = _jsd(np.full(ratios.size, offset), ratios, np.zeros(ratios.size), np.ones(ratios.size))
        assert not np.isnan(out).any() and np.all(np.isfinite(out))
        assert np.all((out >= 0.0) & (out <= LOG2))
    assert out[0] == pytest.approx(LOG2, abs=1e-12) and out[-1] == pytest.approx(LOG2, abs=1e-12)


@pytest.mark.parametrize("case", [0, 5, 11])
def test_jsd_reciprocal_width_ratio_and_argument_order_agree(case):
    offset, ratio, expected = MU_P[case], SIGMA_P[case], JSD_REF[case]
    narrow_first = _jsd(offset, ratio**2, 0.0, 1.0)[0]
    assert narrow_first == pytest.approx(expected, abs=ABS_TOL)
    assert _jsd(0.0, 1.0, offset, ratio**2)[0] == narrow_first
    assert _jsd(0.0, 1.0, offset / ratio, (1.0 / ratio) ** 2)[0] == pytest.approx(expected, abs=ABS_TOL)


def test_jsd_matches_scalar_quadpack_on_mixed_regimes():
    for mu_P, sigma_P, mu_Q, sigma_Q in [(0.0, 1.0, 0.5, 1.5), (0.3, 0.8, -0.2, 0.6), (-1.2, 0.01, 2.0, 100.0)]:
        expected = _scalar_quadpack_reference(mu_P, sigma_P, mu_Q, sigma_Q)
        assert _jsd(mu_P, sigma_P**2, mu_Q, sigma_Q**2)[0] == pytest.approx(expected, abs=ABS_TOL)


@pytest.mark.parametrize("scale", [3.7e-5, 1e150, 1e-140])
@pytest.mark.parametrize("shift_in_wide_widths", [0.0, -20.0])
def test_jsd_is_invariant_to_common_rescaling_and_translation(scale, shift_in_wide_widths):
    shift = shift_in_wide_widths * scale
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = _jsd(scale * MU_P + shift, (scale * SIGMA_P) ** 2, scale * MU_Q + shift, (scale * SIGMA_Q) ** 2)
    np.testing.assert_allclose(out, JSD_REF, rtol=0.0, atol=ABS_TOL)


def test_jsd_exact_limits():
    mu = np.array([0.0, 1.0, -2.0, 1e-300, 1e300])
    var = np.array([1.0, 2.0, 0.5, 1e-300, 1e300])
    np.testing.assert_array_equal(_jsd(mu, var, mu.copy(), var.copy()), np.zeros(mu.size))
    # point masses: identical -> 0, any other pairing -> log 2; regular neighbours unaffected
    out = _jsd([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.25], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0])
    np.testing.assert_array_equal(out[:3], [0.0, LOG2, LOG2])
    assert out[3] == pytest.approx(0.09273338166641254, abs=ABS_TOL)
    assert _jsd(0.0, 1.0, 60.0, 1.0)[0] == pytest.approx(LOG2, abs=1e-12)
    largest, subnormal = np.finfo(float).max, np.nextafter(0.0, 1.0)
    for args, limit in [
        ((0.0, subnormal, 0.0, largest), LOG2),
        ((largest, 1.0, -largest, 1.0), LOG2),
        ((1e300, 0.25e298, 1e300, 1e298), 0.09273338166641254),
    ]:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            forward, reverse = _jsd(*args)[0], _jsd(args[2], args[3], args[0], args[1])[0]
        assert forward == reverse
        assert forward == pytest.approx(limit, abs=ABS_TOL)


def test_jsd_is_symmetric_bounded_and_deterministic():
    rng = np.random.default_rng(7)
    mu_P = rng.uniform(-1e3, 1e3, size=200)
    sigma_P = np.exp(rng.uniform(-50.0, 50.0, size=200))
    sigma_Q = sigma_P * np.exp(rng.uniform(-30.0, 30.0, size=200))
    mu_Q = mu_P + rng.uniform(-40.0, 40.0, size=200) * np.maximum(sigma_P, sigma_Q)
    forward = _jsd(mu_P, sigma_P**2, mu_Q, sigma_Q**2)
    np.testing.assert_array_equal(forward, _jsd(mu_Q, sigma_Q**2, mu_P, sigma_P**2))
    np.testing.assert_array_equal(forward, _jsd(mu_P, sigma_P**2, mu_Q, sigma_Q**2))
    assert np.all((forward >= 0.0) & (forward <= LOG2))


# --------------------------------------------------------------------------- Hellinger and residual scores


def test_shd_matches_numerical_bhattacharyya_integral_and_limits():
    cases = [(0.0, 1.0, 0.5, 1.5), (0.3, 0.8, -0.2, 0.6), (-1.2, 0.05, 2.0, 3.0), (4.0, 2.0, 4.0, 2.0)]
    mu_P, sigma_P, mu_Q, sigma_Q = (np.array(c) for c in zip(*cases))
    out = BHT.compute_SHD(mu_P, np.diag(sigma_P**2), mu_Q, np.diag(sigma_Q**2))
    for value, (m_P, s_P, m_Q, s_Q) in zip(out, cases):
        overlap = integrate.quad(
            lambda x: np.sqrt(norm.pdf(x, m_P, s_P) * norm.pdf(x, m_Q, s_Q)), -60, 60, points=[m_P, m_Q], limit=200
        )[0]
        assert value == pytest.approx(1.0 - overlap, abs=1e-10)
    assert out[3] == 0.0
    # point masses and representable extremes
    points = BHT.compute_SHD(np.array([0.0, 0.0, 0.0]), np.diag([0.0, 0.0, 1.0]), np.zeros(3), np.diag([0.0, 1.0, 0.0]))
    np.testing.assert_array_equal(points, [0.0, 1.0, 1.0])
    extreme = BHT.compute_SHD(
        np.array([0.0, 1e300]), np.diag([1e-300, 1e300]), np.array([0.0, -1e300]), np.diag([1e300, 1e300])
    )
    assert np.all(np.isfinite(extreme)) and np.all((extreme >= 0.0) & (extreme <= 1.0))


def test_res_score_counts_residuals_on_the_sigma_boundaries():
    np.testing.assert_allclose(BHT.compute_res_score(np.array([1.0, -2.0, 3.0]), np.ones(3)), [1 / 3, 2 / 3, 1.0])


def _branch(n_freqs, mu_drt, var_drt, mu_h, var_h, theta0=0.1):
    return {
        "mu_gamma": np.array([0.5, 1.0]),
        "Sigma_gamma": np.diag([0.01, 0.02]),
        "mu_Z_DRT": np.full(n_freqs, mu_drt),
        "Sigma_Z_DRT": np.eye(n_freqs) * var_drt,
        "mu_Z_H": np.full(n_freqs, mu_h),
        "Sigma_Z_H": np.eye(n_freqs) * var_h,
        "theta": np.array([theta0, 1.0, 1.0]),
    }


def test_eis_score_pairs_each_branch_with_the_other_branch_hilbert_transform():
    freq = np.array([1.0, 10.0, 100.0])
    Z = np.array([1.0 - 0.1j, 0.8 - 0.2j, 0.6 - 0.1j])
    real, imag = _branch(3, 0.3, 0.06, 0.4, 0.07), _branch(3, -0.2, 0.05, 0.35, 0.09, theta0=0.2)
    scores = BHT.EIS_score(freq, Z, real, imag)
    for suffix, (drt, hilbert) in {"re": (real, imag), "im": (imag, real)}.items():
        args = (drt["mu_Z_DRT"], drt["Sigma_Z_DRT"], hilbert["mu_Z_H"], hilbert["Sigma_Z_H"])
        norm_sum = np.linalg.norm(args[0]) + np.linalg.norm(args[2])
        assert scores[f"s_mu_{suffix}"] == pytest.approx(1.0 - np.linalg.norm(args[0] - args[2]) / norm_sum)
        assert scores[f"s_HD_{suffix}"] == pytest.approx(1.0 - np.sqrt(BHT.compute_SHD(*args)).mean())
        assert scores[f"s_JSD_{suffix}"] == pytest.approx((LOG2 - BHT.compute_JSD(*args).mean()) / LOG2)
    res_re = real["mu_gamma"][0] + imag["mu_Z_H"] - Z.real
    band_re = np.sqrt(0.01 + 0.09 + 0.1**2)
    np.testing.assert_allclose(scores["s_res_re"], BHT.compute_res_score(res_re, np.full(3, band_re)))
    # zero means on both sides carry no relaxation signal: the shape scores are unavailable, the residual scores kept
    zero = _branch(3, 0.0, 0.06, 0.0, 0.06)
    no_signal = BHT.EIS_score(freq, Z, zero, zero)
    for name in ("s_mu_re", "s_mu_im", "s_HD_re", "s_HD_im", "s_JSD_re", "s_JSD_im"):
        assert np.isnan(no_signal[name]), name
    assert np.all(np.isfinite(no_signal["s_res_re"])) and np.all(np.isfinite(no_signal["s_res_im"]))


def test_eis_score_jsd_of_a_narrow_gaussian_in_a_wide_one():
    freq = np.array([1.0, 10.0, 100.0])
    # Equal means: the JSD depends on the means only through their difference.
    branch = _branch(3, 1.0, 0.02**2, 1.0, 1.0)
    scores = BHT.EIS_score(freq, np.ones(3, complex), branch, branch)
    assert scores["s_JSD_re"] == pytest.approx(1.0 - 0.6056189788514331 / LOG2, abs=ABS_TOL / LOG2)


@pytest.mark.parametrize("legacy_prior", [False, True], ids=["own-branch", "legacy"])
def test_each_residual_band_adds_the_noise_of_the_part_it_compares_with(legacy_prior):
    """res_H_re compares with the measured Z', so its band takes sigma_n_re; res_H_im with Z'', sigma_n_im."""
    freq = np.array([1.0, 10.0, 100.0])
    Z = np.array([1.0 - 0.1j, 0.8 - 0.2j, 0.6 - 0.1j])

    def bands(theta_re, theta_im):
        real, imag = _branch(3, 0.3, 0.06, 0.4, 0.07, theta_re), _branch(3, -0.2, 0.05, 0.35, 0.09, theta_im)
        fit = BHT.hilbert_fit(freq, Z, real, imag, legacy_prior)
        np.testing.assert_array_equal(fit["res_H_re"], fit["mu_Z_H_re_agm"] - Z.real)
        np.testing.assert_array_equal(fit["res_H_im"], fit["mu_Z_H_im_agm"] - Z.imag)
        return fit["band_re_agm"] ** 2, fit["band_im_agm"] ** 2

    base = np.array(bands(0.1, 0.2))
    real_grows = np.array(bands(0.5, 0.2)) - base  # only the real-part noise grows
    imag_grows = np.array(bands(0.1, 0.5)) - base  # only the imaginary-part noise grows
    added_re, added_im = np.full(3, 0.5**2 - 0.1**2), np.full(3, 0.5**2 - 0.2**2)
    if legacy_prior:  # the 2020 bands swap the two noise levels
        np.testing.assert_allclose(real_grows, [np.zeros(3), added_re], atol=1e-12)
        np.testing.assert_allclose(imag_grows, [added_im, np.zeros(3)], atol=1e-12)
    else:
        np.testing.assert_allclose(real_grows, [added_re, np.zeros(3)], atol=1e-12)
        np.testing.assert_allclose(imag_grows, [np.zeros(3), added_im], atol=1e-12)


# --------------------------------------------------------------------------- hyperparameters


def _toy_problem(seed=3, n_freqs=8, n_taus=5):
    """``Z, A_nuis, A_DRT, A_H, M_DRT`` of a random branch with one nuisance column."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n_freqs, n_taus + 1))
    Z = A @ np.linspace(0.5, 1.5, n_taus + 1) + 0.01 * rng.standard_normal(n_freqs)
    return Z, A[:, :1], A[:, 1:], rng.standard_normal((n_freqs, n_taus)), np.eye(n_taus)


def _smooth_problem(seed=3, n_freqs=12, n_taus=8):
    """As :func:`_toy_problem`, with equal coefficients and a first-difference penalty that bounds sigma_lambda."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n_freqs, n_taus + 1))
    Z = A @ np.ones(n_taus + 1) + 0.01 * rng.standard_normal(n_freqs)
    D = np.diff(np.eye(n_taus), axis=0)
    return Z, A[:, :1], A[:, 1:], rng.standard_normal((n_freqs, n_taus)), D.T @ D


def _scale_and_center(Z, A_nuis, A_DRT, M, legacy_prior=False):
    """Scale and centre of the search of a branch; the centre comes from the DRT block only."""
    y, A, M_used, _ = BHT._evidence_problem(Z, A_nuis, A_DRT, M, legacy_prior)
    k = A_nuis.shape[1] if legacy_prior else 0
    return np.linalg.norm(y) / np.sqrt(y.size), BHT._log_center(A[:, k:], M_used[k:, k:])


def _sigma_lambda_limit(Z, A_nuis, A_DRT, M, legacy_prior=False):
    """Upper end of the search of sigma_lambda of a branch."""
    scale, center = _scale_and_center(Z, A_nuis, A_DRT, M, legacy_prior)
    return scale * np.exp(center[2] + BHT._LOG_HALF_RANGE)


def _u_of(theta, Z, A_nuis, A_DRT, M, legacy_prior=False):
    """Optimizer coordinate u of the hyperparameters theta of a branch."""
    scale, center = _scale_and_center(Z, A_nuis, A_DRT, M, legacy_prior)
    return np.arctanh((np.log(theta / scale) - center) / BHT._LOG_HALF_RANGE)


def test_nmll_log_fct_matches_nmll_fct_and_penalizes_degenerate_theta():
    Z, A_nuis, A_DRT, _, M = _toy_problem()
    A, M = np.column_stack((A_nuis, A_DRT)), np.pad(M, ((1, 0), (1, 0)))
    theta = np.array([0.3, 1.2, 0.7])
    expected = BHT.NMLL_fct(theta, Z, A, M)
    assert BHT.NMLL_log_fct(np.log(theta), Z, A, M) == pytest.approx(expected, rel=1e-14)
    # exp(-800) underflows to zero: a finite penalty instead of an exception
    penalty = BHT.NMLL_log_fct(np.full(3, -800.0), Z, A, M)
    assert np.isfinite(penalty) and penalty > 1e9


def test_nmll_is_the_gaussian_evidence_with_equilibrated_log_determinants():
    Z, A_nuis, A_DRT, _, M = _toy_problem()
    A, M = np.column_stack((A_nuis, A_DRT)), np.pad(M, ((1, 0), (1, 0)))
    for theta in ([0.3, 1.2, 0.7], [0.02, 30.0, 0.05]):
        sigma_n, sigma_beta, sigma_lambda = theta
        prior = np.linalg.inv(np.eye(A.shape[1]) / sigma_beta**2 + M / sigma_lambda**2)
        covariance = sigma_n**2 * np.eye(Z.size) + A @ prior @ A.T
        covariance = 0.5 * (covariance + covariance.T)
        expected = -multivariate_normal(np.zeros(Z.size), covariance).logpdf(Z)
        assert BHT.NMLL_fct(np.array(theta), Z, A, M) == pytest.approx(expected, rel=1e-9)


def test_the_noise_floor_binds_only_below_the_free_fit():
    Z, A_nuis, A_DRT, A_H, M = _toy_problem()
    free = BHT.HT_single_est(Z, A_nuis, A_DRT, A_H, M)
    below = BHT.HT_single_est(Z, A_nuis, A_DRT, A_H, M, noise_floor=0.5 * free["theta"][0])
    np.testing.assert_array_equal(below["theta"], free["theta"])
    floor = 10.0 * free["theta"][0]
    bound = BHT.HT_single_est(Z, A_nuis, A_DRT, A_H, M, noise_floor=floor)
    assert bound["theta"][0] == pytest.approx(floor, rel=1e-9)
    assert bound["optimizer_diagnostics"]["objective"] > free["optimizer_diagnostics"]["objective"]


def test_bht_on_noise_free_data_keeps_the_noise_at_the_floor_of_the_projected_branch():
    entry = zarc_entry()
    result = api.run_bht_consistency(entry)
    # Projecting out the resistance column centres the real part; projecting out the inductance column removes the
    # component of the imaginary part along 2 pi f.
    real = entry.Z_exp.real - entry.Z_exp.real.mean()
    omega = 2 * np.pi * entry.freq
    imag = entry.Z_exp.imag - omega * (omega @ entry.Z_exp.imag) / (omega @ omega)
    floors = {
        "real": bht_run.NOISE_FLOOR * np.linalg.norm(real) / np.sqrt(real.size - 1),
        "imag": bht_run.NOISE_FLOOR * np.linalg.norm(imag) / np.sqrt(imag.size - 1),
    }
    assert result.status == "ok"
    for branch, floor in floors.items():
        assert result.optimizer_diagnostics[branch]["noise_floor"] == pytest.approx(floor, rel=1e-12)
    assert min(result.sigma_n_re / floors["real"], result.sigma_n_im / floors["imag"]) == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("legacy_prior", [False, True])
def test_ht_single_est_returns_positive_theta_and_finite_posterior(legacy_prior):
    Z, A_nuis, A_DRT, A_H, M = _toy_problem()
    n_taus = A_DRT.shape[1]
    out = BHT.HT_single_est(Z, A_nuis, A_DRT, A_H, M, legacy_prior=legacy_prior)
    assert out["theta"].shape == (3,) and np.all(out["theta"] > 0)
    assert out["mu_gamma"].shape == (n_taus + 1,) and out["Sigma_gamma"].shape == (n_taus + 1, n_taus + 1)
    for key in ("mu_gamma", "Sigma_gamma", "mu_Z", "Sigma_Z", "mu_Z_H", "Sigma_Z_H"):
        assert np.all(np.isfinite(out[key])), key
    assert np.isfinite(out["optimizer_diagnostics"]["objective"])


@pytest.mark.parametrize("legacy_prior", [False, True], ids=["flat", "legacy"])
def test_ht_single_est_posterior_matches_direct_inverse(monkeypatch, legacy_prior):
    Z, A_nuis, A_DRT, A_H, M = _toy_problem()
    theta = np.array([0.33, 1.2, 0.75])
    u = _u_of(theta, Z, A_nuis, A_DRT, M, legacy_prior)
    fixed = SimpleNamespace(x=u, fun=1.0, success=True, message="fixed", nit=1, nfev=1)
    # The fit with sigma_lambda at the limit is worse, so the fixed theta stays.
    worse = SimpleNamespace(x=u[:2], fun=2.0, success=True, message="limit", nit=1, nfev=1)
    monkeypatch.setattr(BHT, "minimize", lambda fun, x0, **kwargs: fixed if len(x0) == 3 else worse)
    out = BHT.HT_single_est(Z, A_nuis, A_DRT, A_H, M, legacy_prior=legacy_prior)

    # Joint posterior of (R, gamma): the flat prior leaves the nuisance coefficient unpenalized.
    sigma_n, sigma_beta, sigma_lambda = theta
    A, n_freqs = np.column_stack((A_nuis, A_DRT)), Z.size
    prior = np.eye(A.shape[1]) / sigma_beta**2 + np.pad(M, ((1, 0), (1, 0))) / sigma_lambda**2
    if not legacy_prior:
        prior[0, 0] = 0.0
    Sigma = np.linalg.inv(A.T @ A / sigma_n**2 + prior)
    mu = Sigma @ A.T @ Z / sigma_n**2
    expected = {
        "theta": theta,
        "Sigma_gamma": Sigma,
        "mu_gamma": mu,
        "mu_Z": A @ mu,
        "Sigma_Z": A @ Sigma @ A.T + sigma_n**2 * np.eye(n_freqs),
        "mu_Z_DRT": A_DRT @ mu[1:],
        "Sigma_Z_DRT": A_DRT @ Sigma[1:, 1:] @ A_DRT.T,
        "mu_Z_H": A_H @ mu[1:],
        "Sigma_Z_H": A_H @ Sigma[1:, 1:] @ A_H.T,
    }
    for key, value in expected.items():
        np.testing.assert_allclose(out[key], value, rtol=1e-9, atol=1e-11 * np.abs(value).max(), err_msg=key)


def test_a_branch_without_nuisance_column_reports_a_zero_point_mass():
    Z, _, A_DRT, A_H, M = _toy_problem()
    out = BHT.HT_single_est(Z, np.zeros((Z.size, 0)), A_DRT, A_H, M)
    assert out["mu_gamma"][0] == 0.0 and not out["Sigma_gamma"][0].any() and not out["Sigma_gamma"][:, 0].any()
    np.testing.assert_allclose(out["mu_Z"], A_DRT @ out["mu_gamma"][1:], rtol=1e-12)


@pytest.mark.parametrize(("success", "fun"), [(False, 1.0), (True, 1e10)], ids=["failed", "penalty"])
def test_ht_single_est_raises_on_failed_or_penalty_optimum(monkeypatch, success, fun):
    Z, A_nuis, A_DRT, A_H, M = _toy_problem()
    result = SimpleNamespace(x=np.zeros(3), fun=fun, success=success, message="stop", nit=1, nfev=1)
    monkeypatch.setattr(BHT, "minimize", lambda *args, **kwargs: result)
    with pytest.raises(RuntimeError):
        BHT.HT_single_est(Z, A_nuis, A_DRT, A_H, M)


@pytest.mark.parametrize(
    ("objectives", "chosen"),
    [([3.0, 1.0, 2.0, 1.0, 5.0], 1), ([None, 4.0, None, 4.0, 6.0], 1), ([2.0, 2.0, 2.0, 2.0, 2.0], 0)],
    ids=["lowest", "failed-starts-skipped", "earliest-on-a-tie"],
)
def test_ht_single_est_keeps_the_lowest_nmll_of_five_starts(monkeypatch, objectives, chosen):
    Z, A_nuis, A_DRT, A_H, M = _toy_problem()
    starts = []

    def fake_minimize(fun, x0, **kwargs):
        if len(x0) == 2:  # the fit with sigma_lambda at the limit, worse than every start
            return SimpleNamespace(x=np.asarray(x0), fun=10.0, success=True, message="", nit=1, nfev=1)
        starts.append(np.array(x0))
        value = objectives[len(starts) - 1]
        return SimpleNamespace(
            x=np.full(3, len(starts) * 0.1), fun=value or 0.0, success=value is not None, message="", nit=1, nfev=1
        )

    monkeypatch.setattr(BHT, "minimize", fake_minimize)
    out = BHT.HT_single_est(Z, A_nuis, A_DRT, A_H, M)
    assert len(starts) == 5 and np.unique(np.round(starts, 12), axis=0).shape[0] == 5
    np.testing.assert_array_equal(starts[0], np.zeros(3))
    np.testing.assert_allclose(starts[1:], 1.6 * BHT._HALTON_POINTS - 0.8, rtol=0.0, atol=1e-15)
    u = np.full(3, (chosen + 1) * 0.1)
    np.testing.assert_allclose(_u_of(out["theta"], Z, A_nuis, A_DRT, M), u, rtol=1e-9)
    assert out["optimizer_diagnostics"]["start"] == chosen
    assert out["optimizer_diagnostics"]["sigma_lambda_at_limit"] is False


# A limit fit within 1e-9 (relative) of the best start is a tie and goes to the limit; 1e-8 worse does not.
@pytest.mark.parametrize(
    ("limit_objective", "at_limit"),
    [(0.5, True), (1.0, True), (1.0 + 5e-10, True), (1.0 + 1e-8, False), (1.5, False), (None, False)],
)
def test_sigma_lambda_goes_to_the_limit_unless_that_fit_is_worse_than_the_best_start(
    monkeypatch, limit_objective, at_limit
):
    """sigma_n and sigma_beta are fitted again from the best start with sigma_lambda at the upper end of the search."""
    Z, A_nuis, A_DRT, A_H, M = _toy_problem()
    calls = []

    def fake_minimize(fun, x0, **kwargs):
        calls.append((np.array(x0), kwargs["bounds"]))
        if len(x0) == 3:
            return SimpleNamespace(x=np.array([0.1, 0.2, 0.3]), fun=1.0, success=True, message="start", nit=1, nfev=1)
        return SimpleNamespace(
            x=np.array([0.4, 0.5]),
            fun=limit_objective or 0.0,
            success=limit_objective is not None,
            message="limit",
            nit=2,
            nfev=3,
        )

    monkeypatch.setattr(BHT, "minimize", fake_minimize)
    out = BHT.HT_single_est(Z, A_nuis, A_DRT, A_H, M)
    assert len(calls) == 6
    np.testing.assert_array_equal(calls[5][0], [0.1, 0.2])
    assert calls[5][1] == calls[0][1][:2]
    diagnostics = out["optimizer_diagnostics"]
    assert diagnostics["sigma_lambda_at_limit"] is at_limit
    if at_limit:
        limit = _sigma_lambda_limit(Z, A_nuis, A_DRT, M)
        assert out["theta"][2] == pytest.approx(limit, rel=1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):  # u of sigma_lambda at the limit is infinite
            u = _u_of(out["theta"], Z, A_nuis, A_DRT, M)
        np.testing.assert_allclose(u[:2], [0.4, 0.5], rtol=1e-9)
        assert (diagnostics["objective"], diagnostics["message"]) == (limit_objective, "limit")
    else:
        np.testing.assert_allclose(_u_of(out["theta"], Z, A_nuis, A_DRT, M), [0.1, 0.2, 0.3], rtol=1e-9)
        assert (diagnostics["objective"], diagnostics["message"]) == (1.0, "start")


@pytest.mark.parametrize("legacy_prior", [False, True], ids=["flat", "legacy"])
def test_sigma_lambda_stays_inside_the_search_where_the_data_bound_it(legacy_prior):
    """Equal coefficients under a first-difference penalty: the limit is worse and the best start is kept."""
    Z, A_nuis, A_DRT, A_H, M = _smooth_problem()
    out = BHT.HT_single_est(Z, A_nuis, A_DRT, A_H, M, legacy_prior=legacy_prior)
    limit = _sigma_lambda_limit(Z, A_nuis, A_DRT, M, legacy_prior)
    assert out["optimizer_diagnostics"]["sigma_lambda_at_limit"] is False
    assert out["theta"][2] < 1e-6 * limit
    y, A, M_used, _ = BHT._evidence_problem(Z, A_nuis, A_DRT, M, legacy_prior)
    scale = np.linalg.norm(y) / np.sqrt(y.size)
    at_limit = BHT.NMLL_fct(np.r_[out["theta"][:2], limit] / scale, y / scale, A, M_used)
    assert at_limit > out["optimizer_diagnostics"]["objective"] + 1.0
    # Under the identity penalty of the toy problem the data do not bound sigma_lambda.
    Z, A_nuis, A_DRT, A_H, M = _toy_problem()
    out = BHT.HT_single_est(Z, A_nuis, A_DRT, A_H, M, legacy_prior=legacy_prior)
    assert out["optimizer_diagnostics"]["sigma_lambda_at_limit"] is True
    assert out["theta"][2] == pytest.approx(_sigma_lambda_limit(Z, A_nuis, A_DRT, M, legacy_prior), rel=1e-12)


def test_the_fit_is_invariant_to_the_impedance_unit():
    Z, A_nuis, A_DRT, A_H, M = _toy_problem()
    ohm = BHT.HT_single_est(Z, A_nuis, A_DRT, A_H, M)
    kilo = BHT.HT_single_est(1e-3 * Z, A_nuis, A_DRT, A_H, M)
    np.testing.assert_allclose(kilo["theta"], 1e-3 * ohm["theta"], rtol=1e-6)
    np.testing.assert_allclose(kilo["mu_gamma"], 1e-3 * ohm["mu_gamma"], rtol=1e-6, atol=1e-12)


def test_ht_single_est_cancellation_escapes_the_optimizer_callback(monkeypatch):
    Z, A_nuis, A_DRT, A_H, M = _toy_problem()
    events = []

    def minimize(objective, x0, **kwargs):
        kwargs["callback"](np.asarray(x0))
        pytest.fail("cancellation must escape the optimizer callback")

    monkeypatch.setattr(BHT, "minimize", minimize)
    with pytest.raises(CancelledByCallback):
        BHT.HT_single_est(Z, A_nuis, A_DRT, A_H, M, lambda e: events.append(e) or False, {"branch": "real"})
    assert [(e.phase, e.current, e.metadata) for e in events] == [("bht_optimizer_iteration", 1, {"branch": "real"})]


# --------------------------------------------------------------------------- runner


def test_bht_run_returns_finite_fields():
    entry = _example_entry()
    result = api.run_bht_consistency(entry, rbf_type="PWL")
    assert (result.status, result.message, result.errors) == ("ok", "", ())
    n_freqs, n_taus = entry.freq.size, entry.tau.size
    for name in ("z_real_fit", "z_imag_fit", "cov_Z_re", "mu_Z_H_re", "band_re_agm", "band_im_agm", "res_H_re"):
        assert getattr(result, name).shape == (n_freqs,)
        assert np.all(np.isfinite(getattr(result, name))), name
    assert result.res_H_im.shape == (n_freqs,) and np.all(np.isfinite(result.res_H_im))
    assert result.mu_gamma_re.shape == (n_taus + 1,) and result.out_tau.shape == result.mu_gamma_fine_re.shape
    assert np.all(np.isfinite(result.mu_gamma_fine_re)) and np.all(np.isfinite(result.mu_gamma_fine_im))
    assert (
        result.resistance == result.mu_gamma_re[0]
        and result.sigma_n_re == result.theta_re[0]
        and result.sigma_n_im > 0.0
    )
    assert result.A_re.shape == result.A_im.shape == (n_freqs, n_taus + 1) and result.M.shape == (n_taus + 1,) * 2
    # Every run fits L_0, the 2 pi f column; the ZARC has no inductance, so L_0 comes out close to 0.
    np.testing.assert_array_equal(result.A_im[:, 0], 2 * np.pi * result.frequency)
    assert result.inductance_var > 0.0
    assert (
        abs(result.inductance) * 2 * np.pi * result.frequency.max()
        < 1e-3 * np.abs(result.b_re + 1j * result.b_im).max()
    )
    for value in result.scores.values():
        assert np.all(np.isfinite(value)) and np.all((np.asarray(value) >= 0.0) & (np.asarray(value) <= 1.0))
    for branch in ("real", "imag"):
        diagnostics = result.optimizer_diagnostics[branch]
        assert len(diagnostics["theta_0"]) == 3 and diagnostics["nuisance_prior"] == "flat"


def _rc_with_series(resistance=500.0, inductance=0.0, seed=42):
    """A 5 Ohm, 20 ms RC behind a series resistance (and inductance), with 0.01 Ohm noise on both parts."""
    freq = np.logspace(4.0, -1.0, 51)
    rng = np.random.default_rng(seed)
    n_re, n_im = rng.standard_normal(freq.size), rng.standard_normal(freq.size)
    omega = 2 * np.pi * freq
    Z = resistance + 1j * omega * inductance + 5.0 / (1 + 1j * omega * 0.02) + 0.01 * (n_re + 1j * n_im)
    return api.EIS_object(freq, Z.real, Z.imag)


def test_a_large_series_resistance_does_not_change_the_hyperparameters():
    """R_inf = 500 Ohm in front of a 5 Ohm arc: the flat nuisance prior leaves R_inf out of the evidence.

    The data do not bound sigma_lambda of this arc, so both branches put it at the limit of the search, whatever
    R_inf. The legacy Gaussian prior shrinks R_inf towards 0, so sigma_beta of the real part grows to the size of R_inf.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = api.run_bht_consistency(_rc_with_series())
    assert result.status == "ok"
    # L_0 is fitted; with 0.01 Ohm noise and omega up to 6e4 rad/s it is resolved to about 1e-7 H.
    assert abs(result.resistance - 500.0) < 0.05 and abs(result.inductance) < 5e-7
    for theta in (result.theta_re, result.theta_im):
        assert 0.006 < theta[0] < 0.02 and 0.5 < theta[1] < 5.0
    for branch in ("real", "imag"):
        assert result.optimizer_diagnostics[branch]["sigma_lambda_at_limit"] is True
    for resistance in (0.0, 5.0, 5e4):
        other = api.run_bht_consistency(_rc_with_series(resistance=resistance))
        np.testing.assert_allclose(other.theta_re, result.theta_re, rtol=1e-4, err_msg=str(resistance))
        np.testing.assert_allclose(other.theta_im, result.theta_im, rtol=1e-4, err_msg=str(resistance))
        assert other.resistance - resistance == pytest.approx(result.resistance - 500.0, abs=1e-6)
        for branch in ("real", "imag"):
            assert other.optimizer_diagnostics[branch]["sigma_lambda_at_limit"] is True
    legacy = api.run_bht_consistency(_rc_with_series(), legacy_prior=True)
    assert legacy.theta_re[1] > 100.0


def test_the_legacy_prior_shrinks_the_series_terms_and_always_fits_l0():
    entry = _zarc_entry()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = api.run_bht_consistency(entry, rbf_type="PWL", legacy_prior=True)
    assert (result.status, result.options.legacy_prior, result.options.induct_used) == ("ok", True, 0)
    np.testing.assert_array_equal(result.A_im[:, 0], 2 * np.pi * entry.freq)
    for branch in ("real", "imag"):
        assert result.optimizer_diagnostics[branch]["nuisance_prior"] == "legacy Gaussian"
    # The 2020 posterior: one Gaussian prior W = I / sigma_beta^2 + M / sigma_lambda^2 over (R or L, gamma).
    for theta, A, Z, mu in (
        (result.theta_re, result.A_re, entry.Z_exp.real, result.mu_gamma_re),
        (result.theta_im, result.A_im, entry.Z_exp.imag, result.mu_gamma_im),
    ):
        sigma_n, sigma_beta, sigma_lambda = theta
        W = np.eye(A.shape[1]) / sigma_beta**2 + result.M / sigma_lambda**2
        expected = np.linalg.solve(A.T @ A / sigma_n**2 + W, A.T @ Z / sigma_n**2)
        np.testing.assert_allclose(mu, expected, rtol=1e-6, atol=1e-9 * np.abs(expected).max())
    assert result.inductance != 0.0 and result.inductance_var > 0.0
    for value in result.scores.values():
        assert np.all(np.isfinite(value))


def test_the_legacy_prior_ignores_induct_used():
    """The 2020 model fits L_0 whatever induct_used is: 0 and 1 give the same run."""
    entry = zarc_entry(np.logspace(-1.0, 5.0, 41), elements=((50.0, 1e-2, 0.8),), L=1e-5)
    without, with_l = (api.run_bht_consistency(entry, legacy_prior=True, induct_used=L) for L in (0, 1))
    assert (without.status, with_l.status) == ("ok", "ok")
    _scores_equal(without.scores, with_l.scores)
    for name in ("resistance", "inductance", "theta_re", "theta_im", "mu_gamma_re", "mu_gamma_im", "A_im"):
        np.testing.assert_array_equal(getattr(without, name), getattr(with_l, name), err_msg=name)
    assert without.inductance != 0.0


def test_the_legacy_prior_scores_the_example_spectrum():
    """The legacy nuisance column of the imaginary part, 2 pi f in Hz, once put the search centre below the DRT."""
    result = api.run_bht_consistency(api.load_eis_file(EXAMPLE), legacy_prior=True)
    assert result.status == "ok"
    for part in ("re", "im"):
        assert result.scores[f"s_mu_{part}"] > 0.9
        assert result.scores[f"s_HD_{part}"] > 0.3


def _zarc_on_six_decades():
    """A 10 + 50 Ohm ZARC (tau 1 ms, phi 0.8) with 0.04 Ohm noise on 61 frequencies from 1 to 1e-6 times f_max."""
    base = np.logspace(0.0, -6.0, 61)
    rng = np.random.default_rng(0)
    rng.normal(size=122)
    Z = 10 + 50 / (1 + (1j * 2 * np.pi * base * 1e3) ** 0.8) + 0.04 * (rng.normal(size=61) + 1j * rng.normal(size=61))
    return base, Z


def test_the_legacy_prior_does_not_depend_on_where_the_frequency_window_lies():
    """The same spectrum on windows that end at 1 Hz to 1 GHz gives the same scores and imaginary hyperparameters."""
    base, Z = _zarc_on_six_decades()
    results = [
        api.run_bht_consistency(api.EIS_object(base * f_max, Z.real, Z.imag), legacy_prior=True)
        for f_max in (1.0, 1e5, 1e6, 1e9)
    ]
    first = results[0]
    assert first.scores["s_mu_im"] > 0.9 and first.scores["s_HD_im"] > 0.3
    for other in results[1:]:
        for name, value in first.scores.items():
            np.testing.assert_allclose(other.scores[name], value, atol=1e-3, err_msg=name)
        np.testing.assert_allclose(other.theta_im, first.theta_im, rtol=1e-3)


# The example spectrum with the default prior, recorded in 2.4.3 (every run fits L_0). The optimizer stops on
# ftol = 1e-12 along a nearly flat NMLL valley, so the hyperparameters agree across BLAS builds to about 1e-5 and the
# scores, which depend on them smoothly, more closely.
EXAMPLE_THETA_RE = [0.04868192599604231, 15.640892182266432, 5.809153750496575]
EXAMPLE_THETA_IM = [0.053090318212907786, 15.163238201108404, 5.9690952815022]


def test_the_default_prior_is_unchanged_by_the_legacy_centre():
    """The centre of the legacy prior (the DRT block) does not move the default fit of the example spectrum."""
    result = api.run_bht_consistency(api.load_eis_file(EXAMPLE))
    expected = {
        "s_mu_re": 0.999268964457088,
        "s_mu_im": 0.9981363573340174,
        "s_HD_re": 0.6516599991606512,
        "s_HD_im": 0.6298163519038397,
        "s_JSD_re": 0.835646377396037,
        "s_JSD_im": 0.7828179934760856,
    }
    for name, value in expected.items():
        assert result.scores[name] == pytest.approx(value, rel=1e-6), name
    np.testing.assert_allclose(result.theta_re, EXAMPLE_THETA_RE, rtol=1e-4)
    np.testing.assert_allclose(result.theta_im, EXAMPLE_THETA_IM, rtol=1e-4)


def test_induct_used_fits_or_discards_the_inductive_tail():
    entry = _rc_with_series(resistance=10.0, inductance=2e-5)
    fitted = api.run_bht_consistency(entry, induct_used=1)
    assert fitted.status == "ok" and fitted.inductance == pytest.approx(2e-5, rel=0.02)
    np.testing.assert_array_equal(fitted.A_im[:, 0], 2 * np.pi * entry.freq)
    # induct_used=0 fits L_0 as well: the same run.
    default = api.run_bht_consistency(entry, induct_used=0)
    _scores_equal(default.scores, fitted.scores)
    np.testing.assert_array_equal(default.theta_im, fitted.theta_im)

    discarded = api.run_bht_consistency(entry, induct_used=2)
    # Every point above the fastest one with Z'' < 0 is dropped.
    keep = entry.freq <= entry.freq[entry.Z_double_prime < 0].max()
    assert 0 < (~keep).sum() < entry.freq.size
    assert discarded.optimizer_diagnostics["discarded_inductive_points"] == (~keep).sum()
    np.testing.assert_array_equal(discarded.frequency, entry.freq[keep])
    np.testing.assert_array_equal(discarded.b_im, entry.Z_double_prime[keep])
    # The kept points still carry part of omega L, so the discarding run fits L_0 too.
    assert discarded.status == "ok" and discarded.inductance > 0.0
    np.testing.assert_array_equal(discarded.A_im[:, 0], 2 * np.pi * entry.freq[keep])
    assert api.run_bht_consistency(_zarc_entry()).optimizer_diagnostics["discarded_inductive_points"] == 0
    with pytest.warns(UserWarning, match="Most imaginary impedance values are positive"):
        capacitive_free = api.EIS_object(entry.freq, entry.Z_prime, np.abs(entry.Z_double_prime) + 1.0)
    with pytest.raises(EISInputError, match="induct_used=2 discards the 51 highest frequencies.*leaves 0"):
        api.run_bht_consistency(capacitive_free, induct_used=2)


def test_a_failed_fit_gives_a_failed_result_with_nan_scores_without_a_retry(monkeypatch):
    calls = _fail_first(monkeypatch)
    monkeypatch.setattr(BHT, "EIS_score", lambda *args: pytest.fail("failed fits must not be scored"))
    with pytest.warns(RuntimeWarning, match=FAILED):
        result = api.run_bht_consistency(_zarc_entry(), rbf_type="PWL")
    assert calls == ["real"] and result.errors == ("real: RuntimeError: planned failure",)
    assert result.status == "failed" and result.message == FAILED
    assert np.all(np.isnan(result.theta_re)) and np.all(np.isnan(result.theta_im))
    for value in result.scores.values():
        assert np.all(np.isnan(value))
    assert np.all(np.isnan(result.z_real_fit)) and np.all(np.isnan(result.mu_gamma_fine_re))
    assert result.optimizer_diagnostics["real"] is None and result.optimizer_diagnostics["imag"] is None


def test_a_failed_imaginary_fit_names_its_branch(monkeypatch):
    real = BHT.HT_single_est

    def fail_imaginary(*args, **kwargs):
        if args[6]["branch"] == "imaginary":
            raise RuntimeError("planned failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(BHT, "HT_single_est", fail_imaginary)
    with pytest.warns(RuntimeWarning, match="BHT HT estimation failed; imaginary: RuntimeError: planned failure"):
        result = api.run_bht_consistency(_zarc_entry(), rbf_type="PWL")
    assert result.status == "failed" and np.all(np.isnan(result.theta_re))


def test_a_failed_run_warns_once_with_its_failure_message_and_logs_nothing(monkeypatch, caplog):
    _fail_first(monkeypatch, failures=10**6)
    with caplog.at_level(logging.DEBUG), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = api.run_bht_consistency(_zarc_entry(), rbf_type="PWL")
    assert [(record.category, str(record.message)) for record in caught] == [(RuntimeWarning, FAILED)]
    assert (result.status, result.message, result.warnings) == ("failed", FAILED, (FAILED,))
    assert caplog.records == []  # the failure is a warning of the run, not a log record


def test_a_successful_run_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = api.run_bht_consistency(_zarc_entry(), rbf_type="PWL")
    assert (result.status, result.warnings) == ("ok", ())


def test_a_kramers_kronig_consistent_spectrum_scores_clearly_higher_than_one_with_a_halved_imaginary_part():
    """An exact ZARC against the same spectrum with Z'' halved, which no causal impedance with that Z' has.

    Measured (macOS, Accelerate), consistent then halved: s_mu 1.000 and 0.667 for both parts; s_HD 0.59, 0.45
    and 0.07, 0.03; s_JSD 0.78, 0.61 and 0.10, 0.05; share of the residuals within three sigma 1.00, 1.00 and
    0.24, 0.24. Each threshold below leaves at least 0.1 to the measured value, a quarter of the gap between the
    two spectra. s_mu of the halved spectrum has a closed form: each part's fit is compared with the Hilbert
    transform of the other, which is twice or half as large, so s_mu = 1 - |1 - 0.5| / (1 + 0.5) = 2 / 3.
    """
    freq = np.logspace(-2.0, 6.0, 41)
    Z = zarc_impedance(freq)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        consistent = api.run_bht_consistency(api.EIS_object(freq, Z.real, Z.imag)).scores
        halved = api.run_bht_consistency(api.EIS_object(freq, Z.real, 0.5 * Z.imag)).scores
    for part in ("re", "im"):
        assert consistent[f"s_mu_{part}"] > 0.99 and halved[f"s_mu_{part}"] == pytest.approx(2.0 / 3.0, abs=0.02)
        assert consistent[f"s_HD_{part}"] > 0.35 and halved[f"s_HD_{part}"] < 0.17
        assert consistent[f"s_JSD_{part}"] > 0.5 and halved[f"s_JSD_{part}"] < 0.2
        assert consistent[f"s_res_{part}"][2] == 1.0 and halved[f"s_res_{part}"][2] < 0.4


def test_on_the_default_grid_of_the_ridge_runs_the_real_part_hardly_tells_the_halved_spectrum_apart():
    """Why BHT keeps the grid 1/f: on the nodes 1/(2 pi f) the real part of the halved spectrum scores close to
    that of the consistent one.

    The spectra of the test above on the default grid of the ridge runs (Windows, MKL), consistent then halved, real
    part: s_HD 0.61 and 0.42, s_JSD 0.81 and 0.47, share within three sigma 1.00 and 0.51; on the BHT default grid
    1/f s_HD is 0.77 and 0.11. The imaginary part still separates them (s_HD 0.48 and 0.12). The node rule causes
    it, not the extension: 1/(2 pi f) without extension scores as here, 1/f extended 0.8 decade as on 1/f. Each
    threshold below leaves at least 0.1 to the measured value: the halved spectrum passes the thresholds of a
    consistent one in the test above.
    """
    freq = np.logspace(-2.0, 6.0, 41)
    Z = zarc_impedance(freq)
    grid = {"tau_mode": "1/(2pi f)", "tau_extension": (0.0, 0.8)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        consistent = api.run_bht_consistency(api.EIS_object(freq, Z.real, Z.imag), **grid).scores
        halved = api.run_bht_consistency(api.EIS_object(freq, Z.real, 0.5 * Z.imag), **grid).scores
    assert consistent["s_HD_re"] - halved["s_HD_re"] < 0.3  # 0.67 on the grid 1/f
    assert halved["s_HD_re"] > 0.3 and halved["s_JSD_re"] > 0.35 and halved["s_res_re"][2] > 0.4
    assert consistent["s_HD_im"] - halved["s_HD_im"] > 0.25


def _two_rc_entry(seed=3):
    """Two RC elements behind a series resistance and inductance, with 0.01 Ohm noise on both parts."""
    freq = np.logspace(5.0, -2.0, 57)
    omega = 2 * np.pi * freq
    rng = np.random.default_rng(seed)
    Z = 10.0 + 1j * omega * 1e-6 + 20.0 / (1 + 1j * omega * 1e-3) + 10.0 / (1 + 1j * omega * 0.1)
    Z = Z + 0.01 * (rng.standard_normal(freq.size) + 1j * rng.standard_normal(freq.size))
    return api.EIS_object(freq, Z.real, Z.imag)


SPECTRA = {
    "two-RC": _two_rc_entry,
    "zarc_data": lambda: ROOT / "tutorial" / "data" / "measured" / "zarc_data.txt",
    "LIB_data": lambda: ROOT / "tutorial" / "data" / "measured" / "LIB_data.txt",
}
GRIDS = {
    "default": {},
    "custom": {"tau_grid": np.logspace(-7.0, 2.0, 91)},
    "extended": {"tau_extension": (2.0, 1.0)},
}


def test_the_example_spectrum_bounds_sigma_lambda():
    result = api.run_bht_consistency(EXAMPLE)
    for branch in ("real", "imag"):
        assert result.optimizer_diagnostics[branch]["sigma_lambda_at_limit"] is False
    np.testing.assert_allclose(result.theta_re, EXAMPLE_THETA_RE, rtol=1e-4)
    np.testing.assert_allclose(result.theta_im, EXAMPLE_THETA_IM, rtol=1e-4)


@pytest.mark.parametrize("name", ["LIB_data.txt", "data_1.csv"])
def test_measured_spectra_that_do_not_bound_sigma_lambda_put_it_at_the_limit(name):
    result = api.run_bht_consistency(ROOT / "tutorial" / "data" / "measured" / name)
    assert result.status == "ok"
    for branch in ("real", "imag"):
        assert result.optimizer_diagnostics[branch]["sigma_lambda_at_limit"] is True


@pytest.mark.parametrize("grid", list(GRIDS))
@pytest.mark.parametrize("spectrum", list(SPECTRA))
def test_bht_scores_on_default_custom_and_extended_grids(spectrum, grid):
    result = api.run_bht_consistency(SPECTRA[spectrum](), induct_used=1, **GRIDS[grid])
    assert (result.status, result.message) == ("ok", "")
    for name in ("s_mu_re", "s_mu_im", "s_HD_re", "s_HD_im", "s_JSD_re", "s_JSD_im"):
        assert np.isfinite(result.scores[name]) and 0.0 <= result.scores[name] <= 1.0, name


@pytest.mark.parametrize("grid", ["custom", "extended"])
def test_one_scale_factor_keeps_every_product_f_tau_of_an_asymmetric_grid(grid):
    """Frequencies and times share the factor f_0, so the kernels equal those assembled in physical units."""
    entry = _two_rc_entry()
    options = api.BHTOptions(rbf_type="Gaussian", **GRIDS[grid])
    tau = bht_run.resolve_collocation_tau(entry, options)
    # The grid is not centred on 1/f, so scaling tau by its own geometric mean would shift every omega * tau.
    assert abs(np.mean(np.log(tau)) + np.mean(np.log(entry.freq))) > 0.1
    m = bht_run._matrices(entry, tau, options)
    epsilon = rbf_kernels.compute_epsilon(tau, options.coeff, options.rbf_type, options.shape_control)
    assert m["epsilon"] == pytest.approx(epsilon, rel=1e-12)
    A_re, A_im = rbf_kernels.assemble_A_re_im(entry.freq, tau, epsilon, options.rbf_type)
    np.testing.assert_allclose(m["A_H_re"], A_re, rtol=1e-9, atol=1e-12 * np.abs(A_re).max())
    np.testing.assert_allclose(m["A_H_im"], A_im, rtol=1e-9, atol=1e-12 * np.abs(A_im).max())
    result = api.run_bht_consistency(entry, rbf_type="Gaussian", **GRIDS[grid])
    np.testing.assert_array_equal(result.tau, tau)
    assert result.out_tau.min() < tau.min() and result.out_tau.max() > tau.max()


def test_the_warnings_of_the_branch_fits_are_kept_with_the_result(monkeypatch):
    real_cholesky = BHT.cholesky

    def repaired(matrix, **kwargs):
        if kwargs.get("report_repair"):  # the posterior precision of a fit: report a nearest_PD repair
            run_warnings.warn_in_run(f"{kwargs['name']} required nearest_PD within the maximum relative repair.")
        return real_cholesky(matrix, **kwargs)

    monkeypatch.setattr(BHT, "cholesky", repaired)
    with pytest.warns(RuntimeWarning, match="BHT posterior precision required nearest_PD"):
        result = api.run_bht_consistency(_example_entry(), rbf_type="PWL")
    assert result.status == "ok"
    assert result.warnings == ("BHT posterior precision required nearest_PD within the maximum relative repair.",)


def test_runs_never_touch_the_global_rng():
    state = np.random.get_state()
    outcomes = []
    try:
        for global_seed in (1, 987654321):
            np.random.seed(global_seed)
            before = np.random.get_state()[1].copy()
            outcomes.append(api.run_bht_consistency(_zarc_entry(), rbf_type="PWL"))
            np.testing.assert_array_equal(np.random.get_state()[1], before)
    finally:
        np.random.set_state(state)
    _scores_equal(outcomes[0].scores, outcomes[1].scores)
    np.testing.assert_array_equal(outcomes[0].mu_gamma_fine_re, outcomes[1].mu_gamma_fine_re)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"der_used": "bad derivative"}, OptionError),
        ({"coeff": 0.0}, OptionError),
        ({"induct_used": 3}, OptionError),
        ({"induct_used": True}, OptionError),
        ({"legacy_prior": "yes"}, OptionError),
    ],
)
def test_invalid_options_are_rejected(kwargs, error):
    with pytest.raises(error):
        api.run_bht_consistency(_zarc_entry(), rbf_type="PWL", **kwargs)


def test_short_spectrum_is_rejected():
    entry = _zarc_entry()
    entry.freq, entry.Z_prime, entry.Z_double_prime = entry.freq[:4], entry.Z_prime[:4], entry.Z_double_prime[:4]
    with pytest.raises(EISInputError):
        api.run_bht_consistency(entry)


def test_coefficient_identity_zeroth_and_second_order_pwl_regularizers():
    entry = _zarc_entry()
    # The identity penalty duplicates the sigma_beta prior: only the legacy prior takes it.
    with pytest.raises(OptionError, match="legacy_prior=True"):
        api.run_bht_consistency(entry, rbf_type="PWL", der_used="coefficient identity")
    identity = api.run_bht_consistency(entry, rbf_type="PWL", der_used="coefficient identity", legacy_prior=True)
    n = entry.tau.size
    np.testing.assert_array_equal(identity.M_temp, np.eye(n))
    np.testing.assert_array_equal(identity.M, np.pad(np.eye(n), ((1, 0), (1, 0))))
    assert identity.options.der_used == "coefficient identity" and identity.status == "ok"

    # "0th order" is the L2 mass matrix of the hats, not the identity, so the default prior takes it.
    zeroth = api.run_bht_consistency(entry, rbf_type="PWL", der_used="0th order")
    expected = rbf_kernels.assemble_M_0(entry.tau, 0.0, "PWL")
    assert not np.allclose(expected, np.eye(n))
    np.testing.assert_allclose(zeroth.M_temp, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())
    np.testing.assert_array_equal(zeroth.M[1:, 1:], zeroth.M_temp)
    assert zeroth.options.der_used == "0th order" and zeroth.status == "ok"

    second = api.run_bht_consistency(entry, rbf_type="PWL", der_used="2nd order")
    expected = rbf_kernels.assemble_M_2(entry.tau, 0.0, "PWL")
    np.testing.assert_allclose(second.M_temp, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())
    np.testing.assert_array_equal(second.M[1:, 1:], second.M_temp)
    assert second.options.der_used == "2nd order"


def test_progress_events_and_output_grid_density():
    events, entry = [], _zarc_entry()
    result = api.run_bht_consistency(entry, progress_callback=events.append, output_tau_density=3)
    # 12 frequencies over 4 decades: the Gaussian is broad (epsilon 0.99), so the output grid reaches
    # 3 / (epsilon ln 10) = 1.31 decades past each end instead of half a decade, with 3 points per frequency
    # over the half-decade span scaled to the wider one.
    expected = spectrum.fine_tau_grid(entry.tau, 3, rbf_type="Gaussian", epsilon=result.epsilon)
    np.testing.assert_array_equal(result.out_tau, expected)
    pad = 3.0 / (result.epsilon * np.log(10.0))
    assert np.log10(entry.tau.min() / result.out_tau[0]) == pytest.approx(pad, abs=1e-12) and pad > 1.3
    size = int(np.ceil(3 * entry.freq.size * (4.0 + 2.0 * pad) / 5.0))
    assert result.out_tau.size == result.mu_gamma_fine_re.size == size
    phases = [event.phase for event in events]
    assert phases[:2] == ["bht_start", "bht_optimizer_iteration"] and phases[-1] == "bht_complete"
    assert {e.metadata["branch"] for e in events if e.phase == "bht_optimizer_iteration"} == {"real", "imaginary"}
    order = ("bht_optimizer_iteration", "bht_scoring_start", "bht_scoring_complete")
    assert [phases.index(phase) for phase in order] == sorted(phases.index(phase) for phase in order)
    assert phases.index("bht_scoring_start") > max(i for i, p in enumerate(phases) if p == "bht_optimizer_iteration")


def test_cancellation_before_scoring_stops_the_run(monkeypatch):
    monkeypatch.setattr(BHT, "EIS_score", lambda *args: pytest.fail("a cancelled run must not be scored"))
    phases = []

    def cancel_at_scoring(event):
        phases.append(event.phase)
        return event.phase != "bht_scoring_start"

    with pytest.raises(CancelledByCallback):
        api.run_bht_consistency(_zarc_entry(), rbf_type="PWL", progress_callback=cancel_at_scoring)
    assert phases[-1] == "bht_scoring_start"


# --------------------------------------------------------------------------- determinism and golden values


@pytest.mark.parametrize("path", [EXAMPLE, ROOT / "tutorial" / "data" / "2ZARC0.csv"], ids=["1ZARC", "2ZARC0"])
def test_repeated_runs_are_bit_identical(path):
    outcomes = []
    for _ in range(2):
        result = api.run_bht_consistency(path)
        assert result.status == "ok"
        outcomes.append(result)
    first, second = outcomes
    for branch in ("theta_re", "theta_im"):
        np.testing.assert_array_equal(getattr(first, branch), getattr(second, branch))
    _scores_equal(first.scores, second.scores)


# --------------------------------------------------------------------------- public API


def test_run_bht_consistency_returns_a_frozen_ok_result():
    result = api.run_bht_consistency(_zarc_entry(), rbf_type="PWL")
    assert isinstance(result, api.BHTConsistencyResult)
    assert (result.status, result.message) == ("ok", "")
    for value in result.scores.values():
        assert np.all(np.isfinite(value))
    with pytest.raises(ValueError):
        result.frequency[0] = 1.0
    with pytest.raises(TypeError):
        result.scores["s_mu_re"] = 0.0
    diagnostics = export_metadata(result)["diagnostics"]
    assert diagnostics["status"] == "ok"
    assert diagnostics["scores"]["s_mu_re"] == pytest.approx(float(result.scores["s_mu_re"]))
    np.testing.assert_allclose(diagnostics["scores"]["s_res_im"], result.scores["s_res_im"])


def test_run_bht_consistency_reports_failure_as_a_status(monkeypatch):
    _fail_first(monkeypatch, failures=10**6)
    with pytest.warns(RuntimeWarning, match=FAILED):
        result = api.run_bht_consistency(_zarc_entry(), rbf_type="PWL")
    assert result.status == "failed" and result.message
    for value in result.scores.values():
        assert np.all(np.isnan(value))
    diagnostics = export_metadata(result)["diagnostics"]
    assert diagnostics["status"] == "failed" and diagnostics["message"] == result.message
    assert diagnostics.get("scores") is None


@pytest.mark.parametrize("kwargs", [{"rbf_type": "bad rbf"}, {"der_used": "bad"}, {"coeff": 0.0}])
def test_run_bht_consistency_rejects_invalid_options(kwargs):
    with pytest.raises(OptionError):
        api.run_bht_consistency(_zarc_entry(), **kwargs)


def test_run_batch_records_failed_bht_items(monkeypatch):
    _fail_first(monkeypatch, failures=10**6)
    with pytest.warns(RuntimeWarning, match=FAILED) as shown:
        batch = api.run_batch([_zarc_entry(), _zarc_entry(14)], method="bht_consistency", rbf_type="PWL")
    assert (batch.total, batch.succeeded, batch.failed) == (2, 0, 2) and len(shown) == 2  # one warning per item
    item = batch.items[0]
    assert item.status == "failed" and item.result.status == "failed" and item.error == item.result.message
    assert item.warnings == (item.error,)

    with pytest.warns(RuntimeWarning, match=FAILED) as shown:
        stopped = api.run_batch([_zarc_entry(), _zarc_entry(14)], method="bht", rbf_type="PWL", stop_on_error=True)
    assert (stopped.total, stopped.failed) == (1, 1) and len(shown) == 1
    monkeypatch.undo()
    ok = api.run_batch([_zarc_entry()], method="bht_consistency", rbf_type="PWL")
    assert ok.succeeded == 1 and ok.items[0].result.status == "ok"


# --------------------------------------------------------------------------- reviewer regressions (2.4.3)


def _inductive_two_zarc(L=2e-6, seed=0):
    """R_inf = 4 Ohm, ZARCs of 60 and 6 Ohm, a series inductance L and 0.2 % noise, 1 MHz to 0.1 Hz."""
    freq = np.logspace(6.0, -1.0, 71)
    omega = 2 * np.pi * freq
    Z = 4.0 + 60 / (1 + (1j * omega * 2e-4) ** 0.85) + 6 / (1 + (1j * omega * 0.2) ** 0.7) + 1j * omega * L
    rng = np.random.default_rng(seed)
    Z = Z + 0.002 * np.abs(Z) * (rng.standard_normal(freq.size) + 1j * rng.standard_normal(freq.size))
    return api.EIS_object(freq, Z.real, Z.imag)


@pytest.mark.parametrize("induct_used", [0, 1, 2])
def test_an_inductive_tail_keeps_the_real_part_scores(induct_used):
    """2.4.1 fitted no L_0 with induct_used=0, the GUI default: s_1sigma of the real part fell to 0 and the Hilbert
    transform of the imaginary part missed Z'(f_min) by 7 Ohm. Every run now fits L_0."""
    entry = _inductive_two_zarc()
    assert (entry.Z_double_prime > 0).sum() > 5
    result = api.run_bht_consistency(entry, induct_used=induct_used)
    assert result.status == "ok"
    assert result.scores["s_res_re"][0] > 0.5 and result.scores["s_res_re"][2] > 0.95
    assert result.scores["s_JSD_re"] > 0.5
    assert result.inductance == pytest.approx(2e-6, rel=0.3)
    assert abs(result.mu_Z_H_re_agm[-1] - entry.Z_prime[-1]) < 0.5


def test_the_matlab_inductive_spectrum_keeps_its_real_part_scores():
    """The spectrum of MATLAB DRTtools 2.1.3 (comments/repro): L = 0.2 uH, 0.3 % noise, 6 of 71 points with Z'' > 0.
    MATLAB: s_res_re(1 sigma) 0.08 without L, 0.85 with L; pyDRTtools 2.4.1 at induct_used=0: 0.04. Python has no BHT
    run without L_0, so MATLAB's BHTInductiveDataWithoutL warning has no counterpart here."""
    freq = np.logspace(6.0, -1.0, 71)
    omega = 2 * np.pi * freq
    Z = 4.0 + 1j * omega * 2e-7 + 60 / (1 + (1j * omega * 2e-4) ** 0.85) + 6 / (1 + (1j * omega * 0.2) ** 0.7)
    rng = np.random.default_rng(2)
    Z = Z + 0.003 * np.abs(Z) * (rng.standard_normal(freq.size) + 1j * rng.standard_normal(freq.size))
    assert (Z.imag > 0).sum() == 6
    for induct_used in (0, 1):
        result = api.run_bht_consistency(api.EIS_object(freq, Z.real, Z.imag), induct_used=induct_used)
        assert result.scores["s_res_re"][0] > 0.7 and result.inductance == pytest.approx(2e-7, rel=0.1)


def test_fitting_l0_leaves_a_spectrum_without_inductance_unchanged():
    entry = _inductive_two_zarc(L=0.0)
    result = api.run_bht_consistency(entry)
    assert abs(result.inductance) * 2 * np.pi * entry.freq.max() < 0.05
    assert result.scores["s_res_re"][0] > 0.8 and result.scores["s_JSD_re"] > 0.8


def test_a_spectrum_without_relaxation_has_unavailable_shape_scores():
    """A pure resistance: R_inf takes the real part and the DRT means are round-off, so s_mu, s_HD and s_JSD are NaN
    with a warning, while the residual scores stay; 2.4.1 returned s_mu = 0 for 10 Ohm and 1 for 0 Ohm."""
    freq = np.logspace(5.0, -2.0, 35)
    for value in (10.0, 0.0):
        entry = api.EIS_object(freq, np.full(freq.size, value), np.zeros(freq.size))
        with pytest.warns(RuntimeWarning, match="no relaxation signal"):
            result = api.run_bht_consistency(entry)
        assert result.status == "ok" and any("no relaxation signal" in text for text in result.warnings)
        for name in ("s_mu_re", "s_HD_re", "s_JSD_re", "s_mu_im", "s_HD_im", "s_JSD_im"):
            assert np.isnan(result.scores[name]), (value, name)
        assert np.all(result.scores["s_res_re"] == 1.0)
