"""Recovery of analytic DRTs: one and two ZARC elements against their exact distributions."""

import numpy as np
import pytest
from conftest import FEW_DRAWS, ROOT, expected_warnings, roundoff_budget, zarc_entry, zarc_impedance
from scipy.integrate import trapezoid
from scipy.signal import find_peaks

from pyDRTtools import api, rbf_kernels, ridge_nnls
from pyDRTtools.options import LEGACY_GRID, RBF_TYPES

ONE_ZARC = ((50.0, 0.1, 0.8),)
TWO_ZARC = ((25.0, 0.1, 0.8), (50.0, 1e-4, 0.8))


def exact_zarc_drt(tau, elements):
    gamma = np.zeros_like(tau)
    for R, tau_0, phi in elements:
        s = np.sin((1.0 - phi) * np.pi)
        gamma += R / (2.0 * np.pi) * s / (np.cosh(phi * np.log(tau / tau_0)) - np.cos((1.0 - phi) * np.pi))
    return gamma


def _sorted(result):
    order = np.argsort(result.out_tau)
    return result.out_tau[order], result.gamma[order]


def _peaks(tau, gamma):
    indices, _ = find_peaks(gamma, prominence=0.05 * gamma.max())
    return np.log10(tau[indices])


def _relative_residual(entry, result):
    return np.linalg.norm(result.z_real_fit + 1j * result.z_imag_fit - entry.Z_exp) / np.linalg.norm(entry.Z_exp)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("elements", [ONE_ZARC, TWO_ZARC], ids=["1ZARC", "2ZARC"])
@pytest.mark.parametrize("rbf_type", RBF_TYPES)
def test_noiseless_zarc_drt_is_recovered_for_every_basis(rbf_type, elements):
    entry = zarc_entry(elements=elements)
    result = api.run_simple(entry, rbf_type=rbf_type, induct_used=0, cv_type="custom", reg_param=1e-4)
    tau, gamma = _sorted(result)
    expected_peaks = sorted(np.log10([tau_0 for _, tau_0, _ in elements]))

    assert gamma.min() >= -1e-8 * gamma.max()
    # Peaks within the collocation range: PWL drops to 0 past its ends, which is no peak of the DRT.
    collocation = (tau >= result.tau.min()) & (tau <= result.tau.max())
    np.testing.assert_allclose(_peaks(tau[collocation], gamma[collocation]), expected_peaks, atol=0.02)
    inside = (tau > 1e-5) & (tau < 10.0)
    truth = exact_zarc_drt(tau, elements)
    # A finite basis at 10 points per decade smooths the cusp-free ZARC peak by a few percent.
    assert np.linalg.norm((gamma - truth)[inside]) / np.linalg.norm(truth[inside]) < 0.1
    assert trapezoid(gamma, np.log(tau)) == pytest.approx(sum(R for R, _, _ in elements), rel=0.01)
    assert result.resistance == pytest.approx(10.0, rel=0.08)
    assert _relative_residual(entry, result) < 3e-3


@pytest.mark.parametrize("rbf_type", RBF_TYPES)
def test_noisy_two_zarc_drt_is_recovered_with_the_default_mgcv_lambda(rbf_type):
    result = api.run_simple(zarc_entry(elements=TWO_ZARC, noise=0.05, seed=1), rbf_type=rbf_type, induct_used=0)
    tau, gamma = _sorted(result)
    selection = result.lambda_selection
    assert selection.effective_method == "mGCV" and not selection.at_boundary
    for expected in (-4.0, -1.0):
        assert np.min(np.abs(_peaks(tau, gamma) - expected)) < 0.05
    assert trapezoid(gamma, np.log(tau)) == pytest.approx(75.0, rel=0.01)
    assert result.resistance == pytest.approx(10.0, rel=0.08)


@pytest.mark.filterwarnings("ignore:The DRT peaks at tau")  # a small edge peak at 1e-6 s
@pytest.mark.parametrize("rbf_type", ["Gaussian", "C2 Matern", "PWL"])
@pytest.mark.parametrize("der_used", ["0th order", "coefficient identity"])
def test_the_l2_and_the_coefficient_ridge_both_recover_the_noisy_two_zarc(rbf_type, der_used):
    entry = zarc_entry(elements=TWO_ZARC, noise=0.05, seed=1)
    result = api.run_simple(
        entry, rbf_type=rbf_type, induct_used=0, der_used=der_used, cv_type="custom", reg_param=1e-3
    )
    tau, gamma = _sorted(result)
    for expected in (-4.0, -1.0):
        assert np.min(np.abs(_peaks(tau, gamma) - expected)) < 0.1
    inside = (tau > 1e-5) & (tau < 10.0)
    truth = exact_zarc_drt(tau, TWO_ZARC)
    assert np.linalg.norm((gamma - truth)[inside]) / np.linalg.norm(truth[inside]) < 0.1
    assert trapezoid(gamma, np.log(tau)) == pytest.approx(75.0, rel=0.01)
    assert result.resistance == pytest.approx(10.0, rel=0.02)
    # "0th order" is the L2 Gram matrix int phi_i phi_j du of the basis, "coefficient identity" the identity.
    M_gamma = result.M[result.N_RL :, result.N_RL :]
    expected_M = rbf_kernels.assemble_regularization_M(result.tau, result.epsilon, rbf_type, der_used)
    np.testing.assert_allclose(M_gamma, expected_M, rtol=1e-12, atol=1e-12 * np.abs(expected_M).max())
    assert np.array_equal(M_gamma, np.eye(result.tau.size)) == (der_used == "coefficient identity")


def test_a_bayesian_band_with_the_l2_prior_covers_the_noisy_two_zarc():
    entry = zarc_entry(elements=TWO_ZARC, noise=0.05, seed=1)
    with expected_warnings(*FEW_DRAWS["required"], allowed=(*FEW_DRAWS["allowed"], "within 2 basis FWHM")):
        result = api.run_bayesian(entry, der_used="0th order", induct_used=0, NMC_sample=200, n_chains=2, seed=1)
    simple = result.simple
    assert result.options.der_used == simple.options.der_used == "0th order"
    expected_M = rbf_kernels.assemble_M_0(simple.tau, simple.epsilon, "Gaussian")
    np.testing.assert_allclose(simple.M[simple.N_RL :, simple.N_RL :], expected_M, rtol=1e-12, atol=1e-15)
    assert simple.lambda_selection.effective_method == "mGCV" and not simple.lambda_selection.at_boundary
    tau = result.out_tau
    inside = (tau > 1e-5) & (tau < 10.0)
    truth = exact_zarc_drt(tau, TWO_ZARC)
    assert np.all(result.lower_bound[inside] <= truth[inside]) and np.all(truth[inside] <= result.upper_bound[inside])
    for expected in (-4.0, -1.0):
        assert np.min(np.abs(_peaks(tau, result.mean) - expected)) < 0.1
    assert np.all(result.lower_bound >= 0.0) and result.diagnostics["ess_bulk_min"] > 0.0


def _pipeline(der_used, reverse=False, amplitude=1.0, **options):
    freq = np.logspace(-2.0, 5.0, 49)
    Z = amplitude * zarc_impedance(freq, ((2.5, 3e-2, 0.8),), R_inf=0.7, L=1.5e-6)
    if reverse:
        freq, Z = freq[::-1], Z[::-1]
    entry = api.EIS_object(freq, Z.real, Z.imag, imaginary="Zpp")
    return entry, api.run_simple(entry, induct_used=1, der_used=der_used, cv_type="custom", reg_param=1e-4, **options)


def _fwhm_decades(tau, gamma):
    log_tau, half = np.log10(tau), 0.5 * gamma.max()
    peak = int(np.argmax(gamma))
    left = np.flatnonzero(gamma[:peak] < half)[-1]
    right = np.flatnonzero(gamma[peak:] < half)[0] + peak
    crossings = [
        np.interp(half, gamma[i : i + 2][::step], log_tau[i : i + 2][::step])
        for i, step in ((left, 1), (right - 1, -1))
    ]
    return crossings[1] - crossings[0]


@pytest.mark.parametrize("der_used", ["coefficient identity", "0th order", "1st order", "2nd order"])
def test_every_penalty_order_recovers_the_zarc_with_resistance_and_inductance(der_used):
    # The legacy grid collocates on entry.tau = 1/f, the grid the reference penalty is assembled on.
    entry, result = _pipeline(der_used, **LEGACY_GRID)
    tau, gamma = _sorted(result)
    residual = result.z_real_fit + 1j * result.z_imag_fit - entry.Z_exp

    # res == predicted - measured, to the roundoff of the subtraction
    budget = roundoff_budget(entry.Z_exp.view(float), dimension=1)
    np.testing.assert_allclose(result.residual_real + 1j * result.residual_imag, residual, rtol=0.0, atol=budget)
    assert np.linalg.norm(residual) / np.linalg.norm(entry.Z_exp) < 1e-3
    assert abs(_peaks(tau, gamma)[0] - np.log10(3e-2)) < 0.03
    assert trapezoid(gamma, np.log(tau)) == pytest.approx(2.5, rel=0.02)
    # exact ZARC FWHM; 0.2 decades allows the penalty's smoothing on a 1/7-decade grid
    exact_fwhm = 2.0 * np.arccosh(2.0 - np.cos(0.2 * np.pi)) / 0.8 / np.log(10.0)
    assert _fwhm_decades(tau, gamma) == pytest.approx(exact_fwhm, abs=0.2)
    assert result.resistance == pytest.approx(0.7, rel=0.01)
    assert result.inductance == pytest.approx(1.5e-6, rel=0.01)
    np.testing.assert_array_equal(entry.tau, 1.0 / entry.freq)
    expected_M = rbf_kernels.assemble_regularization_M(entry.tau, result.epsilon, "Gaussian", der_used)
    assert not result.M[: result.N_RL].any() and not result.M[:, : result.N_RL].any()
    np.testing.assert_allclose(result.M[result.N_RL :, result.N_RL :], expected_M, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("der_used", ["coefficient identity", "0th order", "2nd order"])
def test_recovery_is_covariant_to_frequency_reversal(der_used):
    forward, backward = _pipeline(der_used)[1], _pipeline(der_used, reverse=True)[1]
    np.testing.assert_array_equal(_sorted(backward)[0], _sorted(forward)[0])
    # the post-solve polish uses LAPACK, whose roundoff is not permutation-equivariant
    np.testing.assert_allclose(_sorted(backward)[1], _sorted(forward)[1], rtol=5e-8, atol=5e-11)
    np.testing.assert_allclose(backward.z_real_fit[::-1], forward.z_real_fit, rtol=2e-10, atol=2e-12)
    assert backward.resistance == pytest.approx(forward.resistance, rel=2e-10)
    assert backward.inductance == pytest.approx(forward.inductance, rel=2e-10)


def _coefficient_budgets(result):
    """Roundoff budget of each coefficient of ``[L, R, x]`` of a combined fit with R and L.

    The solve is a least-squares fit on the unit-norm columns of C = [A_re; A_im; sqrt(lambda) L], L'L = M.
    A relative rounding error eps in the data or in C moves its coefficients z, in the 2-norm, by at most
    cond(C) eps (|z|_2 + |b|_2), with |b|_2 <= |C|_2 |z|_2 + |residual|_2 of the order of |z|_2 here; one
    coefficient of the fit is z over its column norm. ``conftest.roundoff_budget`` adds the factor 10 n, n the
    number of rows.
    """
    C = np.vstack([result.A_re, result.A_im, np.sqrt(result.lambda_value) * ridge_nnls.penalty_root(result.M)])
    norms = np.linalg.norm(C, axis=0)
    z = norms * np.concatenate([[result.inductance, result.resistance], result.x])
    budget = roundoff_budget(
        z, dimension=C.shape[0], condition_number=np.linalg.cond(C / norms), reference_scale=np.linalg.norm(z)
    )
    return budget / norms


@pytest.mark.parametrize("scale", [1e-9, 10.0, 1e6])
def test_recovery_scales_with_the_impedance_amplitude(scale):
    # None of the factors is a power of two, so the scaled data are rounded: the two runs solve problems that
    # differ by a relative eps and agree to the budget of one solve, not bit for bit.
    # On the legacy grid, whose nodes entry.tau the basis below is evaluated on.
    entry, baseline = _pipeline("1st order", **LEGACY_GRID)
    scaled = _pipeline("1st order", amplitude=scale, **LEGACY_GRID)[1]
    np.testing.assert_array_equal(scaled.out_tau, baseline.out_tau)
    assert baseline.N_RL == 2
    budget = _coefficient_budgets(baseline)
    assert np.max(budget[2:]) < 1e-6 * np.max(baseline.x)  # six orders below the 2 % that this test once allowed
    np.testing.assert_array_less(np.abs(scaled.x - scale * baseline.x), scale * budget[2:])
    assert abs(scaled.inductance - scale * baseline.inductance) <= scale * budget[0]
    assert abs(scaled.resistance - scale * baseline.resistance) <= scale * budget[1]
    # gamma is the nonnegative Gaussian basis times x.
    log_tau, log_out = np.log(entry.tau), np.log(baseline.out_tau)
    basis = rbf_kernels.rbf_eval("Gaussian", log_out[:, None] - log_tau[None, :], baseline.epsilon)
    np.testing.assert_array_less(np.abs(scaled.gamma - scale * baseline.gamma), scale * basis @ budget[2:])


@pytest.mark.parametrize("filename", ["zarc_data.txt", "negami_data.txt"])
def test_measured_spectra_give_a_discretization_independent_drt(filename):
    entry = api.load_eis_file(ROOT / "tutorial" / "data" / "measured" / filename)
    results = [
        api.run_simple(entry, rbf_type=rbf, induct_used=0, cv_type="custom", reg_param=1e-4)
        for rbf in ("Gaussian", "PWL")
    ]
    areas = []
    for result in results:
        tau, gamma = _sorted(result)
        assert gamma.min() >= -1e-8 * gamma.max() and result.resistance >= 0.0
        residual = max(np.abs(result.residual_real).max(), np.abs(result.residual_imag).max())
        assert residual < 0.05 * np.abs(entry.Z_exp).max()
        areas.append(trapezoid(gamma, np.log(tau)))
    assert areas[0] > 0.0 and areas[0] == pytest.approx(areas[1], rel=0.2)
    assert results[0].resistance == pytest.approx(results[1].resistance, rel=0.1, abs=1e-3 * areas[0])
