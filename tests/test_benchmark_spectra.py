"""End-to-end tests on the three benchmark spectra.

Every test runs a whole method through the public API on a noise-free two-RC spectrum, on the measured-style
ZARC spectrum ``zarc_data.txt`` and on the battery spectrum ``LIB_data.txt``, and checks the collocation grid,
the conditioning of the Bayesian band, the flat BHT prior, the lambda selection with and without the
blocked-kf-1se fallback of a lower-end lambda and the inductive discard.
"""

import re
import time

import numpy as np
import pytest
from conftest import ROOT, expected_warnings
from scipy.integrate import trapezoid

from pyDRTtools import api, lambda_selection
from pyDRTtools.exceptions import SolverError
from pyDRTtools.options import LEGACY_GRID

MEASURED = ROOT / "tutorial" / "data" / "measured"
# Z = 5 + 20 / (1 + i 2 pi f 0.002) + 8 / (1 + i 2 pi f 0.2) on 51 frequencies from 10 kHz to 0.1 Hz, without noise.
TWO_RC_FREQ = np.logspace(4.0, -1.0, 51)
TWO_RC_R_INF, TWO_RC_ELEMENTS = 5.0, ((20.0, 2e-3), (8.0, 0.2))
# Nine decades at the ten points per decade of 1/f: three past 1/f_max on the fast side and one past 1/f_min.
CUSTOM_GRID = np.logspace(-7.0, 2.0, 91)
# The default grid of the ridge runs: the 51 nodes 1/(2 pi f) and eight more at their 0.1-decade step, 0.8 decade past 1/(2 pi f_min).
DEFAULT_GRID = 1.0 / (2.0 * np.pi * np.logspace(4.0, -1.8, 59))
GRIDS = {"default": {}, "custom": {"tau_grid": CUSTOM_GRID}}
SCORES = ("s_res_re", "s_res_im", "s_mu_re", "s_mu_im", "s_HD_re", "s_HD_im", "s_JSD_re", "s_JSD_im")
# Convergence warnings of a Bayesian run with 300 retained draws in each of two chains.
SHORT_CHAINS = (r"R-hat is ", r"Bulk ESS is ", r"Tail ESS is ")
EDGE_PEAK = r"The DRT peaks at tau = "
LOWER_END = r"{} selected lambda=\S+ on the lower end of the search interval"
FALLBACK = (
    r"^{} selected lambda=1e-08, the lower end of the search interval \[1e-08, 100\]; "
    r"blocked-kf-1se was used instead\.$"
)
# A fallback beside a flagged fast end of the final fit: the advice to select lambda again on an extended grid.
FALLBACK_GRID = r"The lambda selection fell back, or refused its fallback, and the fast end of the collocation grid"
BAYES = {"NMC_sample": 600, "n_chains": 2, "seed": 1}


@pytest.fixture(scope="module")
def two_rc():
    omega = 2.0 * np.pi * TWO_RC_FREQ
    Z = TWO_RC_R_INF + sum(R / (1.0 + 1j * omega * tau) for R, tau in TWO_RC_ELEMENTS)
    return api.EIS_object(TWO_RC_FREQ, Z.real, Z.imag)


@pytest.fixture(scope="module")
def zarc():
    return api.load_eis_file(MEASURED / "zarc_data.txt")


@pytest.fixture(scope="module")
def lib():
    return api.load_eis_file(MEASURED / "LIB_data.txt")


def _assert_grid(result, grid):
    if grid == "custom":
        np.testing.assert_array_equal(result.tau, CUSTOM_GRID)
    else:  # the measured nodes are kept exactly, the extension to roundoff of its geometric step
        np.testing.assert_allclose(result.tau, DEFAULT_GRID, rtol=1e-12)


def _assert_scores_in_unit_interval(result):
    assert (result.status, result.message) == ("ok", "")
    assert set(result.scores) == set(SCORES)
    for name in SCORES:
        score = np.asarray(result.scores[name], dtype=float)
        assert np.all(np.isfinite(score)) and np.all((score >= 0.0) & (score <= 1.0)), name


def _assert_map_peak_inside_band(result):
    peak = np.argmax(result.simple.gamma)
    assert result.lower_bound[peak] <= result.simple.gamma[peak] <= result.upper_bound[peak]
    assert np.all(result.lower_bound >= 0.0) and np.all(result.lower_bound <= result.upper_bound)
    assert np.isfinite(result.diagnostics["rhat_max"]) and result.diagnostics["ess_bulk_min"] > 0.0


# Synthetic two-RC spectrum


@pytest.mark.parametrize("grid", list(GRIDS))
@pytest.mark.parametrize("rbf_type", ["Gaussian", "PWL"])
def test_two_rc_simple_recovers_both_elements_on_the_default_and_a_custom_grid(two_rc, rbf_type, grid):
    # Without noise mGCV keeps improving towards lambda = 0. The two Debye peaks are not sums of the basis
    # functions, though, and blocked validation of that mismatch selects a larger lambda (4e-5 with the Gaussian
    # basis, 4e-7 with PWL): fallback_on_boundary="auto" selects it.
    with expected_warnings(FALLBACK.format("mGCV")):
        result = api.run_simple(two_rc, rbf_type=rbf_type, **GRIDS[grid])
    _assert_grid(result, grid)
    selection = result.lambda_selection
    assert not selection.at_boundary and selection.effective_method == "blocked-kf-1se"
    assert 1e-8 < result.lambda_value < 1e-4
    assert result.resistance == pytest.approx(TWO_RC_R_INF, abs=0.1)
    # The DRT is on the ascending fine output grid for both bases.
    out_tau, gamma = result.out_tau, result.gamma
    assert out_tau.size == 10 * result.tau.size and np.all(np.diff(out_tau) > 0.0) and np.all(gamma >= 0.0)
    fast = out_tau < 2e-2  # the geometric mean of the two time constants
    for part, (R, tau) in zip((fast, ~fast), TWO_RC_ELEMENTS):
        assert out_tau[part][np.argmax(gamma[part])] == pytest.approx(tau, rel=0.05)
        assert trapezoid(gamma[part], np.log(out_tau[part])) == pytest.approx(R, rel=0.02)
    assert max(np.abs(result.residual_real).max(), np.abs(result.residual_imag).max()) < 0.2


def test_two_rc_bayesian_band_on_a_custom_grid_stays_out_of_both_tails(two_rc):
    with expected_warnings(allowed=SHORT_CHAINS):
        result = api.run_bayesian(
            two_rc, tau_grid=CUSTOM_GRID, cv_type="custom", reg_param=1e-2, induct_used=1, **BAYES
        )
    assert result.simple.N_RL == 2 and result.simple.tau.size == CUSTOM_GRID.size
    assert result.options.burn_in == 300 and result.diagnostics["draws_per_chain"] == 300
    _assert_map_peak_inside_band(result)
    # R_inf and L are held at their MAP values: the fastest basis functions cannot trade against a negative R_inf.
    assert np.max(result.upper_bound[result.out_tau < 1e-4]) < 0.35
    # The noise estimate does not carry the smoothing bias of lambda = 1e-2 into the band past the slowest data.
    assert np.max(result.upper_bound[result.out_tau > 10.0]) < 1.5
    assert result.diagnostics["sigma_n_estimated"] and result.diagnostics["sigma_n"][0] < 0.065


def _negligible_inductance(result):
    """Every BHT run fits L_0; on a spectrum without inductance omega_max L_0 is below 1 % of |Z|."""
    omega_max = 2 * np.pi * result.frequency.max()
    return abs(result.inductance) * omega_max < 0.01 * np.abs(result.b_re + 1j * result.b_im).max()


@pytest.mark.parametrize("grid", list(GRIDS))
def test_two_rc_bht_without_inductance_on_the_default_and_a_custom_grid(two_rc, grid):
    result = api.run_bht_consistency(two_rc, induct_used=0, **GRIDS[grid])
    # BHT keeps the legacy grid 1/f as its default.
    np.testing.assert_array_equal(result.tau, 1.0 / TWO_RC_FREQ if grid == "default" else CUSTOM_GRID)
    assert _negligible_inductance(result)
    assert result.resistance == pytest.approx(TWO_RC_R_INF, abs=0.2)
    _assert_scores_in_unit_interval(result)


# zarc_data.txt: one ZARC arc of 50 Ohm behind 10 Ohm, 81 frequencies from 1 MHz to 10 mHz


@pytest.mark.parametrize("cv_type", ["GCV", "mGCV", "LC"])
def test_zarc_simple_selects_an_interior_lambda(zarc, cv_type):
    result = api.run_simple(zarc, cv_type=cv_type)
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method, selection.at_boundary) == (cv_type, cv_type, False)
    assert 1e-5 < result.lambda_value < 1.0
    assert result.resistance == pytest.approx(10.0, abs=0.1) and result.inductance >= 0.0
    assert trapezoid(result.gamma, np.log(result.out_tau)) == pytest.approx(50.0, abs=0.5)
    assert 5e-3 < result.out_tau[np.argmax(result.gamma)] < 2e-2 and np.all(result.gamma >= 0.0)


@pytest.mark.parametrize("tau_extension", [(0, 0), (2, 1)])
def test_zarc_bayesian_band_on_the_default_and_an_extended_grid(zarc, tau_extension):
    with expected_warnings(allowed=SHORT_CHAINS):
        result = api.run_bayesian(zarc, tau_extension=tau_extension, **BAYES)
    assert (result.simple.tau.size > zarc.freq.size) == any(tau_extension)
    _assert_map_peak_inside_band(result)
    assert result.diagnostics["self_transition_fraction"] < 0.1
    # Faster than the measured grid 1/f there is no process, and the band does not invent one.
    assert np.max(result.upper_bound[result.out_tau < 1.0 / zarc.freq.max()]) < 0.6


def test_zarc_bht_without_inductance(zarc):
    result = api.run_bht_consistency(zarc, induct_used=0)
    assert _negligible_inductance(result) and result.resistance == pytest.approx(10.0, abs=0.1)
    _assert_scores_in_unit_interval(result)
    assert min(result.scores["s_mu_re"], result.scores["s_mu_im"]) > 0.98


# LIB_data.txt: a battery spectrum, 107 frequencies from 1 kHz to 5 mHz, the fastest seven of them inductive


def test_lib_gcv_falls_back_to_blocked_kf_1se_by_default_and_keeps_its_lower_end_without_the_fallback(lib, monkeypatch):
    # The legacy grid 1/f, on which GCV selects the lower end here and the reference fallback lambda was measured.
    calls = []
    blocked_kf_1se = lambda_selection._blocked_kf_1se
    monkeypatch.setattr(lambda_selection, "_blocked_kf_1se", lambda *args: calls.append(args) or blocked_kf_1se(*args))
    with expected_warnings(LOWER_END.format("GCV"), allowed=(EDGE_PEAK,)):
        start = time.perf_counter()
        result = api.run_simple(lib, cv_type="GCV", fallback_on_boundary=False, **LEGACY_GRID)
        elapsed = time.perf_counter() - start
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method, selection.at_boundary) == ("GCV", "GCV", True)
    assert not selection.fallback_reason and result.b_re.size == lib.freq.size == 107
    assert not calls  # no blocked validation without the fallback
    # fallback_on_boundary="auto": blocked validation finds a larger lambda, the reference value 10^-3.6.
    with expected_warnings(FALLBACK.format("GCV"), allowed=(EDGE_PEAK, FALLBACK_GRID)):
        start = time.perf_counter()
        result = api.run_simple(lib, cv_type="GCV", **LEGACY_GRID)
        with_fallback = time.perf_counter() - start
    assert calls
    # Without the fallback no blocked validation runs: 0.16 to 0.20 s against 9.7 to 10.0 s with it, a factor of 50 to
    # 60. The reference is timed in this test, because a limit in seconds fails on a busy machine (0.98 s measured).
    assert elapsed < with_fallback / 5.0
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method, selection.at_boundary) == (
        "GCV",
        "blocked-kf-1se",
        False,
    )
    assert result.lambda_value == pytest.approx(10.0**-3.6, rel=1e-12) and selection.fallback_reason in result.warnings


# mGCV on the default grid is also tested in test_lambda_selection.py, in the default lane.
@pytest.mark.parametrize("cv_type", ["GCV", pytest.param("mGCV", marks=pytest.mark.slow)])
def test_on_the_default_grid_lib_falls_back_as_on_the_legacy_grid(lib, cv_type):
    # The spectrum of the test above on the default grid: GCV and mGCV select inside the interval (measured 6.2e-7
    # and 2.2e-6) and on the legacy grid on its lower end, so "auto" asks blocked-kf-1se, which selects 1e-3 here.
    # Without the fallback the DRT peaks at the slow end of the grid, which warns.
    with expected_warnings(EDGE_PEAK + r"\S+ s, within .* of the slowest collocation time"):
        kept = api.run_simple(lib, cv_type=cv_type, fallback_on_boundary=False)
    with expected_warnings(
        rf"^{cv_type} selected lambda=\S+ on the collocation grid of the run and lambda=1e-08, the lower end of the "
        r"search interval \[1e-08, 100\], on the grid tau = 1/f; blocked-kf-1se was used instead\.$"
    ):
        result = api.run_simple(lib, cv_type=cv_type)
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method, selection.at_boundary) == (
        cv_type,
        "blocked-kf-1se",
        False,
    )
    assert selection.fallback_trigger == "legacy_lower_end" and selection.requested_lambda == kept.lambda_value
    assert 1e-7 < kept.lambda_value < 1e-5 and not kept.lambda_selection.at_boundary
    assert result.lambda_value == pytest.approx(1e-3, rel=1e-12) and selection.fallback_reason in result.warnings


@pytest.mark.parametrize("grid", ["default", "legacy"])
def test_lib_induct_used_2_discards_the_inductive_high_frequency_points(lib, grid):
    # On the legacy grid 1/f mGCV selects inside its interval; on the default grid it selects the lower end of the
    # 100 points kept and falls back to blocked-kf-1se.
    if grid == "legacy":
        with expected_warnings(allowed=(EDGE_PEAK,)):
            result = api.run_simple(lib, induct_used=2, **LEGACY_GRID)
    else:
        with expected_warnings(FALLBACK.format("mGCV")):
            result = api.run_simple(lib, induct_used=2)
        assert result.lambda_selection.effective_method == "blocked-kf-1se"
    assert result.b_re.size == result.b_im.size == result.frequency.size == 100
    np.testing.assert_array_equal(result.frequency, lib.freq[7:])
    assert np.all(lib.Z_double_prime[:7] >= 0.0) and lib.Z_double_prime[7] < 0.0
    assert result.inductance == 0.0 and result.N_RL == 1


def test_lib_bayesian_band_with_a_fitted_inductance(lib):
    # lambda = 2.5e-4 is the blocked-kf-1se selection on this spectrum.
    with expected_warnings(allowed=(*SHORT_CHAINS, EDGE_PEAK)):
        result = api.run_bayesian(lib, induct_used=1, cv_type="custom", reg_param=2.5e-4, **BAYES)
    assert result.simple.N_RL == 2 and 3e-7 < result.simple.inductance < 1e-6
    _assert_map_peak_inside_band(result)
    assert result.diagnostics["self_transition_fraction"] < 0.1


def test_lib_bayesian_at_the_default_lower_end_lambda_falls_back_to_blocked_kf_1se_and_samples(lib):
    # On the legacy grid 1/f mGCV selects the lower end (1e-8) here, where the posterior is nearly unregularized
    # and exact HMC cannot move: fallback_on_boundary="auto" selects with blocked-kf-1se in the one Simple run, at
    # the 2.5e-4 of the band test above, and warns once.
    with expected_warnings(FALLBACK.format("mGCV"), allowed=(*SHORT_CHAINS, EDGE_PEAK, FALLBACK_GRID)) as caught:
        result = api.run_bayesian(lib, induct_used=1, **BAYES, **LEGACY_GRID)
    assert sum(re.search(FALLBACK.format("mGCV"), str(record.message)) is not None for record in caught) == 1
    selection = result.simple.lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "blocked-kf-1se")
    assert result.simple.lambda_value == pytest.approx(10.0**-3.6, rel=1e-12) and not selection.at_boundary
    assert result.options.cv_type == "mGCV" and result.options.fallback_on_boundary == "auto"
    assert selection.fallback_reason in result.warnings
    assert result.simple.N_RL == 2 and 3e-7 < result.simple.inductance < 1e-6
    _assert_map_peak_inside_band(result)


def test_lib_bayesian_at_a_custom_lower_end_lambda_fails_fast_and_keeps_the_map(lib):
    # A lambda fixed by hand is never replaced: at 1e-8 the posterior is nearly unregularized. On the legacy grid
    # 1/f, where a chain has 39 to 71 capped trajectories of its first 100, the run stopped for each of seeds 1 to
    # 20 on Windows and Linux, both stacks each. On the default grid a chain has 29 to 60, and the run stopped for
    # only 4 or 5 of the 20 seeds: seed 1 was one of them.
    with expected_warnings(allowed=(EDGE_PEAK,)):
        with pytest.raises(SolverError, match="could not move|hardly moves") as caught:
            api.run_bayesian(lib, induct_used=1, cv_type="custom", reg_param=1e-8, **BAYES, **LEGACY_GRID)
    assert "cv_type='custom'" in str(caught.value)
    simple = caught.value.details["simple_result"]
    assert simple.lambda_value == 1e-8 and simple.lambda_selection.effective_method == "custom"


def test_a_short_lib_bayesian_at_the_lower_end_lambda_keeps_it_fails_fast_and_keeps_the_map(lib):
    # 39 of the frequencies, too few for blocked validation (40): on the legacy grid 1/f mGCV keeps the lower end
    # and nothing falls back.
    short = api.EIS_object(lib.freq[::2][-39:], lib.Z_prime[::2][-39:], lib.Z_double_prime[::2][-39:])
    with expected_warnings(LOWER_END.format("mGCV"), allowed=(EDGE_PEAK,)):
        with pytest.raises(SolverError, match="could not move|hardly moves") as caught:
            api.run_bayesian(short, induct_used=1, **BAYES, **LEGACY_GRID)
    assert "cv_type='custom'" in str(caught.value)
    selection = caught.value.details["simple_result"].lambda_selection
    assert selection.at_boundary and selection.effective_method == "mGCV" and selection.lambda_ < 1e-6


def test_lib_bht_with_a_fitted_inductance(lib):
    result = api.run_bht_consistency(lib, induct_used=1)
    assert result.frequency.size == 107
    assert 3e-7 < result.inductance < 1e-6 and result.resistance == pytest.approx(0.1125, abs=0.005)
    _assert_scores_in_unit_interval(result)
