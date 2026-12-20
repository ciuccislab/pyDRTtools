"""The Boundary20 spectra: what the collocation grid recovers near and past its fast end.

Every run passes its grid explicitly, so that each test means the same whatever the default grid, except those
of the default grid itself, which pass none.
"""

import csv
import dataclasses
import importlib.util
import os
import re
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from boundary20 import (
    LEGACY_GRID,
    RECOVERED,
    STUDY_OPTIONS,
    STUDY_POINTS_PER_DECADE,
    STUDY_REACH,
    boundary20_cases,
    boundary20_spectrum,
    boundary20_target,
    catchment_area,
    is_recovered,
    study_candidates,
    study_gamma,
    study_status,
    target_catchment,
    target_peak_ratio,
)
from conftest import EPS, ROOT, expected_warnings

from pyDRTtools import api, grid_diagnostics, lambda_selection
from pyDRTtools.grid_diagnostics import CollocationGridWarning
from pyDRTtools.options import RidgeOptions

GUI_DEFAULT = dict(cv_type="custom", reg_param=1e-3)
EXTENDED = dict(tau_mode="1/f", tau_extension=(1.5, 1.5))
ANGULAR = dict(tau_mode="1/(2pi f)", tau_extension=(0.0, 0.0))
# Targets between 1/(2 pi f_max) = 1.59 us and the first legacy node 1/f_max = 10 us (C05 to C17).
GAP_CASES = [f"C{i:02d}" for i in range(5, 18)]
# The strong gap targets, at 101 points and at the two other sampling densities.
STRONG_GAP_CASES = ["C05", "C06", "C07", "C08", "C09", "C15", "C16"]
# Of the gap cases, mGCV on the extended grid misses only these: the 0.01 Ohm target and the noisiest spectrum.
MGCV_MISSED = {"C11", "C14"}
# The two mGCV runs of the default lane, one recovered and one missed; the others take 6 to 30 s each.
MGCV_FAST = {"C13", "C14"}

# The texts of the grid diagnostics these runs raise, as CollocationGridWarning.
EDGE_PEAK = r"The DRT peaks at tau = .* within 2 basis FWHM of the fastest collocation time"
R_INF_SPREAD = r"R_inf = .* at lambda = .*: its spread"
FAST_MASS = r"% of the polarization resistance is carried by basis functions centred faster than"
FAST_LEVEL = r"The DRT has not decayed at the fastest collocation time \(\S+ s\), where its coefficient is "
# The same two on a grid that reaches 1/(2 pi f_max) = 1.59 us, which open with that limit instead.
EDGE_PEAK_AT_LIMIT = (
    r"The DRT peaks at the fast limit of the measured band, 1/\(2 pi f_max\) = 1\.59e-06 s: at tau = .* within 2 basis "
    r"FWHM of the fastest collocation time"
)
FAST_LEVEL_AT_LIMIT = (
    r"The DRT has not decayed at the fast limit of the measured band, 1/\(2 pi f_max\) = 1\.59e-06 s: at the fastest "
    r"collocation time \(\S+ s\) its coefficient is "
)
# mGCV of these noise-free spectra ends on the lower end of its lambda interval (a RuntimeWarning).
LOWER_END = r"mGCV selected lambda=\S+,? (the|on the) lower end of the search interval"
# On the default grid, an interior mGCV selection whose counterpart on the legacy grid lies on the lower end.
LEGACY_LOWER_END = (
    r"^mGCV selected lambda=\S+ on the collocation grid of the run and lambda=\S+, the lower end of the search "
    r"interval \[\S+, \S+\], on the grid tau = 1/f; blocked-kf-1se was used instead\.$"
)
# The grid comparison on its own, and the sentence of a lambda fallback beside a flagged fast end.
GRID_COMPARISON = r"^Grid comparison: A refit at the same lambda and basis width on the grid continued by 1 decade "
FALLBACK_GRID = r"The lambda selection fell back, or refused its fallback, and the fast end of the collocation grid"
# The run note of the peaks that move or vanish between lambda / 10, lambda and 10 lambda, one for all of them.
LAMBDA_NOTE = "Lambda sensitivity: "
# The reason that the remedy of a flagged fast end of the 1/f grid gives for its 0.8 decades.
REACHES_WINDOW = ": the grid then reaches 1/(2 pi f_max), the fastest time the data constrain."
# What a flagged fast end of a grid that reaches 1/(2 pi f_max) = 1.59 us says instead of a remedy: of a peak there,
# or of a DRT that has not decayed there; then the possible causes, none of them asserted.
BAND_LIMIT = (
    r"The grid already reaches 1/\(2 pi f_max\), the fastest time the data constrain, so the data fix neither R_inf "
    r"nor (the position of the fastest peak|the fast end of the DRT)\. "
)
BAND_LIMIT_CAUSES = (
    "Possible causes are a broad relaxation tail, truncation of the measured band at f_max with resistance "
    "moved into R_inf, or a fast process at or beyond 1/(2 pi f_max) that the data do not resolve; measuring to "
    "higher frequencies tells them apart."
)


# the fixtures


def test_the_twenty_cases_and_their_spectra():
    cases = boundary20_cases()
    assert list(cases) == [f"C{i:02d}" for i in range(1, 21)]
    for case_id, case in cases.items():
        entry = boundary20_spectrum(case_id)
        assert entry.freq.size == case["n_points"]
        assert entry.freq.max() == pytest.approx(case["f_max_Hz"], rel=1e-15)
        assert entry.freq.min() == pytest.approx(case["f_min_Hz"], rel=1e-15)
        if case["noise_sd_per_component_ohm"] == 0.0:
            assert np.all(entry.Z_double_prime < 0.0)
            # A sum of RC elements: Z' lies between R_inf and R_inf + sum R, and falls with frequency.
            total = case["R_inf_ohm"] + sum(c["R_ohm"] for c in case["components"])
            assert np.all((entry.Z_prime > case["R_inf_ohm"]) & (entry.Z_prime < total))
            assert np.all(np.diff(entry.Z_prime[np.argsort(entry.freq)]) < 0.0)


def test_the_noisy_cases_are_read_from_their_copies():
    for case_id in ("C12", "C13", "C14"):
        entry = boundary20_spectrum(case_id)
        assert entry.freq.size == 101
        # The noisy C10: the same circuit; its spectrum deviates from C10 by the noise only.
        exact = boundary20_spectrum("C10")
        # The CSV keeps 17 digits of the generator's frequencies; its logspace and ours differ by an ulp or two.
        np.testing.assert_allclose(entry.freq, exact.freq, rtol=4 * EPS, atol=0.0)
        sd = boundary20_cases()[case_id]["noise_sd_per_component_ohm"]
        residual = np.concatenate([entry.Z_prime - exact.Z_prime, entry.Z_double_prime - exact.Z_double_prime])
        # 202 normal draws: their sample SD lies within 25 % of sd except with probability about 1e-6.
        assert np.std(residual) == pytest.approx(sd, rel=0.25)


@pytest.mark.parametrize("bump", [0.005, 0.02])
def test_target_peak_ratio_counts_end_maxima_and_prominent_bumps_only(bump):
    # C06, R_target = 10 Ohm: a DRT that falls from its first point, plus a narrow bump at the true 2.5 us
    # whose prominence is the given fraction of the reference height (the falling curve is below 1e-40 there).
    tau = np.logspace(-7.0, -3.0, 401)
    epsilon = 1.0
    reference = boundary20_target("C06")["R_ohm"] * epsilon / np.sqrt(np.pi)
    gamma = reference * (
        np.exp(-((np.log(tau / 1e-7) / 0.3) ** 2)) + bump * np.exp(-((np.log(tau / 2.5e-6) / 0.05) ** 2))
    )
    result = SimpleNamespace(out_tau=tau, gamma=gamma, epsilon=epsilon)
    ratio = target_peak_ratio(result, "C06")
    if bump < 0.01:  # only the end maximum counts, at 1e-7 s
        assert ratio == pytest.approx(1e-7 / 2.5e-6, rel=1e-12)
    else:  # the bump, within half a step (0.01 decade) of out_tau
        assert abs(np.log10(ratio)) <= 0.005
    assert np.isnan(target_peak_ratio(SimpleNamespace(out_tau=tau, gamma=np.zeros_like(tau), epsilon=1.0), "C06"))


# the study's own rule (study_status, catchment_area): maxima of the model on a dense grid, in the truth catchment

LOW_LAMBDA = dict(cv_type="custom", reg_param=1e-5)


def test_the_truth_catchment_ends_at_the_geometric_midpoints_to_the_neighbouring_times():
    assert target_catchment("C01") == (0.0, np.inf)  # one RC
    # C17: 2.5 us beside 20 us; C02: 100 us beside 10 ms. Each target is the fastest: its catchment starts at 0.
    assert target_catchment("C17") == pytest.approx((0.0, np.sqrt(2.5e-6 * 2e-5)), rel=EPS, abs=0.0)
    assert target_catchment("C02") == pytest.approx((0.0, 1e-3), rel=EPS, abs=0.0)


@pytest.mark.parametrize(
    ("case_id", "workflow", "grid", "status", "count"),
    [
        ("C01", GUI_DEFAULT, {}, "recovered", 1),
        ("C10", GUI_DEFAULT, LEGACY_GRID, "displaced", 1),
        ("C14", LOW_LAMBDA, {}, "multiple", 2),
        ("C11", GUI_DEFAULT, LEGACY_GRID, "unresolved", 0),
    ],
    ids=["C01-default-1e-3", "C10-legacy-1e-3", "C14-default-1e-5", "C11-legacy-1e-3"],
)
def test_the_study_rule_gives_each_status(case_id, workflow, grid, status, count):
    with expected_warnings(allowed=(GRID_COMPARISON,)):
        result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, **workflow, **grid)
    tau, gamma = study_gamma(result)
    # The dense grid: at least 2000 points per decade, 8 / epsilon in ln tau past each end of the collocation grid.
    assert np.max(np.diff(np.log10(tau))) <= 1.0 / STUDY_POINTS_PER_DECADE
    reach = STUDY_REACH / result.epsilon
    assert np.log(tau[0]) == pytest.approx(np.log(result.tau.min()) - reach, rel=EPS, abs=10 * EPS)
    assert np.log(tau[-1]) == pytest.approx(np.log(result.tau.max()) + reach, rel=EPS, abs=10 * EPS)
    candidates = study_candidates(result, case_id)
    measured, ratio = study_status(result, case_id)
    assert (measured, candidates.size) == (status, count)
    true_tau = boundary20_target(case_id)["tau_s"]
    step = 1.0 / STUDY_POINTS_PER_DECADE
    if status == "recovered":  # measured at 0.9996 times the true 100 us
        assert abs(np.log10(ratio)) <= RECOVERED
    elif status == "displaced":  # the 0.1 Ohm target piles up at the first node, 1/f_max = 10 us: four times its time
        assert abs(np.log10(ratio * true_tau / result.tau.min())) <= step
    elif status == "multiple":  # measured at 3.18 us, the higher, and at the first node, 1/(2 pi f_max) = 1.59 us
        assert ratio == candidates[0] / true_tau and abs(np.log10(candidates[1] / result.tau.min())) <= step
        assert np.interp(candidates[0], tau, gamma) > np.interp(candidates[1], tau, gamma)
    else:  # no counted maximum faster than the midpoint to the 10 Ohm RC (158 us), and no resistance there: the
        # nonzero coefficients start at 5.6 ms (measured), where erf has reached -1 in double precision.
        assert np.isnan(ratio)
        assert catchment_area(result, case_id) == 0.0


def test_the_catchment_area_is_the_exact_integral_of_the_model():
    # C01, one RC: its catchment is the whole axis, where each Gaussian holds sqrt(pi) / epsilon.
    result = api.run_simple(boundary20_spectrum("C01"), **STUDY_OPTIONS, **GUI_DEFAULT)
    whole = np.sqrt(np.pi) / result.epsilon * result.x.sum()
    # Two sums of 117 nonnegative terms, the erf weights each within a few ulps of sqrt(pi) / epsilon.
    assert catchment_area(result, "C01") == pytest.approx(whole, rel=10 * result.x.size * EPS, abs=0.0)
    # Measured: 10.07 Ohm of the true 10.
    assert catchment_area(result, "C01") == pytest.approx(10.0, rel=0.01)


def test_the_study_rule_agrees_with_the_study_on_c06():
    # The study (protocol.json, Boundary20_All_Results.csv) on the legacy grid at lambda = 1e-3: displaced at 4.00
    # times the true time, 4.99 Ohm in the catchment and R_inf 7.256 Ohm (as quoted, to the last digit given).
    with expected_warnings(EDGE_PEAK, allowed=(R_INF_SPREAD,)):
        result = api.run_simple(boundary20_spectrum("C06"), **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID)
    status, ratio = study_status(result, "C06")
    assert status == "displaced" and ratio == pytest.approx(4.00, abs=5e-3)
    assert catchment_area(result, "C06") == pytest.approx(4.99, abs=5e-3)
    assert result.resistance == pytest.approx(7.256, abs=5e-4)


def test_the_study_rule_rejects_a_target_beside_a_second_maximum_that_the_nearest_maximum_recovers():
    # C14 on 1/f extended by 1.5 decades at lambda = 1e-3: maxima at 0.43 us and at 2.24 us, 0.90 times the true
    # 2.5 us. The nearest maximum recovers the target; the study's rule counts both and calls it multiple.
    with expected_warnings(allowed=(FAST_MASS, R_INF_SPREAD)):
        result = api.run_simple(boundary20_spectrum("C14"), **STUDY_OPTIONS, **GUI_DEFAULT, **EXTENDED)
    assert is_recovered(target_peak_ratio(result, "C14"))
    assert study_status(result, "C14")[0] == "multiple" and study_candidates(result, "C14").size == 2


# legacy grid (1/f, not extended), lambda = 1e-3


@pytest.mark.parametrize("case_id", ["C01", "C03", "C18"])
def test_the_legacy_grid_recovers_targets_inside_it_silently(case_id):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID)
    assert is_recovered(target_peak_ratio(result, case_id))
    assert result.edge_peak is False
    assert [str(record.message) for record in caught] == [] and result.warnings == ()


def test_the_legacy_grid_pins_a_gap_target_to_its_first_node():
    with expected_warnings(EDGE_PEAK, allowed=(R_INF_SPREAD,)):
        result = api.run_simple(boundary20_spectrum("C06"), **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID)
    true_tau = boundary20_target("C06")["tau_s"]
    ratio = target_peak_ratio(result, "C06")
    # The peak sits at the first node, 1/f_max = 1e-5 s, four times the true 2.5 us: within one step of out_tau.
    assert result.tau.min() == pytest.approx(1e-5, rel=1e-15)
    out_step = np.max(np.abs(np.diff(np.log10(result.out_tau))))
    assert abs(np.log10(ratio * true_tau / result.tau.min())) <= out_step
    # R_inf takes up most of the 10 Ohm the grid cannot hold: 7.256 Ohm for a true 2 Ohm (rounded to 1 mOhm).
    assert result.resistance == pytest.approx(7.256, abs=5e-4)
    assert result.edge_peak is True
    # The extension that reaches 1/(2 pi f_max), not a full decade.
    assert result.suggested_tau_extension == (0.8, 0.0)


@pytest.mark.parametrize("case_id", GAP_CASES)
def test_the_legacy_grid_recovers_no_gap_target(case_id):
    # The weak targets beside 10 Ohm (C10, C12 to C14) raise only the grid comparison.
    with expected_warnings(allowed=(EDGE_PEAK, FAST_LEVEL, R_INF_SPREAD, GRID_COMPARISON)):
        result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID)
    assert not is_recovered(target_peak_ratio(result, case_id))


# grids that cover the gap, lambda = 1e-3


@pytest.mark.parametrize("case_id", STRONG_GAP_CASES)
def test_the_extended_grid_recovers_the_strong_gap_targets(case_id):
    with expected_warnings(allowed=(FAST_MASS, R_INF_SPREAD)):
        result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, **GUI_DEFAULT, **EXTENDED)
    assert is_recovered(target_peak_ratio(result, case_id))


def test_accepting_the_suggested_extension_recovers_a_gap_target():
    # C06 on the legacy grid suggests (0.8, 0); on that grid the 2.5 us target is recovered (measured at 2.37 us).
    entry = boundary20_spectrum("C06")
    with expected_warnings(EDGE_PEAK, allowed=(R_INF_SPREAD,)):
        first = api.run_simple(entry, **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID)
    assert not is_recovered(target_peak_ratio(first, "C06"))
    # The target lies 0.2 decades from the new first node, 1.58 us: the edge peak and the fast mass still warn.
    with expected_warnings(EDGE_PEAK_AT_LIMIT, FAST_MASS, allowed=(R_INF_SPREAD,)):
        second = api.run_simple(
            entry, **STUDY_OPTIONS, **GUI_DEFAULT, tau_mode="1/f", tau_extension=first.suggested_tau_extension
        )
    assert second.options.tau_extension == (0.8, 0.0)
    assert second.tau.min() <= 1.0 / (2.0 * np.pi * entry.freq.max())
    assert is_recovered(target_peak_ratio(second, "C06"))
    # That grid reaches 1/(2 pi f_max): the flagged fast end gets no further extension.
    assert second.suggested_tau_extension is None
    [edge] = [text for text in second.warnings if re.search(EDGE_PEAK_AT_LIMIT, text)]
    assert re.search(BAND_LIMIT, edge) and "tau_extension=" not in edge


@pytest.mark.parametrize("case_id", STRONG_GAP_CASES)
def test_the_angular_grid_recovers_the_strong_gap_targets(case_id):
    # C16's 2.5 us target lies 0.2 decades from the first node, 1.59 us: gamma there is 8 % of its largest value.
    with expected_warnings(allowed=(EDGE_PEAK_AT_LIMIT, FAST_LEVEL_AT_LIMIT, R_INF_SPREAD)):
        result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, **GUI_DEFAULT, **ANGULAR)
    assert is_recovered(target_peak_ratio(result, case_id))


# mGCV (fallback_on_boundary="auto") on the extended grid


@pytest.mark.parametrize(
    "case_id", [case if case in MGCV_FAST else pytest.param(case, marks=pytest.mark.slow) for case in GAP_CASES]
)
def test_mgcv_on_the_extended_grid_recovers_all_but_the_weakest_gap_targets(case_id):
    # On the noisiest spectrum (C14) mGCV's small lambda trades R_inf against mass past 1/(2 pi f_max): the refit one
    # decade further moves 5.4 % of it, and the grid comparison warns.
    with expected_warnings(allowed=(LOWER_END, FAST_MASS, GRID_COMPARISON)):
        result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, cv_type="mGCV", **EXTENDED)
    assert is_recovered(target_peak_ratio(result, case_id)) is (case_id not in MGCV_MISSED)


# the default grid (1/(2 pi f), extended 0.8 decades toward slow times), no grid option passed

# The gap targets that the default grid recovers at lambda = 1e-3: the strong ones (measured 7 of 13; none on the
# legacy grid). The weak ones beside 10 Ohm (C10 to C14) and C17, merged with its 20 us neighbour, are missed.
DEFAULT_GRID_RECOVERED = {"C05", "C06", "C07", "C08", "C09", "C15", "C16"}
# Under mGCV the default grid misses only these, as the 1.5-decade extension of the legacy grid does (measured 11 of
# 13).
DEFAULT_GRID_MGCV_MISSED = {"C11", "C14"}


def _default_grid_recovered(workflow, allowed):
    """The gap cases whose target a run with ``workflow`` and no grid option recovers."""
    recovered = set()
    for case_id in GAP_CASES:
        with expected_warnings(allowed=allowed):
            result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, **workflow)
        assert (result.options.tau_mode, result.options.tau_extension) == ("1/(2pi f)", (0.0, 0.8))
        if is_recovered(target_peak_ratio(result, case_id)):
            recovered.add(case_id)
    return recovered


def test_the_default_grid_recovers_seven_of_the_thirteen_gap_targets_at_lambda_1e_3():
    allowed = (EDGE_PEAK_AT_LIMIT, FAST_LEVEL_AT_LIMIT, R_INF_SPREAD, GRID_COMPARISON)
    recovered = _default_grid_recovered(GUI_DEFAULT, allowed=allowed)
    assert recovered == DEFAULT_GRID_RECOVERED and len(recovered) == 7


@pytest.mark.slow  # 13 mGCV runs of 6 to 25 s each
def test_the_default_grid_recovers_eleven_of_the_thirteen_gap_targets_under_mgcv():
    # C13 selects inside the interval (5.6e-7) and on the lower end of the legacy grid, so "auto" falls back to the
    # blocked-kf-1se lambda 6.3e-7 (measured), which still recovers its target.
    allowed = (LOWER_END, LEGACY_LOWER_END, EDGE_PEAK_AT_LIMIT, FAST_LEVEL_AT_LIMIT, FALLBACK_GRID, GRID_COMPARISON)
    recovered = _default_grid_recovered(dict(cv_type="mGCV"), allowed=allowed)
    assert recovered == set(GAP_CASES) - DEFAULT_GRID_MGCV_MISSED and len(recovered) == 11


def test_the_default_grid_has_117_nodes_from_the_fastest_constrained_time_on_101_frequencies():
    entry = boundary20_spectrum("C06")
    # The 2.5 us target lies 0.2 decades from the first node: recovered, and flagged.
    with expected_warnings(EDGE_PEAK_AT_LIMIT):
        result = api.run_simple(entry, **STUDY_OPTIONS, **GUI_DEFAULT)
    # 101 nodes from 1/(2 pi f_max) and 16 steps of 0.05 decades past the slowest: 161 with the (1.5, 1.5) extension.
    assert result.tau.size == 117
    assert result.tau.min() == pytest.approx(1.0 / (2.0 * np.pi * entry.freq.max()), rel=1e-14)
    assert result.tau.max() >= 1.0 / entry.freq.min()


# a fast end at the band limit: the default grid, and the 1/f grid extended by 0.8 decades, reach 1/(2 pi f_max)

# Flagged at lambda = 1e-3 on the default grid: the recovered C06 to C09, C15 and C16, C17 (merged with its 20 us
# neighbour) and C19 (1 us, beyond the band).
BAND_LIMIT_FLAGGED = ["C06", "C07", "C08", "C09", "C15", "C16", "C17", "C19"]
# Of these, the comparison moves 6.2 to 90 % past the first node, which warns on a grid short of the limit.
BAND_LIMIT_COMPARISON_WOULD_WARN = {"C06", "C07", "C08", "C17", "C19"}


@pytest.mark.parametrize("case_id", BAND_LIMIT_FLAGGED)
def test_the_default_grid_flags_a_fast_end_at_the_band_limit_without_an_extension(case_id):
    entry = boundary20_spectrum(case_id)
    with expected_warnings(f"{EDGE_PEAK_AT_LIMIT}|{FAST_LEVEL_AT_LIMIT}", allowed=(R_INF_SPREAD,)) as caught:
        result = api.run_simple(entry, **STUDY_OPTIONS, **GUI_DEFAULT)
    assert grid_diagnostics.reaches_band_limit(result.tau, entry.freq)
    assert result.edge_peak is True and result.suggested_tau_extension is None
    [edge] = [str(r.message) for r in caught if str(r.message).startswith("The DRT ")]
    # Its own opening: the DRT is high at the limit of the band, and nothing is said to be cut off.
    assert re.match(f"{EDGE_PEAK_AT_LIMIT}|{FAST_LEVEL_AT_LIMIT}", edge) and "cut off" not in edge
    sensitivity = result.grid_sensitivity
    assert re.search(BAND_LIMIT, edge) and "tau_extension=" not in edge
    # The comparison's numbers join the warning, with R_inf of the run and of the refit, quoted there only; the
    # comparison itself never warns at the band limit.
    sentence = grid_diagnostics.grid_sensitivity_sentence(sensitivity)
    assert f"R_inf changes from {result.resistance:.4g} to {sensitivity.resistance[1]:.4g} Ohm." in sentence
    # R_inf: changed by the refit, not fixed by the data, one of the possible causes; its values only in the
    # comparison, which comes before the closing sentences.
    assert f"{sentence} The grid already reaches" in edge and edge.count("R_inf") == 3 and "in this run" not in edge
    assert edge.endswith(BAND_LIMIT_CAUSES)
    assert sensitivity.level == "note"
    graded = grid_diagnostics.grid_sensitivity_level(sensitivity.moved_fraction[0], sensitivity.peak_shift_decades)
    assert (graded == "warning") is (case_id in BAND_LIMIT_COMPARISON_WOULD_WARN)
    assert not [text for text in result.warnings if text.startswith("Grid comparison")]


@pytest.mark.parametrize("case_id", ["C06", "C07", "C08", "C09", "C14", "C15", "C16", "C17"])
def test_the_extension_to_the_band_limit_leaves_no_fast_suggestion(case_id):
    # On 1/f extended by 0.8 decades these targets lie 0.2 decades from the new first node, 1.58 us, and their fast
    # end is flagged again (C14 by the comparison alone), but no further fast extension is suggested.
    entry = boundary20_spectrum(case_id)
    with expected_warnings(allowed=(EDGE_PEAK_AT_LIMIT, FAST_LEVEL_AT_LIMIT, FAST_MASS, R_INF_SPREAD)):
        result = api.run_simple(entry, **STUDY_OPTIONS, **GUI_DEFAULT, tau_mode="1/f", tau_extension=(0.8, 0.0))
    assert grid_diagnostics.reaches_band_limit(result.tau, entry.freq)
    assert result.grid_sensitivity.level != "warning"
    assert result.suggested_tau_extension is None
    assert result.edge_peak is (case_id != "C14")


# the fast end level (grid_diagnostics.edge_level) on the legacy grid

MGCV = dict(cv_type="mGCV")


@pytest.mark.parametrize(("case_id", "workflow"), [("C17", GUI_DEFAULT), ("C06", MGCV)], ids=["C17-1e-3", "C06-mGCV"])
def test_a_drt_that_has_not_decayed_at_the_first_node_warns_without_a_peak_there(case_id, workflow):
    # C17: the 2.5 us target merges with the 10 Ohm RC at 20 us; C06 under mGCV's fallback lambda (6.3): no local
    # maximum near the first node, but gamma there is 59 % and 69 % of its largest value. C06's lambda comes from
    # the fallback, which adds its sentence to a flagged fast end.
    with expected_warnings(FAST_LEVEL, allowed=(LOWER_END, R_INF_SPREAD, FALLBACK_GRID)) as caught:
        result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, **workflow, **LEGACY_GRID)
    [edge] = [
        str(r.message)
        for r in caught
        if r.category is CollocationGridWarning and not re.search(f"{R_INF_SPREAD}|{FALLBACK_GRID}", str(r.message))
    ]
    assert re.match(FAST_LEVEL, edge) and "(1e-05 s)" in edge and "peaks at" not in edge
    assert f"{100 * result.edge_level[0]:.1f} % of the largest" in edge
    # The grid comparison of the same end warns too (C17 moves 6.6 %, C06 77 %): its numbers join this warning.
    assert "the collocation grid may cut off a faster process. A refit at the same lambda and basis width" in edge
    assert edge.endswith("Extend it with tau_extension=(0.8, 0)" + REACHES_WINDOW)
    assert result.edge_level[0] >= grid_diagnostics.EDGE_LEVEL_MIN_FRACTION
    assert result.edge_peak is True
    assert result.suggested_tau_extension == (0.8, 0.0)
    # As for an edge peak, the lambda sensitivity solves run.
    assert result.lambda_sensitivity is not None
    assert edge in result.warnings


@pytest.mark.parametrize(
    ("case_id", "workflow"),
    [
        ("C01", GUI_DEFAULT),
        ("C03", GUI_DEFAULT),
        ("C18", GUI_DEFAULT),
        ("C01", MGCV),
        pytest.param("C03", MGCV, marks=pytest.mark.slow),
        pytest.param("C18", MGCV, marks=pytest.mark.slow),
    ],
)
def test_a_drt_that_has_decayed_at_the_first_node_is_not_flagged(case_id, workflow):
    with expected_warnings(allowed=(LOWER_END,)) as caught:
        result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, **workflow, **LEGACY_GRID)
    assert [r for r in caught if r.category is CollocationGridWarning] == []
    assert result.edge_level[0] == 0.0
    assert result.edge_peak is False and result.suggested_tau_extension is None


@pytest.mark.parametrize("workflow", [GUI_DEFAULT, dict(cv_type="custom", reg_param=1e-5), MGCV])
def test_noise_does_not_raise_the_fast_end_of_an_interior_drt(workflow):
    # C01's circuit plus Gaussian noise of SD 0.02 Ohm on both parts.
    exact = boundary20_spectrum("C01")
    noise = np.random.default_rng(20261124).normal(0.0, 0.02, (2, exact.freq.size))
    entry = api.EIS_object(exact.freq, exact.Z_prime + noise[0], exact.Z_double_prime + noise[1], imaginary="Zpp")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = api.run_simple(entry, **STUDY_OPTIONS, **workflow, **LEGACY_GRID)
    assert result.edge_level[0] < grid_diagnostics.EDGE_LEVEL_MIN_FRACTION
    assert result.edge_peak is False
    assert [r for r in caught if r.category is CollocationGridWarning] == []


# the grid comparison (grid_diagnostics.grid_sensitivity) on the legacy grid

# 0.1 Ohm beside 10 Ohm, noise-free and with noise SD 0.001, 0.005 and 0.02 Ohm: a first-node pile-up of 0.5 to 1 %
# of the largest gamma, too small for the edge peak and the end level.
WEAK_CUT_OFF = ["C10", "C12", "C13", "C14"]


def _noisy_interior(sd):
    """C01's circuit plus Gaussian noise of SD ``sd`` on both parts, as in the fast end level test above."""
    exact = boundary20_spectrum("C01")
    noise = np.random.default_rng(20261124).normal(0.0, sd, (2, exact.freq.size))
    return api.EIS_object(exact.freq, exact.Z_prime + noise[0], exact.Z_double_prime + noise[1], imaginary="Zpp")


@pytest.mark.parametrize(
    ("case_id", "workflow"),
    [(case, GUI_DEFAULT) for case in WEAK_CUT_OFF]
    + [
        (case, MGCV) if case in {"C10", "C14"} else pytest.param(case, MGCV, marks=pytest.mark.slow)
        for case in WEAK_CUT_OFF
    ],
    ids=[f"{case}-1e-3" for case in WEAK_CUT_OFF] + [f"{case}-mGCV" for case in WEAK_CUT_OFF],
)
def test_a_weak_process_cut_off_by_the_grid_warns_from_the_comparison(case_id, workflow):
    # Measured: 1.0 to 1.2 % of the refit's polarization resistance moves faster than 10 us, and the first-node
    # peak moves 0.49 to 0.88 decades, to 1.3 to 3.2 us (the true time is 2.5 us).
    with expected_warnings(GRID_COMPARISON, allowed=(LOWER_END, FALLBACK_GRID)) as caught:
        result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, **workflow, **LEGACY_GRID)
    sensitivity = result.grid_sensitivity
    assert sensitivity.level == "warning"
    assert 0.008 <= sensitivity.moved_fraction[0] <= 0.015
    assert sensitivity.moved_fraction[1] == 0.0
    assert sensitivity.peak_shift_decades > grid_diagnostics.GRID_CHECK_PEAK_SHIFT_DECADES
    # The pile-up sits at the first node, 1e-5 s, within one output step; the refit puts the peak faster.
    out_step = np.max(np.abs(np.diff(np.log10(result.out_tau))))
    assert abs(np.log10(sensitivity.fast_peak_tau / 1e-5)) <= out_step
    assert sensitivity.refit_peak_tau < sensitivity.fast_peak_tau
    assert sensitivity.decades == pytest.approx((1.0, 1.0), abs=1e-12) and sensitivity.tau_extension == (1.0, 1.0)
    # Neither of the other two criteria flags these fits: the comparison alone suggests the extension.
    assert result.edge_peak is False
    assert result.suggested_tau_extension == (0.8, 0.0)
    [message] = [str(r.message) for r in caught if re.search(GRID_COMPARISON, str(r.message))]
    assert [r.category for r in caught if str(r.message) == message] == [CollocationGridWarning]
    assert message in result.warnings
    for number in (
        f"{sensitivity.moved_resistance[0]:.3g} Ohm ({100 * sensitivity.moved_fraction[0]:.1f} %",
        "faster than 1e-05 s",
        f"from {sensitivity.fast_peak_tau:.3g} s to {sensitivity.refit_peak_tau:.3g} s",
        f"R_inf changes from {result.resistance:.4g} to {sensitivity.resistance[1]:.4g} Ohm",
    ):
        assert number in message
    assert message.endswith(
        "The collocation grid may cut off a faster process. Extend it with tau_extension=(0.8, 0)" + REACHES_WINDOW
    )
    # The first-node peak vanishes at 10 lambda: the peak stability notes it, the only note of these runs.
    assert [note for note in result.notes if not note.startswith(LAMBDA_NOTE)] == []


@pytest.mark.parametrize("case_id", WEAK_CUT_OFF)
def test_the_default_grid_notes_a_weak_process_at_the_band_limit(case_id, caplog):
    # On the default grid the refit moves 0.74 to 1.5 % past 1/(2 pi f_max): resistance traded against R_inf beyond
    # the band, a note. C14's fastest peak also moves 0.14 decades, which warns on a grid short of the limit.
    entry = boundary20_spectrum(case_id)
    with warnings.catch_warnings(record=True) as caught, caplog.at_level("INFO", logger="pyDRTtools.simple_run"):
        warnings.simplefilter("always")
        on = api.run_simple(entry, **STUDY_OPTIONS, **GUI_DEFAULT)
        off = api.run_simple(entry, **STUDY_OPTIONS, **GUI_DEFAULT, grid_check=False)
    assert [str(record.message) for record in caught] == [] and on.warnings == off.warnings == ()
    sensitivity = on.grid_sensitivity
    assert sensitivity.level == "note" and on.suggested_tau_extension is None and on.edge_peak is False
    assert grid_diagnostics.GRID_CHECK_NOTE_FRACTION <= sensitivity.moved_fraction[0] < 0.02
    graded = grid_diagnostics.grid_sensitivity_level(sensitivity.moved_fraction[0], sensitivity.peak_shift_decades)
    assert (graded == "warning") is (case_id == "C14")
    [note] = [text for text in on.notes if text.startswith("Grid comparison")]
    assert note in caplog.messages
    # The missed target piles up within the edge-peak reach of the first node: the note says that the data do not
    # resolve where (test_a_weak_peak_at_the_band_limit_is_noted_as_unresolved).
    assert sensitivity.fast_peak_tau is not None
    assert note.endswith(
        "The grid already reaches 1/(2 pi f_max) = 1.59e-06 s, the fastest time the data constrain: this is resistance "
        "that a longer grid moves beyond the measured band, traded against R_inf, not a sign of a grid that is too "
        f"short, and it does not warn. {grid_diagnostics.band_limit_peak_sentence(sensitivity.fast_peak_tau)}"
    )
    # Switching the comparison off removes its note, and nothing else.
    assert tuple(text for text in on.notes if text != note) == off.notes
    assert (off.resistance, off.lambda_value, off.suggested_tau_extension) == (on.resistance, on.lambda_value, None)
    np.testing.assert_array_equal(off.gamma, on.gamma)


# The sentence that the note of a grid comparison at the band limit adds for a fastest peak at the fast end.
UNRESOLVED_PEAK = "The fastest peak of the DRT, at "


def test_a_weak_peak_at_the_band_limit_is_noted_as_unresolved():
    # C10: the 0.1 Ohm target at 2.5 us peaks at 1.66 us, 0.66 times its true time and 0.018 decades from the first
    # node, 1.59 us; at lambda = 1e-5 and under mGCV it is recovered within 0.1 decades.
    entry = boundary20_spectrum("C10")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = api.run_simple(entry, **STUDY_OPTIONS, **GUI_DEFAULT)
    assert [str(record.message) for record in caught] == [] and result.warnings == ()
    # The fastest peak of the comparison is the missed target (a product and a quotient: two roundings apart).
    peak, ratio = result.grid_sensitivity.fast_peak_tau, target_peak_ratio(result, "C10")
    assert peak / boundary20_target("C10")["tau_s"] == pytest.approx(ratio, rel=2 * EPS, abs=0.0)
    assert not is_recovered(ratio)
    fwhm = grid_diagnostics.basis_fwhm_log_tau("Gaussian", result.epsilon, result.tau)
    assert np.log(peak / result.tau.min()) <= grid_diagnostics.edge_peak_reach(result.tau, fwhm)[0]
    # It stands for 0.98 % of the polarization resistance (measured), near the target's 0.1 of 10.1 Ohm (0.99 %).
    assert result.grid_sensitivity.fast_peak_share == pytest.approx(0.0098, abs=5e-4)
    [note] = [text for text in result.notes if text.startswith("Grid comparison")]
    assert note.endswith(
        "and it does not warn. The fastest peak of the DRT, at 1.66e-06 s, lies at this limit, so its position is set "
        "by the regularization and the end of the grid as much as by the data: a smaller lambda or an automatic lambda "
        "selection may resolve it."
    )
    assert note.count(UNRESOLVED_PEAK) == 1


@pytest.mark.parametrize("case_id", ["C01", "C03", "C18"])
def test_a_peak_inside_the_band_is_not_noted_as_unresolved(case_id):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, **GUI_DEFAULT)
    assert [str(record.message) for record in caught] == [] and result.warnings == ()
    assert result.grid_sensitivity.fast_peak_tau is None
    assert not [note for note in result.notes if UNRESOLVED_PEAK in note]


def test_a_process_past_the_band_limit_warns_that_the_data_do_not_determine_r_inf():
    # C19: 10 Ohm at 1 us, faster than the first node, 1.59 us. The DRT peaks at 1.61 us and R_inf takes 5.635 Ohm
    # of the true 2 Ohm (rounded to 1 mOhm).
    with expected_warnings(EDGE_PEAK_AT_LIMIT, R_INF_SPREAD) as caught:
        result = api.run_simple(boundary20_spectrum("C19"), **STUDY_OPTIONS, **GUI_DEFAULT)
    assert result.resistance == pytest.approx(5.635, abs=5e-4)
    [edge] = [str(r.message) for r in caught if re.match(EDGE_PEAK_AT_LIMIT, str(r.message))]
    # A real process lies past the limit here, but the warning names it only as one possible cause.
    assert re.search(BAND_LIMIT + re.escape(BAND_LIMIT_CAUSES), edge) and "the position of the fastest peak" in edge


@pytest.mark.parametrize("case_id", ["C01", "C03", "C18"])
def test_a_target_inside_the_grid_moves_nothing_in_the_comparison(case_id):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID)
    sensitivity = result.grid_sensitivity
    # The refit is the fit of the run: the added coefficients stay at their bound 0, up to the roundoff of the
    # active-set solve of the refit's 141 coefficients.
    assert max(sensitivity.moved_fraction) <= 10 * 141 * EPS
    assert sensitivity.resistance[1] == pytest.approx(sensitivity.resistance[0], rel=1e-9)
    assert sensitivity.rss_ratio == pytest.approx(1.0, rel=1e-6)
    assert sensitivity.level is None and sensitivity.fast_peak_tau is None
    assert [str(record.message) for record in caught] == [] and result.warnings == ()
    # C18's 100 ms target lies past 1/(2 pi f_min): the slow-mass note, which the comparison does not add to.
    assert not [note for note in result.notes if "grid comparison" in note.lower()]


@pytest.mark.parametrize("sd", [0.02, 0.05])
@pytest.mark.parametrize("workflow", [GUI_DEFAULT, dict(cv_type="custom", reg_param=1e-5), MGCV])
def test_noise_moves_nothing_past_the_fast_end_of_an_interior_drt(workflow, sd):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = api.run_simple(_noisy_interior(sd), **STUDY_OPTIONS, **workflow, **LEGACY_GRID)
    assert result.grid_sensitivity.moved_fraction[0] < grid_diagnostics.GRID_CHECK_NOTE_FRACTION
    assert result.grid_sensitivity.level is None
    assert [r for r in caught if r.category is CollocationGridWarning] == [] and result.notes == ()


@pytest.mark.parametrize("grid", [LEGACY_GRID, {}], ids=["legacy", "default"])
def test_a_process_below_half_a_percent_is_not_seen(grid):
    # C11: 0.01 Ohm beside 10 Ohm, 0.1 % of the polarization resistance; the documented limit of the comparison. On
    # the default grid no maximum lies near the first node either, so the note of an unresolved peak is not added.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = api.run_simple(boundary20_spectrum("C11"), **STUDY_OPTIONS, **GUI_DEFAULT, **grid)
    assert result.grid_sensitivity.moved_fraction[0] < grid_diagnostics.GRID_CHECK_NOTE_FRACTION
    assert result.grid_sensitivity.level is None and result.grid_sensitivity.fast_peak_tau is None
    assert [str(record.message) for record in caught] == [] and result.notes == ()


def test_a_noted_comparison_is_a_run_note_and_flags_nothing(monkeypatch, caplog):
    # No Boundary20 fit lands between the two grades; C10's comparison graded "note" shows what a note does.
    monkeypatch.setattr(grid_diagnostics, "grid_sensitivity_level", lambda moved, shift: "note")
    with warnings.catch_warnings(record=True) as caught, caplog.at_level("INFO", logger="pyDRTtools.simple_run"):
        warnings.simplefilter("always")
        result = api.run_simple(boundary20_spectrum("C10"), **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID)
    assert caught == [] and result.warnings == ()
    # Beside the note of the first-node peak, which vanishes at 10 lambda (peak stability).
    [note] = [note for note in result.notes if not note.startswith(LAMBDA_NOTE)]
    assert note.startswith("Grid comparison: A refit at the same lambda") and note in caplog.messages
    assert note.endswith("Below 5 %, with no peak moved by more than 0.1 decades, this does not warn.")
    assert result.grid_sensitivity.level == "note" and result.suggested_tau_extension is None


def test_the_comparison_joins_the_edge_warning_of_the_same_end():
    # C09: 1 Ohm at 2.5 us beside 10 Ohm peaks at the first node, and the refit moves 9.5 % past it: one warning.
    with expected_warnings(EDGE_PEAK, allowed=(R_INF_SPREAD,)) as caught:
        result = api.run_simple(boundary20_spectrum("C09"), **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID)
    sensitivity = result.grid_sensitivity
    assert sensitivity.level == "warning" and sensitivity.moved_fraction[0] >= grid_diagnostics.GRID_CHECK_WARN_FRACTION
    [edge] = [str(r.message) for r in caught if re.search(EDGE_PEAK, str(r.message))]
    assert grid_diagnostics.grid_sensitivity_sentence(sensitivity) in edge
    assert edge.endswith("Extend it with tau_extension=(0.8, 0)" + REACHES_WINDOW)
    assert not [text for text in result.warnings if text.startswith("Grid comparison")]


def test_switching_the_comparison_off_changes_nothing_else():
    entry = boundary20_spectrum("C10")
    with expected_warnings(GRID_COMPARISON):
        on = api.run_simple(entry, **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        off = api.run_simple(entry, **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID, grid_check=False)
    assert off.grid_sensitivity is None and on.grid_sensitivity is not None
    assert caught == [] and off.warnings == ()
    # The note of the first-node peak, which vanishes at 10 lambda, does not depend on the comparison.
    assert off.notes == on.notes and all(note.startswith(LAMBDA_NOTE) for note in off.notes)
    # The comparison only reads the run: the same computation gives the same bits.
    for name in ("tau", "out_tau", "gamma", "x", "x_map", "z_real_fit", "z_imag_fit", "mu", "Sigma_inv"):
        np.testing.assert_array_equal(getattr(off, name), getattr(on, name))
    for name in ("resistance", "inductance", "lambda_value", "edge_peak", "edge_level", "extrapolated_fraction"):
        assert getattr(off, name) == getattr(on, name)
    # Only what the comparison raised differs: its warning and the extension it suggests.
    assert on.suggested_tau_extension == (0.8, 0.0) and off.suggested_tau_extension is None


def test_compare_grids_recovers_the_target_and_agrees_with_the_automatic_comparison():
    entry = boundary20_spectrum("C06")
    # The grid of the first run goes in the options: the keyword tau_extension is the amount added.
    options = api.build_options("simple", **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID)
    with expected_warnings(EDGE_PEAK, allowed=(R_INF_SPREAD, FAST_MASS)):
        comparison = api.compare_grids(entry, options)
    base, extended = comparison.base, comparison.extended
    assert not is_recovered(target_peak_ratio(base, "C06")) and is_recovered(target_peak_ratio(extended, "C06"))
    assert extended.options.cv_type == "custom" and extended.lambda_value == base.lambda_value
    assert extended.options.tau_extension == (1.0, 1.0)
    # Both epsilons come from the mean log spacing of a grid of 101 and of 141 nodes, equal up to its roundoff.
    assert extended.epsilon == pytest.approx(base.epsilon, rel=10 * 141 * EPS, abs=0.0)
    # One computation on identical inputs in one process (the same assembly and the same single-threaded solve).
    assert comparison.sensitivity == base.grid_sensitivity
    assert comparison.sensitivity.moved_fraction[0] > 0.99


# a lambda fallback beside a flagged fast end


def test_a_fallback_beside_a_flagged_fast_end_says_to_select_lambda_again():
    # C06 under mGCV: the lower end falls back to blocked-kf-1se (6.3), and the fast end level flags the final fit.
    with expected_warnings(FAST_LEVEL, FALLBACK_GRID, allowed=(LOWER_END, R_INF_SPREAD)):
        result = api.run_simple(boundary20_spectrum("C06"), **STUDY_OPTIONS, **MGCV, **LEGACY_GRID)
    assert result.lambda_selection.fallback == lambda_selection.FALLBACK_USED
    assert grid_diagnostics.FALLBACK_GRID_MESSAGE in result.warnings
    # The sentence advises; lambda stays the fallback's.
    assert result.lambda_selection.effective_method == "blocked-kf-1se"
    assert result.lambda_value == result.lambda_selection.lambda_


def test_a_fallback_that_was_not_applicable_adds_nothing(monkeypatch):
    # C06 under mGCV as above, but with the selection of a fallback that could not score the spectrum (too few
    # frequencies or no finite held-out loss): mGCV's own lambda is kept, and there is no other to select again.
    select = lambda_selection.select_lambda_for

    def not_applicable(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            selection = select(*args, **kwargs)
        return dataclasses.replace(
            selection,
            effective_method="mGCV",
            fallback_reason="mGCV selected lambda=1e-08, ...; the blocked-kf-1se fallback is not applicable (...)",
            fallback=lambda_selection.FALLBACK_NOT_APPLICABLE,
        )

    monkeypatch.setattr(lambda_selection, "select_lambda_for", not_applicable)
    with expected_warnings(FAST_LEVEL, allowed=(R_INF_SPREAD,)):
        result = api.run_simple(boundary20_spectrum("C06"), **STUDY_OPTIONS, **MGCV, **LEGACY_GRID)
    assert result.lambda_selection.fallback_reason and result.edge_peak is True
    assert grid_diagnostics.FALLBACK_GRID_MESSAGE not in result.warnings


def test_a_fallback_beside_an_unflagged_fast_end_adds_nothing():
    # C01 under mGCV falls back as well, but nothing flags its fast end.
    with expected_warnings(LOWER_END):
        result = api.run_simple(boundary20_spectrum("C01"), **STUDY_OPTIONS, **MGCV, **LEGACY_GRID)
    assert result.lambda_selection.fallback_reason
    assert grid_diagnostics.FALLBACK_GRID_MESSAGE not in result.warnings


def test_a_fallback_beside_a_fast_end_at_the_band_limit_adds_nothing():
    # C06 under mGCV on the default grid: the lower end falls back and the edge peak flags the final fit, but the grid
    # reaches 1/(2 pi f_max) already, so there is no further-reaching grid to select lambda on.
    entry = boundary20_spectrum("C06")
    with expected_warnings(EDGE_PEAK_AT_LIMIT, allowed=(LOWER_END, R_INF_SPREAD)):
        result = api.run_simple(entry, **STUDY_OPTIONS, **MGCV)
    assert grid_diagnostics.reaches_band_limit(result.tau, entry.freq)
    assert result.lambda_selection.fallback_reason and result.edge_peak is True
    assert grid_diagnostics.FALLBACK_GRID_MESSAGE not in result.warnings
    assert result.suggested_tau_extension is None


def test_a_strictly_larger_fallback_beside_a_fast_end_at_the_band_limit_adds_nothing():
    # C06 again, with the search interval starting a decade lower (the case of astra/assessment 01ab706): mGCV selects
    # the new lower end 1e-9 and blocked-kf-1se selects 1e-8, strictly larger, so the fallback does not rest on the
    # tie at 1e-8 that the test above covers. The same assertions, and the method and lambda that were used.
    entry = boundary20_spectrum("C06")
    with expected_warnings(EDGE_PEAK_AT_LIMIT, allowed=(LOWER_END, R_INF_SPREAD)):
        result = api.run_simple(entry, **STUDY_OPTIONS, **MGCV, lambda_interval=(1e-9, 100.0))
    assert grid_diagnostics.reaches_band_limit(result.tau, entry.freq)
    assert result.lambda_selection.fallback_reason and result.edge_peak is True
    assert result.lambda_selection.effective_method == "blocked-kf-1se"
    assert result.lambda_selection.requested_lambda < result.lambda_value
    assert grid_diagnostics.FALLBACK_GRID_MESSAGE not in result.warnings
    assert result.suggested_tau_extension is None


# peak stability over lambda (grid_diagnostics.lambda_sensitivity) at lambda = 1e-3

# The default grid, 1/(2 pi f) extended by 0.8 decades on the slow side.
ANGULAR_EXTENDED = dict(tau_mode="1/(2pi f)", tau_extension=(0.0, 0.8))


def _lambda_notes(result):
    return [note for note in result.notes if note.startswith(LAMBDA_NOTE)]


def _out_step(result):
    """The largest step of ``result.out_tau`` in decades: a peak time is known to this."""
    return np.max(np.abs(np.diff(np.log10(result.out_tau))))


@pytest.mark.parametrize("grid", [LEGACY_GRID, ANGULAR_EXTENDED], ids=["legacy", "angular-extended"])
def test_a_weak_interior_peak_that_lambda_moves_is_noted(grid, caplog):
    # C02: 0.1 Ohm at 100 us beside 10 Ohm at 10 ms. The weak peak lies at 70, 53 and 30 us at lambda 1e-4, 1e-3
    # and 1e-2 on either grid; the 10 ms peak stays.
    with warnings.catch_warnings(record=True) as caught, caplog.at_level("INFO", logger="pyDRTtools.simple_run"):
        warnings.simplefilter("always")
        result = api.run_simple(boundary20_spectrum("C02"), **STUDY_OPTIONS, **GUI_DEFAULT, **grid)
    # A note, not a warning.
    assert [str(record.message) for record in caught] == [] and result.warnings == ()
    sensitivity = result.lambda_sensitivity
    assert sensitivity["lambda"] == pytest.approx((1e-4, 1e-3, 1e-2), rel=1e-15)
    [weak] = sensitivity["unstable_peaks"]
    neighbours = dict(zip(sensitivity["peaks"][1], sensitivity["peak_neighbours"]))
    shifts = dict(zip(sensitivity["peaks"][1], sensitivity["peak_shift_decades"]))
    for value, expected in zip(neighbours[weak], (69.8e-6, 53.1e-6, 29.9e-6)):
        assert abs(np.log10(value / expected)) <= _out_step(result)
    assert max(shifts[weak]) > grid_diagnostics.LAMBDA_SENSITIVITY_PEAK_SHIFT_DECADES
    # The 10 ms peak is stable and not reported.
    [slow] = [tau for tau in sensitivity["peaks"][1] if tau > 1e-3]
    assert abs(np.log10(slow / 1e-2)) <= 2 * _out_step(result)
    assert max(shifts[slow]) < 0.05 and slow not in sensitivity["unstable_peaks"]
    [note] = _lambda_notes(result)
    assert note in caplog.messages
    assert note == (
        f"{LAMBDA_NOTE}1 of the 2 DRT peaks at lambda = 0.001 moves by more than 0.1 decades or vanishes (no peak "
        f"within 0.5 decades) at lambda = 0.0001 or 0.01: {weak:.3g} s (moves {max(shifts[weak]):.2f} decades). Its "
        "position is set by the regularization as much as by the data."
    )


def test_a_first_node_peak_that_vanishes_at_ten_lambda_is_noted():
    # C10: the pile-up of the 2.5 us target at the first node, 10 us, is gone at lambda = 1e-2.
    with expected_warnings(GRID_COMPARISON):
        result = api.run_simple(boundary20_spectrum("C10"), **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID)
    sensitivity = result.lambda_sensitivity
    [first_node] = sensitivity["unstable_peaks"]
    assert abs(np.log10(first_node / 1e-5)) <= _out_step(result)
    [(low, tau, high)] = [entry for entry in sensitivity["peak_neighbours"] if entry[1] == first_node]
    assert low == tau and high is None
    assert all(abs(np.log10(peak / first_node)) > 0.5 for peak in sensitivity["peaks"][2])
    [note] = _lambda_notes(result)
    assert note.startswith(f"{LAMBDA_NOTE}1 of the 2 DRT peaks at lambda = 0.001 moves")
    assert f": {first_node:.3g} s (vanishes at 10 lambda). Its position is set by" in note


@pytest.mark.parametrize("case_id", ["C01", "C03", "C18"])
def test_peaks_that_lambda_does_not_move_are_not_noted(case_id):
    result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID)
    sensitivity = result.lambda_sensitivity
    # One peak at each lambda, matched at both neighbours within 0.05 decades (C18: 0.006 and 0.012).
    assert [len(peaks) for peaks in sensitivity["peaks"]] == [1, 1, 1]
    [shifts] = sensitivity["peak_shift_decades"]
    assert None not in shifts and max(shifts) < 0.05
    assert sensitivity["unstable_peaks"] == () and _lambda_notes(result) == []


# the report script, scripts/boundary20.py


def _import_report():
    """Keep the script's worker thread settings local to this import."""
    spec = importlib.util.spec_from_file_location("boundary20_report", ROOT / "scripts" / "boundary20.py")
    module = importlib.util.module_from_spec(spec)
    with patch.object(os, "environ", os.environ.copy()):
        spec.loader.exec_module(module)
    return module


def test_the_report_script_writes_one_row_per_fit_and_counts_the_gap_cases(tmp_path, capsys):
    report = _import_report()
    path = tmp_path / "rows.csv"
    assert report.main(["--cases", "C01", "C10", "--workflows", "gui", "--csv", str(path)]) == 0
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == report.COLUMNS
    assert [(row["case"], row["grid"]) for row in rows] == [(c, g) for c in ("C01", "C10") for g in report.GRIDS]
    # The grid marked as the default is the one of the options class, whatever it is.
    default = (RidgeOptions().tau_mode, RidgeOptions().tau_extension)
    for row in rows:
        grid = report.GRIDS[row["grid"]]
        assert (row["default_grid"] == "True") == ((grid["tau_mode"], grid["tau_extension"]) == default)
    for row in rows[:4]:  # C01, inside every grid: recovered by both rules, nothing flagged, moved or noted
        assert (row["status"], row["nearest_recovered"]) == ("recovered", "True")
        assert abs(np.log10(float(row["time_ratio"]))) <= RECOVERED
        # The catchment of the one RC is the whole axis: 10.065 Ohm of the true 10 on every grid (measured).
        assert 0.0 < float(row["catchment_area_error_percent"]) < 1.0
        assert (row["edge_peak"], row["grid_level"], row["noted"]) == ("False", "", "False")
        assert float(row["grid_moved_fraction_fast"]) == 0.0
        assert (row["unstable_peaks"], row["n_warnings"], row["n_notes"]) == ("0", "0", "0")
    # The reference relative impedance error of C01 at lambda 1e-3 on the legacy grid. A fixed-lambda solve differs
    # between machines by about 1e-11 of the impedance; over a residual of 0.7 % of it that is 1.5e-9 relative.
    assert float(rows[0]["relative_Z_error_percent"]) == pytest.approx(0.6824094078370376, rel=1e-8)
    legacy = rows[4]  # C10 on the legacy grid: missed, and flagged by the grid comparison alone
    assert (legacy["status"], legacy["nearest_recovered"]) == ("displaced", "False")
    # Its one maximum lies at the first node, 1e-5 s, four times the true 2.5 us (within a step of the dense grid);
    # the catchment holds 0.028 Ohm of the 0.1 Ohm target, an error of -72 % (measured).
    assert abs(np.log10(float(legacy["time_ratio"]) / 4.0)) <= 1.0 / STUDY_POINTS_PER_DECADE
    assert -75.0 < float(legacy["catchment_area_error_percent"]) < -70.0
    assert (legacy["edge_peak"], legacy["grid_level"]) == ("False", "warning")
    assert (legacy["lambda_requested"], legacy["lambda_used"], legacy["selector"]) == ("0.001", "0.001", "custom")
    assert legacy["noted"] == "False"  # flagged, so not counted as noted
    # The 1/f grid extended by 1.5 decades moves nothing graded; on the two 1/(2 pi f) grids the comparison grades
    # C10 a note: missed (one maximum, at 0.59 and 0.66 times the true time), not flagged, noted.
    fields = ("status", "nearest_recovered", "edge_peak", "grid_level", "noted")
    assert tuple(rows[5][key] for key in fields) == ("displaced", "False", "False", "", "False")
    for row in rows[6:]:
        assert tuple(row[key] for key in fields) == ("displaced", "False", "False", "note", "True")
        # Displaced, yet the catchment holds the target's 0.1 Ohm within 1 % (measured -0.37 %).
        assert abs(float(row["catchment_area_error_percent"])) < 1.0
    table = {line["grid"]: line for line in report.summary([report.fit("C10", "gui", grid) for grid in report.GRIDS])}
    keys = ("fits", "recovered", "nearest_recovered", "flagged", "noted", "neither")
    assert {key: table["legacy"][key] for key in keys} == dict(
        fits=1, recovered=0, nearest_recovered=0, flagged=1, noted=0, neither=0
    )
    noted = {"legacy-extended": 0, "characteristic": 1, "characteristic-slow": 1}
    for grid, count in noted.items():
        assert {key: table[grid][key] for key in keys} == dict(
            fits=1, recovered=0, nearest_recovered=0, flagged=0, noted=count, neither=1
        )
    out = capsys.readouterr().out
    assert "Gap cases C05 to C17" in out and f"{report.default_grid()}*" in out
    # No fit of C10 differs between the two rules: no count in brackets.
    assert "  noted  " in out and not re.search(r"\d/\d \(", out)
    # C14 on the 1/f grid extended by 1.5 decades: multiple by the study's rule, recovered by the nearest maximum, and
    # the summary counts it as missed with the nearest-maximum count in brackets.
    [line] = report.summary([report.fit("C14", "gui", "legacy-extended")])
    assert (line["recovered"], line["nearest_recovered"], line["neither"]) == (0, 1, 1)
    report.print_summary([line])
    assert re.search(r"^legacy-extended\s+gui\s+0/1 \(1\)\s", capsys.readouterr().out, re.MULTILINE)
