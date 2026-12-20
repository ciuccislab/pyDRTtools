"""Peak analysis: candidate detection and selection, peak functions, and the Gaussian fit."""

import json
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import EXAMPLE, ROOT, broad_overlapping_zarcs, expected_warnings, read_table

from pyDRTtools import api, peak_analysis, peak_run, simple_run
from pyDRTtools import io as pio
from pyDRTtools.exceptions import CancelledByCallback, OptionError, SolverError
from pyDRTtools.options import LEGACY_GRID, PeakOptions

# The warning of a fit that leaves much unexplained.
POOR_FIT = r"Peak fit relative L2 error 0\.\d+ exceeds 0\.25\."
DATA_1 = ROOT / "tutorial" / "data" / "measured" / "data_1.csv"
EDGE_PEAK = r"The DRT peaks at tau = "


def make_entry(points=21):
    # 21 frequencies support seven peaks.
    freq = np.logspace(0.0, 2.0, points)
    return api.EIS_object(freq, np.ones_like(freq), -np.ones_like(freq))


def _patch_simple(monkeypatch, gamma, tau_vec, calls=None):
    def fake_simple_run(entry, options, progress_callback=None):
        if calls is not None:
            calls.append(options.as_kwargs())
        return SimpleNamespace(gamma=np.array(gamma, dtype=float), out_tau=np.array(tau_vec, dtype=float), warnings=())

    monkeypatch.setattr(simple_run, "execute_simple_run", fake_simple_run)


def _patch_optimizers(monkeypatch, record, local_success=True):
    """Replace the least-squares solver by one that returns its start point and records its arguments."""

    def fake_ls(residual, x0, **kwargs):
        record.setdefault("x0", []).append(np.array(x0))
        record.setdefault("bounds", []).append(kwargs["bounds"])
        record.setdefault("jac", []).append(kwargs["jac"])
        residual(x0)
        return SimpleNamespace(x=x0, success=local_success, status=1 if local_success else 0, message="m", nfev=1)

    monkeypatch.setattr(peak_run, "least_squares", fake_ls)


def _rc_entry(elements):
    """Noise-free series of RC elements ``(R, tau)`` behind 10 Ohm, ten frequencies per decade."""
    freq = np.logspace(-2.0, 6.0, 81)
    Z = 10.0 + sum(R / (1.0 + 2j * np.pi * freq * tau) for R, tau in elements)
    return api.EIS_object(freq, Z.real, Z.imag)


def _areas(result):
    return result.component_amplitudes * result.component_widths_log_tau * np.sqrt(2.0 * np.pi)


def _mixture(centers_log10, heights, inverse_widths, points=401):
    tau_vec = np.logspace(-4.0, 4.0, points)
    parameters = np.column_stack([np.sqrt(heights), np.log(10.0) * np.asarray(centers_log10), inverse_widths]).ravel()
    return peak_analysis.peak_fct(parameters, tau_vec, len(heights)), tau_vec


def _five_candidate_problem():
    gamma = np.zeros(21)
    gamma[[2, 6, 10, 14, 18]] = [2.0, 5.0, 4.0, 3.0, 1.0]
    return gamma, np.exp(np.linspace(-5.0, 5.0, gamma.size))


def test_detect_candidates_reports_heights_widths_and_valley_basins():
    gamma = np.array([0.0, 3.0, 2.0, 1.0, 2.0, 4.0, 2.0, 0.5, 2.0, 5.0, 0.0])
    log_tau = np.linspace(-3.0, 3.0, gamma.size)
    candidates = peak_analysis.detect_peak_candidates(gamma, np.exp(log_tau), height_threshold=0.1, prominence=0.1)
    assert [c.index for c in candidates] == [1, 5, 9]
    np.testing.assert_allclose([c.log_tau_center for c in candidates], log_tau[[1, 5, 9]])
    np.testing.assert_allclose([c.height for c in candidates], gamma[[1, 5, 9]])
    assert all(c.prominence > 0 and c.width > 0 and c.width_log_tau > 0 for c in candidates)
    np.testing.assert_allclose(
        [c.basin_bounds for c in candidates],
        [(log_tau[0], log_tau[3]), (log_tau[3], log_tau[7]), (log_tau[7], log_tau[-1])],
    )
    assert candidates[0].tau_center == pytest.approx(np.exp(log_tau[1]))


def test_detect_candidates_applies_prominence_distance_and_width_thresholds():
    tau_vec = np.exp(np.linspace(-2.0, 2.0, 9))
    gamma = np.array([0.0, 1.0, 0.0, 0.9, 0.0, 0.4, 0.0, 0.0, 0.0])

    def indices(**kwargs):
        return [c.index for c in peak_analysis.detect_peak_candidates(gamma, tau_vec, **kwargs)]

    assert indices(prominence=0.5) == [1, 3]
    assert indices(distance=3) == [1, 5]
    assert indices(height_threshold=0.95) == [1]
    assert indices(width=1.1) == []


def test_detect_candidates_on_descending_tau_keeps_original_indices_in_increasing_tau_order():
    tau_vec = np.exp(np.linspace(3.0, -3.0, 11))
    gamma = np.zeros(11)
    gamma[[2, 8]] = [2.0, 1.0]
    candidates = peak_analysis.detect_peak_candidates(gamma, tau_vec)
    ascending = peak_analysis.detect_peak_candidates(gamma[::-1], tau_vec[::-1])
    assert [c.index for c in candidates] == [8, 2]
    assert [c.log_tau_center for c in candidates] == [c.log_tau_center for c in ascending]
    assert [c.basin_bounds for c in candidates] == [c.basin_bounds for c in ascending]


def test_peak_fct_matches_the_gaussian_closed_form():
    tau = np.logspace(-5.0, 2.0, 17)
    log_tau = np.log(tau)
    gaussian = peak_analysis.peak_fct([0.8, -2.0, 1.5, 1.2, 0.5, 3.0], tau, 2)
    expected = 0.64 * np.exp(-0.5 * 1.5**2 * (log_tau + 2.0) ** 2) + 1.44 * np.exp(-4.5 * (log_tau - 0.5) ** 2)
    np.testing.assert_allclose(gaussian, expected, rtol=1e-14)


def test_peak_fct_rejects_a_wrong_parameter_count_and_bad_timescales():
    tau = np.logspace(-3.0, 3.0, 11)
    with pytest.raises(ValueError):
        peak_analysis.peak_fct([1.0, 0.0, 2.0, 1.0], tau, 1)
    with pytest.raises(ValueError):
        peak_analysis.peak_fct([1.0, 0.0, 2.0], -tau, 1)


def test_parameter_bounds_keep_amplitudes_and_inverse_widths_in_range():
    bounds = peak_analysis.parameter_bounds(2, -3.0, 3.0, 5.0)
    assert len(bounds) == 6
    for first in (0, 3):
        assert 0.0 < bounds[first][0] < bounds[first][1] == 5.0
        assert bounds[first + 1] == (-3.0, 3.0)
        assert 0.0 < bounds[first + 2][0] < bounds[first + 2][1]


def test_inverse_width_bound_follows_the_grid_spacing_and_is_never_below_ten():
    def upper(tau_vec):
        return peak_analysis.parameter_bounds(1, -3.0, 3.0, 5.0, tau_vec=tau_vec)[2][1]

    assert peak_analysis.parameter_bounds(1, -3.0, 3.0, 5.0)[2][1] == 10.0
    assert upper(np.exp(np.linspace(-3.0, 3.0, 13))) == 10.0  # spacing 0.5: a width of 0.1 is already below it
    assert upper(np.exp(np.linspace(-3.0, 3.0, 241))) == pytest.approx(40.0)
    assert upper(np.exp(np.linspace(3.0, -3.0, 241))) == pytest.approx(40.0)  # descending tau
    assert upper(np.exp(np.linspace(-3.0, 3.0, 60001))) == 1000.0  # capped


def test_half_maximum_window_interpolates_crossings_and_stops_at_the_grid_ends():
    log_tau = np.linspace(-2.0, 2.0, 9)
    values = np.array([0.0, 0.0, 1.0, 4.0, 1.0, -3.0, 0.0, 3.0, 2.0])
    left, right = peak_analysis.half_maximum_window(values, log_tau, 3)
    assert (left, right) == pytest.approx((log_tau[3] - 0.5 * 2.0 / 3.0, log_tau[3] + 0.5 * 2.0 / 3.0))
    # No crossing on the right of the last maximum; the negative residual on its left counts as zero.
    assert peak_analysis.half_maximum_window(values, log_tau, 7) == pytest.approx((log_tau[6] + 0.25, log_tau[8]))


@pytest.mark.parametrize("peak_method", ["separate", "combine"])
def test_a_very_narrow_peak_is_fitted(monkeypatch, peak_method):
    gamma, tau = _mixture([-1.0, 1.5], [2.0, 1.0], [25.0, 4.0], points=1601)  # widths 0.04 and 0.25 in ln tau
    _patch_simple(monkeypatch, gamma, tau)
    result = api.run_peak_analysis(make_entry(), N_peaks=2, peak_method=peak_method)
    np.testing.assert_allclose(result.component_widths_log_tau, [0.04, 0.25], rtol=1e-6)
    np.testing.assert_allclose(result.component_amplitudes, [2.0, 1.0], rtol=1e-6)
    assert result.relative_l2_error < 1e-6


@pytest.mark.parametrize("n_peaks", [1, 2, 3])
def test_separate_fit_recovers_noise_free_mixture_and_returns_its_components(monkeypatch, n_peaks):
    truth = np.linspace(-2.5, 2.5, n_peaks)
    gamma, tau = _mixture(truth, np.linspace(1.4, 0.7, n_peaks), np.linspace(3.0, 4.0, n_peaks))
    _patch_simple(monkeypatch, gamma, tau)
    entry = make_entry()
    result = api.run_peak_analysis(entry, N_peaks=n_peaks, peak_method="separate", height_threshold_factor=0.0)
    np.testing.assert_allclose(result.component_centers_log_tau / np.log(10.0), truth, atol=1e-6)
    assert result.relative_l2_error < 1e-6
    assert [c.index for c in result.selected_candidates] == [c.index for c in result.candidates]
    assert (
        result.optimizer_diagnostics["sequential_status"]
        == [result.optimizer_diagnostics["sequential_status"][0]] * n_peaks
    )
    assert result.optimizer_diagnostics["joint_status"] is None
    assert result.options.N_peaks == n_peaks
    assert result.column_headings == [f"Gaussian_{k + 1}" for k in range(n_peaks)]
    assert result.component_curves.shape == (n_peaks, tau.size)
    for k, curve in enumerate(result.component_curves):
        parameters = [np.sqrt(result.component_amplitudes[k]), result.component_centers_log_tau[k]]
        expected = peak_analysis.peak_fct([*parameters, 1.0 / result.component_widths_log_tau[k]], tau, 1)
        np.testing.assert_allclose(curve, expected)
    np.testing.assert_allclose(result.gamma_fit_tot, result.component_curves.sum(axis=0))


def test_combine_fit_has_ordered_centers_and_returns_the_total_curve(monkeypatch):
    gamma, tau = _mixture([-2.0, 0.0, 2.0], [1.0, 0.8, 1.2], [3.0, 3.5, 3.0], points=201)
    _patch_simple(monkeypatch, gamma, tau)
    options = dict(peak_method="combine", N_peaks=3)
    assert api.run_peak_analysis(make_entry(), **options).warnings == ()
    policy = "selection_policy='low_frequency_first' applies only to peak_method='separate'"
    with expected_warnings(policy) as shown:
        result = api.run_peak_analysis(make_entry(), selection_policy="low_frequency_first", **options)
    assert np.all(np.diff(result.component_centers_log_tau) > 0)
    assert [c.index for c in result.selected_candidates] == [c.index for c in result.candidates]
    assert [str(record.message) for record in shown] == list(result.warnings)  # the policy applies only to separate
    assert result.relative_l2_error < 1e-6
    assert result.optimizer_diagnostics["joint_status"] > 0 and result.optimizer_diagnostics["joint_evaluations"] > 0
    assert result.component_curves.shape == (3, tau.size)
    assert result.column_headings == ["Gaussian_1", "Gaussian_2", "Gaussian_3"]
    np.testing.assert_allclose(result.gamma_fit_tot, result.component_curves.sum(axis=0))


def test_combine_refines_overlapping_peaks_that_the_sequential_fit_cannot_separate(monkeypatch):
    # The second peak is a shoulder of the first: the DRT has one maximum.
    gamma, tau = _mixture([-0.12, 0.12], [1.0, 0.5], [2.5, 2.5])
    assert len(peak_analysis.detect_peak_candidates(gamma, tau)) == 1
    _patch_simple(monkeypatch, gamma, tau)
    separate = api.run_peak_analysis(make_entry(), N_peaks=2, peak_method="separate")
    combine = api.run_peak_analysis(make_entry(), N_peaks=2, peak_method="combine")
    assert len(separate.selected_candidates) == len(combine.selected_candidates) == 2
    assert combine.relative_l2_error < 1e-6 < separate.relative_l2_error < 0.1
    np.testing.assert_allclose(combine.component_centers_log_tau / np.log(10.0), [-0.12, 0.12], atol=1e-5)
    np.testing.assert_allclose(combine.component_amplitudes, [1.0, 0.5], rtol=1e-5)


@pytest.mark.parametrize("peak_method", ["separate", "combine"])
def test_the_fit_is_deterministic_and_leaves_a_given_generator_unused(monkeypatch, peak_method):
    gamma, tau = _mixture([-2.0, 1.0], [1.0, 0.6], [3.0, 4.0], points=201)
    _patch_simple(monkeypatch, gamma, tau)

    def fit(rng):
        result = api.run_peak_analysis(make_entry(), peak_method=peak_method, N_peaks=2, rng=rng)
        return np.concatenate(
            [result.component_centers_log_tau, result.component_amplitudes, result.component_widths_log_tau]
        )

    shared = np.random.default_rng(5)
    state = shared.bit_generator.state
    np.testing.assert_array_equal(fit(None), fit(None))
    np.testing.assert_array_equal(fit(None), fit(shared))  # rng is accepted and has no effect
    assert shared.bit_generator.state == state


def test_descending_tau_gives_the_same_fit_with_indices_of_the_given_grid(monkeypatch):
    gamma, tau = _mixture([-2.0, 1.0], [1.0, 0.6], [3.0, 4.0], points=201)
    _patch_simple(monkeypatch, gamma, tau)
    ascending = api.run_peak_analysis(make_entry(), N_peaks=2)
    _patch_simple(monkeypatch, gamma[::-1], tau[::-1])
    descending = api.run_peak_analysis(make_entry(), N_peaks=2)
    np.testing.assert_array_equal(descending.component_centers_log_tau, ascending.component_centers_log_tau)
    np.testing.assert_array_equal(descending.component_curves, ascending.component_curves[:, ::-1])
    for group in ("candidates", "selected_candidates"):
        assert [c.index for c in getattr(descending, group)] == [200 - c.index for c in getattr(ascending, group)]


@pytest.mark.parametrize("peak_method", ["separate", "combine"])
@pytest.mark.parametrize("rbf_type", ["Gaussian", "PWL"])
def test_two_separated_rc_elements_are_recovered_within_four_percent(rbf_type, peak_method):
    result = api.run_peak_analysis(
        _rc_entry([(20.0, 0.002), (8.0, 0.2)]),
        rbf_type=rbf_type,
        cv_type="custom",
        reg_param=1e-4,
        N_peaks=2,
        peak_method=peak_method,
    )
    np.testing.assert_allclose(np.exp(result.component_centers_log_tau), [0.002, 0.2], rtol=0.04)
    np.testing.assert_allclose(_areas(result), [20.0, 8.0], rtol=0.04)


@pytest.mark.parametrize("peak_method", ["separate", "combine"])
@pytest.mark.parametrize("rbf_type", ["Gaussian", "PWL"])
def test_a_shoulder_is_seeded_at_the_largest_positive_residual_instead_of_raising(rbf_type, peak_method):
    result = api.run_peak_analysis(
        _rc_entry([(20.0, 0.002), (10.0, 0.005)]),
        rbf_type=rbf_type,
        cv_type="custom",
        reg_param=1e-4,
        N_peaks=2,
        peak_method=peak_method,
    )
    assert len(result.candidates) == 1 and len(result.selected_candidates) == 2  # one maximum, two seeds
    shoulder = max(result.selected_candidates, key=lambda c: c.log_tau_center)
    assert shoulder.height > 0.0 and shoulder.tau_center > 0.002
    assert np.all(result.component_amplitudes > 0.0) and np.all(result.component_widths_log_tau > 0.0)
    assert np.all(
        (0.001 < np.exp(result.component_centers_log_tau)) & (np.exp(result.component_centers_log_tau) < 0.01)
    )
    assert _areas(result).sum() == pytest.approx(30.0, rel=0.04)


@pytest.mark.parametrize("peak_method", ["separate", "combine"])
@pytest.mark.parametrize("n_peaks", [3, 5])
def test_the_peaks_do_not_depend_on_the_impedance_unit(n_peaks, peak_method):
    # Three ZARCs behind 10 Ohm; at 1e-6 of the scale a fit in Ohm squared would stop near its start.
    freq = np.logspace(6.0, -2.0, 81)
    omega = 2.0 * np.pi * freq
    Z = 10.0 + sum(R / (1.0 + (1j * omega * tau) ** 0.9) for R, tau in ((45.0, 1e-3), (37.0, 3e-2), (20.0, 2.0)))

    def fit(scale):
        with expected_warnings(allowed=(EDGE_PEAK, POOR_FIT)):
            return api.run_peak_analysis(
                api.EIS_object(freq, scale * Z.real, scale * Z.imag),
                cv_type="custom",
                reg_param=1e-3,
                N_peaks=n_peaks,
                peak_method=peak_method,
            )

    reference = fit(1.0)
    for scale in (2.0**-20, 2.0**-10, 2.0**27):
        result = fit(scale)
        for name in ("component_centers_log_tau", "component_widths_log_tau"):
            np.testing.assert_allclose(getattr(result, name), getattr(reference, name), rtol=1e-9, err_msg=name)
        np.testing.assert_allclose(result.component_amplitudes / scale, reference.component_amplitudes, rtol=1e-9)


@pytest.mark.parametrize("rbf_type", ["Gaussian", "PWL"])
def test_a_fast_peak_at_negative_log_tau_has_valid_bounds_and_a_nonnegative_amplitude(monkeypatch, rbf_type):
    record = {}
    real_least_squares = peak_run.least_squares

    def recording_least_squares(residual, x0, **kwargs):
        record["x0"], record["bounds"] = np.array(x0), kwargs["bounds"]
        return real_least_squares(residual, x0, **kwargs)

    monkeypatch.setattr(peak_run, "least_squares", recording_least_squares)
    entry = _rc_entry([(15.0, 1e-5)])
    result = api.run_peak_analysis(
        entry, rbf_type=rbf_type, cv_type="custom", reg_param=1e-4, N_peaks=1, peak_method="separate"
    )
    log_tau = np.log(result.simple.out_tau)
    lower, upper = record["bounds"]
    assert np.all(lower < upper) and np.all(lower <= record["x0"]) and np.all(record["x0"] <= upper)
    assert lower[0] > 0.0 and lower[2] > 0.0  # sigma_f and the inverse width stay positive where ln(tau) < 0
    assert log_tau.min() <= lower[1] < upper[1] < 0.0
    assert upper[2] == max(10.0, 1.0 / np.min(np.abs(np.diff(log_tau))))
    assert result.component_amplitudes[0] > 0.0 and result.component_widths_log_tau[0] > 0.0
    assert np.exp(result.component_centers_log_tau[0]) == pytest.approx(1e-5, rel=0.04)
    assert _areas(result)[0] == pytest.approx(15.0, rel=0.04)


def test_separate_fits_start_at_the_policy_seeds_inside_their_windows_with_forwarded_ridge_options(monkeypatch):
    gamma, tau = _five_candidate_problem()
    calls = []
    _patch_simple(monkeypatch, gamma, tau, calls)
    record = {}
    _patch_optimizers(monkeypatch, record)
    ridge = dict(rbf_type="PWL", der_used="2nd order", coeff=0.4)
    # The solver is replaced: the fit is its start points, three Gaussians for five spikes.
    with pytest.warns(RuntimeWarning, match=POOR_FIT):
        result = api.run_peak_analysis(
            make_entry(),
            N_peaks=3,
            peak_method="separate",
            selection_policy="high_frequency_first",
            peak_distance=1,
            **ridge,
        )
    log_tau = np.log(tau)
    assert [c.index for c in result.selected_candidates] == [2, 6, 10]
    assert len(record["x0"]) == 3 and all(x0.size == 3 for x0 in record["x0"])  # one Gaussian per fit
    np.testing.assert_allclose([x0[1] for x0 in record["x0"]], log_tau[[2, 6, 10]])
    # The fits work on the DRT divided by its maximum.
    np.testing.assert_allclose([x0[0] ** 2 for x0 in record["x0"]], gamma[[2, 6, 10]] / np.max(gamma))
    for x0, (lower, upper), index in zip(record["x0"], record["bounds"], [2, 6, 10]):
        # A spike is at half height halfway to its neighbours, which bound the centre.
        np.testing.assert_allclose([lower[1], upper[1]], log_tau[[index - 1, index + 1]])
        assert x0[2] == pytest.approx(np.sqrt(2.0 * np.log(2.0)) / 0.25) and lower[2] < x0[2] < upper[2]
    assert {key: calls[0][key] for key in ridge} == ridge
    assert result.options.der_used == "2nd order"
    with pytest.warns(RuntimeWarning, match=POOR_FIT):
        tallest_first = api.run_peak_analysis(make_entry(), N_peaks=2, peak_method="separate", peak_distance=1)
    assert [c.index for c in tallest_first.selected_candidates] == [6, 10]


def test_seed_prefers_a_positive_maximum_and_otherwise_takes_the_largest_positive_residual():
    tau = np.exp(np.linspace(-4.0, 4.0, 17))
    thresholds = dict(height_threshold=0.0, prominence=0.0, distance=1, width=0.0)
    residual = np.full(17, -0.1)
    residual[4], residual[10] = -5.0, 0.3  # the largest |residual| is negative
    residual[14:] = [0.5, 0.6, 0.7]  # the largest residual is at the boundary, no maximum

    def seed(values):
        return peak_run._seed(values, tau, thresholds, "most_prominent", False, 1e-12)[0]

    assert seed(residual).index == 10
    monotonic = np.linspace(-5.0, 0.7, 17)
    assert seed(monotonic).index == 16 and seed(monotonic).height == pytest.approx(0.7)
    assert seed(-np.abs(residual)) is None


def _data_1_peaks(
    N_peaks, peak_method="separate", selection_policy="most_prominent", required=(), allowed=(), **options
):
    with expected_warnings(*required, allowed=(EDGE_PEAK, *allowed)) as shown:
        result = api.run_peak_analysis(
            DATA_1,
            cv_type="custom",
            reg_param=1e-3,
            N_peaks=N_peaks,
            peak_method=peak_method,
            selection_policy=selection_policy,
            **options,
        )
    return result, [str(record.message) for record in shown]


@pytest.mark.parametrize(
    ("policy", "n_peaks", "drt_maxima", "on_residual"),
    [
        ("high_frequency_first", 4, [0, 1, 2, 3], 0),
        ("high_frequency_first", 6, [0, 1, 2, 3, 5], 1),  # the fourth component leaves no residual at 9.7 s
        ("low_frequency_first", 4, [2, 3, 4, 5], 0),
        ("low_frequency_first", 6, [0, 1, 2, 3, 4, 5], 0),
        ("low_frequency_first", 7, [0, 1, 2, 3, 4, 5], 1),
    ],
)
def test_frequency_ordered_separate_fits_are_seeded_on_the_drt_maxima_in_tau_order(
    policy, n_peaks, drt_maxima, on_residual
):
    # data_1.csv on the legacy grid, whose DRT has six maxima (seven on the default grid, three below 10 ms): a
    # residual seed would land on a side lobe of the peak just fitted.
    sentence = (
        f"{n_peaks} peaks requested: {n_peaks - on_residual} seeded on DRT maxima, "
        f"{on_residual} on the largest positive residual."
    )
    result, shown = _data_1_peaks(
        n_peaks,
        selection_policy=policy,
        required=[re.escape(sentence)] if on_residual else [],
        allowed=(POOR_FIT,),
        **LEGACY_GRID,
    )
    candidates = result.candidates
    np.testing.assert_allclose(
        [c.tau_center for c in candidates], [1.02e-3, 8.33e-3, 8.04e-2, 1.16, 9.67, 93.3], rtol=0.01
    )
    seeds = result.selected_candidates
    assert len(seeds) == n_peaks and len({c.index for c in seeds}) == n_peaks  # no maximum is seeded twice
    on_maxima = [k for k, c in enumerate(candidates) if c.index in {s.index for s in seeds}]
    assert on_maxima == drt_maxima
    assert (sentence in shown) == bool(on_residual)
    # The peak table keeps what the warning counts, peak by peak.
    origins = result.peak_table()["seed_origin"].tolist()
    assert origins.count("drt_maximum") == n_peaks - on_residual and origins.count("residual") == on_residual
    if policy == "low_frequency_first" and n_peaks == 4:
        np.testing.assert_allclose(np.exp(result.component_centers_log_tau), [0.081, 1.13, 9.9, 84.0], rtol=0.02)
        assert result.relative_l2_error < 0.2


# The band-limit warning of the ridge run of broad_overlapping_zarcs: its DRT peaks at 1.67e-7 s, at 1/(2 pi f_max).
BROAD_EDGE = r"The DRT peaks at the fast limit of the measured band, 1/\(2 pi f_max\) = 1\.59e-07 s"


def test_the_peak_table_and_the_sidecar_record_where_each_peak_was_seeded(tmp_path):
    # broad_overlapping_zarcs: the ridge DRT has two maxima that pass the thresholds (the edge bump at 1.67e-7 s and
    # the broad maximum near 1 ms). Three components from the fast end take both, then the residual; the separate fit
    # leaves 41 % of the DRT unexplained.
    sentence = "3 peaks requested: 2 seeded on DRT maxima, 1 on the largest positive residual."
    with expected_warnings(re.escape(sentence), BROAD_EDGE, POOR_FIT):
        result = api.run_peak_analysis(
            broad_overlapping_zarcs(),
            cv_type="custom",
            reg_param=1e-3,
            N_peaks=3,
            peak_method="separate",
            selection_policy="high_frequency_first",
        )
    assert len(result.candidates) == 2
    origins = ["drt_maximum", "drt_maximum", "residual"]
    table = result.peak_table()
    assert list(table)[-1] == "seed_origin" and table["seed_origin"].tolist() == origins
    np.testing.assert_allclose(table["tau_peak_s"], [3.21e-7, 4.82e-3, 1.4], rtol=0.01)
    # The sidecar, built and written, and the companion table of an export, read back.
    assert [peak["seed_origin"] for peak in pio.export_metadata(result)["diagnostics"]["peaks"]] == origins
    pio.export_drt(result, tmp_path / "fit.csv")
    sidecar = json.loads((tmp_path / "fit.csv.metadata.json").read_text(encoding="utf-8"))
    assert [peak["seed_origin"] for peak in sidecar["diagnostics"]["peaks"]] == origins
    rows = read_table(tmp_path / "fit_peaks.csv")
    assert rows[0] == list(table) and [row[-1] for row in rows[1:4]] == origins
    np.testing.assert_array_equal(np.asarray([row[:-1] for row in rows[1:4]], dtype=float)[:, 4], table["tau_peak_s"])


def test_a_close_fit_of_two_gaussians_does_not_separate_broad_overlapping_processes():
    # The audit's D01 example: two Gaussians reproduce the ridge DRT of 30 Ohm at 1 ms and 15 Ohm at 1 s (phi = 0.4)
    # within 4.87 %, yet put 6.59 and 38.50 Ohm at 0.544 ms and 17.95 ms. The relative L2 error is measured against
    # the ridge DRT; only the slower component started on a maximum of that DRT.
    with expected_warnings(BROAD_EDGE):
        result = api.run_peak_analysis(broad_overlapping_zarcs(), cv_type="custom", reg_param=1e-3, N_peaks=2)
    table = result.peak_table()
    assert result.relative_l2_error == pytest.approx(0.0487, abs=5e-5)
    assert result.relative_l2_error == pytest.approx(
        np.linalg.norm(result.gamma_fit_tot - result.simple.gamma) / np.linalg.norm(result.simple.gamma), rel=1e-12
    )
    np.testing.assert_allclose(table["tau_peak_s"], [0.544e-3, 17.95e-3], rtol=1e-3)
    np.testing.assert_allclose(table["peak_area_ohm"], [6.59, 38.50], rtol=1e-3)
    assert table["seed_origin"].tolist() == ["residual", "drt_maximum"]


def _two_separated_zarcs():
    freq = np.logspace(5, -3, 81)
    z = 10 + 50 / (1 + (2j * np.pi * freq * 1e-3) ** 0.9) + 30 / (1 + (2j * np.pi * freq * 1.0) ** 0.9)
    return api.EIS_object(freq, z.real, z.imag)


@pytest.mark.parametrize(
    ("policy", "relative_l2_error"),
    [("most_prominent", 0.0555249), ("low_frequency_first", 0.79655), ("high_frequency_first", 0.515926)],
)
def test_a_sequential_separate_fit_can_leave_a_large_residual_that_its_error_and_warning_report(
    policy, relative_l2_error
):
    # Characterization (N8): 50 Ohm at 1 ms and 30 Ohm at 1 s. Three separate peaks fitted one after the other from
    # the slowest or the fastest maximum on leave 80 % and 52 % of the ridge DRT unexplained; the default selection
    # fits it within 5.6 %. The method, not the code: only the error and the generic warning say so.
    poor = [POOR_FIT] if relative_l2_error > 0.25 else []
    with expected_warnings(*poor):
        result = api.run_peak_analysis(
            _two_separated_zarcs(),
            cv_type="custom",
            reg_param=1e-3,
            peak_method="separate",
            selection_policy=policy,
            N_peaks=3,
        )
    assert result.relative_l2_error == pytest.approx(relative_l2_error, rel=1e-3)


@pytest.mark.parametrize(
    ("peak_method", "n_peaks", "relative_l2_error"),
    [
        ("separate", 4, 0.13102068506044087),
        ("separate", 5, 0.12082293686040577),
        ("separate", 6, 0.10220127257821866),
        ("combine", 4, 0.12408466043236588),
        ("combine", 5, 0.08755127742168525),
        ("combine", 6, 0.05917716792429816),
    ],
)
def test_most_prominent_and_combine_keep_the_largest_positive_residual_seeds(peak_method, n_peaks, relative_l2_error):
    # The reference errors are those of the legacy grid.
    result, _ = _data_1_peaks(n_peaks, peak_method=peak_method, **LEGACY_GRID)
    assert result.relative_l2_error == pytest.approx(relative_l2_error, rel=1e-12, abs=0.0)
    if peak_method == "combine":
        policy = "selection_policy='high_frequency_first' applies only to peak_method='separate'"
        ordered, _ = _data_1_peaks(
            n_peaks, "combine", "high_frequency_first", required=[re.escape(policy)], **LEGACY_GRID
        )
        np.testing.assert_array_equal(ordered.component_centers_log_tau, result.component_centers_log_tau)
        assert ordered.relative_l2_error == result.relative_l2_error


def test_the_combined_fit_of_data_1_completes_at_the_largest_allowed_peak_count():
    # min(10, 107 // 3) peaks; the exact trust-region step of the joint fit can fail with "SVD did not converge" on
    # Apple Accelerate.
    result, _ = _data_1_peaks(10, peak_method="combine")
    assert result.component_curves.shape[0] == 10
    assert result.relative_l2_error < 0.05


def test_a_least_squares_fit_whose_svd_fails_is_run_again_from_the_same_start_with_lsmr(monkeypatch):
    gamma, tau = _mixture([-1.0], [1.5], [3.0])
    _patch_simple(monkeypatch, gamma, tau)
    calls, restart_points = [], []
    real_least_squares = peak_run.least_squares

    def failing_once_least_squares(residual, x0, **kwargs):
        calls.append((np.array(x0), kwargs))
        if len(calls) == 1:
            residual(x0)
            raise np.linalg.LinAlgError("SVD did not converge")

        def recording_residual(params):
            if not restart_points or not np.array_equal(params, restart_points[-1]):
                restart_points.append(np.array(params))
            return residual(params)

        return real_least_squares(recording_residual, x0, **kwargs)

    monkeypatch.setattr(peak_run, "least_squares", failing_once_least_squares)
    events = []
    result = api.run_peak_analysis(
        make_entry(), N_peaks=1, peak_method="separate", progress_callback=lambda event: events.append(event)
    )
    assert len(calls) == 2
    (first_x0, first), (second_x0, second) = calls
    assert "tr_solver" not in first and second.pop("tr_solver") == "lsmr"
    np.testing.assert_array_equal(second_x0, first_x0)
    assert second.keys() == first.keys() and second["method"] == "trf" and second["x_scale"] == "jac"
    np.testing.assert_allclose(result.component_centers_log_tau, [-np.log(10.0)], atol=1e-6)
    assert result.relative_l2_error < 1e-6
    ticks = [event.current for event in events if event.phase == "peak_sequential_optimizer_iteration"]
    np.testing.assert_array_equal(restart_points[0], first_x0)
    assert ticks == list(range(1, 2 + len(restart_points)))  # the restart counts its start point again


@pytest.mark.parametrize("peak_method", ["separate", "combine"])
@pytest.mark.parametrize("policy", ["most_prominent", "high_frequency_first", "low_frequency_first"])
def test_a_fit_without_a_drt_maximum_above_the_thresholds_says_so(monkeypatch, peak_method, policy):
    gamma, tau = _mixture([-2.0, 1.0], [1.0, 0.6], [3.0, 4.0], points=201)
    _patch_simple(monkeypatch, gamma, tau)
    reference = api.run_peak_analysis(make_entry(), N_peaks=2, peak_method=peak_method)
    rejected = r"No maximum of the DRT passed the peak thresholds: all 2 components were seeded on the residual\."
    with expected_warnings(rejected, allowed=(r"selection_policy=",)):
        result = api.run_peak_analysis(
            make_entry(), N_peaks=2, peak_method=peak_method, selection_policy=policy, height_threshold_factor=1e3
        )
    assert result.candidates == () and len(result.selected_candidates) == 2
    for name in ("component_centers_log_tau", "component_amplitudes", "component_widths_log_tau"):
        np.testing.assert_array_equal(getattr(result, name), getattr(reference, name))  # the fit is unchanged


@pytest.mark.parametrize(
    "kwargs",
    [{"N_peaks": 0}, {"N_peaks": 1.5}, {"peak_method": "bogus"}, {"selection_policy": "largest_height"}]
    + [{"peak_distance": 0}, {"peak_prominence": -0.1}, {"height_threshold_factor": np.nan}, {"de_popsize": 0}]
    + [{"separate_max_relative_l2_error": -0.1}, {"de_recombination": 1.1}, {"de_mutation": (1.5, 0.5)}]
    + [{"de_mutation": 2.0}, {"de_mutation": (0.1, 0.5, 1.0)}],
)
def test_invalid_controls_are_rejected_before_the_ridge_run(monkeypatch, kwargs):
    calls = []
    _patch_simple(monkeypatch, *_five_candidate_problem(), calls)
    with pytest.raises(OptionError):
        api.run_peak_analysis(make_entry(), **kwargs)
    assert calls == []


def test_the_default_objective_is_the_combined_fit(monkeypatch):
    assert PeakOptions().peak_method == "combine"
    gamma, tau = _mixture([-2.0, 1.0], [1.0, 0.6], [3.0, 4.0], points=201)
    _patch_simple(monkeypatch, gamma, tau)
    default = api.run_peak_analysis(make_entry(), N_peaks=2)
    combine = api.run_peak_analysis(make_entry(), N_peaks=2, peak_method="combine")
    assert default.options.peak_method == "combine" and default.optimizer_diagnostics["joint_status"] is not None
    np.testing.assert_array_equal(default.component_centers_log_tau, combine.component_centers_log_tau)
    # A policy alone does not switch to the separate fit, which is the only one that uses it.
    with expected_warnings(r"selection_policy='low_frequency_first' applies only to peak_method='separate'\."):
        api.run_peak_analysis(make_entry(), N_peaks=2, selection_policy="low_frequency_first")


class _RidgeRunReached(Exception):
    pass


def _stop_at_the_ridge_run(monkeypatch, calls):
    def fake_simple_run(entry, options, progress_callback=None):
        calls.append(entry.freq.size)
        raise _RidgeRunReached

    monkeypatch.setattr(simple_run, "execute_simple_run", fake_simple_run)


def _peak_count_error(N_peaks, limit, n_frequencies):
    return re.escape(
        f"N_peaks={N_peaks} exceeds the {limit} peaks that {n_frequencies} frequencies support "
        "(three parameters per peak, at most 10)."
    )


@pytest.mark.parametrize(("points", "limit"), [(20, 6), (29, 9), (30, 10), (40, 10)])
def test_the_peak_count_is_limited_to_a_third_of_the_frequencies_and_ten_before_the_ridge_run(
    monkeypatch, points, limit
):
    calls = []
    _stop_at_the_ridge_run(monkeypatch, calls)
    for N_peaks in (limit - 1, limit):
        with pytest.raises(_RidgeRunReached):
            api.run_peak_analysis(make_entry(points), N_peaks=N_peaks)
    assert calls == [points, points]
    for peak_method in ("combine", "separate"):
        with pytest.raises(OptionError, match=_peak_count_error(limit + 1, limit, points)) as caught:
            api.run_peak_analysis(make_entry(points), N_peaks=limit + 1, peak_method=peak_method)
        assert caught.value.details["method"] == "peak_analysis"
    assert calls == [points, points]


def test_the_peak_count_limit_counts_the_frequencies_left_by_the_inductive_discard(monkeypatch):
    calls = []
    _stop_at_the_ridge_run(monkeypatch, calls)
    entry = make_entry(31)
    entry.Z_double_prime[-4:] = 0.5  # the four highest frequencies are inductive
    with pytest.raises(OptionError, match=_peak_count_error(10, 9, 27)):
        api.run_peak_analysis(entry, N_peaks=10, induct_used=2)
    assert calls == []
    for induct_used, N_peaks in ((2, 9), (1, 10)):
        with pytest.raises(_RidgeRunReached):
            api.run_peak_analysis(entry, N_peaks=N_peaks, induct_used=induct_used)
    # The ridge run gets the measured spectrum both times: with induct_used=2 it discards the same four points itself
    # and records how many.
    assert calls == [31, 31]


def test_more_peaks_than_positive_residual_raises_after_the_last_useful_fit(monkeypatch):
    _patch_simple(monkeypatch, *_five_candidate_problem())
    record = {}
    _patch_optimizers(monkeypatch, record)
    # Each replaced fit removes its spike entirely: nothing positive is left for a sixth Gaussian.
    with pytest.raises(SolverError, match="Requested 6 peaks, but no positive residual is left after 5"):
        api.run_peak_analysis(make_entry(), N_peaks=6, peak_distance=1)
    assert len(record["x0"]) == 5


def test_relative_l2_limit_raises_and_poor_fit_otherwise_warns(monkeypatch):
    # One Gaussian started on one of two equal peaks leaves half of the DRT unexplained.
    _patch_simple(monkeypatch, *_mixture([-2.0, 2.0], [1.0, 1.0], [4.0, 4.0], points=201))
    _patch_optimizers(monkeypatch, {})
    with pytest.raises(SolverError):
        api.run_peak_analysis(make_entry(), N_peaks=1, peak_method="separate", separate_max_relative_l2_error=0.05)
    with pytest.warns(RuntimeWarning, match=POOR_FIT) as shown:
        result = api.run_peak_analysis(make_entry(), N_peaks=1, peak_method="separate")
    assert result.relative_l2_error > 0.25
    assert result.warnings == (str(shown[0].message),) and len(shown) == 1
    with pytest.warns(RuntimeWarning, match=POOR_FIT):
        # The other mode's limit.
        api.run_peak_analysis(make_entry(), N_peaks=1, peak_method="separate", combine_max_relative_l2_error=0.05)


def test_failed_least_squares_fit_raises(monkeypatch):
    _patch_simple(monkeypatch, *_five_candidate_problem())
    _patch_optimizers(monkeypatch, {}, local_success=False)
    with pytest.raises(SolverError):
        api.run_peak_analysis(make_entry(), N_peaks=1)


@pytest.mark.parametrize("cancel_phase", ["peak_sequential_optimizer_iteration", "peak_joint_optimizer_iteration"])
def test_cancellation_during_optimization_leaves_the_input_unchanged(monkeypatch, cancel_phase):
    entry = make_entry()
    before = {name: getattr(entry, name).copy() for name in ("freq", "Z_prime", "Z_double_prime")}
    _patch_simple(monkeypatch, *_five_candidate_problem())
    record = {}
    _patch_optimizers(monkeypatch, record)
    phases = []

    def callback(event):
        phases.append(event.phase)
        return event.phase != cancel_phase

    with pytest.raises(CancelledByCallback):
        api.run_peak_analysis(entry, N_peaks=1, peak_method="combine", progress_callback=callback)
    assert phases[0] == "peak_start" and phases[-1] == cancel_phase
    assert len(record["x0"]) == (1 if "sequential" in cancel_phase else 2)
    for name, values in before.items():
        np.testing.assert_array_equal(getattr(entry, name), values)


PEAK_TABLE_HEADER = [
    "peak_number",
    "peak_height_ohm",
    "mu_ln_tau",
    "sigma_ln_tau",
    "tau_peak_s",
    "characteristic_frequency_peak_hz",
    "peak_area_ohm",
    "seed_origin",
]


@pytest.fixture(scope="module")
def example_peaks():
    # Two Gaussians at tau = 0.1002 s and 1.622 s on the example spectrum.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return api.run_peak_analysis(api.load_eis_file(EXAMPLE), cv_type="custom", reg_param=1e-3, N_peaks=2)


def test_the_peak_table_lists_the_fitted_peaks_by_increasing_tau(example_peaks):
    table = example_peaks.peak_table()
    assert list(table) == PEAK_TABLE_HEADER
    np.testing.assert_array_equal(table["peak_number"], [1, 2])
    np.testing.assert_allclose(table["tau_peak_s"], [0.10021, 1.62221], rtol=1e-4)
    np.testing.assert_array_equal(table["mu_ln_tau"], example_peaks.component_centers_log_tau)
    np.testing.assert_array_equal(table["tau_peak_s"], np.exp(table["mu_ln_tau"]))
    np.testing.assert_allclose(table["characteristic_frequency_peak_hz"], 1 / (2 * np.pi * table["tau_peak_s"]))
    height, sigma = table["peak_height_ohm"], table["sigma_ln_tau"]
    np.testing.assert_array_equal(height, example_peaks.component_amplitudes)
    np.testing.assert_array_equal(sigma, example_peaks.component_widths_log_tau)
    np.testing.assert_allclose(table["peak_area_ohm"], height * sigma * np.sqrt(2 * np.pi), rtol=1e-15)
    # The 0.1 s peak started on the tallest maximum of the DRT, the 1.62 s peak on the residual it left.
    assert table["seed_origin"].tolist() == ["drt_maximum", "residual"]


def test_the_drt_export_writes_the_peak_table_above_the_curves_and_into_the_metadata(example_peaks, tmp_path):
    pio.export_drt(example_peaks, tmp_path / "peak_drt.csv")
    table = example_peaks.peak_table()
    rows = read_table(tmp_path / "peak_drt_peaks.csv")
    assert rows[0] == PEAK_TABLE_HEADER
    numbers = [column for name, column in table.items() if name != "seed_origin"]
    np.testing.assert_array_equal(np.asarray([row[:-1] for row in rows[1:3]], dtype=float), np.column_stack(numbers))
    assert [row[0] for row in rows[1:3]] == ["1", "2"] and [row[-1] for row in rows[1:3]] == ["drt_maximum", "residual"]
    # An empty line, then the curves, read back bit-exact.
    lines = (tmp_path / "peak_drt_peaks.csv").read_text(encoding="utf-8-sig").splitlines()
    assert lines[3] == "" and lines[4] == "tau_s,Gaussian_1,Gaussian_2"
    curves = np.column_stack((example_peaks.simple.out_tau, *example_peaks.component_curves))
    np.testing.assert_array_equal(np.asarray(rows[4:], dtype=float), curves)

    metadata = json.loads((tmp_path / "peak_drt.csv.metadata.json").read_text(encoding="utf-8"))
    peaks = metadata["diagnostics"]["peaks"]
    assert [sorted(peak) for peak in peaks] == [sorted(PEAK_TABLE_HEADER)] * 2
    for name, column in table.items():
        np.testing.assert_array_equal([peak[name] for peak in peaks], column)
    assert metadata["diagnostics"]["relative_l2_error"] == example_peaks.relative_l2_error
