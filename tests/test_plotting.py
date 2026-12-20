"""Tests for the axes conventions of the DRT views: gamma(ln tau) against tau, as the results hold them."""

import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from conftest import example_subset
from matplotlib.figure import Figure
from scipy.integrate import trapezoid

from pyDRTtools import api, plotting

RIDGE = {"cv_type": "custom", "reg_param": 1e-3}


@pytest.fixture(scope="module")
def results():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "simple": api.run_simple(example_subset(), **RIDGE),
            "bayesian": api.run_bayesian(example_subset(), NMC_sample=60, burn_in=10, n_chains=2, seed=1, **RIDGE),
            "peak": api.run_peak_analysis(example_subset(), N_peaks=2, peak_method="separate", **RIDGE),
        }


def _drt_axes(result, **kwargs):
    ax = Figure().subplots()
    plotting.plot_drt(ax, result, **kwargs)
    return ax


def _curves(ax):
    """The drawn curves, without the vertical window markers."""
    return [line for line in ax.get_lines() if len(line.get_xdata()) > 2]


@pytest.mark.parametrize("method", ["simple", "bayesian", "peak"])
def test_drt_curves_are_drawn_on_out_tau_without_a_jacobian(results, method):
    result = results[method]
    simple = result.ridge
    ax = _drt_axes(result)
    assert ax.get_xscale() == "log" and ax.get_xlabel() == plotting.TAU_LABEL
    # The ordinate is the DRT per unit of ln tau, as DRTtools labels it.
    assert ax.get_ylabel() == plotting.GAMMA_LABEL == r"$\gamma(\ln\tau)$ / Ω"
    if method == "bayesian":
        expected = [simple.gamma, result.mean, result.lower_bound, result.upper_bound]
    else:
        expected = [simple.gamma, *(result.component_curves if method == "peak" else ())]
    curves = _curves(ax)
    assert len(curves) == len(expected)
    for line, values in zip(curves, expected):
        # The abscissa is tau itself, neither 1/tau nor 1/(2 pi tau); the ordinate is gamma(ln tau), not gamma/tau.
        np.testing.assert_array_equal(line.get_xdata(), simple.out_tau)
        np.testing.assert_array_equal(line.get_ydata(), values)


def test_bayesian_band_has_the_abscissa_and_the_density_of_its_curves(results):
    result = results["bayesian"]
    (band,) = _drt_axes(result).collections
    vertices = band.get_paths()[0].vertices
    tau = result.out_tau
    np.testing.assert_array_equal(np.unique(vertices[:, 0]), tau)
    for bound, pick in ((result.lower_bound, np.min), (result.upper_bound, np.max)):
        drawn = np.array([pick(vertices[vertices[:, 0] == value, 1]) for value in tau])
        np.testing.assert_array_equal(drawn, bound)


@pytest.mark.parametrize("window, divisor", [("1/f", 1.0), ("1/(2pi f)", 2 * np.pi)])
def test_window_markers_use_the_named_frequency_convention(results, window, divisor):
    result = results["simple"]
    ax = _drt_axes(result, window_markers=window)
    markers = sorted(line.get_xdata()[0] for line in ax.get_lines() if len(line.get_xdata()) == 2)
    freq = result.frequency
    # The characteristic frequency of tau is 1/(2 pi tau): its window ends are 1/(2 pi f), not 1/f.
    np.testing.assert_allclose(markers, [1 / (divisor * freq.max()), 1 / (divisor * freq.min())], rtol=1e-15)


@pytest.mark.parametrize("window", ["1/f", "1/(2pi f)", "both"])
def test_a_legend_inside_the_axes_has_a_white_box_that_the_grid_lines_stop_at(results, window):
    # A legend without a background let the vertical grid lines run through the window-marker label.
    ax = _drt_axes(results["simple"], window_markers=window)
    legend = ax.get_legend()
    frame = legend.get_frame()
    assert legend.get_frame_on()
    assert matplotlib.colors.to_hex(frame.get_facecolor()) == "#ffffff" and frame.get_alpha() >= 0.9
    assert frame.get_edgecolor()[3] == 0  # no border: only the grid lines behind the label are hidden
    assert legend.get_zorder() > max(line.get_zorder() for line in ax.get_xgridlines())


@pytest.mark.parametrize("data", ["eis", "simple"])
def test_plot_peaks_draws_nothing_without_a_peak_analysis(results, data):
    # As plot_drt draws nothing for the data alone, plot_peaks draws nothing for what is not a peak analysis.
    ax = Figure().subplots()
    assert plotting.plot_peaks(ax, example_subset() if data == "eis" else results["simple"]) is None
    assert not ax.get_lines()


@pytest.mark.parametrize("plot", [plotting.plot_bode, plotting.plot_residuals])
def test_an_unknown_part_is_refused_with_the_allowed_parts(results, plot):
    with pytest.raises(ValueError, match="part must be one of .*'real'.*'bogus'"):
        plot(Figure().subplots(), results["simple"], part="bogus")


def _boxcar_entry():
    """gamma = 1 Ohm for -5 <= ln(tau) <= -1 behind R_inf = 1 Ohm, 65 frequencies from 1e5 to 1e-4 Hz."""
    freq = np.logspace(5.0, -4.0, 65)
    log_tau = np.linspace(-5.0, -1.0, 2001)
    kernel = 1.0 / (1.0 + 1j * 2 * np.pi * freq[:, None] * np.exp(log_tau)[None, :])
    Z = 1.0 + trapezoid(kernel, log_tau, axis=1)
    return api.EIS_object(freq, Z.real, Z.imag)


@pytest.mark.parametrize("peak_method", ["separate", "combine"])
def test_the_peak_plot_shows_the_apex_of_every_fitted_curve(peak_method):
    """A Gaussian fitted to a boxcar DRT overshoots it; the y limit covers the fitted curves as well as the DRT."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = api.run_peak_analysis(
            _boxcar_entry(), N_peaks=1, cv_type="custom", reg_param=1e-2, peak_method=peak_method
        )
    ax = Figure().subplots()
    plotting.plot_peaks(ax, result)
    highest = max(np.nanmax(line.get_ydata()) for line in ax.get_lines())
    assert highest > np.nanmax(result.simple.gamma)  # the fit does overshoot the DRT here
    assert ax.get_ylim()[1] >= highest


def test_unavailable_bht_scores_are_marked_on_the_score_plot():
    freq = np.logspace(5.0, -2.0, 35)
    with pytest.warns(RuntimeWarning, match="no relaxation signal"):
        result = api.run_bht_consistency(api.EIS_object(freq, np.full(35, 10.0), np.zeros(35)))
    ax = Figure().subplots()
    plotting.plot_bht_scores(ax, result)
    assert [text.get_text() for text in ax.texts].count("n/a") == 6
