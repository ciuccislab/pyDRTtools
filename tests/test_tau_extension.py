"""Collocation grids extended past the measured frequency window (``tau_extension``)."""

import json
import re
import warnings

import numpy as np
import pytest
from boundary20 import LEGACY_GRID, STUDY_OPTIONS, boundary20_spectrum
from conftest import (
    EPS,
    EXAMPLE,
    ROOT,
    assert_roundoff_equal,
    broad_overlapping_zarcs,
    expected_warnings,
    zarc_entry,
)

from pyDRTtools import api, cli, grid_diagnostics
from pyDRTtools.exceptions import OptionError
from pyDRTtools.grid_diagnostics import CollocationGridWarning
from pyDRTtools.lambda_selection import FALLBACK_METHODS, FALLBACK_TARGET
from pyDRTtools.options import (
    BHT_TAU_EXTENSION,
    BHT_TAU_MODE,
    DEFAULT_TAU_EXTENSION,
    DEFAULT_TAU_MODE,
    MAX_TAU_EXTENSION_DECADES,
    BayesianOptions,
    BHTOptions,
    PeakOptions,
    RidgeOptions,
)
from pyDRTtools.rbf_kernels import rbf_eval, x_to_gamma
from pyDRTtools.run_warnings import record_warnings
from pyDRTtools.spectrum import EIS_object, collocation_tau, fine_tau_grid, resolve_collocation_tau

# 152 log-spaced frequencies from 5 MHz down to 20 Hz: 1/f_max = 200 ns.
FREQ = np.logspace(np.log10(5e6), np.log10(20.0), 152)
BASE = {
    "rbf_type": "Gaussian",
    "shape_control": "FWHM Coefficient",
    "coeff": 0.5,
    "der_used": "1st order",
    "data_used": "Combined Re-Im Data",
    "induct_used": 1,
    "cv_type": "custom",
    "reg_param": 1e-3,
}
GUI_DEFAULT = {"cv_type": "custom", "reg_param": 1e-3}
LIB = ROOT / "tutorial" / "data" / "measured" / "LIB_data.txt"


def _spectrum(tau0, ascending=False):
    freq = FREQ[::-1] if ascending else FREQ
    Z = 10.0 + 100.0 / (1.0 + 1j * 2.0 * np.pi * freq * tau0)
    return EIS_object(freq, Z.real, Z.imag)


def _peak(result):
    return float(result.out_tau[np.argmax(result.gamma)])


def _decades(value, target):
    return abs(np.log10(value / target))


# collocation_tau


def test_collocation_tau_without_extension_is_the_reciprocal_frequency():
    for freq in (FREQ, FREQ[::-1]):
        tau = collocation_tau(freq)
        assert np.array_equal(tau, np.divide(1.0, freq))
        assert np.array_equal(collocation_tau(freq, (0.0, 0.0)), np.divide(1.0, freq))


@pytest.mark.parametrize("ascending", [False, True], ids=["descending-freq", "ascending-freq"])
def test_collocation_tau_keeps_the_order_and_the_measured_points(ascending):
    freq = FREQ[::-1] if ascending else FREQ
    # 1 decade is 27.97 steps of 0.0357 decades: 28 steps on each extended side.
    for extension, (n_fast, n_slow) in {(1, 0): (28, 0), (0, 1): (0, 28), (1, 1): (28, 28)}.items():
        tau = collocation_tau(freq, extension)
        assert tau.size == freq.size + n_fast + n_slow
        log_step = np.diff(np.log(tau))
        assert np.all(log_step < 0.0) if ascending else np.all(log_step > 0.0)
        assert np.allclose(log_step, log_step[0], rtol=1e-9)
        start = n_slow if ascending else n_fast
        assert np.array_equal(tau[start : start + freq.size], 1.0 / freq)
        if n_fast:
            assert tau.min() == pytest.approx(20.0e-9, rel=5e-3)  # 200 ns over 28 steps of 0.0357 decades


def test_collocation_tau_uses_the_smallest_whole_number_of_steps():
    freq = np.logspace(3, -1, 41)  # 0.1 decade per step
    assert collocation_tau(freq, (1.0, 0.0)).size == 41 + 10  # exact multiple: no extra step to roundoff
    assert collocation_tau(freq, (1.01, 0.0)).size == 41 + 11
    assert collocation_tau(freq, (0.0, 0.05)).size == 41 + 1


# tau_mode: collocation nodes at 1/f or at the characteristic relaxation times 1/(2 pi f)

ANGULAR = "1/(2pi f)"
# The reason that the remedy of a flagged fast end of the 1/f grid gives for its 0.8 decades.
REACHES_WINDOW = ": the grid then reaches 1/(2 pi f_max), the fastest time the data constrain."


@pytest.mark.parametrize("ascending", [False, True], ids=["descending-freq", "ascending-freq"])
def test_collocation_tau_mode_sets_the_measured_nodes(ascending):
    freq = FREQ[::-1] if ascending else FREQ
    assert np.array_equal(collocation_tau(freq, tau_mode="1/f"), np.divide(1.0, freq))
    for mode in (ANGULAR, "1/(2πf)", "characteristic_time", " 1/(2pi f) "):
        tau = collocation_tau(freq, tau_mode=mode)
        np.testing.assert_allclose(tau, 1.0 / (2.0 * np.pi * freq), rtol=1e-15)
        assert np.array_equal(collocation_tau(freq, (0.0, 0.0), mode), tau)
    assert np.array_equal(collocation_tau(freq, tau_mode="reciprocal_frequency"), np.divide(1.0, freq))


@pytest.mark.parametrize("ascending", [False, True], ids=["descending-freq", "ascending-freq"])
def test_the_extension_continues_the_angular_grid_at_its_log_spacing(ascending):
    freq = FREQ[::-1] if ascending else FREQ
    nodes = 1.0 / (2.0 * np.pi * freq)
    # The angular grid has the log spacing of 1/f: 28 steps per extended decade, as there.
    for extension, (n_fast, n_slow) in {(1, 0): (28, 0), (0, 1): (0, 28), (1, 1): (28, 28)}.items():
        tau = collocation_tau(freq, extension, ANGULAR)
        assert tau.size == freq.size + n_fast + n_slow
        log_step = np.diff(np.log(tau))
        assert np.all(log_step < 0.0) if ascending else np.all(log_step > 0.0)
        assert np.allclose(log_step, log_step[0], rtol=1e-9)
        start = n_slow if ascending else n_fast
        np.testing.assert_allclose(tau[start : start + freq.size], nodes, rtol=1e-15)
        # The angular grid is 1/f shifted by log10(2 pi) = 0.798 decades, with the extension.
        np.testing.assert_allclose(tau, collocation_tau(freq, extension) / (2.0 * np.pi), rtol=1e-12)
        # Each extended side continues 28 mean steps of log10(5 MHz / 20 Hz) / 151 decades from the end node.
        decades = 28 * np.log10(5e6 / 20.0) / 151
        if n_fast:
            assert np.log10(nodes.min() / tau.min()) == pytest.approx(decades, rel=1e-9)
        if n_slow:
            assert np.log10(tau.max() / nodes.max()) == pytest.approx(decades, rel=1e-9)


@pytest.mark.parametrize("value", ["1/(2 pi f)", "2pi f", "", None, 1.0, ("1/f",)])
def test_collocation_tau_rejects_an_unknown_tau_mode(value):
    with pytest.raises(ValueError, match="tau_mode must be '1/f' or '1/\\(2pi f\\)'"):
        collocation_tau(FREQ, tau_mode=value)


def test_tau_mode_is_an_option_of_every_run():
    for options_type in (RidgeOptions, BayesianOptions, PeakOptions, BHTOptions):
        # BHT keeps the legacy grid 1/f as its default.
        assert options_type().tau_mode == ("1/f" if options_type is BHTOptions else ANGULAR)
        for spelling, canonical in (
            (ANGULAR, ANGULAR),
            ("1/(2πf)", ANGULAR),
            ("characteristic_time", ANGULAR),
            ("reciprocal_frequency", "1/f"),
            ("1/f", "1/f"),
        ):
            assert options_type(tau_mode=spelling).tau_mode == canonical
        with pytest.raises(OptionError, match="tau_mode"):
            options_type(tau_mode="omega")


def test_resolve_collocation_tau_follows_the_tau_mode():
    entry = _spectrum(1e-6)
    np.testing.assert_allclose(
        resolve_collocation_tau(entry, RidgeOptions(tau_mode=ANGULAR, tau_extension=(0, 0))),
        1.0 / (2.0 * np.pi * FREQ),
        rtol=1e-15,
    )
    np.testing.assert_array_equal(
        resolve_collocation_tau(entry, BHTOptions(tau_mode=ANGULAR, tau_extension=(1, 1))),
        collocation_tau(FREQ, (1, 1), ANGULAR),
    )
    assert resolve_collocation_tau(entry, RidgeOptions(tau_mode="reciprocal_frequency", tau_extension=(0, 0))) is (
        entry.tau
    )


def test_a_tau_mode_beside_a_tau_grid_is_not_used():
    # The angular tau_mode is the default: one passed cannot be told from it, so a tau_mode beside a tau_grid does
    # not raise.
    for method in ("simple", "bayesian", "peak", "bht"):
        for mode in (ANGULAR, "1/(2πf)", "characteristic_time"):
            options = api.build_options(method, tau_grid=[1e-3, 1e-2], tau_mode=mode)
            assert (options.tau_grid, options.tau_mode) == ((1e-3, 1e-2), "1/f")
        assert api.build_options(method, tau_grid=[1e-3, 1e-2]).tau_grid == (1e-3, 1e-2)
        assert api.build_options(method, tau_grid=[1e-3, 1e-2], tau_mode="1/f").tau_grid == (1e-3, 1e-2)
    # Two nodes: the DRT has not decayed at the first, past 1/(2 pi f_max), which also holds 6.7 % of the resistance.
    fast_mass = "of the polarization resistance is carried by basis functions centred faster than 1/(2 pi f_max)"
    with expected_warnings(re.escape(LEVEL_AT_LIMIT), re.escape(fast_mass)):
        result = api.run_simple(_spectrum(1e-6), **BASE, tau_grid=[1e-8, 1e-3], tau_mode=ANGULAR)
    np.testing.assert_array_equal(result.tau, [1e-8, 1e-3])


@pytest.mark.parametrize("mode", [ANGULAR, "1/(2πf)", "characteristic_time"])
def test_run_simple_collocates_at_the_characteristic_relaxation_times(mode):
    result = api.run_simple(_spectrum(1e-6), **BASE, tau_mode=mode, tau_extension=(0, 0))
    assert result.options.tau_mode == ANGULAR
    np.testing.assert_allclose(result.tau, 1.0 / (2.0 * np.pi * FREQ), rtol=1e-15)
    assert result.x.size == FREQ.size
    assert _decades(_peak(result), 1e-6) < 0.01
    # The nodes lie inside the angular window: nothing is extrapolated, and no slow-mass note is made.
    assert result.extrapolated_fraction == (0.0, 0.0)
    assert result.notes == ()
    # Every run solves at lambda / 10 and 10 lambda.
    assert result.edge_peak is False and result.lambda_sensitivity is not None


def test_the_angular_grid_combines_with_the_extension():
    result = api.run_simple(_spectrum(1e-6), **BASE, tau_mode=ANGULAR, tau_extension=(1, 1))
    np.testing.assert_array_equal(result.tau, collocation_tau(FREQ, (1, 1), ANGULAR))
    assert result.tau.size == 208
    assert result.lambda_sensitivity is not None
    assert _decades(_peak(result), 1e-6) < 0.01


def test_the_angular_grid_recovers_a_fast_zarc_that_1_over_f_clamps():
    # A ZARC at tau_0 = 1/(2 pi f_max): 1/f stops 0.80 decades slower, at its first node 1/f_max.
    freq = np.logspace(-2.0, 6.0, 81)
    fastest = 1.0 / (2.0 * np.pi * freq.max())
    options = {"cv_type": "custom", "reg_param": 1e-3}
    entry = zarc_entry(freq, elements=((50.0, fastest, 0.9),))
    # Both peaks sit within two basis widths of the fast end: an edge-peak warning each, and on the angular
    # grid R_inf trades against the fast end of the DRT as lambda changes.
    with pytest.warns(CollocationGridWarning, match="The DRT peaks at tau"):
        legacy = api.run_simple(entry, **options, **LEGACY_GRID)
    # The angular grid reaches 1/(2 pi f_max): its warning opens with that limit, not with a grid that cuts off.
    with expected_warnings(re.escape(EDGE_AT_LIMIT), r"^R_inf = ") as caught:
        angular = api.run_simple(entry, **options, tau_mode=ANGULAR, tau_extension=(0, 0))
    assert len(caught) == 2 and len({str(record.message) for record in caught}) == 2
    assert all(record.category is CollocationGridWarning for record in caught)
    assert _decades(_peak(legacy), 1.0 / freq.max()) < 0.005
    assert _decades(_peak(legacy), fastest) == pytest.approx(np.log10(2.0 * np.pi), abs=0.01)
    assert angular.tau.min() == pytest.approx(fastest, rel=1e-15)
    assert _decades(_peak(angular), fastest) < 0.03
    assert abs(angular.resistance - 10.0) < abs(legacy.resistance - 10.0)
    # Three times slower, the angular grid holds the peak; 1/f still clamps it to its first node. The broad ZARC
    # (phi = 0.9) has not decayed at the first angular node, 0.48 decades away: the fast end level flags it.
    entry = zarc_entry(freq, elements=((50.0, 3.0 * fastest, 0.9),))
    with pytest.warns(CollocationGridWarning, match="The DRT peaks at tau"):
        legacy = api.run_simple(entry, **options, **LEGACY_GRID)
    with pytest.warns(CollocationGridWarning, match=re.escape(LEVEL_AT_LIMIT)), record_warnings() as recorded:
        angular = api.run_simple(entry, **options, tau_mode=ANGULAR, tau_extension=(0, 0))
    assert legacy.edge_peak and _decades(_peak(legacy), 1.0 / freq.max()) < 0.005
    assert not [text for text in recorded if text.startswith((EDGE_WARNING, EDGE_AT_LIMIT))]
    assert angular.edge_peak and angular.edge_level[0] >= grid_diagnostics.EDGE_LEVEL_MIN_FRACTION
    assert _decades(_peak(angular), 3.0 * fastest) < 0.01
    assert angular.resistance == pytest.approx(10.0, abs=0.5)


@pytest.mark.filterwarnings("ignore:R-hat is", "ignore:Bulk ESS is", "ignore:Tail ESS is")  # 40 retained draws
def test_a_short_bayesian_run_collocates_at_the_characteristic_relaxation_times():
    options = {**BASE, "reg_param": 0.1, "NMC_sample": 60, "burn_in": 20, "n_chains": 2, "seed": 3}
    options["trajectory_time"] = np.pi / 32
    result = api.run_bayesian(_spectrum(1e-6), **options, tau_mode="characteristic_time", tau_extension=(0, 0))
    assert result.options.tau_mode == ANGULAR
    np.testing.assert_allclose(result.simple.tau, 1.0 / (2.0 * np.pi * FREQ), rtol=1e-15)
    assert result.Xs_gamma_chains.shape == (2, FREQ.size, 60)
    assert np.all(result.lower_bound <= result.upper_bound)
    assert _decades(float(result.out_tau[np.argmax(result.mean)]), 1e-6) < 0.05


def test_bht_collocates_at_the_characteristic_relaxation_times():
    result = api.run_bht_consistency(_spectrum(1e-6), tau_mode="1/(2πf)")
    assert result.status == "ok"
    np.testing.assert_allclose(result.tau, 1.0 / (2.0 * np.pi * FREQ), rtol=1e-15)
    assert result.A_H_re.shape == (FREQ.size, FREQ.size)
    assert result.scores["s_res_re"][0] > 0.9


@pytest.mark.parametrize("peak_method", ["separate", "combine"])
def test_a_peak_analysis_collocates_at_the_characteristic_relaxation_times(peak_method):
    result = api.run_peak_analysis(
        _spectrum(1e-6), **BASE, N_peaks=1, peak_method=peak_method, tau_mode=ANGULAR, tau_extension=(0, 0)
    )
    np.testing.assert_allclose(result.simple.tau, 1.0 / (2.0 * np.pi * FREQ), rtol=1e-15)
    assert np.exp(result.component_centers_log_tau[0]) == pytest.approx(1e-6, rel=0.05)


# The default grid: 1/(2 pi f), continued 0.8 decades toward slow times

DEFAULT_GRID = {"tau_mode": ANGULAR, "tau_extension": (0.0, 0.8)}


def test_every_ridge_based_run_defaults_to_the_angular_grid_continued_toward_slow_times():
    from pyDRTtools.options import LEGACY_GRID as OPTIONS_LEGACY_GRID

    for options_type in (RidgeOptions, BayesianOptions, PeakOptions):
        options = options_type()
        assert (options.tau_mode, options.tau_extension) == (ANGULAR, (0.0, 0.8))
    assert (DEFAULT_TAU_MODE, DEFAULT_TAU_EXTENSION) == (ANGULAR, (0.0, 0.8))
    assert OPTIONS_LEGACY_GRID == LEGACY_GRID == {"tau_mode": "1/f", "tau_extension": (0.0, 0.0)}
    assert RidgeOptions(**LEGACY_GRID).tau_mode == "1/f"
    # BHT keeps the legacy grid: on the nodes 1/(2 pi f) it discriminates much less well (test_bht.py).
    assert (BHTOptions().tau_mode, BHTOptions().tau_extension) == (BHT_TAU_MODE, BHT_TAU_EXTENSION)
    assert {"tau_mode": BHT_TAU_MODE, "tau_extension": BHT_TAU_EXTENSION} == LEGACY_GRID


def test_runs_without_grid_options_collocate_on_the_default_grid():
    entry = _spectrum(1e-6)
    expected = collocation_tau(FREQ, (0.0, 0.8), ANGULAR)
    # 23 steps of 0.0358 decades cover 0.8: the grid starts at 1/(2 pi f_max) and ends past 1/f_min.
    assert expected.size == FREQ.size + 23
    assert expected.min() == 1.0 / (2.0 * np.pi * FREQ.max()) and expected.max() > 1.0 / FREQ.min()
    np.testing.assert_array_equal(api.run_simple(entry, **BASE).tau, expected)
    np.testing.assert_array_equal(resolve_collocation_tau(entry, RidgeOptions()), expected)
    # The legacy grid is the measured grid 1/f.
    assert resolve_collocation_tau(entry, RidgeOptions(**LEGACY_GRID)) is entry.tau
    np.testing.assert_array_equal(api.run_simple(entry, **BASE, **LEGACY_GRID).tau, 1.0 / FREQ)


def test_a_tau_grid_replaces_the_default_tau_mode_and_extension():
    for method in ("simple", "bayesian", "peak", "bht"):
        options = api.build_options(method, tau_grid=[1e-3, 1e-2])
        assert (options.tau_mode, options.tau_extension, options.tau_grid) == ("1/f", (0.0, 0.0), (1e-3, 1e-2))
        # A custom grid set on options that hold the default grid replaces it as well.
        replaced = api.build_options(method, api.build_options(method), tau_grid=[1e-3, 1e-2])
        assert (replaced.tau_mode, replaced.tau_extension) == ("1/f", (0.0, 0.0))
        # The default extension of the method is replaced beside any tau_mode, and a tau_mode is not used: the
        # default cannot be told from one passed.
        assert api.build_options(method, tau_grid=[1e-3, 1e-2], tau_mode="1/f").tau_extension == (0.0, 0.0)
        default_extension = api.build_options(method).tau_extension
        for extension in ((0, 0), default_extension):
            options = api.build_options(method, tau_grid=[1e-3, 1e-2], tau_mode=ANGULAR, tau_extension=extension)
            assert (options.tau_mode, options.tau_extension) == ("1/f", (0.0, 0.0))
        # Another extension still defines a grid of its own: for BHT, whose default is (0, 0), so does (0, 0.8).
        for extension in {(0.0, 1.0), (0.0, 0.8)} - {default_extension}:
            with pytest.raises(OptionError, match="tau_grid and a nonzero tau_extension"):
                api.build_options(method, tau_grid=[1e-3, 1e-2], tau_extension=extension)
    result = api.run_simple(_spectrum(1e-6), **BASE, tau_grid=np.logspace(-8, -3, 51))
    np.testing.assert_allclose(result.tau, np.logspace(-8, -3, 51), rtol=1e-15)


def test_the_cli_refuses_a_tau_mode_or_extension_beside_its_tau_grid(tmp_path):
    path = tmp_path / "debye.csv"
    Z = 10.0 + 100.0 / (1.0 + 1j * 2.0 * np.pi * FREQ * 1e-6)
    np.savetxt(path, np.column_stack((FREQ, Z.real, Z.imag)), delimiter=",")
    arguments = ["batch", str(path), "--output-dir", str(tmp_path / "out"), "--cv-type", "custom"]
    grid = ["--tau-grid", "1e-8", "1e-3", "51"]
    # The options replace a default tau_mode or tau_extension by the custom grid; a flag given asks for its grid.
    for flags in (["--tau-mode", "1/(2pi f)"], ["--tau-mode", "characteristic_time"], ["--tau-extension", "0", "0.8"]):
        assert cli.main([*arguments, *grid, *flags]) == cli.EXIT_USAGE_ERROR
    assert not (tmp_path / "out").exists()
    assert cli.main([*arguments, *grid, "--tau-mode", "1/f", "--tau-extension", "0", "0"]) == cli.EXIT_OK


def test_the_cli_help_names_the_default_grid_and_that_of_the_hilbert_transform(capsys):
    assert cli.main(["batch", "--help"]) == cli.EXIT_OK
    text = " ".join(capsys.readouterr().out.split())
    assert "(default 1/(2pi f); '1/f' with --tau-extension 0 0 is the legacy grid" in text
    assert "and the default of the Hilbert transform)" in text
    assert "(default 0 0.8; the Hilbert transform defaults to 0 0)" in text


def test_tau_mode_1_over_f_alone_keeps_the_default_extension_and_is_not_the_legacy_grid():
    # 1/f continued 0.8 decades past 1/f_min: the slow mass of a 30 ms relaxation is a warning there, as on every
    # grid other than the default and the legacy one, not the note of those two.
    with pytest.warns(CollocationGridWarning, match=SLOW_MASS_WARNING):
        result = api.run_simple(_spectrum(30e-3), **BASE, tau_mode="1/f")
    assert result.options.tau_extension == (0.0, 0.8)
    assert result.tau.max() > 1.0 / FREQ.min() and result.notes == ()


def test_the_default_grid_does_not_judge_the_r_inf_spread_of_an_unflagged_run():
    # A 100 ns relaxation: on the default grid, as on the unextended angular one, R_inf spreads by 7.3 % of the
    # polarization resistance over lambda / 10 to 10 lambda, and nothing is flagged. A slow extension other than the
    # default is judged, and warns.
    entry = _spectrum(100e-9)
    for grid in (DEFAULT_GRID, {"tau_mode": ANGULAR, "tau_extension": (0, 0)}):
        with record_warnings() as recorded:
            result = api.run_simple(entry, **BASE, **grid)
        r_inf = result.lambda_sensitivity["R_inf"]
        polarization = grid_diagnostics.polarization_resistance(result.out_tau, result.gamma)
        assert max(r_inf) - min(r_inf) > grid_diagnostics.LAMBDA_SENSITIVITY_R_INF_FRACTION * polarization
        assert result.edge_peak is False and recorded == []
    with pytest.warns(CollocationGridWarning, match="R_inf = .* its spread"):
        api.run_simple(entry, **BASE, tau_mode=ANGULAR, tau_extension=(0, 1))


def test_on_the_default_grid_a_relaxation_faster_than_1_over_f_max_is_extension_mass():
    # tau_0 = 100 ns lies between 1/(2 pi f_max) = 32 ns and 1/f_max = 200 ns: the default grid holds it, and
    # extension_fraction keeps its window [1/f_max, 1/f_min], so its fast entry is not zero.
    result = api.run_simple(_spectrum(1e-7), **BASE)
    assert result.extrapolated_fraction == (0.0, 0.0)
    assert result.extension_fraction[0] > 0.9
    assert _decades(_peak(result), 1e-7) < 0.02


# Options


def test_tau_extension_is_an_option_of_every_run():
    for options_type in (RidgeOptions, BayesianOptions, PeakOptions, BHTOptions):
        assert options_type().tau_extension == ((0.0, 0.0) if options_type is BHTOptions else (0.0, 0.8))
        assert options_type(tau_extension=[1, 0.5]).tau_extension == (1.0, 0.5)


@pytest.mark.parametrize("value", [(-1, 0), "x", (1,), (0, -1), (np.inf, 0), (np.nan, 0), (1, 2, 3), (True, 0), None])
def test_invalid_tau_extension_raises_option_error(value):
    with pytest.raises(OptionError, match="tau_extension"):
        RidgeOptions(tau_extension=value)


def test_each_tau_extension_entry_is_capped_at_ten_decades():
    assert MAX_TAU_EXTENSION_DECADES == 10.0
    assert RidgeOptions(tau_extension=(10, 10)).tau_extension == (10.0, 10.0)
    assert BHTOptions(tau_extension=(10, 0)).tau_extension == (10.0, 0.0)
    for value, side in (((10.01, 0), "fast"), ((0, 11), "slow"), ((12, 0.5), "fast")):
        for method in ("simple", "bayesian", "peak", "bht"):
            with pytest.raises(OptionError, match=rf"tau_extension extends the {side} side .* most is 10 decades"):
                api.build_options(method, tau_extension=value)
        with pytest.raises(OptionError, match=f"{side} side"):
            api.run_simple(_spectrum(1e-6), **BASE, tau_extension=value)
        with pytest.raises(OptionError, match=f"{side} side"):
            api.run_batch([_spectrum(1e-6)], method="simple", **BASE, tau_extension=value)


# Output grid (fine_tau_grid): widened past half a decade until the boundary basis functions have decayed

# 10 frequencies per decade, 100 kHz to 0.1 Hz: the coarsest grid on which the default Gaussian keeps half a decade.
COARSE_FREQ = np.logspace(5, -1, 61)


def _coarse_spectrum():
    Z = 10.0 + 100.0 / (1.0 + 1j * 2.0 * np.pi * COARSE_FREQ * 1e-3)
    return EIS_object(COARSE_FREQ, Z.real, Z.imag)


def _log10_step(out_tau):
    return float(np.mean(np.diff(np.log10(out_tau))))


@pytest.mark.parametrize("rbf_type", ["Gaussian", "PWL"])
def test_the_default_gaussian_and_pwl_keep_the_half_decade_output_grid(rbf_type):
    entry = _coarse_spectrum()
    result = api.run_simple(entry, **{**BASE, "rbf_type": rbf_type}, **LEGACY_GRID)
    assert np.array_equal(result.out_tau, fine_tau_grid(entry.tau))
    assert np.array_equal(result.out_tau, entry.tau_fine)
    assert result.out_tau.size == 10 * entry.tau.size
    assert np.log10(result.out_tau[0]) == pytest.approx(np.log10(entry.tau.min()) - 0.5, abs=1e-12)
    assert np.log10(result.out_tau[-1]) == pytest.approx(np.log10(entry.tau.max()) + 0.5, abs=1e-12)


@pytest.mark.parametrize(
    ("overrides", "floor"),
    [
        ({"rbf_type": "C0 Matern"}, np.exp(-9.0)),
        ({"rbf_type": "C2 Matern"}, np.exp(-9.0)),
        ({"rbf_type": "C4 Matern"}, np.exp(-9.0)),
        ({"rbf_type": "C6 Matern"}, np.exp(-9.0)),
        # Shape Factor 2 reaches exp(-9) 0.65 decades out; at 1.5 the ridge posterior on this grid is improper.
        ({"shape_control": "Shape Factor", "coeff": 2.0}, np.exp(-9.0)),
        ({"rbf_type": "Inverse Quadratic"}, 1e-2),
    ],
    ids=["C0", "C2", "C4", "C6", "broad-Gaussian", "Inverse-Quadratic"],
)
@pytest.mark.parametrize("method", ["simple", "bht"])
@pytest.mark.filterwarnings("ignore:The ridge system is ill conditioned")  # the broad Gaussian
def test_heavy_tailed_or_broad_bases_widen_the_output_grid_until_the_end_bases_decay(overrides, floor, method):
    entry = _coarse_spectrum()
    options = {**BASE, **overrides}
    if method == "simple":
        result = api.run_simple(entry, **options, **LEGACY_GRID)
    else:
        result = api.run_bht_consistency(entry, **{key: options[key] for key in ("rbf_type", "shape_control", "coeff")})
    out_tau, epsilon, rbf_type = result.out_tau, result.epsilon, options["rbf_type"]
    np.testing.assert_array_equal(out_tau, fine_tau_grid(entry.tau, rbf_type=rbf_type, epsilon=epsilon))
    default = fine_tau_grid(entry.tau)
    assert out_tau[0] < default[0] and out_tau[-1] > default[-1]
    # The basis functions at both grid ends have decayed at the outer ends of the output grid ...
    for centre, end in ((entry.tau.min(), out_tau[0]), (entry.tau.max(), out_tau[-1])):
        assert rbf_eval(rbf_type, np.log(end / centre), epsilon) <= floor + 1e-12
    # ... and the output grid is at least as dense in log tau as the half-decade one.
    assert out_tau.size > default.size
    assert _log10_step(out_tau) <= _log10_step(default) * (1.0 + 1e-12)


def test_a_very_broad_basis_caps_the_output_padding_at_three_decades():
    tau = 1.0 / COARSE_FREQ
    out_tau = fine_tau_grid(tau, rbf_type="Gaussian", epsilon=0.05)
    assert np.log10(out_tau[0]) == pytest.approx(np.log10(tau.min()) - 3.0, abs=1e-12)
    assert np.log10(out_tau[-1]) == pytest.approx(np.log10(tau.max()) + 3.0, abs=1e-12)
    # 6 measured decades: the 7-decade half-decade span becomes 12 decades, with the points scaled to match.
    assert out_tau.size == int(np.ceil(10 * tau.size * 12.0 / 7.0))
    assert _log10_step(out_tau) <= _log10_step(fine_tau_grid(tau)) * (1.0 + 1e-12)


def test_the_output_grid_ignores_the_basis_without_a_positive_epsilon():
    tau = 1.0 / COARSE_FREQ
    default = fine_tau_grid(tau)
    for rbf_type, epsilon in (("PWL", 0.05), ("C0 Matern", None), ("C0 Matern", 0.0), (None, 0.05)):
        assert np.array_equal(fine_tau_grid(tau, rbf_type=rbf_type, epsilon=epsilon), default)


# Custom collocation grid (tau_grid)


def test_tau_grid_is_an_option_of_every_run():
    for options_type in (RidgeOptions, BayesianOptions, PeakOptions, BHTOptions):
        assert options_type().tau_grid is None
        options = options_type(tau_grid=np.array([1e-3, 1e-2, 1e-1]))
        assert options.tau_grid == (1e-3, 1e-2, 1e-1) and isinstance(options.tau_grid, tuple)
        assert options_type(tau_grid=[3.0, 2.0]).tau_grid == (3.0, 2.0)  # descending is fine


@pytest.mark.parametrize(
    "value",
    [
        [1.0],
        [],
        [[1.0, 2.0]],
        [1.0, 1.0],
        [1.0, 3.0, 2.0],
        [0.0, 1.0],
        [-1.0, 1.0],
        [1.0, np.inf],
        [1.0, np.nan],
        "1,2",
    ],
)
def test_invalid_tau_grid_raises_option_error(value):
    for options_type in (RidgeOptions, BHTOptions):
        with pytest.raises(OptionError, match="tau_grid"):
            options_type(tau_grid=value)


def test_tau_grid_and_tau_extension_together_raise_option_error():
    for method in ("simple", "bayesian", "peak", "bht"):
        with pytest.raises(OptionError, match="tau_grid and a nonzero tau_extension"):
            api.build_options(method, tau_grid=[1e-3, 1e-2], tau_extension=(1, 0))
        assert api.build_options(method, tau_grid=[1e-3, 1e-2], tau_extension=(0, 0)).tau_grid == (1e-3, 1e-2)


def test_a_two_point_tau_grid_with_the_pwl_second_derivative_raises_option_error():
    # Rejected with the options, before the data are loaded and before the solver sees the grid.
    pwl_m2 = dict(rbf_type="PWL", der_used="2nd order", tau_grid=(1e-4, 1e-2))
    message = r"rbf_type='PWL' with der_used='2nd order' needs a tau_grid of at least 3 timescales.*got 2\."
    with pytest.raises(OptionError, match=message):
        api.run_simple(_spectrum(1e-6), cv_type="custom", **pwl_m2)
    for method in ("simple", "bayesian", "peak", "bht"):
        with pytest.raises(OptionError, match=message):
            api.build_options(method, **pwl_m2)
        assert api.build_options(method, **{**pwl_m2, "der_used": "1st order"}).tau_grid == (1e-4, 1e-2)
        assert len(api.build_options(method, **{**pwl_m2, "tau_grid": (1e-4, 1e-3, 1e-2)}).tau_grid) == 3


def test_resolve_collocation_tau_prefers_the_custom_grid_then_the_extension():
    entry = _spectrum(1e-6)
    assert resolve_collocation_tau(entry, RidgeOptions(**LEGACY_GRID)) is entry.tau
    np.testing.assert_array_equal(
        resolve_collocation_tau(entry, RidgeOptions(tau_mode="1/f", tau_extension=(1, 0))),
        collocation_tau(FREQ, (1, 0)),
    )
    grid = resolve_collocation_tau(entry, BHTOptions(tau_grid=[1e-8, 1e-6, 1e-4]))
    assert grid.dtype == float
    np.testing.assert_array_equal(grid, [1e-8, 1e-6, 1e-4])


def test_run_simple_collocates_on_the_custom_grid():
    tau_grid = np.logspace(-8.0, -3.0, 81)
    result = api.run_simple(_spectrum(1e-6), **BASE, tau_grid=tau_grid)
    np.testing.assert_array_equal(result.tau, tau_grid)
    assert result.A_re.shape == (FREQ.size, result.N_RL + tau_grid.size)
    assert result.lambda_sensitivity is not None  # a custom grid is not the default grid
    assert _decades(_peak(result), 1e-6) < 0.03


def test_the_cli_batch_runs_on_a_custom_grid(tmp_path):
    path = tmp_path / "debye.csv"
    Z = 10.0 + 100.0 / (1.0 + 1j * 2.0 * np.pi * FREQ * 1e-6)
    np.savetxt(path, np.column_stack((FREQ, Z.real, Z.imag)), delimiter=",")
    arguments = ["batch", str(path), "--output-dir", str(tmp_path / "out"), "--cv-type", "custom"]
    assert cli.main([*arguments, "--tau-grid", "1e-8", "1e-3", "51"]) == cli.EXIT_OK
    metadata = json.loads((tmp_path / "out" / "debye" / "metadata.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(metadata["run_options"]["tau_grid"], np.geomspace(1e-8, 1e-3, 51), rtol=1e-12)
    for bad in (["1e-8", "1e-3", "1.5"], ["-1", "1e-3", "5"], ["1e-3", "1e-3", "5"]):
        assert cli.main([*arguments, "--tau-grid", *bad]) == cli.EXIT_USAGE_ERROR
    both = [*arguments, "--tau-grid", "1e-8", "1e-3", "51", "--tau-extension", "1", "0"]
    assert cli.main(both) == cli.EXIT_USAGE_ERROR


def test_the_2000_node_limit_holds_for_tau_grid_of_the_cli_and_for_an_array(tmp_path):
    dense = np.logspace(-9.0, -2.0, 2001)
    for method in ("simple", "bayesian", "bht", "peak"):
        assert len(api.build_options(method, tau_grid=dense[:-1]).tau_grid) == 2000
        with pytest.raises(OptionError, match="2,001 nodes"):
            api.build_options(method, tau_grid=dense)
    path = tmp_path / "debye.csv"
    Z = 10.0 + 100.0 / (1.0 + 1j * 2.0 * np.pi * FREQ * 1e-6)
    np.savetxt(path, np.column_stack((FREQ, Z.real, Z.imag)), delimiter=",")
    arguments = ["batch", str(path), "--output-dir", str(tmp_path / "out"), "--cv-type", "custom"]
    assert cli.main([*arguments, "--tau-grid", "1e-9", "1e-2", "2001"]) == cli.EXIT_USAGE_ERROR
    assert not (tmp_path / "out").exists()


# Recovery of a single fast relaxation


def test_the_legacy_grid_reports_a_faster_relaxation_at_the_first_collocation_point():
    result = api.run_simple(_spectrum(100e-9), **BASE, **LEGACY_GRID)
    assert result.tau.size == 152
    assert _decades(_peak(result), 200e-9) < 0.01


def test_fast_extension_recovers_a_relaxation_below_the_measured_window():
    result = api.run_simple(_spectrum(100e-9), **BASE, tau_mode="1/f", tau_extension=(1, 0))
    assert result.tau.size == 180
    assert result.tau[0] == pytest.approx(20.0e-9, rel=5e-3)
    assert _decades(_peak(result), 100e-9) < 0.03


def test_extension_on_both_ends_recovers_the_same_peak():
    result = api.run_simple(_spectrum(100e-9), **BASE, tau_extension=(1, 1))
    assert result.tau.size == 208
    assert _decades(_peak(result), 100e-9) < 0.03


@pytest.mark.parametrize("extension", [(0, 0), (1, 0), (1, 1)])
def test_frequency_order_does_not_change_the_peak_or_r_inf(extension):
    descending = api.run_simple(_spectrum(100e-9), **BASE, tau_extension=extension)
    ascending = api.run_simple(_spectrum(100e-9, ascending=True), **BASE, tau_extension=extension)
    assert np.array_equal(np.sort(ascending.tau), np.sort(descending.tau))
    assert _peak(ascending) == pytest.approx(_peak(descending), rel=1e-12)
    assert ascending.resistance == pytest.approx(descending.resistance, rel=1e-6)


@pytest.mark.parametrize("extension", [(0, 0), (1, 0), (1, 1)])
def test_a_relaxation_inside_the_window_is_recovered_on_every_grid(extension):
    result = api.run_simple(_spectrum(1e-6), **BASE, tau_extension=extension)
    assert _decades(_peak(result), 1e-6) < 0.01


# Every selector, basis, penalty and data choice runs on the extended grid


# blocked-kf-1se takes about a minute on 208 columns (20 s on the 152 of the grid 1/f); GCV, mGCV and rGCV
# reach it too, since on this noise-free spectrum they select the lower end of the interval and fall back.
_SLOW = pytest.mark.slow


@pytest.mark.parametrize(
    "cv_type",
    [
        pytest.param("GCV", marks=_SLOW),
        pytest.param("mGCV", marks=_SLOW),
        pytest.param("rGCV", marks=_SLOW),
        "LC",
        "re-im",
        "kf",
        pytest.param("blocked-kf-1se", marks=_SLOW),
    ],
)
def test_every_lambda_selector_runs_on_an_extended_grid(cv_type):
    options = {key: value for key, value in BASE.items() if key != "reg_param"}  # reg_param is for "custom" only
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")  # the documented fallback warning of a noise-free spectrum
        result = api.run_simple(_spectrum(100e-9), **{**options, "cv_type": cv_type}, tau_extension=(1, 1))
    selection = result.lambda_selection
    assert selection.requested_method == cv_type
    if selection.effective_method != cv_type:
        assert cv_type in FALLBACK_METHODS and selection.effective_method == FALLBACK_TARGET
    assert result.tau.size == 208
    assert np.all(np.isfinite(result.gamma)) and np.isfinite(result.lambda_value)


@pytest.mark.parametrize(
    "overrides",
    [
        {"rbf_type": "PWL"},
        {"rbf_type": "C2 Matern"},
        {"der_used": "2nd order"},
        {"data_used": "Im Data"},
        {"induct_used": 0},
    ],
    ids=["PWL", "C2-Matern", "2nd-order", "Im-Data", "no-inductance"],
)
def test_other_bases_penalties_and_data_run_on_an_extended_grid(overrides):
    result = api.run_simple(_spectrum(100e-9), **{**BASE, **overrides}, tau_extension=(1, 1))
    assert result.tau.size == 208
    assert result.x.size == 208
    assert np.all(np.isfinite(result.gamma))


# Runs built on the ridge result: the sampler and the peak fit see as many coefficients as collocation times


@pytest.mark.filterwarnings("ignore:R-hat is", "ignore:Bulk ESS is", "ignore:Tail ESS is")  # 40 retained draws
def test_a_short_bayesian_run_completes_on_a_grid_extended_at_both_ends():
    # The noise-free posterior is sharp (sigma from the low-bias reference fit) and presses on many walls, so the
    # default trajectory time leaves HMC stuck; short trajectories at reg_param=0.1 let it move.
    options = {**BASE, "reg_param": 0.1, "NMC_sample": 60, "burn_in": 20, "n_chains": 2, "seed": 3}
    options["trajectory_time"] = np.pi / 32
    result = api.run_bayesian(_spectrum(1e-6), **options, tau_extension=(1, 1))
    n_tau = result.simple.tau.size
    assert n_tau == 208
    assert result.Xs_gamma_chains.shape == (2, n_tau, 60)
    assert result.mu_gamma.shape == (n_tau,) and result.Sigma_gamma.shape == (n_tau, n_tau)
    assert result.out_tau.shape == result.mean.shape == result.lower_bound.shape == result.simple.out_tau.shape
    assert np.all(result.lower_bound <= result.upper_bound)
    assert _decades(float(result.out_tau[np.argmax(result.mean)]), 1e-6) < 0.05


@pytest.mark.parametrize("peak_method", ["separate", "combine"])
def test_a_peak_analysis_completes_on_a_grid_extended_at_both_ends(peak_method):
    result = api.run_peak_analysis(_spectrum(1e-6), **BASE, N_peaks=1, peak_method=peak_method, tau_extension=(1, 1))
    assert result.simple.tau.size == 208
    assert result.component_curves.shape[1] == result.simple.out_tau.size == result.gamma_fit_tot.size
    assert np.exp(result.component_centers_log_tau[0]) == pytest.approx(1e-6, rel=0.05)


# Interfaces


def test_every_entry_point_accepts_tau_extension():
    entry = _spectrum(1e-6)
    assert api.build_options("simple", tau_extension=(1, 1)).tau_extension == (1.0, 1.0)
    assert api.build_options("peak", tau_extension=(0, 2)).tau_extension == (0.0, 2.0)
    for method in ("bht", "bht_consistency"):
        assert api.build_options(method, tau_extension=(1, 1)).tau_extension == (1.0, 1.0)
    # run_batch passes it through as well.
    batch = api.run_batch([entry], method="simple", **BASE, tau_extension=(1, 0))
    assert batch.items[0].result.tau.size == 180


def test_bht_keeps_the_measured_collocation_grid_by_default():
    result = api.run_bht_consistency(_spectrum(1e-6))
    np.testing.assert_array_equal(result.tau, 1.0 / FREQ)


def test_a_bht_batch_without_grid_options_keeps_the_bht_default_grid():
    entry = _spectrum(1e-6)
    batch = api.run_batch([entry], method="bht")
    np.testing.assert_array_equal(batch.items[0].result.tau, 1.0 / FREQ)
    # The grid options of a batch reach its BHT runs, as those of a single run do.
    batch = api.run_batch([entry], method="bht", tau_mode=ANGULAR, tau_extension=(0, 0.8))
    np.testing.assert_array_equal(batch.items[0].result.tau, collocation_tau(FREQ, (0.0, 0.8), ANGULAR))


@pytest.mark.parametrize("grid", ["extension", "custom"])
def test_bht_collocates_on_an_extended_or_custom_grid(grid):
    if grid == "extension":
        options, tau = {"tau_extension": (1, 0)}, collocation_tau(FREQ, (1, 0))
    else:
        tau = np.logspace(-8.0, -1.0, 71)
        options = {"tau_grid": tau}
    result = api.run_bht_consistency(_spectrum(1e-6), **options)
    assert result.status == "ok"
    np.testing.assert_allclose(result.tau, tau, rtol=1e-15)
    assert result.A_H_re.shape == result.A_H_im.shape == (FREQ.size, tau.size)
    assert result.mu_gamma_re.shape == (tau.size + 1,)
    assert result.scores["s_res_re"][0] > 0.9


def test_the_cli_batch_runs_on_an_extended_grid(tmp_path):
    path = tmp_path / "debye.csv"
    Z = 10.0 + 100.0 / (1.0 + 1j * 2.0 * np.pi * FREQ * 1e-6)
    np.savetxt(path, np.column_stack((FREQ, Z.real, Z.imag)), delimiter=",")
    arguments = ["batch", str(path), "--output-dir", str(tmp_path / "out"), "--cv-type", "custom"]
    arguments += ["--reg-param", "1e-3", "--tau-extension", "1", "0"]
    assert cli.main(arguments) == cli.EXIT_OK
    metadata = json.loads((tmp_path / "out" / "debye" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["run_options"]["tau_extension"] == [1.0, 0.0]


# Edge peaks (grid_diagnostics.edge_peaks)

EDGE_WARNING = "The DRT peaks at tau = "
# The opening of a flagged fast end on a grid that reaches 1/(2 pi f_max): a peak, or a level, at that limit.
EDGE_AT_LIMIT = "The DRT peaks at the fast limit of the measured band, 1/(2 pi f_max) = "
LEVEL_AT_LIMIT = "The DRT has not decayed at the fast limit of the measured band, 1/(2 pi f_max) = "


def test_a_peak_at_the_first_collocation_time_warns_and_suggests_a_fast_extension():
    # On the 1/f grid the fast end is extended to 1/(2 pi f_max), 0.8 decades, and the warning says why.
    match = r"fastest collocation time .*tau_extension=\(0\.8, 0\): the grid then reaches 1/\(2 pi f_max\)"
    with pytest.warns(CollocationGridWarning, match=match):
        result = api.run_simple(_spectrum(100e-9), **BASE, **LEGACY_GRID)
    assert result.edge_peak is True and result.suggested_tau_extension == (0.8, 0.0)
    # An edge peak also runs the lambda sensitivity check, whose R_inf moves here too.
    edge = [text for text in result.warnings if text.startswith(EDGE_WARNING)]
    assert len(edge) == 1
    assert [text for text in result.warnings if text not in edge and not text.startswith("R_inf = ")] == []


@pytest.mark.parametrize(("tau0", "extension"), [(100e-9, (1, 0)), (1e-6, (0, 0)), (1e-6, (1, 1))])
def test_a_peak_inside_the_grid_does_not_warn(tau0, extension):
    with record_warnings() as recorded:
        result = api.run_simple(_spectrum(tau0), **BASE, tau_extension=extension)
    assert result.edge_peak is False
    assert not [text for text in recorded if text.startswith((EDGE_WARNING, EDGE_AT_LIMIT, LEVEL_AT_LIMIT))]


def test_a_grid_short_of_the_band_limit_is_extended_to_it():
    # A Debye element at 5 ns, past the first node. A 1/f grid extended by less than 0.8 decades is short of
    # 1/(2 pi f_max): it is extended to it, not a decade.
    with record_warnings() as recorded:
        result = api.run_simple(_spectrum(5e-9), **BASE, tau_mode="1/f", tau_extension=(0.5, 0.0))
    assert not grid_diagnostics.reaches_band_limit(result.tau, FREQ)
    assert result.suggested_tau_extension == (0.8, 0.0)
    [edge] = [text for text in recorded if text.startswith(EDGE_WARNING)]
    assert edge.endswith("Extend it with tau_extension=(0.8, 0)" + REACHES_WINDOW)


# The closing sentences of a flagged fast end (a peak) on a grid that reaches 1/(2 pi f_max), 31.8 ns of FREQ, which
# the opening names: what the data cannot fix there, then the possible causes, none of them asserted.
BAND_LIMIT = (
    "The grid already reaches 1/(2 pi f_max), the fastest time the data constrain, so the data fix neither R_inf nor "
    "the position of the fastest peak"
)
BAND_LIMIT_CAUSES = (
    ". Possible causes are a broad relaxation tail, truncation of the measured band at f_max with resistance "
    "moved into R_inf, or a fast process at or beyond 1/(2 pi f_max) that the data do not resolve; measuring to "
    "higher frequencies tells them apart."
)


@pytest.mark.parametrize(
    "grid",
    [
        pytest.param({}, id="default"),
        pytest.param({"tau_mode": ANGULAR, "tau_extension": (0.0, 0.0)}, id="angular"),
        pytest.param({"tau_mode": ANGULAR, "tau_extension": (0.5, 0.0)}, id="angular-extended"),
        pytest.param({"tau_mode": "1/f", "tau_extension": (0.8, 0.0)}, id="1/f-at-the-window"),
    ],
)
def test_a_fast_end_at_the_band_limit_warns_without_suggesting_an_extension(grid):
    # The Debye element at 5 ns lies 0.8 decades past 1/(2 pi f_max): no grid brings it into the measured band.
    with record_warnings() as recorded:
        result = api.run_simple(_spectrum(5e-9), **BASE, **grid)
    assert grid_diagnostics.reaches_band_limit(result.tau, FREQ)
    assert result.edge_peak is True and result.suggested_tau_extension is None
    [edge] = [text for text in recorded if text.startswith(f"{EDGE_AT_LIMIT}3.18e-08 s: at tau = ")]
    assert "within 2 basis FWHM of the fastest collocation time" in edge and "cut off" not in edge
    sensitivity = result.grid_sensitivity
    # R_inf of the run and of the refit, once: in the comparison's sentence, which goes before the closing one.
    r_inf = f"R_inf changes from {result.resistance:.4g} to {sensitivity.resistance[1]:.4g} Ohm."
    assert edge.endswith(f"{r_inf} {BAND_LIMIT}{BAND_LIMIT_CAUSES}")
    # R_inf: changed by the refit, not fixed by the data, one of the possible causes.
    assert edge.count("R_inf") == 3 and "in this run" not in edge and "tau_extension=" not in edge
    # The comparison's numbers, which would warn on a grid short of the limit, grade a note here and go into the edge
    # warning.
    moved, shift = sensitivity.moved_fraction[0], sensitivity.peak_shift_decades
    assert grid_diagnostics.grid_sensitivity_level(moved, shift) == "warning" and sensitivity.level == "note"
    assert grid_diagnostics.grid_sensitivity_sentence(sensitivity) in edge
    assert not [text for text in recorded if text.startswith("Grid comparison")]


def test_a_custom_grid_at_the_band_limit_says_so_instead_of_widening():
    tau_grid = np.geomspace(1.0 / (2.0 * np.pi * FREQ.max()), 1e-1, 90)
    with record_warnings() as recorded:
        result = api.run_simple(_spectrum(5e-9), **BASE, tau_grid=tau_grid)
    assert result.suggested_tau_extension is None and result.grid_sensitivity is None
    [edge] = [text for text in recorded if text.startswith(f"{EDGE_AT_LIMIT}3.18e-08 s: at tau = ")]
    # No comparison on a custom grid: R_inf of the run alone, before the closing sentences.
    r_inf = f"R_inf is {result.resistance:.4g} Ohm in this run."
    assert edge.endswith(f"{r_inf} {BAND_LIMIT}{BAND_LIMIT_CAUSES}")
    assert "Widen tau_grid" not in edge


def test_the_band_limit_warning_reports_what_moved_and_asserts_no_process():
    # Two contrasting spectra whose DRT peaks at 1/(2 pi f_max): the broad tail of the audit's D01 case, whose
    # analytical DRT has one maximum near 1 ms and no process near 1e-7 s, and Boundary20 C19, a real 10 Ohm RC at
    # 1 us, faster than the first node. Both warnings give what the grid comparison measured (how far the fastest
    # peak and R_inf moved), then the same possible causes.
    runs = {
        "broad tail": (broad_overlapping_zarcs(), dict(rbf_type="Gaussian", **GUI_DEFAULT)),
        "fast RC": (boundary20_spectrum("C19"), dict(STUDY_OPTIONS, **GUI_DEFAULT)),
    }
    closings = {}
    for name, (entry, options) in runs.items():
        with expected_warnings(re.escape(EDGE_AT_LIMIT), allowed=(r"R_inf = .* at lambda = .*: its spread",)) as caught:
            result = api.run_simple(entry, **options)
        [edge] = [str(r.message) for r in caught if str(r.message).startswith(EDGE_AT_LIMIT)]
        s = result.grid_sensitivity
        measured = (
            f"the fastest peak moves from {s.fast_peak_tau:.3g} s to {s.refit_peak_tau:.3g} s "
            f"({s.peak_shift_decades:.2f} decades); R_inf changes from {s.resistance[0]:.4g} to {s.resistance[1]:.4g} "
            "Ohm."
        )
        # The measurement comes first, then what the data cannot fix and the causes; no process is said to be there.
        assert measured in edge and edge.index(measured) < edge.index(BAND_LIMIT)
        assert edge.endswith(f"{measured} {BAND_LIMIT}{BAND_LIMIT_CAUSES}")
        assert "the fast process" not in edge and "lies at or beyond" not in edge
        closings[name] = edge[edge.index(BAND_LIMIT) :]
        if name == "broad tail":
            # The audit's numbers: the first maximum moves from 1.67e-7 s to 1.32e-3 s.
            assert (s.fast_peak_tau, s.refit_peak_tau) == pytest.approx((1.67e-7, 1.32e-3), rel=5e-3)
            assert s.resistance == pytest.approx((0.4596, 0.2516), abs=1e-4)
        else:
            assert s.peak_shift_decades == pytest.approx(0.27, abs=0.005) and s.resistance[1] < 1e-6
    # The data cannot tell the two apart, and neither does the closing.
    assert closings["broad tail"] == closings["fast RC"]


def test_an_ungraded_comparison_at_the_band_limit_still_joins_the_edge_warning():
    # LIB_data.txt as the tutorial runs it on its second grid (blocked-kf-1se selects lambda = 2.5e-3 there): the DRT
    # has not decayed at 1/(2 pi f_max), and the grid comparison moves 0.3 %, too little to grade. At the band limit
    # what it measured is all that the edge warning can report: its numbers go in, and R_inf is quoted there only.
    with record_warnings() as recorded:
        result = api.run_simple(LIB, cv_type="custom", reg_param=2.5e-3, induct_used=1, tau_extension=(0, 1.8))
    sensitivity = result.grid_sensitivity
    assert sensitivity is not None and sensitivity.level is None
    [edge] = [text for text in recorded if text.startswith(LEVEL_AT_LIMIT)]
    sentence = grid_diagnostics.grid_sensitivity_sentence(sensitivity)
    assert f"{sentence} The grid already reaches" in edge and "in this run" not in edge


@pytest.mark.parametrize("points_per_decade", [6, 10, 20, 30])
@pytest.mark.parametrize("order", [1, -1], ids=["descending-freq", "ascending-freq"])
def test_which_grids_reach_the_band_limit(points_per_decade, order):
    freq = np.logspace(5.0, 0.0, 5 * points_per_decade + 1)[::order]
    reaches = grid_diagnostics.reaches_band_limit
    assert reaches(collocation_tau(freq, DEFAULT_TAU_EXTENSION, DEFAULT_TAU_MODE), freq)
    assert reaches(collocation_tau(freq, (0.0, 0.0), ANGULAR), freq)
    assert reaches(collocation_tau(freq, (grid_diagnostics.ANGULAR_GAP_DECADES, 0.0), "1/f"), freq)
    assert not reaches(collocation_tau(freq), freq)
    # One step less than 0.8 decades on the 1/f grid stops short.
    short = grid_diagnostics.ANGULAR_GAP_DECADES - 1.0 / points_per_decade
    assert not reaches(collocation_tau(freq, (short, 0.0), "1/f"), freq)
    # A custom grid: its fastest time at or below the limit, or slower by at most the tolerance.
    limit = grid_diagnostics.band_limit_tau(freq)
    tolerance = grid_diagnostics.BAND_LIMIT_TOLERANCE_DECADES
    for offset, expected in [(-0.5, True), (0.0, True), (0.99 * tolerance, True), (1.01 * tolerance, False)]:
        assert reaches(limit * 10.0 ** (offset + np.array([2.0, 1.0, 0.0])), freq) is expected


def test_the_band_limit_tolerance_is_the_margin_of_the_angular_gap():
    # 0.8 - log10(2 pi) = 0.0018 decades: the 1/f grid extended by 0.8 decades passes the limit by it, and the
    # tolerance accepts as much on the other side, far below a grid step (0.033 decades at 30 points per decade).
    tolerance = grid_diagnostics.BAND_LIMIT_TOLERANCE_DECADES
    assert tolerance == grid_diagnostics.ANGULAR_GAP_DECADES - np.log10(2.0 * np.pi)
    assert 0.0018 < tolerance < 0.002


@pytest.mark.parametrize(
    ("fast", "slow", "tau_mode", "extension", "suggested"),
    [
        (True, False, ANGULAR, (0.0, 0.8), None),
        (True, False, ANGULAR, (0.5, 0.0), None),
        (True, False, "1/f", (0.8, 0.0), None),
        (True, True, ANGULAR, (0.0, 0.8), (0.0, 1.8)),
        (True, True, "1/f", (0.8, 0.0), (0.8, 1.0)),
        (False, True, ANGULAR, (0.0, 0.8), (0.0, 1.8)),
        (True, True, ANGULAR, (0.0, 10.0), None),
    ],
)
def test_a_flagged_fast_end_at_the_band_limit_adds_nothing_to_the_suggestion(
    fast, slow, tau_mode, extension, suggested
):
    # The slow end keeps its decade; the result is None when nothing changes.
    suggest = grid_diagnostics.suggested_tau_extension
    assert suggest(fast, slow, extension, tau_mode=tau_mode, band_limit=True) == suggested
    assert suggest(fast, slow, extension, True, tau_mode, band_limit=True) is None


def test_the_band_limit_sentence_closes_the_warning_of_a_fast_end():
    tau, fwhm, limit = np.logspace(-6.5, 0, 66), 0.23, 1.0 / (2.0 * np.pi * 1e6)
    band = BAND_LIMIT
    # A DRT that has not decayed there has no peak to place: the data do not fix its fast end.
    level_band = band.replace("the position of the fastest peak", "the fast end of the DRT")
    closing = BAND_LIMIT_CAUSES
    # The fast end opens with the limit of the band: nothing is said to be cut off there.
    peak = (
        "The DRT peaks at the fast limit of the measured band, 1/(2 pi f_max) = 1.59e-07 s: at tau = 4e-07 s, within 2 "
        "basis FWHM of the fastest collocation time (3.16e-07 s)."
    )
    common = dict(tau_mode=ANGULAR, band_limit=limit)
    message = grid_diagnostics.edge_peak_message([4e-7], [], tau, (0, 0.8), fwhm, resistance=(2.966, 0.8008), **common)
    # What was measured comes first: R_inf of the run and of the refit.
    assert message == (
        f"{peak} R_inf is 2.966 Ohm in this run and 0.8008 Ohm in the refit of the grid comparison. {band}{closing}"
    )
    # A comparison quotes R_inf of the run and of the refit: the closing sentence does not quote them again.
    comparison = "A refit moves 1 Ohm; R_inf changes from 2.966 to 0.8008 Ohm."
    message = grid_diagnostics.edge_peak_message(
        [4e-7], [], tau, (0, 0.8), fwhm, resistance=(2.966, 0.8008), comparison=comparison, **common
    )
    assert message == f"{peak} {comparison} {band}{closing}"
    # Without a comparison, and where the data do not determine R_inf (Im Data).
    message = grid_diagnostics.edge_peak_message([4e-7], [], tau, (0, 0.8), fwhm, resistance=(2.966, None), **common)
    assert message.endswith(f"{peak} R_inf is 2.966 Ohm in this run. {band}{closing}")
    nan = float("nan")
    level = dict(fast_level=0.2, resistance=(nan, nan))
    message = grid_diagnostics.edge_peak_message([], [], tau, (0, 0.8), fwhm, **level, **common)
    assert message == (
        "The DRT has not decayed at the fast limit of the measured band, 1/(2 pi f_max) = 1.59e-07 s: at the fastest "
        f"collocation time (3.16e-07 s) its coefficient is 20.0 % of the largest (at least 5 %). {level_band}{closing}"
    )
    # Without band_limit, the remedy of a grid short of the limit.
    message = grid_diagnostics.edge_peak_message([], [], tau, (0, 0.8), fwhm, **level, tau_mode=ANGULAR)
    assert message.startswith("The DRT has not decayed at the fastest collocation time (3.16e-07 s)")
    assert message.endswith("Extend it with tau_extension=(1, 0.8).")
    # A flagged slow end keeps its own opening, and its remedy after the sentence.
    message = grid_diagnostics.edge_peak_message([4e-7], [1.0], tau, (0, 0.8), fwhm, **common)
    assert message == (
        f"{peak} It also peaks at tau = 1 s, within 2 basis FWHM of the slowest collocation time (1 s): the "
        f"collocation grid may cut off a slower process. {band}{closing} Extend the grid on the slower side with "
        "tau_extension=(0, 1.8)."
    )
    message = grid_diagnostics.edge_peak_message([], [1.0], tau, (0, 0.8), fwhm, fast_level=0.2, **common)
    assert message.startswith("The DRT has not decayed at the fast limit of the measured band")
    assert " It also peaks at tau = 1 s, within 2 basis FWHM of the slowest collocation time (1 s): " in message
    message = grid_diagnostics.edge_peak_message([4e-7], [1.0], tau, (0, 10), fwhm, **common)
    assert message.endswith(f"{closing} tau_extension is already at its 10-decade limit on the slower side.")
    message = grid_diagnostics.edge_peak_message([4e-7], [1.0], tau, (0, 0), fwhm, custom_grid=True, **common)
    assert message.endswith(f"{closing} Widen tau_grid on the slower side.")
    message = grid_diagnostics.edge_peak_message([4e-7], [], tau, (0, 0), fwhm, custom_grid=True, **common)
    assert message.endswith(f"{band}{closing}")
    # A slow end alone is not affected by the band limit of the fast side.
    message = grid_diagnostics.edge_peak_message([], [1.0], tau, (0, 0.8), fwhm, **common)
    assert message.endswith("a slower process. Extend it with tau_extension=(0, 1.8).")


@pytest.mark.parametrize(
    ("fast", "slow", "tau_mode", "extension", "suggested"),
    [
        (True, False, "1/f", (0.0, 0.0), (0.8, 0.0)),
        (True, True, "1/f", (0.5, 0.3), (0.8, 1.3)),
        (True, False, "1/f", (0.8, 0.0), (1.8, 0.0)),
        (True, False, "1/f", (9.5, 0.0), (10.0, 0.0)),
        (False, True, "1/f", (0.0, 0.0), (0.0, 1.0)),
        (True, False, ANGULAR, (0.0, 0.0), (1.0, 0.0)),
        (True, True, ANGULAR, (0.5, 0.0), (1.5, 1.0)),
    ],
)
def test_the_fast_end_of_the_reciprocal_grid_is_extended_to_the_angular_window(
    fast, slow, tau_mode, extension, suggested
):
    # Only a flagged fast end of the 1/f grid short of 0.8 decades: the slow end and 1/(2pi f) keep one decade. The
    # rule alone, without band_limit: a run passes it for a grid that reaches 1/(2 pi f_max), and then the fast end
    # adds nothing (test_a_flagged_fast_end_at_the_band_limit_adds_nothing_to_the_suggestion).
    assert grid_diagnostics.suggested_tau_extension(fast, slow, extension, tau_mode=tau_mode) == suggested
    assert grid_diagnostics.suggested_tau_extension(fast, slow, extension, True, tau_mode) is None


@pytest.mark.parametrize("points_per_decade", [6, 10, 20, 30])
def test_the_suggested_fast_extension_reaches_the_angular_window_at_any_density(points_per_decade):
    # log10(2 pi) = 0.798 decades rounded up to 0.8: the whole steps collocation_tau adds reach 1/(2 pi f_max).
    assert grid_diagnostics.ANGULAR_GAP_DECADES == 0.8 >= np.log10(2.0 * np.pi)
    freq = np.logspace(5.0, 0.0, 5 * points_per_decade + 1)
    tau = collocation_tau(freq, (grid_diagnostics.ANGULAR_GAP_DECADES, 0.0), "1/f")
    window = 1.0 / (2.0 * np.pi * freq.max())
    assert tau.min() <= window
    # And no further than needed: one step fewer stops short of the window.
    step = np.log10(freq[0] / freq[1])
    assert tau.min() * 10**step > window


def test_the_suggested_extension_stops_at_the_cap():
    tau, fwhm = np.logspace(-6, 0, 61), 0.23
    message = grid_diagnostics.edge_peak_message([1e-6], [], tau, (9.5, 0), fwhm)
    assert message.endswith("tau_extension=(10, 0).")
    message = grid_diagnostics.edge_peak_message([1e-6], [1.0], tau, (10, 1), fwhm)
    assert message.endswith("tau_extension=(10, 2).")
    message = grid_diagnostics.edge_peak_message([1e-6], [], tau, (10, 1), fwhm)
    assert message.endswith("tau_extension is already at its 10-decade limit there.")
    message = grid_diagnostics.edge_peak_message([1e-6], [], tau, (0, 0), fwhm, custom_grid=True)
    assert message.endswith("Widen tau_grid on the faster side.")


def test_edge_peaks_counts_an_end_maximum_and_ignores_ripples():
    # At the slow end of a ridge DRT the regularization pulls a cut-off peak about 0.2 decades inside the grid,
    # beyond two FWHM, so the slow side is tested on given curves.
    tau = np.logspace(-6, 0, 61)
    out_tau = np.logspace(-6.5, 0.5, 71)
    log_out = np.log10(out_tau)
    fwhm = grid_diagnostics.basis_fwhm_log_tau("PWL", 0.0, tau)  # 0.1 decade in ln tau
    assert fwhm == pytest.approx(0.1 * np.log(10.0))
    main = np.exp(-0.5 * ((log_out + 3.0) / 0.2) ** 2)
    rising = main + 0.5 * np.clip(log_out, -0.5, None) + 0.25  # highest at the slow end of out_tau
    assert grid_diagnostics.edge_peaks(out_tau, rising, tau, fwhm) == ((), (pytest.approx(out_tau[-1]),))
    ripple = main + 0.01 * np.exp(-0.5 * ((log_out + 6.0) / 0.05) ** 2)  # 1 % of the peak: not a peak
    assert grid_diagnostics.edge_peaks(out_tau, ripple, tau, fwhm) == ((), ())
    assert grid_diagnostics.edge_peaks(out_tau, np.zeros_like(out_tau), tau, fwhm) == ((), ())


def test_a_central_peak_on_a_sparse_grid_is_not_an_edge_peak():
    # 8 frequencies over 3 decades: two basis FWHM (3.95 in ln tau) exceed half the grid span (3.45), so
    # without the cap the peak at 10**-1.5 s, mid-grid, would be flagged at both ends.
    freq = np.logspace(3, 0, 8)
    Z = 10.0 + 100.0 / (1.0 + 1j * 2.0 * np.pi * freq * 10**-1.5)
    with record_warnings() as recorded:
        result = api.run_simple(EIS_object(freq, Z.real, Z.imag), **BASE)
    assert result.edge_peak is False
    assert not [text for text in recorded if text.startswith((EDGE_WARNING, EDGE_AT_LIMIT, LEVEL_AT_LIMIT))]


def test_a_peak_counts_at_the_nearer_end_only():
    tau = np.logspace(-3, 0, 31)
    out_tau = np.logspace(-3.5, 0.5, 41)
    gamma = np.exp(-0.5 * ((np.log10(out_tau) + 1.4) / 0.2) ** 2)  # peak 1.4 decades from the slow end
    # A FWHM wide enough to reach both ends without the cap.
    fwhm = 3.0 * np.log(10.0)
    assert grid_diagnostics.edge_peak_reach(tau, fwhm) == (pytest.approx(0.75 * np.log(10.0)), True)
    assert grid_diagnostics.edge_peaks(out_tau, gamma, tau, fwhm) == ((), ())
    near_slow = np.exp(-0.5 * ((np.log10(out_tau) + 0.5) / 0.2) ** 2)
    assert grid_diagnostics.edge_peaks(out_tau, near_slow, tau, fwhm) == ((), (pytest.approx(10**-0.5),))


# The fast end level (grid_diagnostics.edge_level)


@pytest.mark.parametrize("order", [1, -1], ids=["ascending-tau", "descending-tau"])
def test_edge_level_divides_the_end_coefficients_by_the_largest(order):
    tau = np.array([1e-5, 1e-4, 1e-3, 1e-2])[::order]
    x = np.array([2.0, 4.0, 1.0, 0.5])[::order]
    assert grid_diagnostics.edge_level(x, tau) == (0.5, 0.125)


def test_edge_level_without_a_positive_coefficient():
    tau = np.logspace(-5, -2, 4)
    assert grid_diagnostics.edge_level(np.zeros(4), tau) == (0.0, 0.0)
    assert grid_diagnostics.edge_level(np.array([]), np.array([])) == (0.0, 0.0)
    assert np.isnan(grid_diagnostics.edge_level(np.array([1.0, np.nan, 0.0, 0.0]), tau)).all()


@pytest.mark.parametrize("rbf_type", ["PWL", "Gaussian"])
def test_a_run_reports_the_end_coefficients_of_its_basis(rbf_type):
    # A Debye element at 100 ns peaks at the first node, 1/f_max = 200 ns: the largest coefficient is there.
    with expected_warnings(EDGE_WARNING, allowed=("R_inf = ",)):
        result = api.run_simple(_spectrum(100e-9), **{**BASE, "rbf_type": rbf_type}, **LEGACY_GRID)
    assert result.edge_level == (1.0, 0.0)
    # For PWL the coefficient is the DRT itself at the node: one product of the basis row there with x.
    if rbf_type == "PWL":
        fastest = np.argmin(result.tau)
        _, at_node = x_to_gamma(result.x, result.tau[fastest : fastest + 1], result.tau, result.epsilon, "PWL")
        assert_roundoff_equal(at_node, [result.x[fastest]], dimension=result.tau.size)


def test_the_level_message_names_the_share_and_the_fastest_time():
    tau, fwhm = np.logspace(-5, 0, 51), 0.23
    message = grid_diagnostics.edge_peak_message([], [], tau, (0, 0), fwhm, fast_level=0.592, tau_mode="1/f")
    assert message == (
        "The DRT has not decayed at the fastest collocation time (1e-05 s), where its coefficient is 59.2 % of the "
        "largest (at least 5 %): the collocation grid may cut off a faster process. Extend it with "
        "tau_extension=(0.8, 0): the grid then reaches 1/(2 pi f_max), the fastest time the data constrain."
    )
    # With a slow edge peak: one warning for both ends; the slow end still gets one decade.
    message = grid_diagnostics.edge_peak_message([], [1.0], tau, (0, 0), fwhm, fast_level=0.1, tau_mode="1/f")
    assert message.startswith("The DRT peaks at tau = 1 s, within 2 basis FWHM of the slowest collocation time")
    assert ", and has not decayed at the fastest collocation time (1e-05 s), where its coefficient is 10.0 %" in message
    assert message.endswith("a faster and slower process. Extend it with tau_extension=(0.8, 1)" + REACHES_WINDOW)
    # The 1/(2pi f) grid starts at 1/(2 pi f_max) already: one decade, without the reason.
    message = grid_diagnostics.edge_peak_message([], [1.0], tau, (0, 0), fwhm, fast_level=0.1, tau_mode=ANGULAR)
    assert message.endswith("a faster and slower process. Extend it with tau_extension=(1, 1).")
    message = grid_diagnostics.edge_peak_message(
        [], [], tau, (0, 0), fwhm, custom_grid=True, fast_level=0.1, tau_mode="1/f"
    )
    assert message.endswith("Widen tau_grid on the faster side.")
    message = grid_diagnostics.edge_peak_message([], [], tau, (10, 0), fwhm, fast_level=0.1, tau_mode="1/f")
    assert message.endswith("tau_extension is already at its 10-decade limit there.")


def test_a_slow_tail_cut_at_f_min_is_not_flagged_by_its_level():
    # A finite-length Warburg element with T = 1 s from 100 kHz to 1 Hz: its DRT still holds half its largest value
    # at the slowest collocation time, which the slow-mass note covers.
    freq = np.logspace(5, 0, 101)
    s = np.sqrt(2j * np.pi * freq * 1.0)
    tanh = (1.0 - np.exp(-2.0 * s)) / (1.0 + np.exp(-2.0 * s))  # tanh(s) without the overflow of exp(2 s)
    Z = 2.0 + 10.0 / (1.0 + 2j * np.pi * freq * 1e-4) + 20.0 * tanh / s
    with record_warnings() as recorded:
        result = api.run_simple(EIS_object(freq, Z.real, Z.imag), **STUDY_OPTIONS, **LEGACY_GRID, **GUI_DEFAULT)
    assert result.edge_level[1] > 0.5 > grid_diagnostics.EDGE_LEVEL_MIN_FRACTION
    assert result.edge_level[0] < grid_diagnostics.EDGE_LEVEL_MIN_FRACTION
    assert result.edge_peak is False and result.suggested_tau_extension is None
    assert recorded == []
    # Beside it, the ripples of the Warburg DRT move with lambda: notes of the peak stability.
    [note] = [text for text in result.notes if not text.startswith("Lambda sensitivity: ")]
    assert "Warburg element" in note


def test_a_battery_spectrum_is_flagged_at_its_fast_end_only():
    # LIB_data.txt under mGCV (its fallback, lambda 0.0096) without an inductance: gamma ends at 8.4 % of its
    # largest value at the fast end and 40 % at the slow one, the diffusion tail.
    with pytest.warns(
        CollocationGridWarning, match="The DRT has not decayed at the fastest collocation time"
    ) as caught:
        result = api.run_simple(LIB, cv_type="mGCV", induct_used=0, **LEGACY_GRID)
    fast, slow = result.edge_level
    assert fast >= grid_diagnostics.EDGE_LEVEL_MIN_FRACTION and slow >= grid_diagnostics.EDGE_LEVEL_MIN_FRACTION
    assert result.suggested_tau_extension == (0.8, 0.0)
    [edge] = [str(r.message) for r in caught if str(r.message).startswith("The DRT ")]
    assert "slow" not in edge and "a faster process" in edge


@pytest.mark.filterwarnings("ignore:R-hat is", "ignore:Bulk ESS is", "ignore:Tail ESS is")
def test_bayesian_and_peak_results_carry_the_edge_flag_and_warning_of_their_ridge_run():
    entry = _spectrum(100e-9)
    with pytest.warns(CollocationGridWarning, match=EDGE_WARNING):
        bayes = api.run_bayesian(
            entry, **{**BASE, "reg_param": 0.1}, NMC_sample=60, burn_in=20, n_chains=2, seed=3, **LEGACY_GRID
        )
    with pytest.warns(CollocationGridWarning, match=EDGE_WARNING):
        peak = api.run_peak_analysis(entry, **BASE, N_peaks=1, **LEGACY_GRID)
    for result in (bayes, peak):
        assert result.ridge.edge_peak is True
        assert any(text.startswith(EDGE_WARNING) for text in result.warnings)


# Extrapolated fraction (grid_diagnostics.extrapolated_fraction)

FAST_MASS_WARNING = r"faster than 1/\(2 pi f_max\) = 3\.18e-08 s: R_inf and L are weakly determined there"


def test_extrapolated_fraction_counts_the_basis_functions_outside_the_angular_window():
    freq = np.array([1e3, 1e2, 1e1])  # window 1/(2 pi f): 1.59e-4 s to 1.59e-2 s
    tau = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    x = np.array([1.0, 2.0, 3.0, 0.0, 4.0])
    fast, slow = grid_diagnostics.extrapolated_fraction(x, tau, freq, "Gaussian")
    assert (fast, slow) == (pytest.approx(3 / 10), pytest.approx(4 / 10))
    # PWL weighs each hat by its area: half a step at the ends of this uniform grid.
    assert grid_diagnostics.extrapolated_fraction(x, tau, freq, "PWL") == (
        pytest.approx(2.5 / 7.5),
        pytest.approx(2 / 7.5),
    )
    assert np.isnan(grid_diagnostics.extrapolated_fraction(np.zeros(5), tau, freq, "Gaussian")).all()


def test_the_default_grid_has_no_fast_extrapolated_mass():
    # 1/f_max lies 0.8 decades above 1/(2 pi f_max): no basis function of the default grid is centred below it.
    result = api.run_simple(_spectrum(100e-9), **BASE)
    assert result.extrapolated_fraction[0] == 0.0


@pytest.mark.parametrize(("tau0", "extension"), [(1e-6, (0, 0)), (1e-6, (1, 1)), (100e-9, (1, 0))])
def test_a_relaxation_inside_the_window_has_no_extrapolated_mass(tau0, extension):
    with record_warnings() as recorded:
        result = api.run_simple(_spectrum(tau0), **BASE, tau_extension=extension)
    assert result.extrapolated_fraction == (0.0, 0.0)
    assert not [text for text in recorded if "of the polarization resistance is carried by" in text]


def test_fast_mass_outside_the_window_warns_that_r_inf_and_l_are_weakly_determined():
    with pytest.warns(CollocationGridWarning, match=FAST_MASS_WARNING):
        result = api.run_simple(_spectrum(10e-9), **BASE, tau_extension=(2, 0))
    fast, slow = result.extrapolated_fraction
    assert fast > grid_diagnostics.EXTRAPOLATED_FRACTION_THRESHOLD and slow == 0.0
    assert any("an inductance a*tau" in text for text in result.warnings)


SLOW_MASS_WARNING = r"slower than 1/\(2 pi f_min\).*series capacitance tau/a"


@pytest.mark.parametrize("grid", [{}, LEGACY_GRID], ids=["default", "legacy"])
def test_slow_mass_on_the_default_grid_is_a_note_not_a_warning(caplog, grid):
    # A Debye element at 30 ms, beyond 1/(2 pi f_min) = 8 ms: the slow end of the default and of the legacy grid is
    # 0.8 decades past the window. Only the default grid has nodes past 1/f_min = 50 ms (its 23 steps end at 53 ms).
    with record_warnings() as recorded, caplog.at_level("INFO", logger="pyDRTtools.simple_run"):
        result = api.run_simple(_spectrum(30e-3), **BASE, **grid)
    slow, slow_extension = result.extrapolated_fraction[1], result.extension_fraction[1]
    assert slow > grid_diagnostics.EXTRAPOLATED_FRACTION_THRESHOLD
    assert (slow_extension > 0.0) if grid == {} else (slow_extension == 0.0)
    assert not [text for text in recorded if "slower than" in text]
    [note] = result.notes
    assert f"{100 * slow:.1f} % of the polarization resistance" in note
    assert f"and {100 * slow_extension:.1f} % slower than 1/f_min = 0.05 s" in note
    assert "Warburg element or a CPE" in note and "not of the collocation grid" in note
    assert [r.getMessage() for r in caplog.records if r.levelname == "INFO" and r.getMessage() == note] == [note]


@pytest.mark.parametrize("extension", [(0, 1), (1, 0)])
def test_slow_mass_on_an_extended_grid_warns_about_the_low_frequency_resistance(extension):
    with pytest.warns(CollocationGridWarning, match=SLOW_MASS_WARNING):
        result = api.run_simple(_spectrum(30e-3), **BASE, tau_mode="1/f", tau_extension=extension)
    assert result.extrapolated_fraction[1] > grid_diagnostics.EXTRAPOLATED_FRACTION_THRESHOLD
    assert result.notes == ()


def test_a_run_without_slow_mass_has_no_notes():
    assert api.run_simple(_spectrum(1e-6), **BASE).notes == ()


def test_messages_name_only_the_sides_above_the_threshold():
    above = grid_diagnostics.EXTRAPOLATED_FRACTION_THRESHOLD * 1.01
    below = grid_diagnostics.EXTRAPOLATED_FRACTION_THRESHOLD
    assert grid_diagnostics.extrapolated_fraction_messages((below, below), FREQ) == []
    [fast] = grid_diagnostics.extrapolated_fraction_messages((above, 0.0), FREQ)
    assert "R_inf and L are weakly determined" in fast
    [slow] = grid_diagnostics.extrapolated_fraction_messages((np.nan, above), FREQ)
    assert "low-frequency resistance" in slow
    assert grid_diagnostics.extrapolated_fraction_messages((np.nan, above), FREQ, slow_side=False) == []


def test_the_slow_mass_note_quotes_both_fractions_above_the_threshold_only():
    below = grid_diagnostics.EXTRAPOLATED_FRACTION_THRESHOLD
    assert grid_diagnostics.slow_mass_note((0.0, below), (0.0, 0.0), FREQ) is None
    assert grid_diagnostics.slow_mass_note((0.0, np.nan), (0.0, np.nan), FREQ) is None
    note = grid_diagnostics.slow_mass_note((0.0, 0.25), (0.0, 0.125), FREQ)
    assert note.startswith("25.0 % of the polarization resistance")
    assert "and 12.5 % slower than 1/f_min = 0.05 s" in note


# Extension fraction (grid_diagnostics.extension_fraction): the share outside the measured grid 1/f


def test_extension_fraction_counts_the_basis_functions_outside_the_measured_grid():
    freq = np.array([1e3, 1e2, 1e1])  # grid 1/f: 1e-3 s to 1e-1 s
    tau = np.array([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    x = np.array([1.0, 2.0, 3.0, 0.0, 4.0])
    assert grid_diagnostics.extension_fraction(x, tau, freq, "Gaussian") == (
        pytest.approx(1 / 10),
        pytest.approx(4 / 10),
    )
    assert np.isnan(grid_diagnostics.extension_fraction(np.zeros(5), tau, freq, "Gaussian")).all()


def test_the_default_grid_has_no_extension_mass():
    result = api.run_simple(_spectrum(1e-6), **BASE)
    assert result.extension_fraction == (0.0, 0.0)


def test_a_relaxation_between_the_two_windows_is_extension_mass_but_not_extrapolated_mass():
    # tau_0 = 100 ns lies between 1/(2 pi f_max) = 32 ns and 1/f_max = 200 ns.
    result = api.run_simple(_spectrum(1e-7), **BASE, tau_extension=(1, 0))
    assert result.extrapolated_fraction[0] < 0.05
    assert result.extension_fraction[0] > 0.9
    fractions = result.window_fractions()
    assert fractions["extrapolated_fraction_1/(2πf)_fast"] == result.extrapolated_fraction[0]
    assert fractions["extension_fraction_1/f_fast"] == result.extension_fraction[0]


def test_summaries_and_batch_exports_carry_both_fractions(tmp_path):
    from pyDRTtools.batch import export_batch
    from pyDRTtools.io import export_metadata
    from pyDRTtools.results import WINDOW_FRACTION_KEYS

    batch = api.run_batch([_spectrum(1e-7)], method="simple", **BASE, tau_extension=(1, 0))
    result = batch.items[0].result
    assert export_metadata(result)["diagnostics"]["window_fractions"] == result.window_fractions()
    [row] = export_batch(batch, tmp_path / "out")
    assert {key: row[key] for key in WINDOW_FRACTION_KEYS} == result.window_fractions()
    header = (tmp_path / "out" / "batch_summary.csv").read_text(encoding="utf-8-sig").splitlines()[0].split(",")
    assert set(WINDOW_FRACTION_KEYS) <= set(header)
    [folder] = [path for path in (tmp_path / "out").iterdir() if path.is_dir()]
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["diagnostics"]["window_fractions"] == result.window_fractions()


# Lambda sensitivity (grid_diagnostics.lambda_sensitivity)

LAMBDA_SENSITIVITY_WARNING = r"R_inf = 7\.68, 5\.18, 0 Ohm at lambda = 0\.0001, 0\.001, 0\.01: its spread"


def test_the_default_grid_without_an_edge_peak_has_a_lambda_sensitivity_too():
    result = api.run_simple(_spectrum(1e-6), **BASE, **LEGACY_GRID)
    assert result.edge_peak is False
    sensitivity = result.lambda_sensitivity
    assert sensitivity["lambda"] == pytest.approx((1e-4, 1e-3, 1e-2), rel=1e-15)
    # The existing keys first, in their order, then the peaks and their stability.
    assert list(sensitivity) == [
        "lambda",
        "R_inf",
        "L",
        "peaks",
        "peak_neighbours",
        "peak_shift_decades",
        "unstable_peaks",
    ]
    assert sensitivity["R_inf"][1] == result.resistance and sensitivity["L"][1] == result.inductance
    # The 1 us relaxation is one stable peak at each lambda.
    assert [len(peaks) for peaks in sensitivity["peaks"]] == [1, 1, 1]
    assert sensitivity["unstable_peaks"] == () and result.notes == ()


def test_the_r_inf_spread_does_not_warn_on_an_unextended_grid_without_a_flagged_end():
    # tau_0 = 100 ns on the unextended 1/(2 pi f) grid (first node 31.8 ns): no edge peak, yet R_inf spreads by
    # 7.3 % of the polarization resistance over the three lambdas. Only an extended or custom grid or a flagged
    # end judges the spread.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = api.run_simple(_spectrum(1e-7), **BASE, tau_mode=ANGULAR, tau_extension=(0.0, 0.0))
    assert result.edge_peak is False
    assert [r for r in caught if r.category is CollocationGridWarning] == []
    assert not [text for text in result.warnings if text.startswith("R_inf = ")]
    polarization = grid_diagnostics.polarization_resistance(result.out_tau, result.gamma)
    spread = max(result.lambda_sensitivity["R_inf"]) - min(result.lambda_sensitivity["R_inf"])
    assert spread > grid_diagnostics.LAMBDA_SENSITIVITY_R_INF_FRACTION * polarization
    assert grid_diagnostics.lambda_sensitivity_message(result.lambda_sensitivity, polarization) is not None


def test_the_lambda_sensitivity_solves_leave_the_main_solution_unchanged():
    from pyDRTtools import ridge_core

    entry = boundary20_spectrum("C02")
    result = api.run_simple(entry, **STUDY_OPTIONS, **GUI_DEFAULT, **LEGACY_GRID)
    assert result.lambda_sensitivity["unstable_peaks"]  # the extra solves ran, and found something to note
    # The same computation on the same inputs in one process gives the same bits.
    solved = ridge_core.solve_prepared_ridge(
        ridge_core.prepare_ridge_system(entry, result.options), result.lambda_value, result.options.sigma_n
    )
    for name in ("out_tau", "gamma", "x", "x_map", "mu", "Sigma_inv", "z_real_fit", "z_imag_fit"):
        np.testing.assert_array_equal(getattr(result, name), getattr(solved, name))
    assert (result.resistance, result.inductance) == (solved.resistance, solved.inductance)


ZERO_DRT_NOTE = "The DRT is zero to working precision: its largest value, "


def test_a_drt_without_peaks_has_no_peak_stability_and_only_the_zero_drt_note():
    # A resistance in series with an inductance: R_inf and L hold the whole spectrum, and gamma is 0 at all three
    # lambdas.
    freq = boundary20_spectrum("C01").freq
    # Z'' is positive, as for an inductance.
    with expected_warnings(r"Most imaginary impedance values are positive"):
        entry = EIS_object(freq, np.full(freq.size, 2.0), 2.0 * np.pi * freq * 1e-6, imaginary="Zpp")
        result = api.run_simple(entry, **{**STUDY_OPTIONS, "induct_used": 1}, **GUI_DEFAULT, **LEGACY_GRID)
    # The ridge solve leaves rounding in gamma on some BLAS builds, so zero means below the zero-DRT guard.
    assert np.all(np.isfinite(result.gamma)) and np.all(result.gamma >= 0.0)
    assert np.max(np.abs(result.gamma)) < grid_diagnostics.ZERO_DRT_FRACTION * np.max(np.abs(entry.Z_exp))
    sensitivity = result.lambda_sensitivity
    assert sensitivity["peaks"] == ((), (), ())
    assert sensitivity["peak_neighbours"] == sensitivity["peak_shift_decades"] == sensitivity["unstable_peaks"] == ()
    # A DRT that is zero to working precision says so in one note.
    [note] = result.notes
    assert note.startswith(ZERO_DRT_NOTE) and "is below 1e-09 of the largest |Z| of the data" in note


def test_peak_stability_judges_the_peaks_of_the_selected_lambda_only():
    stability = grid_diagnostics.peak_stability
    # No peak at lambda: nothing to judge, whatever the neighbours hold.
    assert stability(((1e-3, 1e-1), (), (1e-2,))) == {
        "peak_neighbours": (),
        "peak_shift_decades": (),
        "unstable_peaks": (),
    }
    assert grid_diagnostics.unstable_peak_notes({"lambda": (1e-4, 1e-3, 1e-2), **stability(((), (), ()))}) == []
    # Two extra peaks at lambda / 10 are ignored; each peak at lambda takes its nearest neighbour.
    result = stability(((1e-5, 1e-3, 1.1e-1), (1e-3, 1e-1), (1e-3, 1e-1)))
    assert result["peak_neighbours"] == ((1e-3, 1e-3, 1e-3), (1.1e-1, 1e-1, 1e-1))
    assert result["peak_shift_decades"][1][0] == pytest.approx(np.log10(1.1), rel=1e-12)
    assert result["unstable_peaks"] == ()


@pytest.mark.parametrize(
    ("other", "shift", "unstable"),
    [
        (10**0.09, 0.09, False),  # within 0.1 decade: stable
        (10**0.11, 0.11, True),  # past 0.1 decade: unstable, still matched
        (10**0.49, 0.49, True),
        (10**0.51, None, True),  # past 0.5 decade: no match, absent
    ],
)
def test_peak_stability_thresholds(other, shift, unstable):
    tau = 1e-4
    result = grid_diagnostics.peak_stability(((tau,), (tau,), (tau * other,)))
    [(low, _, high)] = result["peak_neighbours"]
    [(low_shift, high_shift)] = result["peak_shift_decades"]
    assert low == tau and low_shift == 0.0
    if shift is None:
        assert high is None and high_shift is None
    else:
        assert high == tau * other and high_shift == pytest.approx(shift, rel=1e-12)
    assert result["unstable_peaks"] == ((tau,) if unstable else ())
    notes = grid_diagnostics.unstable_peak_notes({"lambda": (1e-4, 1e-3, 1e-2), **result})
    assert len(notes) == int(unstable)
    if unstable:
        expected = "vanishes at 10 lambda" if shift is None else f"moves {shift:.2f} decades"
        assert f": 0.0001 s ({expected})." in notes[0]


def test_the_unstable_peaks_of_a_run_make_one_note():
    # Four peaks at lambda: one stable; one moved 0.2 decades at lambda / 10 and 0 at 10 lambda (the larger shift is
    # quoted); one gone at lambda / 10 and moved at 10 lambda; one moved at lambda / 10 and gone at 10 lambda.
    peaks = ((1e-5, 10**-2.8, 10**0.3), (1e-5, 1e-3, 1e-1, 1.0), (1e-5, 1e-3, 10**-0.85))
    sensitivity = {"lambda": (1e-4, 1e-3, 1e-2), **grid_diagnostics.peak_stability(peaks)}
    assert sensitivity["unstable_peaks"] == (1e-3, 1e-1, 1.0)
    [note] = grid_diagnostics.unstable_peak_notes(sensitivity)
    assert note == (
        "Lambda sensitivity: 3 of the 4 DRT peaks at lambda = 0.001 move by more than 0.1 decades or vanish (no peak "
        "within 0.5 decades) at lambda = 0.0001 or 0.01: 0.001 s (moves 0.20 decades); 0.1 s (moves 0.15 decades, "
        "vanishes at lambda / 10); 1 s (moves 0.30 decades, vanishes at 10 lambda). Their positions are set by the "
        "regularization as much as by the data."
    )
    # The dictionary keeps every peak.
    assert len(sensitivity["peak_neighbours"]) == len(sensitivity["peak_shift_decades"]) == 4


@pytest.mark.parametrize("grid", [{}, LEGACY_GRID], ids=["default", "legacy"])
@pytest.mark.parametrize("workflow", [{}, dict(GUI_DEFAULT, induct_used=0)], ids=["api", "gui"])
def test_the_example_spectrum_has_one_peak_note(workflow, grid):
    # Its noise makes two or three peaks that move with lambda at every setting: one note for all of them.
    result = api.run_simple(EXAMPLE, **workflow, **grid)
    unstable = result.lambda_sensitivity["unstable_peaks"]
    assert len(unstable) >= 2
    [note] = [text for text in result.notes if text.startswith("Lambda sensitivity: ")]
    assert note.startswith(f"Lambda sensitivity: {len(unstable)} of the {len(result.lambda_sensitivity['peaks'][1])}")
    assert all(f"{tau:.3g} s (" in note for tau in unstable)
    assert note.count("set by the regularization as much as by the data") == 1


# A DRT of rounding noise (grid_diagnostics.is_zero_drt)


@pytest.mark.parametrize("grid", [{}, LEGACY_GRID], ids=["default", "legacy"])
def test_a_purely_resistive_spectrum_is_not_diagnosed(grid, caplog):
    # Z = 2 Ohm at every frequency, at the GUI start-up choices: on the legacy grid the DRT is rounding noise of
    # 2e-15 Ohm, which would raise the edge-peak and R_inf-spread warnings and a peak note if it were judged; on
    # the default grid it is 0.
    freq = boundary20_spectrum("C01").freq
    entry = EIS_object(freq, np.full(freq.size, 2.0), np.zeros(freq.size))
    with warnings.catch_warnings(record=True) as caught, caplog.at_level("INFO", logger="pyDRTtools.simple_run"):
        warnings.simplefilter("always")
        result = api.run_simple(entry, **GUI_DEFAULT, induct_used=0, **grid)
        no_comparison = api.run_simple(entry, **GUI_DEFAULT, induct_used=0, **grid, grid_check=False)
    assert [str(record.message) for record in caught] == [] and result.warnings == ()
    [note] = result.notes
    assert note.startswith(ZERO_DRT_NOTE) and note in caplog.messages
    assert "is below 1e-09 of the largest |Z| of the data (2 Ohm)" in note
    assert np.max(np.abs(result.gamma)) < grid_diagnostics.ZERO_DRT_FRACTION * 2.0
    assert result.edge_peak is False and result.suggested_tau_extension is None
    assert result.grid_sensitivity.level is None
    assert result.lambda_sensitivity["peaks"] == ((), (), ()) and result.lambda_sensitivity["unstable_peaks"] == ()
    # The fit itself is not touched: R_inf holds the spectrum.
    assert result.resistance == pytest.approx(2.0, rel=1e-12)
    assert no_comparison.notes == result.notes and no_comparison.resistance == result.resistance


def test_the_zero_drt_guard_follows_the_scale_of_the_data():
    z = np.full(5, 2.0 + 0.0j)
    assert grid_diagnostics.is_zero_drt(np.full(3, 1.9e-9), z)
    assert not grid_diagnostics.is_zero_drt(np.full(3, 2.1e-9), z)
    assert not grid_diagnostics.is_zero_drt([0.0, np.nan], z)  # not finite: not judged zero
    assert grid_diagnostics.is_zero_drt(np.zeros(3), z)


@pytest.mark.parametrize("grid", [{}, LEGACY_GRID], ids=["default", "legacy"])
def test_the_weakest_drt_of_the_suite_is_still_diagnosed(grid):
    # Boundary20 C11, 0.01 Ohm beside 10 Ohm: its largest gamma is 1.09 times its largest |Z|, nine decades above
    # the guard; its peaks are judged and its grid comparison is made.
    entry = boundary20_spectrum("C11")
    result = api.run_simple(entry, **STUDY_OPTIONS, **GUI_DEFAULT, **grid)
    assert np.max(np.abs(result.gamma)) > 1e8 * grid_diagnostics.ZERO_DRT_FRACTION * np.max(np.abs(entry.Z_exp))
    assert not grid_diagnostics.is_zero_drt(result.gamma, entry.Z_exp)
    assert [len(peaks) for peaks in result.lambda_sensitivity["peaks"]] == [1, 1, 1]
    assert result.grid_sensitivity is not None and not any(note.startswith(ZERO_DRT_NOTE) for note in result.notes)


def test_r_inf_that_moves_with_lambda_on_an_extended_grid_warns():
    # tau_0 = 100 ns at the fast end: the extended grid trades the relaxation against R_inf as lambda changes.
    with pytest.warns(CollocationGridWarning, match=LAMBDA_SENSITIVITY_WARNING):
        result = api.run_simple(_spectrum(1e-7), **BASE, tau_mode="1/f", tau_extension=(1, 0))
    sensitivity = result.lambda_sensitivity
    assert sensitivity["lambda"] == pytest.approx((1e-4, 1e-3, 1e-2))
    assert np.round(sensitivity["R_inf"], 2).tolist() == [7.68, 5.18, 0.0]
    assert sensitivity["R_inf"][1] == result.resistance
    assert sensitivity["L"][1] == result.inductance
    assert len(sensitivity["L"]) == 3


# Grid comparison (grid_diagnostics.grid_sensitivity)

GRID_COMPARISON_WARNING = r"^Grid comparison: A refit at the same lambda and basis width"
# Every basis with the first- and the second-derivative penalty, where the basis has one.
BASES_AND_PENALTIES = [
    (rbf_type, der_used)
    for rbf_type in ("Gaussian", "C0 Matern", "C2 Matern", "C4 Matern", "C6 Matern", "Inverse Quadratic", "PWL")
    for der_used in ("1st order", "2nd order")
    if (rbf_type, der_used) != ("C0 Matern", "2nd order")  # undefined: OptionError
]


def test_grid_check_is_a_validated_option_of_the_ridge_runs():
    assert RidgeOptions().grid_check is True
    assert BayesianOptions().grid_check is True and PeakOptions().grid_check is True
    assert "grid_check" not in BHTOptions.__dataclass_fields__
    assert RidgeOptions(grid_check=False).grid_check is False
    for bad in ("yes", None, 1.5):
        with pytest.raises(OptionError, match="grid_check must be a boolean"):
            RidgeOptions(grid_check=bad)


@pytest.mark.parametrize(("rbf_type", "der_used"), BASES_AND_PENALTIES)
def test_every_basis_and_penalty_runs_through_the_grid_comparison(rbf_type, der_used):
    # A Debye element at 100 ns, past the first node 200 ns: the refit moves 82 to 100 % of it faster.
    with record_warnings():
        result = api.run_simple(
            _spectrum(100e-9), **{**BASE, "rbf_type": rbf_type, "der_used": der_used}, **LEGACY_GRID
        )
    sensitivity = result.grid_sensitivity
    # A share of a sum of nonnegative terms: at most 1 up to the roundoff of summing the refit's coefficients.
    assert sensitivity.level == "warning" and 0.5 < sensitivity.moved_fraction[0] <= 1.0 + 10 * 208 * EPS
    assert sensitivity.epsilon == result.epsilon and sensitivity.lambda_value == result.lambda_value
    assert np.isfinite(sensitivity.rss_ratio) and np.all(np.isfinite(sensitivity.moved_resistance))
    assert result.suggested_tau_extension == (0.8, 0.0)


@pytest.mark.parametrize(
    "overrides",
    [{"data_used": "Im Data"}, {"data_used": "Re Data"}, {"induct_used": 0}],
    ids=["Im-Data", "Re-Data", "no-inductance"],
)
def test_the_grid_comparison_keeps_the_series_elements_a_branch_does_not_determine_undetermined(overrides):
    with record_warnings() as recorded:
        result = api.run_simple(_spectrum(100e-9), **{**BASE, **overrides}, **LEGACY_GRID)
    sensitivity = result.grid_sensitivity
    assert sensitivity.level == "warning"
    if overrides.get("data_used") == "Im Data":
        assert np.isnan(sensitivity.resistance).all()
        [edge] = [text for text in recorded if text.startswith(EDGE_WARNING)]
        assert "A refit at the same lambda" in edge and "R_inf changes" not in edge
    elif overrides.get("data_used") == "Re Data":
        assert np.isnan(sensitivity.inductance).all()
    else:
        assert sensitivity.inductance == (0.0, 0.0)


def test_a_custom_tau_grid_has_no_grid_comparison():
    result = api.run_simple(_spectrum(1e-6), **BASE, tau_grid=tuple(np.geomspace(1e-8, 1e-1, 80)))
    assert result.grid_sensitivity is None and result.notes == ()


@pytest.mark.parametrize("tau_mode", ["1/f", ANGULAR])
def test_the_grid_comparison_continues_an_extended_grid_from_its_ends(tau_mode):
    result = api.run_simple(_spectrum(1e-6), **BASE, tau_mode=tau_mode, tau_extension=(0.5, 0.25))
    sensitivity = result.grid_sensitivity
    assert sensitivity.tau_extension == (1.5, 1.25)
    assert sensitivity.grid_ends == (result.tau.min(), result.tau.max())
    # The refit grid is the grid of tau_extension=(1.5, 1.25): one more decade each side, in whole steps.
    refit = collocation_tau(FREQ, (1.5, 1.25), tau_mode)
    step = np.log10(FREQ[0] / FREQ[-1]) / (FREQ.size - 1)
    assert sensitivity.decades[0] == pytest.approx(np.log10(result.tau.min() / refit.min()), rel=1e-12)
    assert sensitivity.decades[1] == pytest.approx(np.log10(refit.max() / result.tau.max()), rel=1e-12)
    assert all(1.0 <= decades < 1.0 + step for decades in sensitivity.decades)
    assert sensitivity.moved_fraction == (0.0, 0.0) and sensitivity.level is None


def test_a_grid_at_the_extension_limit_has_no_grid_comparison(caplog):
    with record_warnings(), caplog.at_level("INFO", logger="pyDRTtools.simple_run"):
        result = api.run_simple(_spectrum(1e-6), **BASE, tau_extension=(MAX_TAU_EXTENSION_DECADES,) * 2)
    assert result.grid_sensitivity is None
    assert result.notes == ("No grid comparison: tau_extension is at its 10-decade limit on both sides.",)
    assert result.notes[0] in caplog.messages
    # At the limit on one side only, the other side is continued.
    with record_warnings():
        one_side = api.run_simple(_spectrum(1e-6), **BASE, tau_extension=(MAX_TAU_EXTENSION_DECADES, 0.0))
    assert one_side.grid_sensitivity.decades[0] == 0.0 and one_side.grid_sensitivity.decades[1] >= 1.0


def test_a_shape_control_that_would_change_epsilon_refuses_the_grid_comparison(monkeypatch):
    from pyDRTtools import rbf_kernels

    compute_epsilon = rbf_kernels.compute_epsilon

    def wider_on_a_longer_grid(grid, *args):
        epsilon = compute_epsilon(grid, *args)
        return epsilon * 1.01 if np.size(grid) > FREQ.size else epsilon

    monkeypatch.setattr(rbf_kernels, "compute_epsilon", wider_on_a_longer_grid)
    result = api.run_simple(_spectrum(1e-6), **BASE, **LEGACY_GRID)
    assert result.grid_sensitivity is None
    [note] = result.notes
    assert note.startswith("No grid comparison: on the continued grid the FWHM Coefficient 0.5 gives epsilon ")
    assert note.endswith("so the refit would change the basis width as well as the grid.")


def test_the_grid_comparison_grades_the_fast_end():
    level = grid_diagnostics.grid_sensitivity_level
    note, warn, shift = (
        grid_diagnostics.GRID_CHECK_NOTE_FRACTION,
        grid_diagnostics.GRID_CHECK_WARN_FRACTION,
        grid_diagnostics.GRID_CHECK_PEAK_SHIFT_DECADES,
    )
    assert level(np.nextafter(note, 0.0), 2.0) is None
    assert level(note, None) == "note" and level(note, shift) == "note"
    assert level(note, np.nextafter(shift, 1.0)) == "warning"
    assert level(np.nextafter(warn, 0.0), 0.0) == "note" and level(warn, None) == "warning"
    assert level(float("nan"), 1.0) is None


def test_the_grid_comparison_note_and_warning_texts():
    from pyDRTtools.results import GridSensitivity

    common = dict(
        decades=(1.0, 1.0),
        tau_extension=(1.0, 1.0),
        grid_ends=(1e-5, 1.0),
        lambda_value=1e-3,
        epsilon=2.0,
        moved_fraction=(0.012, 0.0),
        moved_resistance=(0.123, 0.0),
        resistance=(2.1, 2.0),
        inductance=(0.0, 0.0),
        rss_ratio=0.9,
    )
    noted = GridSensitivity(**common, level="note")
    assert grid_diagnostics.grid_sensitivity_message(noted, (0.0, 0.0)) == (
        "Grid comparison: A refit at the same lambda and basis width on the grid continued by 1 decade past its fast "
        "end moves 0.123 Ohm (1.2 % of the polarization resistance) to basis functions centred faster than 1e-05 s; "
        "R_inf changes from 2.1 to 2 Ohm. Below 5 %, with no peak moved by more than 0.1 decades, this does not warn."
    )
    shifted = GridSensitivity(
        **common, fast_peak_tau=1e-5, refit_peak_tau=2e-6, peak_shift_decades=0.69897, level="warning"
    )
    message = grid_diagnostics.grid_sensitivity_message(shifted, (0.5, 0.0), ANGULAR)
    assert (
        "; the fastest peak moves from 1e-05 s to 2e-06 s (0.70 decades); R_inf changes from 2.1 to 2 Ohm." in message
    )
    assert message.endswith("The collocation grid may cut off a faster process. Extend it with tau_extension=(1.5, 0).")
    # On the 1/f grid a fast extension below 0.8 decades is raised to 0.8, which reaches 1/(2 pi f_max).
    message = grid_diagnostics.grid_sensitivity_message(shifted, (0.5, 0.0), "1/f")
    assert message.endswith("Extend it with tau_extension=(0.8, 0)" + REACHES_WINDOW)
    # With the edge warning of the fast end, the sentence goes before its remedy.
    edge = grid_diagnostics.edge_peak_message(
        [1e-5],
        [],
        np.logspace(-5, 0, 51),
        (0, 0),
        0.23,
        comparison=grid_diagnostics.grid_sensitivity_sentence(shifted),
        tau_mode="1/f",
    )
    assert "faster process. A refit at the same lambda" in edge
    assert edge.endswith("tau_extension=(0.8, 0)" + REACHES_WINDOW)
    # On a grid that reaches 1/(2 pi f_max) the comparison is a note that says what moved there.
    message = grid_diagnostics.grid_sensitivity_message(noted, (0.0, 0.8), ANGULAR, band_limit=1e-5)
    assert message == (
        "Grid comparison: A refit at the same lambda and basis width on the grid continued by 1 decade past its fast "
        "end moves 0.123 Ohm (1.2 % of the polarization resistance) to basis functions centred faster than 1e-05 s; "
        "R_inf changes from 2.1 to 2 Ohm. The grid already reaches 1/(2 pi f_max) = 1e-05 s, the fastest time the "
        "data constrain: this is resistance that a longer grid moves beyond the measured band, traded against R_inf, "
        "not a sign of a grid that is too short, and it does not warn."
    )
    # A fastest peak within the edge-peak reach of the fast end: the data do not resolve its position. A run at a
    # fixed lambda is pointed to an automatic selection too.
    peak = dict(fast_peak_tau=1.05e-5, refit_peak_tau=9e-6, peak_shift_decades=0.067, level="note")
    peaked = GridSensitivity(**common, **peak, fast_peak_share=grid_diagnostics.BAND_LIMIT_PEAK_MIN_SHARE)
    unresolved = (
        "The fastest peak of the DRT, at 1.05e-05 s, lies at this limit, so its position is set by the regularization "
        "and the end of the grid as much as by the data: a smaller lambda{} may resolve it."
    )
    message = grid_diagnostics.grid_sensitivity_message(peaked, (0.0, 0.8), ANGULAR, band_limit=1e-5)
    assert message.endswith("and it does not warn. " + unresolved.format(" or an automatic lambda selection"))
    message = grid_diagnostics.grid_sensitivity_message(
        peaked, (0.0, 0.8), ANGULAR, band_limit=1e-5, fixed_lambda=False
    )
    assert message.endswith("and it does not warn. " + unresolved.format(""))
    # A peak that stands for a smaller share of the polarization resistance is a ripple at the first node and is not
    # named; neither is one whose share is unknown.
    for share in (np.nextafter(grid_diagnostics.BAND_LIMIT_PEAK_MIN_SHARE, 0.0), None):
        ripple = GridSensitivity(**common, **peak, fast_peak_share=share)
        message = grid_diagnostics.grid_sensitivity_message(ripple, (0.0, 0.8), ANGULAR, band_limit=1e-5)
        assert message.endswith("and it does not warn.")
    # Short of the band limit the comparison keeps its usual grading and wording: a peak there may lie past the grid.
    assert "The fastest peak of the DRT" not in grid_diagnostics.grid_sensitivity_message(peaked, (0.0, 0.0))


def test_the_bundled_example_runs_without_a_warning_on_the_default_grid(caplog):
    with warnings.catch_warnings(record=True) as caught, caplog.at_level("INFO", logger="pyDRTtools.simple_run"):
        warnings.simplefilter("always")
        result = api.run_simple(EXAMPLE)
    assert [str(record.message) for record in caught] == [] and result.warnings == ()
    assert result.suggested_tau_extension is None and result.edge_peak is False
    # Measured: the refit moves 0.84 % (0.425 Ohm) past 1/(2 pi f_max) and the first-node peak 0.59 decades, which
    # warns on a grid short of the limit; here it is one note.
    sensitivity = result.grid_sensitivity
    assert grid_diagnostics.grid_sensitivity_level(sensitivity.moved_fraction[0], sensitivity.peak_shift_decades) == (
        "warning"
    )
    assert sensitivity.level == "note"
    [note] = [text for text in result.notes if text.startswith("Grid comparison")]
    assert note in caplog.messages and "moves beyond the measured band, traded against R_inf" in note
    # That first-node maximum, at 1.58e-07 s, is a ripple: it stands for 0.07 % of the polarization resistance
    # (measured), far below the share that names a fastest peak unresolved, so the note says nothing of it.
    assert sensitivity.fast_peak_tau == pytest.approx(1.58e-7, rel=0.01)
    assert 0.0 < sensitivity.fast_peak_share < grid_diagnostics.BAND_LIMIT_PEAK_MIN_SHARE / 5
    assert note.endswith("and it does not warn.") and "The fastest peak of the DRT" not in note
    # compare_grids grades the same.
    comparison = api.compare_grids(EXAMPLE)
    assert comparison.sensitivity.level == "note" and comparison.sensitivity == sensitivity


@pytest.mark.parametrize("name", ["2ZARC2.csv", "2ZARC5.csv"])
def test_a_first_node_ripple_of_a_bundled_spectrum_is_not_named_unresolved(name):
    # At the API defaults both have a first-node maximum within the edge reach that stands for 0.17 and 0.23 % of the
    # polarization resistance (measured): a ripple, not a process the data leave unresolved.
    result = api.run_simple(ROOT / "tutorial" / "data" / name)
    sensitivity = result.grid_sensitivity
    assert sensitivity.fast_peak_tau is not None
    assert 0.0 < sensitivity.fast_peak_share < grid_diagnostics.BAND_LIMIT_PEAK_MIN_SHARE / 2
    assert not [note for note in result.notes if "The fastest peak of the DRT" in note]


def test_a_peak_analysis_inherits_the_grid_comparison_of_its_ridge_run():
    with record_warnings() as recorded:
        result = api.run_peak_analysis(_spectrum(100e-9), **BASE, N_peaks=1, **LEGACY_GRID)
    assert result.simple.grid_sensitivity.level == "warning"
    [edge] = [text for text in recorded if text.startswith(EDGE_WARNING)]
    assert grid_diagnostics.grid_sensitivity_sentence(result.simple.grid_sensitivity) in edge


def test_compare_grids_rejects_what_it_cannot_continue():
    with pytest.raises(OptionError, match="does not apply to a custom tau_grid"):
        api.compare_grids(_spectrum(1e-6), **BASE, tau_grid=tuple(np.geomspace(1e-8, 1e-1, 80)))
    with pytest.raises(OptionError, match=r"adds nothing to the tau_extension \(0\.0, 0\.8\)"):
        api.compare_grids(_spectrum(1e-6), **BASE, tau_extension=(0, 0))
    with pytest.raises(OptionError, match="tau_extension"):
        api.compare_grids(_spectrum(1e-6), **BASE, tau_extension=(-1, 0))


def test_compare_grids_keeps_the_run_and_skips_the_check_of_the_continued_one():
    # At the API defaults, with the default extension (1, 1): the first run and its comparison are those of
    # run_simple, bit for bit.
    result = api.run_simple(EXAMPLE)
    comparison = api.compare_grids(EXAMPLE)
    assert comparison.base.lambda_value == result.lambda_value and comparison.base.resistance == result.resistance
    np.testing.assert_array_equal(comparison.base.gamma, result.gamma)
    assert comparison.sensitivity == result.grid_sensitivity
    # The continued run makes no comparison of its own: no grid_sensitivity and no grid comparison note.
    extended = comparison.extended
    assert extended.options.grid_check is False and extended.grid_sensitivity is None
    assert not [note for note in extended.notes if note.startswith("Grid comparison")]


def test_compare_grids_spends_one_assembly_and_one_solve_less(monkeypatch):
    from pyDRTtools import ridge_core

    counts = {"prepare": 0, "solve": 0}

    def counted(name, function):
        def wrapper(*args, **kwargs):
            counts[name] += 1
            return function(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(ridge_core, "prepare_ridge_system", counted("prepare", ridge_core.prepare_ridge_system))
    monkeypatch.setattr(ridge_core, "solve_prepared_ridge", counted("solve", ridge_core.solve_prepared_ridge))
    api.run_simple(EXAMPLE, **GUI_DEFAULT)
    single = dict(counts)
    counts.update(prepare=0, solve=0)
    api.compare_grids(EXAMPLE, **GUI_DEFAULT)
    # Measured: a run makes 2 assemblies and 4 solves (its own, its grid comparison, lambda / 10 and 10 lambda);
    # compare_grids makes twice that less one of each, as its continued run skips the grid comparison.
    assert single == {"prepare": 2, "solve": 4}
    assert counts == {"prepare": 2 * single["prepare"] - 1, "solve": 2 * single["solve"] - 1}


@pytest.mark.parametrize("flag", [[], ["--no-grid-check"]], ids=["default", "no-grid-check"])
def test_the_cli_batch_can_skip_the_grid_comparison(tmp_path, flag):
    path = tmp_path / "debye.csv"
    Z = 10.0 + 100.0 / (1.0 + 1j * 2.0 * np.pi * FREQ * 1e-6)
    np.savetxt(path, np.column_stack((FREQ, Z.real, Z.imag)), delimiter=",")
    arguments = ["batch", str(path), "--output-dir", str(tmp_path / "out"), "--cv-type", "custom", *flag]
    assert cli.main(arguments) == cli.EXIT_OK
    metadata = json.loads((tmp_path / "out" / "debye" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["run_options"]["grid_check"] is (not flag)


@pytest.mark.parametrize(
    ("impedance_unit", "unit"),
    [("Ω", "Ohm"), ("", "Ohm"), ("Ω cm²", "Ohm cm²"), ("Ω m²", "Ohm m²"), ("Ω mm²", "Ohm mm²")],
)
def test_the_grid_notes_spell_the_unit_of_the_data_as_the_gui_does(impedance_unit, unit):
    assert grid_diagnostics.resistance_unit(impedance_unit) == unit


@pytest.mark.parametrize("impedance_unit", [5, b"Ohm", None, ""], ids=["int", "bytes", "None", "empty"])
def test_a_unit_that_is_not_a_non_empty_string_is_spelled_ohm(impedance_unit):
    assert grid_diagnostics.resistance_unit(impedance_unit) == "Ohm"


def test_a_run_whose_impedance_unit_is_not_a_string_completes_as_with_the_unit_untouched():
    entry = api.load_eis_file(EXAMPLE)
    untouched = api.run_simple(entry)
    entry.impedance_unit = 5
    result = api.run_simple(entry)
    assert result.lambda_value == untouched.lambda_value
    np.testing.assert_array_equal(result.gamma, untouched.gamma)
    assert result.notes == untouched.notes


def test_the_four_resistance_sentences_take_the_unit_of_the_data():
    from pyDRTtools.results import GridSensitivity

    area = "Ohm cm²"

    def in_area(text):
        return text.replace(" Ohm", f" {area}")

    # Each default text keeps "Ohm"; with unit= every resistance, and nothing else, is in that unit.
    zero = grid_diagnostics.zero_drt_note(np.full(3, 2e-15), np.full(3, 2.0 + 0j))
    assert zero.startswith("The DRT is zero to working precision: its largest value, 2e-15 Ohm, is below 1e-09 of the")
    assert "of the data (2 Ohm), so R_inf" in zero
    assert grid_diagnostics.zero_drt_note(np.full(3, 2e-15), np.full(3, 2.0 + 0j), unit=area) == in_area(zero)
    band = grid_diagnostics.band_limit_sentence((2.966, 0.8008))
    assert band.startswith("R_inf is 2.966 Ohm in this run and 0.8008 Ohm in the refit of the grid comparison. ")
    assert grid_diagnostics.band_limit_sentence((2.966, 0.8008), unit=area) == in_area(band)
    sensitivity = {"lambda": (1e-4, 1e-3, 1e-2), "R_inf": (7.68, 5.18, 0.0)}
    spread = grid_diagnostics.lambda_sensitivity_message(sensitivity, 100.0)
    assert spread.startswith("R_inf = 7.68, 5.18, 0 Ohm at lambda = 0.0001, 0.001, 0.01: its spread, 7.68 Ohm, is ")
    assert "polarization resistance (100 Ohm), above" in spread
    assert grid_diagnostics.lambda_sensitivity_message(sensitivity, 100.0, unit=area) == in_area(spread)
    comparison = GridSensitivity(
        decades=(1.0, 1.0),
        tau_extension=(1.0, 1.0),
        grid_ends=(1e-5, 1.0),
        lambda_value=1e-3,
        epsilon=2.0,
        moved_fraction=(0.012, 0.0),
        moved_resistance=(0.123, 0.0),
        resistance=(2.1, 2.0),
        inductance=(0.0, 0.0),
        rss_ratio=0.9,
        level="note",
    )
    sentence = grid_diagnostics.grid_sensitivity_sentence(comparison)
    assert "moves 0.123 Ohm (1.2 % of the polarization" in sentence and sentence.endswith("from 2.1 to 2 Ohm.")
    assert grid_diagnostics.grid_sensitivity_sentence(comparison, unit=area) == in_area(sentence)
    # The two messages that quote them pass the unit on.
    note = grid_diagnostics.grid_sensitivity_message(comparison, (0.0, 0.8), ANGULAR, band_limit=1e-5)
    assert grid_diagnostics.grid_sensitivity_message(comparison, (0.0, 0.8), ANGULAR, 1e-5, unit=area) == in_area(note)
    edge = dict(tau_mode=ANGULAR, band_limit=1e-5, resistance=(2.966, 0.8008))
    tau = np.logspace(-5, 0, 51)
    message = grid_diagnostics.edge_peak_message([1e-5], [], tau, (0, 0.8), 0.23, **edge)
    assert grid_diagnostics.edge_peak_message([1e-5], [], tau, (0, 0.8), 0.23, **edge, unit=area) == in_area(message)


# A bare Ohm: a resistance of Ohm data, or of area-specific data without its area.
BARE_OHM = re.compile(r"\bOhm\b(?! cm²)")


@pytest.mark.parametrize(
    ("spectrum", "quoted"),
    [
        # A fast peak at the band limit with a grid comparison too small to grade: its sentence still quotes what
        # moved and R_inf of the run and of the refit.
        ("C06", "(0.00 decades); R_inf changes from 1.884 to 1.884 Ohm cm²."),
        # The same with a graded grid comparison: its sentence quotes what moved and R_inf.
        ("C07", "moves 3.91 Ohm cm² (38.0 % of the polarization resistance)"),
        # The bundled example: the grid comparison at the band limit is a note.
        ("1ZARC.csv", "moves 0.425 Ohm cm² (0.8"),
    ],
)
def test_the_grid_warnings_and_notes_of_area_specific_data_quote_resistances_in_its_unit(tmp_path, spectrum, quoted):
    entry = api.load_eis_file(EXAMPLE) if spectrum == "1ZARC.csv" else boundary20_spectrum(spectrum)
    path = tmp_path / "area.csv"
    columns = np.column_stack((entry.freq, entry.Z_exp.real, entry.Z_exp.imag))
    np.savetxt(path, columns, delimiter=",", header="freq (Hz),Z' (Ohm cm2),Z'' (Ohm cm2)", comments="")
    # Measured: the default mGCV selection ends at the lower end of its interval on both Boundary20 spectra.
    lower_end = r"mGCV selected lambda=1(\.0+)?e-08"
    with expected_warnings(allowed=(lower_end, "The DRT peaks at the fast limit")):
        ohm = api.run_simple(entry)
    with expected_warnings(allowed=(lower_end, "The DRT peaks at the fast limit")):
        area = api.run_simple(path)
    assert (ohm.impedance_unit, area.impedance_unit) == ("Ω", "Ω cm²")
    texts = [*area.warnings, *area.notes]
    assert any(quoted in text for text in texts)
    assert not [text for text in texts if BARE_OHM.search(text)]
    # The values, the levels and which texts appear are those of the Ohm data; only the unit differs.
    assert [*area.warnings] == [text.replace(" Ohm", " Ohm cm²") for text in ohm.warnings]
    assert [*area.notes] == [text.replace(" Ohm", " Ohm cm²") for text in ohm.notes]
