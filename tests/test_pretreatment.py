"""Tests for the opt-in EIS pretreatment tools."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import EXAMPLE, ROOT, expected_warnings, roundoff_budget

from pyDRTtools import api, lambda_selection, pretreatment
from pyDRTtools.exceptions import EISInputError, OptionError

MEASURED = ROOT / "tutorial" / "data" / "measured"


def _base_arrays():
    return np.logspace(0.0, 4.0, 5), np.array([5.0, 4.0, 3.0, 2.0, 1.0]), np.array([-0.5, -1.0, -1.5, -1.0, -0.5])


def _with(arrays, row, column, value):
    arrays = [
        np.array(a, dtype=complex if k == row and isinstance(value, complex) else float) for k, a in enumerate(arrays)
    ]
    arrays[row][column] = value
    return tuple(arrays)


def _local_outlier_fixture(spike_index=7):
    freq = 10.0 ** np.linspace(0.0, 2.0, 15)
    phase = np.arange(freq.size, dtype=float)
    impedance = np.sin(phase / 2.0) + 1j * np.cos(phase / 3.0)
    impedance[spike_index] += 10.0 + 10.0j
    return freq, impedance.real, impedance.imag


def _assert_unchanged(arrays, originals):
    for actual, expected in zip(arrays, originals):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("descending", [False, True])
def test_valid_spectra_keep_their_order_and_prepare_returns_copies(descending):
    arrays = tuple(a[::-1].copy() if descending else a for a in _base_arrays())
    original = tuple(a.copy() for a in arrays)

    result = pretreatment.prepare_eis_arrays(*arrays)

    assert result.indices == (0, 1, 2, 3, 4) and result.outliers == ()
    for returned, caller, expected in zip((result.freq, result.Z_prime, result.Z_double_prime), arrays, original):
        np.testing.assert_array_equal(returned, expected)
        assert not np.shares_memory(returned, caller)
    _assert_unchanged(arrays, original)


def test_prepare_returns_signed_imaginary_part():
    freq, z_real, z_imag = _base_arrays()

    result = pretreatment.prepare_eis_arrays(freq, z_real, -z_imag, imaginary="-Zpp")

    np.testing.assert_array_equal(result.Z_double_prime, z_imag)


@pytest.mark.parametrize(
    "arrays",
    [
        _with(_base_arrays(), 0, 1, np.nan),
        _with(_base_arrays(), 1, 1, np.inf),
        _with(_base_arrays(), 0, 0, 0.0),
        _with(_base_arrays(), 0, 2, 10.0),
        (_base_arrays()[0][:-1], *_base_arrays()[1:]),
        _with(_base_arrays(), 1, 0, 5.0 + 1j),
        (_base_arrays()[0], np.array([np.complex128(5.0 + 1j)] * 5, dtype=object), _base_arrays()[2]),
        tuple(a[:4] for a in _base_arrays()),
        ([], [], []),
    ],
    ids=[
        "nan-freq",
        "inf-real",
        "zero-freq",
        "duplicate",
        "lengths",
        "complex",
        "complex-object",
        "four-points",
        "empty",
    ],
)
@pytest.mark.parametrize("sort", [False, "ascending"])
def test_invalid_spectra_are_rejected_like_eis_object(arrays, sort):
    with pytest.raises(EISInputError):
        api.EIS_object(*arrays)
    with pytest.raises(EISInputError):
        pretreatment.prepare_eis_arrays(*arrays, sort=sort)
    with pytest.raises(EISInputError):
        pretreatment.correct_inductive_tail(*arrays, 1.0e-6)
    with pytest.raises(EISInputError):
        pretreatment.estimate_high_frequency_inductance(*arrays)


def test_nonmonotonic_data_raise_unless_sorting_is_explicit():
    freq, z_real = np.array([10.0, 1.0, 100.0, 1e3, 1e4]), np.array([2.0, 1.0, 3.0, 4.0, 5.0])
    z_imag = -z_real
    original = tuple(a.copy() for a in (freq, z_real, z_imag))

    with pytest.raises(EISInputError):
        pretreatment.prepare_eis_arrays(freq, z_real, z_imag)
    for sort, order in (("ascending", [1, 0, 2, 3, 4]), ("descending", [4, 3, 2, 0, 1])):
        result = pretreatment.prepare_eis_arrays(freq, z_real, z_imag, sort=sort)
        np.testing.assert_array_equal(result.freq, freq[order])
        np.testing.assert_array_equal(result.Z_prime, z_real[order])
        np.testing.assert_array_equal(result.Z_double_prime, z_imag[order])
        assert result.indices == tuple(order)
    _assert_unchanged((freq, z_real, z_imag), original)


@pytest.mark.parametrize("bad_sort", [True, None, "yes", "increasing"])
def test_an_invalid_sort_argument_is_an_option_error(bad_sort):
    with pytest.raises(OptionError, match="sort must be False, 'ascending' or 'descending'"):
        pretreatment.prepare_eis_arrays(*_base_arrays(), sort=bad_sort)


@pytest.mark.parametrize("imaginary", ["Z", "negative", 1])
def test_an_unknown_imaginary_convention_is_an_option_error_of_every_helper(imaginary):
    arrays = _base_arrays()
    for call in (
        lambda: pretreatment.prepare_eis_arrays(*arrays, imaginary=imaginary),
        lambda: pretreatment.estimate_high_frequency_inductance(*arrays, imaginary=imaginary),
        lambda: pretreatment.correct_inductive_tail(*arrays, 1e-6, imaginary=imaginary),
    ):
        with pytest.raises(OptionError, match="imaginary must be None, 'Zpp' or '-Zpp'"):
            call()


def test_outlier_flagging_is_opt_in():
    options = {"outlier_threshold": np.nan, "outlier_min_points": False}

    assert pretreatment.prepare_eis_arrays(*_local_outlier_fixture(), **options).outliers == ()


def test_outlier_flagging_marks_one_interior_point_without_removing_data():
    freq, z_real, z_imag = _local_outlier_fixture(spike_index=7)

    result = pretreatment.prepare_eis_arrays(freq, z_real, z_imag, flag_outliers=True, outlier_threshold=150.0)

    assert result.outliers == (7,)
    assert result.indices == tuple(range(freq.size))
    np.testing.assert_array_equal(result.Z_prime, z_real)


def test_filtered_copy_requires_explicit_local_outlier_flagging():
    freq, z_real, z_imag = _local_outlier_fixture(spike_index=7)
    original = tuple(a.copy() for a in (freq, z_real, z_imag))

    with pytest.raises(OptionError, match="filter_outliers=True requires flag_outliers=True"):
        pretreatment.prepare_eis_arrays(freq, z_real, z_imag, filter_outliers=True)
    result = pretreatment.prepare_eis_arrays(
        freq, z_real, z_imag, flag_outliers=True, outlier_threshold=150.0, filter_outliers=True
    )

    np.testing.assert_array_equal(result.freq, np.delete(freq, 7))
    np.testing.assert_array_equal(result.Z_prime, np.delete(z_real, 7))
    np.testing.assert_array_equal(result.Z_double_prime, np.delete(z_imag, 7))
    assert result.outliers == (7,)
    assert result.indices == tuple(i for i in range(freq.size) if i != 7)
    _assert_unchanged((freq, z_real, z_imag), original)


def test_filtered_sorted_copy_reports_original_indices_in_output_order():
    freq, z_real, z_imag = _local_outlier_fixture(spike_index=7)

    result = pretreatment.prepare_eis_arrays(
        freq, z_real, z_imag, sort="descending", flag_outliers=True, outlier_threshold=150.0, filter_outliers=True
    )

    expected = tuple(i for i in range(freq.size - 1, -1, -1) if i != 7)
    np.testing.assert_array_equal(result.freq, freq[list(expected)])
    np.testing.assert_array_equal(result.Z_double_prime, z_imag[list(expected)])
    assert result.indices == expected


@pytest.mark.parametrize("spike_index", [0, 14])
def test_outlier_flagging_flags_a_spike_at_an_end_itself(spike_index):
    result = pretreatment.prepare_eis_arrays(*_local_outlier_fixture(spike_index=spike_index), flag_outliers=True)

    assert result.outliers == (spike_index,)


def _rq_spectrum(seed=1, n=60):
    """The R + RQ spectrum of the outlier tests, 1e5 to 0.1 Hz in descending rows, with 0.01 ohm noise."""
    freq = np.logspace(5.0, -1.0, n)
    rng = np.random.default_rng(seed)
    noise = 0.01 * (rng.normal(size=n) + 1j * rng.normal(size=n))
    return freq, 10.0 + 50.0 / (1.0 + (2j * np.pi * freq * 1e-2) ** 0.85) + noise, rng


def _flagged_and_removed(freq, z):
    flagged = pretreatment.prepare_eis_arrays(freq, z.real, z.imag, flag_outliers=True)
    kept = pretreatment.prepare_eis_arrays(freq, z.real, z.imag, flag_outliers=True, filter_outliers=True)
    return flagged.outliers, tuple(sorted(set(range(freq.size)) - set(kept.indices)))


@pytest.mark.parametrize("deviation", [3.0, -3.0, 3.0j], ids=["real+", "real-", "imag"])
@pytest.mark.parametrize("end", ["first", "last"])
def test_an_outlier_in_an_end_row_is_flagged_itself_not_its_neighbour(end, deviation):
    freq, z, _ = _rq_spectrum()
    row = 0 if end == "first" else freq.size - 1
    z[row] += deviation

    assert _flagged_and_removed(freq, z) == ((row,), (row,))


@pytest.mark.parametrize("row", [1, 20, 58])
def test_an_outlier_next_to_an_end_or_inside_stays_on_its_row(row):
    freq, z, _ = _rq_spectrum()
    z[row] += 3.0

    assert _flagged_and_removed(freq, z) == ((row,), (row,))


@pytest.mark.parametrize("row", [0, 1, 50, 51])
def test_an_outlier_near_an_end_of_an_unevenly_spaced_spectrum_is_flagged_on_its_row(row):
    freq, z, _ = _rq_spectrum()
    keep = np.setdiff1d(np.arange(freq.size), [1, 3, 4, 52, 54, 55, 57, 58])
    freq, z = freq[keep], z[keep]
    z[row] += 3.0

    assert freq.size == 52
    assert _flagged_and_removed(freq, z) == ((row,), (row,))


@pytest.mark.parametrize("row", [0, 1, 58, 59])
def test_seeded_outliers_at_and_next_to_the_ends_never_flag_a_good_row(row):
    hits = 0
    for seed in range(200):
        freq, z, rng = _rq_spectrum(seed=1000 + seed)
        z[row] += rng.uniform(0.5, 5.0) * rng.choice([-1.0, 1.0]) * (1.0 if rng.random() < 0.5 else 1.0j)
        outliers = pretreatment.prepare_eis_arrays(freq, z.real, z.imag, flag_outliers=True).outliers
        assert set(outliers) <= {row}, (seed, outliers)
        hits += row in outliers

    if row in (0, 59):
        assert hits >= 160


def test_seeded_clean_spectra_flag_no_row():
    flagged = 0
    for seed in range(200):
        freq, z, _ = _rq_spectrum(seed=5000 + seed)
        flagged += len(pretreatment.prepare_eis_arrays(freq, z.real, z.imag, flag_outliers=True).outliers)

    assert flagged == 0


@pytest.mark.parametrize("row", [0, 1, 2, 3])
def test_three_four_and_five_points_flag_without_error(row):
    # A spectrum needs five frequencies, so three and four points reach only the private helper.
    freq = np.logspace(4.0, 0.0, 5)
    z = 5.0 - np.log10(freq) + 0.5j * np.log10(freq) + np.array([0.0, 0.01, -0.01, 0.005, -0.005])
    z[row] += 1.0
    with pytest.warns(UserWarning, match="scale is zero"):
        three = pretreatment._local_outliers(freq[:3], z[:3], 8.0, 3)
    four = pretreatment._local_outliers(freq[:4], z[:4], 1.0, 3)
    five = pretreatment.prepare_eis_arrays(
        freq, z.real, z.imag, flag_outliers=True, outlier_threshold=1.0, outlier_min_points=3
    )

    assert three == ()
    assert four == (row,)
    assert five.outliers == (row,)


@pytest.mark.parametrize(
    "arrays",
    [
        (np.logspace(0.0, 4.0, 5), [5.0, 4.0, 3.0, 2.0, 1.0], [-5.0, -4.0, -3.0, -2.0, -1.0]),
        (np.logspace(0.0, 2.0, 9), 2.0 * np.linspace(0.0, 2.0, 9) + 1.0, -3.0 * np.linspace(0.0, 2.0, 9) + 0.5),
    ],
    ids=["too-few-points", "degenerate-scale"],
)
def test_skipped_outlier_flagging_warns_and_keeps_every_point(arrays):
    with pytest.warns(UserWarning):
        result = pretreatment.prepare_eis_arrays(*arrays, flag_outliers=True)

    assert result.outliers == ()
    assert result.indices == tuple(range(len(arrays[0])))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"outlier_threshold": 0.0},
        {"outlier_threshold": -1.0},
        {"outlier_threshold": np.nan},
        {"outlier_threshold": np.inf},
        {"outlier_min_points": 2},
        {"outlier_min_points": True},
        {"outlier_min_points": 5.0},
        {"outlier_threshold": "150"},
        {"flag_outliers": "yes"},
        {"flag_outliers": 1},
        {"filter_outliers": "yes"},
    ],
)
def test_an_invalid_outlier_argument_is_an_option_error_that_names_it(kwargs):
    (name,) = kwargs
    with pytest.raises(OptionError, match=name):
        pretreatment.prepare_eis_arrays(*_local_outlier_fixture(), **{"flag_outliers": True, **kwargs})


@pytest.mark.parametrize("imaginary", ["Zpp", "-Zpp"])
def test_high_frequency_inductance_estimate_recovers_the_linear_tail(imaginary):
    freq = np.array([1.0, 10000.0, 10.0, 1000.0, 100.0])
    signed = -0.125 + 2.0 * np.pi * freq * 2.5e-6
    z_imag = signed if imaginary == "Zpp" else -signed
    original = z_imag.copy()

    estimate = pretreatment.estimate_high_frequency_inductance(
        freq, np.ones_like(freq), z_imag, n_points=3, imaginary=imaginary
    )

    budget = roundoff_budget(0.0, dimension=z_imag.size, reference_scale=np.max(np.abs(z_imag)))
    assert estimate.selected_indices == (1, 3, 4)
    assert estimate.inductance_h == pytest.approx(2.5e-6)
    assert estimate.intercept_ohm == pytest.approx(-0.125)
    assert estimate.r_squared == pytest.approx(1.0)
    assert estimate.rmse_ohm == pytest.approx(0.0, abs=budget)
    np.testing.assert_array_equal(z_imag, original)


@pytest.mark.parametrize("imaginary", ["Zpp", "-Zpp"])
def test_inductive_tail_correction_returns_signed_zpp_copies(imaginary):
    freq = np.logspace(1.0, 5.0, 5)
    z_real = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    baseline = np.array([-1.0, -2.0, -3.0, -2.0, -1.0])
    measured = baseline + 2.0 * np.pi * freq * 3.0e-6
    z_imag = measured if imaginary == "Zpp" else -measured
    originals = tuple(a.copy() for a in (freq, z_real, z_imag))

    estimate = pretreatment.InductanceEstimate(3.0e-6, 0.0, 1.0, 0.0, (0, 1, 2))
    for inductance in (3.0e-6, estimate):
        corrected = pretreatment.correct_inductive_tail(freq, z_real, z_imag, inductance, imaginary=imaginary)
        np.testing.assert_allclose(corrected.freq, freq)
        np.testing.assert_allclose(corrected.Z_prime, z_real)
        np.testing.assert_allclose(corrected.Z_double_prime, baseline)
        assert not np.shares_memory(corrected.freq, freq)
        assert not np.shares_memory(corrected.Z_prime, z_real)
    _assert_unchanged((freq, z_real, z_imag), originals)


@pytest.mark.parametrize(
    "inductance", [np.nan, True, np.array(True), np.complex128(1e-6 + 1j), 10**1000, "1e-6", np.ones(2)]
)
def test_an_invalid_inductance_is_an_option_error_without_a_casting_warning(inductance, recwarn):
    with pytest.raises(OptionError, match="inductance_h"):
        pretreatment.correct_inductive_tail(*_base_arrays(), inductance)
    assert len(recwarn) == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_points": 2},
        {"n_points": 6},
        {"n_points": True},
        {"indices": [0, 1]},
        {"indices": [0, 1, 5]},
        {"indices": [0, 1, 1]},
        {"indices": [0.0, 1.0, 2.0]},
    ],
)
def test_an_invalid_point_selection_of_the_inductance_estimate_is_an_option_error(kwargs):
    (name,) = kwargs
    with pytest.raises(OptionError, match=name):
        pretreatment.estimate_high_frequency_inductance(
            np.logspace(4.0, 0.0, 5), np.ones(5), [0.5, 0.4, 0.3, 0.2, 0.1], **kwargs
        )


def test_pretreatment_and_eis_object_do_not_silently_correct_inductive_tail():
    freq = np.logspace(0.0, 4.0, 5)
    z_real = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    z_imag = np.array([-0.5, -0.4, -0.3, -0.2, -0.1]) + 2.0 * np.pi * freq * 5.0e-6

    np.testing.assert_array_equal(pretreatment.prepare_eis_arrays(freq, z_real, z_imag).Z_double_prime, z_imag)
    np.testing.assert_array_equal(api.EIS_object(freq, z_real, z_imag).Z_double_prime, z_imag)


@pytest.mark.parametrize(
    "path, points, dropped, positive",
    [(MEASURED / "zarc_data.txt", 81, 0, 1), (EXAMPLE, 81, 2, 12), (MEASURED / "LIB_data.txt", 107, 7, 7)],
    ids=["zarc_data", "1ZARC", "LIB_data"],
)
def test_discarding_inductive_data_drops_only_the_contiguous_high_frequency_points(path, points, dropped, positive):
    entry = api.load_eis_file(path)
    originals = [entry.freq.copy(), entry.Z_prime.copy(), entry.Z_double_prime.copy()]
    assert (entry.freq.size, np.count_nonzero(entry.Z_double_prime >= 0.0)) == (points, positive)

    kept = pretreatment.discard_high_freq_inductive(entry)
    keep = np.sort(np.argsort(-entry.freq)[dropped:])  # all but the `dropped` highest frequencies, in the file's order
    for name in ("freq", "Z_prime", "Z_double_prime", "Z_exp"):
        np.testing.assert_array_equal(getattr(kept, name), getattr(entry, name)[keep])
    np.testing.assert_array_equal(kept.tau, 1.0 / entry.freq[keep])
    assert kept.Z_double_prime[np.argmax(kept.freq)] < 0.0
    assert (kept is entry) == (dropped == 0)
    assert pretreatment.discard_high_freq_inductive(kept) is kept
    _assert_unchanged([entry.freq, entry.Z_prime, entry.Z_double_prime], originals)

    result = api.run_simple(entry, induct_used=2, cv_type="custom", reg_param=1e-3)
    np.testing.assert_array_equal(result.frequency, kept.freq)
    assert result.b_re.size == result.b_im.size == points - dropped and result.inductance == 0.0
    assert result.discarded_inductive_points == dropped
    # LIB_data has an inductive tail of 7 points, which a fit without inductance warns about; the others have none.
    with expected_warnings(*([r"The 7 highest frequencies have Z'' >= 0"] if dropped == 7 else [])):
        assert api.run_simple(entry, induct_used=0, cv_type="custom", reg_param=1e-3).b_re.size == points


@pytest.mark.parametrize("descending", [True, False])
def test_discarding_inductive_data_keeps_the_order_and_needs_five_remaining_points(descending):
    freq = np.logspace(4.0, 0.0, 9)
    z_real = np.linspace(1.0, 9.0, 9)
    z_imag = np.array([0.3, 0.0, -0.1, 0.2, -0.4, -0.6, 0.1, -0.2, -0.1])  # fastest first
    order = slice(None) if descending else slice(None, None, -1)
    entry = api.EIS_object(freq[order], z_real[order], z_imag[order])

    kept = pretreatment.discard_high_freq_inductive(entry)
    np.testing.assert_array_equal(kept.freq, freq[2:][order])
    np.testing.assert_array_equal(kept.Z_double_prime, z_imag[2:][order])

    with pytest.warns(UserWarning, match="Most imaginary impedance values are positive"):
        inductive = api.EIS_object(freq[order], z_real[order], np.where(np.arange(9) < 7, 0.5, -0.5)[order])
    with pytest.raises(EISInputError, match="discards the 7 highest frequencies.*leaves 2; at least 5 must remain"):
        pretreatment.discard_high_freq_inductive(inductive)
    for run in (api.run_simple, api.run_bht_consistency, lambda_selection.suggest_lambda_by_envelope):
        with pytest.raises(EISInputError, match="at least 5 must remain"):
            run(inductive, induct_used=2)


@pytest.mark.parametrize("remaining", [4, 3])
def test_a_discard_that_leaves_too_few_points_for_a_spectrum_names_the_discard(remaining):
    # 9 points of which the 9 - remaining fastest are inductive: the error is the discard's, not "measure more".
    freq = np.logspace(4.0, 0.0, 9)
    z = 10.0 + 20.0 / (1.0 + 2j * np.pi * freq * 1e-2)
    z_imag = np.where(np.arange(9) < 9 - remaining, 0.5, z.imag)
    with pytest.warns(UserWarning):
        entry = api.EIS_object(freq, z.real, z_imag)
    message = (
        f"induct_used=2 discards the {9 - remaining} highest frequencies.*leaves {remaining}; at least 5 must remain"
    )
    with pytest.raises(EISInputError, match=message):
        pretreatment.discard_high_freq_inductive(entry)
    with pytest.raises(EISInputError, match="induct_used=2 discards"):
        api.run_simple(entry, induct_used=2, cv_type="custom", reg_param=1e-3)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_induct_used_2_discards_in_the_bayesian_peak_and_batch_runs():
    entry = api.load_eis_file(EXAMPLE)
    ridge = dict(induct_used=2, cv_type="custom", reg_param=1e-3)
    runs = {
        "bayesian": api.run_bayesian(entry, NMC_sample=40, burn_in=20, seed=1, **ridge),
        "peak": api.run_peak_analysis(entry, N_peaks=1, **ridge),
        "batch": api.run_batch([EXAMPLE], method="simple", **ridge).items[0].result,
        "bht": api.run_bht_consistency(entry, induct_used=2),
    }
    for name, result in runs.items():
        assert (getattr(result, "ridge", None) or result).frequency.size == 79, name
    assert runs["bht"].optimizer_diagnostics["discarded_inductive_points"] == 2


# The ZARC of the inductive-tail checks: 3 Ohm at 20 ms, phi = 0.8, R_inf = 0.8 Ohm, 65 points from 1 MHz to 0.01 Hz.
TAIL_FREQ = np.logspace(6.0, -2.0, 65)
TAIL_ZARC = 0.8 + 3.0 / (1.0 + (2j * np.pi * TAIL_FREQ * 0.02) ** 0.8)
TAIL_FIXED = dict(cv_type="custom", reg_param=1e-3)


def _tail_entry(inductance=0.0, z_imag=None):
    z = TAIL_ZARC + 2j * np.pi * TAIL_FREQ * inductance
    return api.EIS_object(TAIL_FREQ, z.real, z.imag if z_imag is None else z_imag)


def _inductive_tail_warnings(result):
    return [text for text in result.warnings if "inductive tail" in text]


@pytest.mark.parametrize(
    "inductance, points, residual", [(0.2e-6, 17, 0.1006), (20e-6, 26, 0.9952)], ids=["0.2uH", "20uH"]
)
def test_a_fit_without_inductance_of_an_inductive_tail_warns_and_names_both_remedies(inductance, points, residual):
    # The fit misses the tail (the nonnegative DRT gives Z'' <= 0): it used to return status "ok" without a word.
    entry = _tail_entry(inductance)
    with pytest.warns(UserWarning, match="inductive tail") as caught:
        result = api.run_simple(entry, induct_used=0, **TAIL_FIXED)
    [message] = _inductive_tail_warnings(result)
    assert [str(record.message) for record in caught] == [message]
    assert message.startswith(f"The {points} highest frequencies have Z'' >= 0, up to ")
    assert (
        "Ohm at 1e+06 Hz" in message
        and "without series inductance (induct_used=0, 'Fitting w/o Inductance')" in message
    )
    assert "Fit the inductance (induct_used=1, 'Fitting with Inductance')" in message
    assert f"discard these {points} points (induct_used=2, 'Discard Inductive Data')" in message
    # The fit itself is unchanged; its relative residual shows the misfit.
    assert result.status == "ok" and result.inductance == 0.0
    assert result.relative_residual == pytest.approx(residual, abs=5e-5)
    # The imaginary-only fit has no R_inf to absorb anything and warns the same way.
    with pytest.warns(UserWarning, match="inductive tail"):
        assert _inductive_tail_warnings(api.run_simple(entry, induct_used=0, data_used="Im Data", **TAIL_FIXED))


@pytest.mark.parametrize("inductance", [0.2e-6, 20e-6], ids=["0.2uH", "20uH"])
@pytest.mark.parametrize(
    "options",
    [dict(induct_used=1), dict(induct_used=2), dict(induct_used=0, data_used="Re Data")],
    ids=["fitted", "discarded", "real-part"],
)
def test_a_model_that_handles_the_inductive_tail_does_not_warn(inductance, options):
    # Every UserWarning fails this test, so none is raised.
    result = api.run_simple(_tail_entry(inductance), **options, **TAIL_FIXED)
    assert result.warnings == ()
    assert result.relative_residual < 0.004


@pytest.mark.parametrize("positive", [0, 1, 2, 3], ids=["clean", "one-point", "two-points", "three-points"])
def test_a_capacitive_spectrum_with_a_few_noisy_points_above_zero_does_not_warn(positive):
    # Up to three highest frequencies pushed above zero, even rising with frequency as a tail does: the shortest
    # inductive tail that warns has four points.
    z_imag = TAIL_ZARC.imag.copy()
    z_imag[:positive] = np.linspace(2e-3, 1e-3, positive)
    result = api.run_simple(_tail_entry(z_imag=z_imag), induct_used=0, **TAIL_FIXED)
    assert result.warnings == () and result.relative_residual < 0.001


def test_noise_alone_does_not_make_an_inductive_tail():
    # Seeded 1 % noise on the capacitive ZARC: a run of Z'' >= 0 at the fast end is common, a smooth one of four rare.
    rng = np.random.default_rng(20261211)
    runs = []
    for _ in range(200):
        z_imag = TAIL_ZARC.imag + 0.01 * np.abs(TAIL_ZARC) * rng.standard_normal(TAIL_FREQ.size)
        entry = _tail_entry(z_imag=z_imag)
        runs.append(TAIL_FREQ.size - pretreatment.discard_high_freq_inductive(entry).freq.size)
        assert pretreatment.unmodelled_inductive_tail_message(entry) is None
    assert sum(run >= 3 for run in runs) > 10  # the runs are there, only their shape keeps them quiet


def test_an_inductive_tail_that_cannot_be_discarded_names_only_the_fitted_inductance():
    # 9 points, 5 of them inductive: discarding them would leave 4, fewer than a spectrum needs.
    freq = np.logspace(5.0, 1.0, 9)
    z = 1.0 + 2.0 / (1.0 + 2j * np.pi * freq * 1e-2) + 2j * np.pi * freq * 1e-5
    with pytest.warns(UserWarning, match="Most imaginary impedance values are positive"):
        entry = api.EIS_object(freq, z.real, z.imag)
    message = pretreatment.unmodelled_inductive_tail_message(entry)
    assert message.startswith("The 5 highest frequencies") and message.endswith("'Fitting with Inductance').")
    assert "induct_used=2" not in message


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # the R-hat of 40 draws
def test_the_bayesian_and_peak_runs_without_inductance_warn_about_an_inductive_tail():
    # The ridge run under both warns; lambda = 1e-2, as at 1e-3 the misfit MAP leaves the HMC chains stuck.
    entry = _tail_entry(20e-6)
    fixed = dict(induct_used=0, cv_type="custom", reg_param=1e-2)
    with pytest.warns(UserWarning, match="inductive tail"):
        bayesian = api.run_bayesian(entry, NMC_sample=40, burn_in=20, seed=1, **fixed)
    with pytest.warns(UserWarning, match="inductive tail"):
        peak = api.run_peak_analysis(entry, N_peaks=1, **fixed)
    for result in (bayesian, peak):
        assert len(_inductive_tail_warnings(result)) == 1
        assert result.ridge.relative_residual == pytest.approx(0.9952, abs=5e-5)


# ---------------------------------------------------------------------------------------------------------------------
# 2.5.4, items U1 and U2: the cause-neutral warning computed from the data alone. A model with Z'' <= 0 everywhere
# leaves at least b = ||max(Z'', 0)|| / ||Z|| of relative residual. "Regression" tests failed on 2.5.3; the
# "characterization" tests passed on 2.5.3 already and pin what must not change.
# ---------------------------------------------------------------------------------------------------------------------
def _perturbed_tail_entry(sign=1.0, imaginary="Zpp", inductance=20e-6):
    """The reference example: 65 points, the second frequency 0.01 % below the first, one Z'' value times 1.0002."""
    freq = TAIL_FREQ.copy()
    freq[1] = 0.9999 * freq[0]
    z = 0.8 + 3.0 / (1.0 + (2j * np.pi * freq * 0.02) ** 0.8) + 2j * np.pi * freq * inductance
    z_imag = z.imag.copy()
    z_imag[1] *= 1.0002
    return api.EIS_object(freq, z.real, sign * z_imag, imaginary=imaginary)


def _data_bound(entry):
    """``||max(Z'', 0)|| / ||Z||`` of the signed Z'' of ``entry``, computed here."""
    zr, zi = entry.Z_prime, entry.Z_double_prime
    return float(np.linalg.norm(np.maximum(zi, 0.0)) / np.linalg.norm(np.hypot(zr, zi)))


def _assert_names_the_bound(message, bound):
    assert "lower bound on its relative residual" in message
    assert f"||max(Z'', 0)|| / ||Z|| = {bound:.3g} ({100 * bound:.3g} %)" in message
    # The rule cannot tell the causes apart: it names all four.
    assert "inductive tail" in message and "instrument artefact" in message and "sign convention" in message
    assert "noise" in message
    assert "Fit the inductance (induct_used=1, 'Fitting with Inductance')" in message


@pytest.mark.parametrize("scale", [0.0, 1e-200, 1e200])
def test_positive_imaginary_bound_handles_zero_and_extreme_units(scale):
    freq = np.logspace(5, -2, 20)
    imag = np.sin(np.arange(freq.size)) - 0.3
    entry = api.EIS_object(freq, np.full(freq.size, scale), imag * scale)
    expected = np.linalg.norm(np.maximum(imag, 0)) / np.linalg.norm(1 + 1j * imag) if scale else 0.0
    with np.errstate(all="raise"):
        assert pretreatment._positive_imaginary_bound(entry) == pytest.approx(expected, rel=1e-15, abs=0)
        assert (pretreatment.unmodelled_inductive_tail_message(entry) is not None) == bool(scale)


def test_a_tail_that_breaks_the_ordering_rule_warns_and_names_the_bound():
    # Regression (U1): on 2.5.3 one Z'' value times 1.0002 removed the warning of a 99.59 % residual.
    entry = _perturbed_tail_entry()
    bound = _data_bound(entry)
    with pytest.warns(UserWarning, match="lower bound on its relative residual") as caught:
        result = api.run_simple(entry, induct_used=0, **TAIL_FIXED)
    [message] = _inductive_tail_warnings(result)
    assert [str(record.message) for record in caught] == [message]
    _assert_names_the_bound(message, bound)
    assert message.startswith("Z'' > 0 at 26 of 65 frequencies, up to ")
    assert "discard the 26 highest frequencies with Z'' >= 0 (induct_used=2, 'Discard Inductive Data')" in message
    # A message only: the fit, its status and its residual are those of 2.5.3, and the bound is a lower bound.
    assert result.status == "ok" and result.inductance == 0.0
    assert result.relative_residual == pytest.approx(0.995925, abs=5e-7)
    assert bound <= result.relative_residual
    # The imaginary-only fit warns the same way, and its residual is bounded too.
    with pytest.warns(UserWarning, match="lower bound on its relative residual"):
        imaginary_only = api.run_simple(entry, induct_used=0, data_used="Im Data", **TAIL_FIXED)
    assert _inductive_tail_warnings(imaginary_only) == [message]
    assert bound <= imaginary_only.relative_residual


def test_the_bound_warning_is_computed_from_the_data_alone():
    # Regression (U1, U2): the message no longer needs a run of strictly rising Z''. 0.2 uH at 20 points per decade
    # to 1 MHz with 3 % noise: the run rule of 2.5.3 misses about one draw in ten, the bound (9.3 % noise-free) none.
    assert pretreatment.INDUCTIVE_BOUND_THRESHOLD == 0.04
    entry = _perturbed_tail_entry()
    message = pretreatment.unmodelled_inductive_tail_message(entry)
    _assert_names_the_bound(message, _data_bound(entry))
    rng = np.random.default_rng(20261214)
    freq = np.logspace(6.0, -2.0, 161)
    z = 0.8 + 3.0 / (1.0 + (2j * np.pi * freq * 0.02) ** 0.8) + 2j * np.pi * freq * 0.2e-6
    for _ in range(100):
        noisy = z + 0.03 * np.abs(z) * (rng.standard_normal(freq.size) + 1j * rng.standard_normal(freq.size))
        assert pretreatment.unmodelled_inductive_tail_message(api.EIS_object(freq, noisy.real, noisy.imag))


def test_the_bound_warning_starts_at_the_threshold():
    # Regression: two positive Z'' values that are not a leading run (so the run rule is silent) warn from 4 % on.
    def entry_with_bound(bound):
        z_imag = TAIL_ZARC.imag.copy()
        z_imag[[0, 2]] = 0.0
        others = float(np.sum(TAIL_ZARC.real**2) + np.sum(z_imag**2))
        z_imag[[0, 2]] = np.sqrt(bound**2 * others / (2.0 * (1.0 - bound**2)))
        return api.EIS_object(TAIL_FREQ, TAIL_ZARC.real, z_imag)

    below, above = entry_with_bound(0.0399), entry_with_bound(0.0401)
    assert _data_bound(below) == pytest.approx(0.0399, rel=1e-12)
    assert pretreatment.unmodelled_inductive_tail_message(below) is None
    message = pretreatment.unmodelled_inductive_tail_message(above)
    _assert_names_the_bound(message, _data_bound(above))
    # The two values are not the leading run that induct_used=2 discards: that remedy is not offered.
    assert message.startswith("Z'' > 0 at 2 of 65 frequencies") and "induct_used=2" not in message


def test_an_imaginary_column_of_the_opposite_sign_convention_is_named():
    # Regression: a capacitive spectrum whose -Z'' column is read as Z''. On 2.5.3 nothing was said at the fit.
    with pytest.warns(UserWarning, match="Most imaginary impedance values are positive"):
        entry = api.EIS_object(TAIL_FREQ, TAIL_ZARC.real, -TAIL_ZARC.imag, imaginary="Zpp")
    message = pretreatment.unmodelled_inductive_tail_message(entry)
    _assert_names_the_bound(message, _data_bound(entry))
    assert "an imaginary column of the opposite sign convention" in message


def test_noise_alone_reaches_the_bound_and_the_warning_names_it_as_a_cause():
    # Regression: where -Z'' is small against the noise, half of the values are positive and the bound tends to
    # noise / sqrt(2), which is 4 % at 5.7 % noise. Without any inductance, 20,000 draws each: no spectrum reaches
    # 4 % at 4 % noise or less on this circuit, 0.13 % of them do at 5 %, 2.8 % at 6 % and 29 % at 8 %. The 2.5.4
    # message named three causes that "the data cannot tell" and left this one out.
    def noisy(noise):
        rng = np.random.default_rng(1)
        z = TAIL_ZARC + noise * np.abs(TAIL_ZARC) * (rng.standard_normal(65) + 1j * rng.standard_normal(65))
        return api.EIS_object(TAIL_FREQ, z.real, z.imag)

    assert pretreatment.unmodelled_inductive_tail_message(noisy(0.03)) is None
    entry = noisy(0.08)
    message = pretreatment.unmodelled_inductive_tail_message(entry)
    _assert_names_the_bound(message, _data_bound(entry))
    assert "or noise of about 5 % of |Z| or more" in message


def test_a_sign_reversed_imaginary_column_read_as_such_gives_the_same_answer():
    # Regression for the tail (no message on 2.5.3), characterization for the spectrum without inductance (none).
    as_zpp, as_minus_zpp = _perturbed_tail_entry(), _perturbed_tail_entry(sign=-1.0, imaginary="-Zpp")
    np.testing.assert_array_equal(as_minus_zpp.Z_double_prime, as_zpp.Z_double_prime)
    assert pretreatment.unmodelled_inductive_tail_message(as_minus_zpp) == (
        pretreatment.unmodelled_inductive_tail_message(as_zpp)
    )
    with pytest.warns(UserWarning, match="lower bound on its relative residual"):
        result = api.run_simple(as_minus_zpp, induct_used=0, **TAIL_FIXED)
    assert len(_inductive_tail_warnings(result)) == 1
    without_tail = api.EIS_object(TAIL_FREQ, TAIL_ZARC.real, -TAIL_ZARC.imag, imaginary="-Zpp")
    assert pretreatment.unmodelled_inductive_tail_message(without_tail) is None
    assert api.run_simple(without_tail, induct_used=0, **TAIL_FIXED).warnings == ()


@pytest.mark.parametrize(
    "inductance, options",
    [
        (0.0, dict(induct_used=0)),
        (20e-6, dict(induct_used=1)),
        (20e-6, dict(induct_used=2)),
        (20e-6, dict(induct_used=0, data_used="Re Data")),
    ],
    ids=["no-inductance", "inductance-fitted", "inductive-points-discarded", "real-part-only"],
)
def test_the_bound_warning_is_silent_when_the_model_can_follow_the_data(inductance, options):
    # Characterization (passed on 2.5.3): negative controls on the perturbed example. Every UserWarning fails this test.
    entry = _perturbed_tail_entry(inductance=inductance)
    result = api.run_simple(entry, **options, **TAIL_FIXED)
    assert result.warnings == ()
    assert result.relative_residual < 0.004


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # the R-hat of 40 draws
def test_the_bayesian_and_peak_runs_give_the_bound_warning():
    # Regression: the ridge run under both warns once; lambda = 1e-2 as in the test of the run rule above. Not on the
    # perturbed example: with its two frequencies 0.01 % apart, the HMC sampler of 2.5.3 cannot move at lambda 1e-2,
    # 1e-1 or 1 (SolverError). Here the second Z'' value is raised 1 % above the first, which breaks the run rule too.
    z_imag = (TAIL_ZARC + 2j * np.pi * TAIL_FREQ * 20e-6).imag
    z_imag[1] = 1.01 * z_imag[0]
    entry = _tail_entry(20e-6, z_imag=z_imag)
    assert pretreatment._inductive_run(entry)[1] == 26
    fixed = dict(induct_used=0, cv_type="custom", reg_param=1e-2)
    with pytest.warns(UserWarning, match="lower bound on its relative residual"):
        bayesian = api.run_bayesian(entry, NMC_sample=40, burn_in=20, seed=1, **fixed)
    with pytest.warns(UserWarning, match="lower bound on its relative residual"):
        peak = api.run_peak_analysis(entry, N_peaks=1, **fixed)
    for result in (bayesian, peak):
        [message] = _inductive_tail_warnings(result)
        _assert_names_the_bound(message, _data_bound(entry))


def test_a_bht_run_fits_l0_and_gives_no_tail_warning():
    # Characterization (passed on 2.5.3): BHT fits L_0 whatever induct_used is, so its model follows Z'' > 0.
    for induct_used in (0, 1):
        result = api.run_bht_consistency(_perturbed_tail_entry(), induct_used=induct_used)
        assert result.status == "ok" and result.inductance > 0.0
        assert _inductive_tail_warnings(result) == []


def test_the_seeded_subset_of_the_monte_carlo_meets_both_gates():
    # Regression (U2), the default-lane subset of the slow test below: the worst cells, 40 draws each. On 2.5.3 the
    # 9.3 % tail (0.2 uH at 20 points per decade to 1 MHz, 3 % noise) was missed in about one draw in ten; with a
    # threshold of 5 % the tails whose noise-free bound is 5 % were missed in up to 7 % of the draws at 3 % noise.
    import inductive_bound

    def worst(cell):
        dense = cell.points_per_decade == 20 and cell.noise == 0.03
        return dense and (cell.inductance == 0.0 or cell.clean_bound >= 0.05)

    counts = inductive_bound.count(inductive_bound.TEST_SEED, 40, worst)
    # Per top frequency: no inductance, 2 and 20 uH, the bounds 5 to 7 %; 0.2 uH too at 1 MHz (9.3 %), not at 0.1 MHz.
    assert len(counts) == 19
    for c in counts:
        if c.cell.inductance == 0.0:
            assert c.flagged == c.over_threshold == 0, c
        else:
            assert c.flagged == c.draws, c


@pytest.mark.slow
def test_the_threshold_out_of_sample():
    # U2 on the test seed, disjoint from the seed the threshold was fixed on and from the seed that tested the first
    # threshold (see inductive_bound); 400 draws per cell (0 of 381 bounds a rate below 1 % at 95 %). Asserted, as
    # fixed before these draws were looked at:
    # - without inductance the bound alone never reaches the threshold, at any noise;
    # - the whole warning (the run rule of 2.5.3 included) flags fewer than 1 % of the draws at 3 % noise;
    # - no tail whose noise-free bound is at least 5 % is missed, at any noise.
    import inductive_bound

    counts = inductive_bound.count(inductive_bound.TEST_SEED, inductive_bound.TEST_DRAWS)
    assert len(counts) == 2 * 2 * 10 * 3
    for c in counts:
        if c.cell.inductance == 0.0:
            assert c.over_threshold == 0, c
            if c.cell.noise == 0.03:
                assert c.flagged / c.draws < 0.01, c
        elif c.cell.clean_bound >= 0.05:
            assert c.flagged == c.draws, c


@pytest.mark.parametrize("data_used", ["Combined Re-Im Data", "Re Data", "Im Data"])
def test_the_relative_residual_is_that_of_the_fitted_parts(data_used):
    entry = _tail_entry(0.2e-6)
    result = api.run_simple(entry, induct_used=1, data_used=data_used, **TAIL_FIXED)
    z = entry.Z_exp
    fitted = {"Combined Re-Im Data": (True, True), "Re Data": (True, False), "Im Data": (False, True)}[data_used]
    residual = [part for part, used in zip((result.residual_real, result.residual_imag), fitted, strict=True) if used]
    data = [part for part, used in zip((z.real, z.imag), fitted, strict=True) if used]
    expected = np.linalg.norm(np.concatenate(residual)) / np.linalg.norm(np.concatenate(data))
    assert np.isfinite(expected) and result.relative_residual == pytest.approx(expected, rel=1e-12)


def test_every_run_records_the_inductive_points_it_discarded():
    entry = _tail_entry(20e-6)
    with pytest.warns(UserWarning, match="inductive tail"):
        excluded = api.run_simple(entry, induct_used=0, **TAIL_FIXED)
    runs = {
        "excluded": excluded,
        "fitted": api.run_simple(entry, induct_used=1, **TAIL_FIXED),
        "simple": api.run_simple(entry, induct_used=2, **TAIL_FIXED),
        "peak": api.run_peak_analysis(entry, induct_used=2, N_peaks=1, **TAIL_FIXED).ridge,
    }
    counts = {name: result.discarded_inductive_points for name, result in runs.items()}
    assert counts == {"excluded": 0, "fitted": 0, "simple": 26, "peak": 26}
    assert runs["peak"].frequency.size == runs["simple"].frequency.size == 39
