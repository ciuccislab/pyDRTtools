"""Tests for the opt-in EIS pretreatment tools."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import EXAMPLE, ROOT, roundoff_budget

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
