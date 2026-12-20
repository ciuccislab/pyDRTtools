"""Tests for the input validation of EIS_object and the file parsers."""

import numpy as np
import pandas as pd
import pytest
from conftest import EXAMPLE, ROOT, expected_warnings, run_python

from pyDRTtools import api, rbf_kernels, ridge_core, simple_run
from pyDRTtools.exceptions import CancelledByCallback, EISInputError, OptionError
from pyDRTtools.io import export_drt
from pyDRTtools.options import LEGACY_GRID

FREQ = np.array([1.0, 10.0, 100.0, 1e3, 1e4, 1e5])
Z_RE = np.array([5.0, 4.0, 3.0, 2.0, 1.5, 1.0])
Z_IM = np.array([-0.5, -1.0, -1.5, -1.0, -0.5, -0.25])
WORKFLOWS = ["simple", "bayesian", "bht", "peak"]


def _check_entry(entry):
    np.testing.assert_allclose(entry.freq, FREQ)
    np.testing.assert_allclose(entry.Z_prime, Z_RE)
    np.testing.assert_allclose(entry.Z_double_prime, Z_IM)


def _rows(separator=",", sign=1.0, order="fri", index=None, start=0, end=FREQ.size):
    columns = {
        "f": FREQ,
        "r": Z_RE,
        "i": sign * Z_IM,
        "m": np.hypot(Z_RE, Z_IM),  # |Z|
        "p": np.degrees(np.arctan2(Z_IM, Z_RE)),  # phase
        "t": 20.0 + np.arange(FREQ.size),  # temperature
        "k": FREQ / 1000.0,  # frequency in kHz
    }
    return "".join(
        separator.join(([f"{k + index}"] if index is not None else []) + [f"{columns[c][k]:g}" for c in order]) + "\n"
        for k in range(start, end)
    )


TAIL = _rows(" ", start=3)  # the rows after 100 Hz


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# EIS_object construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64, int, object])
def test_eis_object_coerces_input_to_float_arrays_and_builds_inverse_frequency_tau(dtype):
    entry = api.EIS_object(FREQ.astype(dtype), Z_RE.astype(dtype), -np.arange(1, 7).astype(dtype))

    for attr in ("freq", "Z_prime", "Z_double_prime"):
        assert getattr(entry, attr).dtype == np.float64
    np.testing.assert_allclose(entry.Z_exp, entry.Z_prime + 1j * entry.Z_double_prime)
    # The collocation tau is 1/frequency in Hz, not 1/(2*pi*frequency).
    np.testing.assert_allclose(entry.tau, [1.0, 0.1, 0.01, 1e-3, 1e-4, 1e-5])
    assert entry.tau_fine.size == 10 * entry.freq.size
    assert entry.tau_fine.min() <= entry.tau.min() and entry.tau_fine.max() >= entry.tau.max()
    assert entry.tau_fine.min() > 1.0 / (2.0 * np.pi * FREQ.max())
    assert set(vars(entry)) == {"freq", "Z_prime", "Z_double_prime", "Z_exp", "tau", "tau_fine"}  # input only


@pytest.mark.parametrize("size", [2, 3, 4])
def test_spectra_with_fewer_than_five_frequencies_are_rejected(tmp_path, size):
    with pytest.raises(EISInputError):
        api.EIS_object(FREQ[:size], Z_RE[:size], Z_IM[:size])
    with pytest.raises(EISInputError):
        api.load_eis_file(_write(tmp_path / "short.csv", "".join(_rows().splitlines(True)[:size])))
    entry = api.EIS_object(FREQ, Z_RE, Z_IM)
    entry.freq, entry.Z_prime, entry.Z_double_prime = FREQ[:size], Z_RE[:size], Z_IM[:size]
    with pytest.raises(EISInputError):
        api.run_simple(entry, rbf_type="PWL", cv_type="custom")


@pytest.mark.parametrize(
    "freq", [np.finfo(float).tiny * 10.0 ** np.arange(5), np.finfo(float).max / 10.0 ** np.arange(5)]
)
def test_representable_extreme_frequencies_give_valid_grids(freq):
    entry = api.EIS_object(freq, np.ones(5), -np.ones(5))
    assert np.isfinite(entry.tau).all() and np.all(entry.tau > 0.0)
    assert entry.tau_fine.size == 50 and np.all(np.diff(entry.tau_fine) > 0.0)
    assert entry.tau_fine[0] <= entry.tau.min() and entry.tau.max() <= entry.tau_fine[-1]


@pytest.mark.parametrize(
    "freq",
    [
        np.nextafter(0.0, 1.0) * np.arange(1.0, 6.0),  # the reciprocal overflows
        np.finfo(float).tiny / 2.0 * np.arange(1.0, 6.0),  # the half-decade fine grid is not representable
        np.finfo(float).max / np.array([8.0, 4.0, 2.0, 1.0 + 2**-52, 1.0]),  # the reciprocals collapse
    ],
)
def test_unrepresentable_timescale_grids_are_rejected(freq):
    with pytest.raises(EISInputError):
        api.EIS_object(freq, np.ones(len(freq)), -np.ones(len(freq)))


def test_eis_object_preserves_descending_order():
    entry = api.EIS_object(FREQ[::-1], Z_RE[::-1], Z_IM[::-1])

    np.testing.assert_array_equal(entry.freq, FREQ[::-1])
    np.testing.assert_array_equal(entry.Z_prime, Z_RE[::-1])
    np.testing.assert_array_equal(entry.Z_double_prime, Z_IM[::-1])


def _with(values, index, value):
    values = np.array(values, dtype=float)
    values[index] = value
    return values


@pytest.mark.parametrize(
    ("freq", "z_real", "z_imag", "kwargs"),
    [
        pytest.param(FREQ, Z_RE, Z_IM[:-1], {}, id="mismatched-lengths"),
        pytest.param([], [], [], {}, id="empty"),
        pytest.param(FREQ, _with(Z_RE, 1, np.nan), Z_IM, {}, id="nan"),
        pytest.param(_with(FREQ, -1, np.inf), Z_RE, Z_IM, {}, id="inf"),
        pytest.param(_with(FREQ, 0, 0.0), Z_RE, Z_IM, {}, id="zero-frequency"),
        pytest.param(_with(FREQ, 0, -1.0), Z_RE, Z_IM, {}, id="negative-frequency"),
        pytest.param(_with(FREQ, 2, FREQ[1]), Z_RE, Z_IM, {}, id="duplicate-adjacent"),
        pytest.param(_with(FREQ, -1, FREQ[0]), Z_RE, Z_IM, {}, id="duplicate-distant"),
        pytest.param(FREQ[[0, 2, 1, 3, 4, 5]], Z_RE, Z_IM, {}, id="nonmonotonic"),
        pytest.param(np.ones((5, 5)), np.ones((5, 5)), np.ones((5, 5)), {}, id="matrix"),
    ],
)
def test_eis_object_rejects_invalid_input(freq, z_real, z_imag, kwargs):
    with pytest.raises(EISInputError):
        api.EIS_object(freq, z_real, z_imag, **kwargs)


@pytest.mark.parametrize("component", [0, 1, 2])
@pytest.mark.parametrize(
    "container", [list, np.asarray, pytest.param(lambda values: np.asarray(values, dtype=object), id="object")]
)
def test_eis_object_rejects_complex_components_without_casting_warning(component, container, recwarn):
    values = [FREQ, Z_RE, Z_IM]
    values[component] = container([np.complex128(k + 0.25j) for k in range(1, FREQ.size + 1)])

    with pytest.raises(ValueError):
        api.EIS_object(*values, imaginary="Zpp")

    assert len(recwarn) == 0


def test_eis_object_imaginary_sign_conventions(recwarn):
    converted = api.EIS_object(FREQ, Z_RE, -Z_IM, imaginary="-Zpp")
    assert len(recwarn) == 0
    with pytest.warns(UserWarning, match="Pass imaginary='-Zpp'"):
        implicit = api.EIS_object(FREQ, Z_RE, -Z_IM)
    # An explicit convention that leaves the capacitive arc positive is as likely a mistake as an omitted one.
    with pytest.warns(UserWarning, match="Check imaginary='Zpp'"):
        explicit = api.EIS_object(FREQ, Z_RE, -Z_IM, imaginary="Zpp")
    with pytest.warns(UserWarning, match="Check imaginary='-Zpp'"):
        api.EIS_object(FREQ, Z_RE, Z_IM, imaginary="-Zpp")

    _check_entry(converted)
    np.testing.assert_allclose(converted.Z_exp, Z_RE + 1j * Z_IM)
    np.testing.assert_allclose(explicit.Z_double_prime, -Z_IM)
    np.testing.assert_allclose(implicit.Z_double_prime, -Z_IM)


# ---------------------------------------------------------------------------
# copy_input and the run-boundary refresh
# ---------------------------------------------------------------------------


def test_copy_input_returns_input_only_copies_without_shared_memory():
    entry = api.EIS_object(FREQ, Z_RE, Z_IM)

    copied = entry.copy_input()

    _check_entry(copied)
    for name in ("freq", "Z_prime", "Z_double_prime", "Z_exp"):
        assert not np.shares_memory(getattr(copied, name), getattr(entry, name))
        assert getattr(copied, name).flags.writeable
    assert set(vars(copied)) == set(vars(entry))


@pytest.mark.parametrize("mutation", ["duplicate_frequency", "mismatched_length", "nonfinite_impedance"])
def test_copy_input_revalidates_the_mutated_current_triplet(mutation):
    entry = api.EIS_object(FREQ, Z_RE, Z_IM)
    if mutation == "duplicate_frequency":
        entry.freq[1] = entry.freq[0]
    elif mutation == "mismatched_length":
        entry.Z_prime = entry.Z_prime[:-1]
    else:
        entry.Z_double_prime[1] = np.nan

    with pytest.raises(ValueError):
        entry.copy_input()


def _masked_entry():
    entry = api.EIS_object(FREQ, Z_RE, Z_IM)
    mask = np.array([True, False, True, True, True, True])
    entry.freq, entry.Z_prime, entry.Z_double_prime = FREQ[mask], Z_RE[mask], Z_IM[mask]
    return entry, mask


def test_a_reassigned_shorter_triplet_is_copied_and_left_unchanged_by_a_cancelled_run():
    entry, mask = _masked_entry()
    copied = entry.copy_input()
    phases = []

    with pytest.raises(CancelledByCallback):
        api.run_simple(
            entry,
            rbf_type="PWL",
            cv_type="custom",
            reg_param=0.25,
            progress_callback=lambda e: phases.append(e.phase) or False,
        )

    np.testing.assert_array_equal(copied.freq, FREQ[mask])
    np.testing.assert_array_equal(copied.Z_double_prime, Z_IM[mask])
    assert phases == ["simple_start"]
    assert entry.freq.shape == copied.freq.shape == (5,)


API_RUNS = {
    "simple": api.run_simple,
    "bayesian": api.run_bayesian,
    "bht": api.run_bht_consistency,
    "peak": api.run_peak_analysis,
}
WORKFLOW_OPTIONS = {
    "simple": {"cv_type": "custom", "reg_param": 0.25},
    "bayesian": {"cv_type": "custom", "reg_param": 0.25, "NMC_sample": 8, "burn_in": 2},
    "bht": {},
    "peak": {"cv_type": "custom", "reg_param": 0.25},
}


def _run_to_first_progress(workflow, entry, callback):
    """Run ``workflow`` on ``entry``."""
    return API_RUNS[workflow](entry, rbf_type="PWL", progress_callback=callback, **WORKFLOW_OPTIONS[workflow])


@pytest.mark.parametrize("workflow", WORKFLOWS)
@pytest.mark.parametrize("invalid", [np.nan, 1.0], ids=["nonfinite", "duplicate"])
def test_workflow_rejects_mutated_invalid_input_before_progress(workflow, invalid):
    entry = api.EIS_object(FREQ, Z_RE, Z_IM)
    entry.freq[1] = invalid
    phases = []

    with pytest.raises(EISInputError):
        _run_to_first_progress(workflow, entry, lambda event: phases.append(event.phase))

    assert phases == []


DATA_ADEQUACY_ROUTES = [("PWL", "FWHM Coefficient"), ("Gaussian", "Shape Factor")]


def _run_public_boundary(workflow, size, callback, *, rbf_type, shape_control):
    data = api.EIS_object(FREQ, Z_RE, Z_IM)
    data.freq, data.Z_prime, data.Z_double_prime = FREQ[:size], Z_RE[:size], Z_IM[:size]
    common = {"rbf_type": rbf_type, "shape_control": shape_control, "coeff": 0.5, "progress_callback": callback}
    if workflow == "peak":
        return api.run_peak_analysis(data, cv_type="custom", reg_param=1e-3, **common)
    if workflow == "simple":
        return api.run_simple(data, cv_type="custom", reg_param=1e-3, **common)
    if workflow == "bayesian":
        options = {"NMC_sample": 8, "burn_in": 2, "n_chains": 2, "seed": 17}
        return api.run_bayesian(data, cv_type="custom", reg_param=1e-3, **options, **common)
    return api.run_bht_consistency(data, **common)


@pytest.mark.parametrize("rbf_type,shape_control", DATA_ADEQUACY_ROUTES)
@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_short_spectra_raise_eis_input_error_before_work(monkeypatch, workflow, rbf_type, shape_control):
    def unexpected_work(*args, **kwargs):
        pytest.fail("data-adequacy rejection must happen before solver preparation")

    if workflow == "simple":
        monkeypatch.setattr(ridge_core, "prepare_ridge_system", unexpected_work)
    elif workflow in {"bayesian", "peak"}:
        monkeypatch.setattr(simple_run, "execute_simple_run", unexpected_work)
    else:
        monkeypatch.setattr(rbf_kernels, "compute_epsilon", unexpected_work)
    phases = []

    with pytest.raises(EISInputError) as excinfo:
        _run_public_boundary(
            workflow, 4, lambda e: phases.append(e.phase), rbf_type=rbf_type, shape_control=shape_control
        )

    assert not isinstance(excinfo.value, api.SolverError)
    assert phases == []


@pytest.mark.parametrize("rbf_type,shape_control", DATA_ADEQUACY_ROUTES)
@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_five_distinct_frequencies_pass_every_data_adequacy_boundary(workflow, rbf_type, shape_control):
    phases = []

    with pytest.raises(CancelledByCallback):
        _run_public_boundary(
            workflow, 5, lambda e: phases.append(e.phase) or False, rbf_type=rbf_type, shape_control=shape_control
        )

    assert len(phases) == 1


# ---------------------------------------------------------------------------
# CSV parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "content"),
    [
        pytest.param("data.csv", _rows(), id="headerless"),
        pytest.param("data.CSV", _rows(), id="uppercase-suffix"),
        pytest.param("data.csv", "freq,Z_prime,Z_double_prime\n" + _rows(), id="header-row"),
        pytest.param("data.csv", "freq;Z_prime;Z_double_prime\n" + _rows(";"), id="semicolon-header"),
        pytest.param("data.csv", _rows(";"), id="semicolon-headerless"),
        pytest.param("data.csv", "Freq;Real;Imag\n" + _rows(";").replace(".", ","), id="semicolon-decimal-comma"),
        pytest.param("data.csv", _rows(";").replace(".", ","), id="semicolon-decimal-comma-headerless"),
        pytest.param("data.csv", _rows().replace("\n", ",999\n"), id="headerless-extra-numeric-column"),
        # Excel writes rows of empty cells below cells that were edited and cleared.
        pytest.param("data.csv", "freq,Z_prime,Z_double_prime\n" + _rows() + ",,\n,,\n", id="empty-cell-rows"),
        pytest.param(
            "data.csv", "Freq;Real;Imag\n" + _rows(";").replace(".", ",") + ";;\n", id="empty-cell-rows-semicolon"
        ),
        pytest.param("data.csv", "zre,zim,f\n" + _rows(order="rif"), id="named-aliases"),
        pytest.param("data.csv", ",Freq,Real,Imag\n" + _rows(index=0), id="unnamed-index"),
        pytest.param("data.csv", "row,f,zre,zim\n" + _rows(index=0), id="zero-based-index"),
        pytest.param("data.csv", "row,f,zre,zim\n" + _rows(index=1), id="one-based-index"),
        pytest.param("data.csv", "Unnamed: 0,frequency,zreal,zimag\n" + _rows(index=0), id="pandas-unnamed"),
    ],
)
def test_from_file_reads_csv_layouts(tmp_path, name, content):
    _check_entry(api.load_eis_file(str(_write(tmp_path / name, content))))


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("frequency,real,phase\n1,5,0\n10,4,0\n100,3,0\n", id="unrecognized-header"),
        pytest.param("zre,zim,f\n5,-0.5,1\nnot-numeric,-1,10\n3,-1.5,100\n", id="nonnumeric-selected-column"),
        pytest.param("freq,Zre,Zim\nalso,not,numeric\n", id="nonnumeric-body"),
        pytest.param("freq;Z';Z''\n1;not-numeric;-0.5\n", id="semicolon-nonnumeric"),
        pytest.param("", id="empty"),
        pytest.param("1,5\n10,4\n100,3\n", id="two-columns"),
        pytest.param("0" + _rows()[1:], id="nonpositive-frequency"),
    ],
)
def test_from_file_rejects_invalid_csv(tmp_path, content):
    path = _write(tmp_path / "data.csv", content)

    with pytest.raises(ValueError) as exc_info:
        api.load_eis_file(str(path))

    assert str(path) in str(exc_info.value)


@pytest.mark.parametrize("rows", [_rows(";").replace(".", ","), _rows(";")], ids=["decimal-comma", "decimal-point"])
def test_a_semicolon_header_is_diagnosed_as_a_comma_header(tmp_path, rows):
    comma = _write(tmp_path / "comma.csv", "Frequency (kHz),Z',Z''\n" + _rows())
    semicolon = _write(tmp_path / "semicolon.csv", "Frequency (kHz);Z';Z''\n" + rows)
    with pytest.raises(EISInputError, match="The frequency must be in Hz: 'Frequency \\(kHz\\)'") as expected:
        api.load_eis_file(comma)

    with pytest.raises(EISInputError) as exc_info:
        api.load_eis_file(semicolon)

    assert str(exc_info.value) == str(expected.value).replace(str(comma), str(semicolon))


@pytest.mark.parametrize("bad", ["total,,", "1e-2,,"])
@pytest.mark.parametrize("header", ["freq,Z',Z''\n", "freq,Z',Z''\n\n", "\nfreq,Z',Z''\n", ""])
def test_a_csv_row_that_is_not_numeric_is_named_by_its_line(tmp_path, header, bad):
    path = _write(tmp_path / "data.csv", header + _rows() + bad + "\n")
    line = header.count("\n") + FREQ.size + 1

    with pytest.raises(EISInputError) as exc_info:
        api.load_eis_file(path)

    assert str(exc_info.value) == (
        f"Could not parse '{path}' as numeric data at line {line}: "
        f"invalid numeric row {bad!r}; expected numeric columns freq, Z', Z''."
    )


def test_a_semicolon_row_with_an_empty_cell_is_named_by_its_line(tmp_path):
    rows = _rows(";").replace(".", ",").splitlines(keepends=True)
    path = _write(tmp_path / "data.csv", "Freq;Real;Imag\n" + "".join(rows[:3]) + "5;;-1,0\n" + "".join(rows[3:]))

    with pytest.raises(EISInputError, match="at line 5: invalid numeric row '5;;-1,0';"):
        api.load_eis_file(path)


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("# measured 2026-11-19\nfreq,Z',Z''\n" + _rows(), id="hash"),
        pytest.param("% cell 3\nfreq,Z',Z''\n" + _rows(), id="percent"),
        pytest.param("// cell 3\nfreq,Z',Z''\n" + _rows(), id="slashes"),
        pytest.param("  # indented\n\n# two\nfreq,Z',Z''\n" + _rows(), id="indented-and-blank"),
        pytest.param("# no header\n" + _rows(), id="headerless"),
        pytest.param("freq,Z',Z''\n" + _rows(end=3) + "# pause\n% pause\n" + _rows(start=3), id="between-rows"),
        pytest.param("# cell 3\nFreq;Real;Imag\n" + _rows(";").replace(".", ","), id="semicolon-decimal-comma"),
    ],
)
def test_csv_comment_lines_are_skipped(tmp_path, content):
    _check_entry(api.load_eis_file(_write(tmp_path / "data.csv", content)))


def test_a_csv_row_after_comment_lines_is_named_by_its_line(tmp_path):
    path = _write(tmp_path / "data.csv", "# a\n% b\nfreq,Z',Z''\n" + _rows(end=3) + "# c\ntotal,,\n" + _rows(start=3))

    with pytest.raises(EISInputError, match="at line 8: invalid numeric row 'total,,';"):
        api.load_eis_file(path)


@pytest.mark.parametrize("title", ["EIS run 3", "; cell 3"])
def test_a_csv_title_line_without_a_comment_mark_is_refused(tmp_path, title):
    path = _write(tmp_path / "data.csv", title + "\nfreq,Z',Z''\n" + _rows())

    with pytest.raises(EISInputError) as exc_info:
        api.load_eis_file(path)

    message = str(exc_info.value)
    assert str(path) in message
    assert "row 1 is not a header of column names; start lines that are not data with #" in message


@pytest.mark.parametrize(
    "header",
    [
        "# DRTtools synthetic quickstart fixture; frequency unit Hz; signed_Z_double_prime\n"
        "frequency_hz,Z_prime_ohm,signed_Z_double_prime_ohm\n",
        "frequency_hz,Z_prime_ohm,signed_Z_double_prime_ohm\n",
        "freq,Z',signed_ZDoublePrime\n",
    ],
    ids=["drttools-sample", "no-comment", "signed-zdoubleprime"],
)
def test_the_signed_z_double_prime_column_of_drttools_is_read_as_signed(tmp_path, header):
    entry = api.load_eis_file(_write(tmp_path / "data.csv", header + _rows()))

    _check_entry(entry)
    assert (entry.imaginary, entry.imaginary_source) == ("Zpp", "default")


def test_from_file_reads_committed_example_csv_like_generator(tmp_path):
    from tutorial.generate_artificial_eis_data import generate_data

    generate_data(tmp_path, noise_sigma_ohm=0.05, seed=12129, points_per_decade=10)
    expected = pd.read_csv(tmp_path / "1ZARC.csv")

    entry = api.load_eis_file(EXAMPLE)

    np.testing.assert_allclose(entry.freq, expected["Freq"].to_numpy())
    np.testing.assert_allclose(entry.Z_prime, expected["Real"].to_numpy())
    np.testing.assert_allclose(entry.Z_double_prime, expected["Imag"].to_numpy())
    assert np.count_nonzero(entry.Z_double_prime < 0.0) > entry.Z_double_prime.size // 2


def _named_csv(path, headers, columns, separator):
    rows = "".join(separator.join(f"{value:g}" for value in row) + "\n" for row in zip(*columns))
    return _write(path, separator.join(headers) + "\n" + rows)


@pytest.mark.parametrize("separator", [",", ";"])
@pytest.mark.parametrize(
    ("headers", "columns"),
    [
        (("freq", "frequency", "real", "imag"), (FREQ, FREQ, Z_RE, Z_IM)),
        (("freq", "Z'", "Z'", "imag"), (FREQ, Z_RE, Z_RE, Z_IM)),
        (("freq", "real", " Imag ", " ZIMAG "), (FREQ, Z_RE, Z_IM, Z_IM)),
        (("Unnamed: 0", "real", "frequency", "imag", "freq"), (np.arange(FREQ.size), Z_RE, FREQ, Z_IM, FREQ)),
        (("imag", "frequency", "real", "zimag"), (np.arange(FREQ.size), FREQ, Z_RE, Z_IM)),
    ],
)
def test_named_csv_rejects_duplicate_semantic_columns(tmp_path, separator, headers, columns):
    path = _named_csv(tmp_path / "ambiguous.csv", headers, columns, separator)

    with pytest.raises(ValueError):
        api.load_eis_file(path)


# ---------------------------------------------------------------------------
# api.load_eis_file delimiter handling
# ---------------------------------------------------------------------------


def _noted(header, separator, note, sign=1.0):
    rows = zip(FREQ, Z_RE, sign * Z_IM)
    return header + "".join(
        f"{f:g}{separator}{r:g}{separator}{i:g}{separator}{note.format(k)}\n" for k, (f, r, i) in enumerate(rows)
    )


@pytest.mark.parametrize(
    ("content", "imaginary"),
    [
        (_noted("frequency;real;imag;note\n", ";", "run,{}"), "Zpp"),
        (_noted("frequency,real,imag,note\n", ",", "run{}"), "Zpp"),
        (_noted("frequency;real;imag;note\n", ";", "run,{}", sign=-1.0), "-Zpp"),
        (_noted("frequency;real;imag;note\n", ";", '"run;{}, first"'), "Zpp"),
        (_noted("frequency,real,imag,note\n", ",", '"run,{}; first"'), "Zpp"),
        (_noted("", ",", "999"), "Zpp"),
        (_noted("", ";", "999"), "Zpp"),
    ],
)
def test_load_eis_file_reads_supported_delimiters(tmp_path, content, imaginary):
    _check_entry(api.load_eis_file(_write(tmp_path / "input.csv", content), imaginary=imaginary))


@pytest.mark.parametrize(
    "content",
    [
        _noted("", ",", "run{}"),
        _noted("", ";", "run{}"),
        _rows() + "1e6,0.5,-0.1,extra,more\n",
        _noted("frequency;real;imag;note\n", ";", "run,{}").replace(";4;", ";not-numeric;"),
        "frequency;real;note\n" + _rows(";", order="fr").replace("\n", ";run\n"),
        "frequency;freq;real;imag;note\n" + _rows(";", order="ffri").replace("\n", ";run\n"),
        _noted("frequency;real;imag;note\n", ";", "run,{}").replace("\n10;", "\n1;"),
        "",
    ],
)
def test_load_eis_file_rejects_invalid_csv(tmp_path, content):
    with pytest.raises(EISInputError):
        api.load_eis_file(_write(tmp_path / "input.csv", content))


@pytest.mark.parametrize("separator", [",", ";", "\t"])
@pytest.mark.parametrize("header", ["frequency{0}real{0}imag\n", ""])
def test_rows_that_all_end_in_a_delimiter_load_as_with_the_delimiter_on_the_first_row_too(tmp_path, separator, header):
    # A spreadsheet export that ends every data row in a delimiter but not its first row (N6).
    rows = _rows(separator).replace("\n", f"{separator}\n")
    text = header.format(separator) + rows if header else rows.replace(f"{separator}\n", "\n", 1)
    _check_entry(api.load_eis_file(_write(tmp_path / "input.csv", text)))


@pytest.mark.parametrize("delimiter", ["0", "a", "x", "e", "+", "-", "."])
def test_a_digit_a_letter_a_sign_or_a_decimal_point_is_never_a_delimiter(tmp_path, delimiter):
    # Lines of one token that the sniffer would split at a character of a number or a word (N7).
    rows = [f"{k + 1}{delimiter}{k + 2}{delimiter}{k + 3}" for k in range(1, 10)]
    if delimiter == "0":
        rows = ["10203", "40506", "70809", "20104", "50607"]  # one column of digits, split at the zeros
    with pytest.raises(EISInputError):
        api.load_eis_file(_write(tmp_path / "input.csv", "\n".join(rows) + "\n"))


@pytest.mark.parametrize("separator", [",", ";"])
def test_a_headerless_file_with_a_text_column_is_asked_for_numbers_or_a_header(tmp_path, separator):
    with pytest.raises(EISInputError, match="without a header must contain only numbers.*name the columns"):
        api.load_eis_file(_write(tmp_path / "input.csv", _noted("", separator, "run{}")))


# ---------------------------------------------------------------------------
# TXT parsing and shared file behaviour
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("data.txt", _rows("\t")),
        ("data.txt", _rows("  ")),
        ("data.txt", _rows("\t").replace("\n", " 999\n")),
        ("data.TXT", _rows("\t")),
        ("data.txt", "freq\tZ_prime\tZ_double_prime\n" + _rows("\t")),
        ("data.txt", "\n# export\n \t\n  # data\n1\t5\t-0.5 # first\n\n10 4 -1\n\t# next\n100 3 -1.5 # last\n" + TAIL),
        ("data.txt", "\n# export\nfreq Z_prime Z_double_prime # labels\n1 5 -0.5\n10 4 -1\n100 3 -1.5\n" + TAIL),
        ("data.txt", "% export\n  // cell 3\nfreq Z' Z''\n1 5 -0.5\n% pause\n10 4 -1\n100 3 -1.5\n" + TAIL),
    ],
)
def test_from_file_reads_txt_layouts(tmp_path, name, content):
    _check_entry(api.load_eis_file(_write(tmp_path / name, content)))


@pytest.mark.parametrize(
    ("header", "order"),
    [
        pytest.param("freq imag real\n", "fir", id="named-imag-before-real"),
        pytest.param("real imag frequency\n", "rif", id="named-frequency-last"),
        pytest.param("freq real imag\n", "fri", id="named-positional"),
        pytest.param("f Z' Z''\n", "fri", id="primes-positional"),
        pytest.param("freq Zmod Phase Zre Zim\n", "fmpri", id="named-beyond-third"),
        pytest.param("freq Z' phase Z''\n", "frpi", id="named-around-phase"),
        pytest.param("freq imag real temp\n", "firt", id="named-with-extra-column"),
        pytest.param("temperature real imag frequency\n", "trif", id="named-frequency-after-unnamed"),
        pytest.param("freq/s real imag freq\n", "krif", id="named-frequency-after-unrecognized"),
        pytest.param("real freq imag time\n", "rfit", id="named-time-last"),
        pytest.param("freq Z' Z''\n", "fri", id="primes"),
        pytest.param("freq\tZ'\tZ''\tphase (deg)\ttemperature (C)\n", "fript", id="tab-names-with-spaces"),
        pytest.param(" Freq \t Z' \t Z'' \n", "fri", id="tab-names-padded"),
        pytest.param('"freq" "Zim" "Zre"\n', "fir", id="double-quoted"),
        pytest.param("'freq'\t'real'\t'imag'\n", "fri", id="single-quoted"),
        pytest.param("", "fri", id="headerless"),
    ],
)
def test_from_file_reads_txt_columns_in_the_order_their_header_names(tmp_path, header, order):
    entry = api.load_eis_file(_write(tmp_path / "data.txt", header + _rows(" ", order=order)))

    np.testing.assert_array_equal(entry.freq, FREQ)
    np.testing.assert_array_equal(entry.Z_prime, Z_RE)
    np.testing.assert_array_equal(entry.Z_double_prime, Z_IM)


def test_from_file_reads_a_txt_header_over_an_unnamed_index(tmp_path):
    entry = api.load_eis_file(_write(tmp_path / "data.txt", "\tfreq\tZre\tZim\n" + _rows("\t", index=2)))

    np.testing.assert_array_equal(entry.Z_exp, Z_RE + 1j * Z_IM)
    np.testing.assert_array_equal(entry.freq, FREQ)


@pytest.mark.parametrize(
    ("header", "order", "named"),
    [
        ("real freq temp time", "frit", "frequency as 'freq' (column 2), real impedance as 'real' (column 1)"),
        ("freq temp time real", "frit", "frequency as 'freq' (column 1), real impedance as 'real' (column 4)"),
        ("col1 col2 col3", "fri", None),
        ("Sample A spectrum", "fri", None),
        ("Frequency [Hz]\tReal Z\tImag Z", "fri", "frequency as 'Frequency [Hz]' (column 1)"),
        ("freq\tZ real\tZ imag", "fri", "frequency as 'freq' (column 1)"),
        # A frequency in another unit than Hz, and a minus sign before the real part, name no column.
        ("Freq (kHz)\tZ'\tZ''", "kri", 'real impedance as "Z\'" (column 2), imaginary impedance as "Z\'\'" (column 3)'),
        ("freq\t-Z'\tZ''", "fri", "frequency as 'freq' (column 1), imaginary impedance as \"Z''\" (column 3)"),
    ],
)
def test_from_file_rejects_a_txt_header_that_does_not_name_all_three_columns(tmp_path, header, order, named):
    path = _write(tmp_path / "data.txt", header + "\n" + _rows("\t", order=order))

    with pytest.raises(EISInputError) as exc_info:
        api.load_eis_file(path)

    message = str(exc_info.value)
    assert f"header {header!r} at line 1 of '{path}'" in message
    assert ("it names none of" in message) if named is None else (f"it names {named} but no" in message)
    assert "'freq', 'frequency', 'f'" in message and "'zre'" in message and "'zim'" in message


def test_from_file_rejects_a_txt_header_that_names_a_quantity_twice(tmp_path):
    path = _write(tmp_path / "data.txt", "freq real real temp\n" + _rows(" ").replace("\n", " 25\n"))

    with pytest.raises(EISInputError) as exc_info:
        api.load_eis_file(path)

    message = str(exc_info.value)
    assert f"'{path}'" in message and "header 'freq real real temp' at line 1" in message
    assert "real impedance: 'real' (column 2), 'real' (column 3)" in message


@pytest.mark.parametrize(
    ("header", "rows", "names", "columns"),
    [
        ("Frequency (Hz)  Z' (Ohm)  Z'' (Ohm)", _rows("\t"), 6, 3),
        ("Frequency / Hz Real / Ohm Imaginary / Ohm", _rows("\t"), 9, 3),
        ("EIS spectrum", _rows("\t"), 2, 3),
        ("freq real imag", _rows(" ", order="frit"), 3, 4),
        ("freq\tZ'\tZ''", _rows("\t", order="frip"), 3, 4),
        ("freq Zre Zim", _rows(" ", index=0), 3, 4),
        ("freq Zre Zim", _rows(" ", index=1), 3, 4),
        ('"freq"\t"Zre"\t"Zim"', _rows("\t", index=1), 3, 4),
    ],
    ids=["spaces-6", "slashes-9", "title-2", "extra-column", "tab-extra-column", "index-0", "index-1", "quoted-index"],
)
def test_from_file_rejects_a_txt_header_with_another_number_of_names_than_columns(
    tmp_path, header, rows, names, columns
):
    path = _write(tmp_path / "data.txt", header + "\n" + rows)

    with pytest.raises(EISInputError) as exc_info:
        api.load_eis_file(path)

    message = str(exc_info.value)
    assert f"header {header!r} at line 1 of '{path}'" in message
    assert f"has {names} names for {columns} data columns" in message
    assert "one name per column, in the order of the columns" in message and "delete the header" in message
    assert "for example" not in message and "index" not in message


def _example_layout(case):
    """The bundled example written as tab- or space-separated TXT in one of the column layouts below."""
    table = pd.read_csv(EXAMPLE)
    f, re_, im = (table[name].to_numpy() for name in ("Freq", "Real", "Imag"))
    index = np.arange(1, f.size + 1)
    columns = {
        "f": f,
        "r": re_,
        "i": im,
        "-i": -im,
        "m": np.hypot(re_, im),
        "p": np.degrees(np.arctan2(im, re_)),
        "t": 2.5 * index,
        "n": index,
        "n0": index - 1,  # the index of a DataFrame written by pandas
    }
    header, order, rows = {
        "AG-1a": ("Freq (Hz)\tZ'\tZ''", "f r i p", slice(None)),
        "AG-1b": ("Freq (Hz)\tZ' (Ohm)\tZ'' (Ohm)", "f r i m p t", slice(None)),
        "AG-1c": ("\tFreq (Hz)\tZ'\tZ''", "n f r i", slice(None)),
        "AG-2a": ("freq\tZmod\tPhase\tZ'(Ohm)\tZ''(Ohm)", "f m p r i", slice(None)),
        "AG-2b": ("freq\tZ'\tPhase\t-Z''", "f r p -i", slice(None)),
        "AG-2c": ("Time/s\tZre\tZim\tFreq/Hz", "t r i f", slice(None)),
        "AG-3": ("freq\tZ'\tZ''", "n r i p", slice(None)),
        "AG-4a": ("\tfreq\tZre\tZim", "n0 f r i", slice(2, None)),
        "AG-4b": ('"freq" "Zre" "Zim"', "n f r i", slice(None)),
        "AG-4c": ('"freq" "Zim" "Zre"', "f i r", slice(None)),
    }[case]
    separator = " " if header.startswith('"') else "\t"
    if case == "AG-3":
        columns["f"] = index.astype(float)  # 1 to N Hz: frequencies that look like a row index
    lines = [separator.join(repr(float(columns[name][k])) for name in order.split()) for k in range(f.size)[rows]]
    expected = (columns["f"][rows], re_[rows], im[rows])
    return header + "\n" + "\n".join(lines) + "\n", expected


@pytest.mark.parametrize(
    ("case", "read"),
    [
        ("AG-1a", False),
        ("AG-1b", False),
        ("AG-1c", True),  # 'Freq (Hz)' names the frequency column with its unit
        ("AG-2a", True),
        ("AG-2b", True),  # the minus sign of "-Z''" says that the column stores -Z''
        ("AG-2c", True),
        ("AG-3", False),
        ("AG-4a", True),
        ("AG-4b", False),
        ("AG-4c", True),
    ],
)
def test_from_file_reads_a_txt_header_by_name_or_rejects_it(tmp_path, case, read):
    content, expected = _example_layout(case)
    path = _write(tmp_path / "data.txt", content)

    if read:
        entry = api.load_eis_file(path)
        for loaded, values in zip((entry.freq, entry.Z_prime, entry.Z_double_prime), expected):
            np.testing.assert_array_equal(loaded, values)
    else:
        with pytest.raises(EISInputError) as exc_info:
            api.load_eis_file(path)
        assert f"at line 1 of '{path}'" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Column names with units and the sign of the imaginary column
# ---------------------------------------------------------------------------

MEASURED_40 = np.loadtxt(ROOT / "tutorial" / "data" / "measured" / "data_1.csv", delimiter=",")[:40]
# Headers and how their third column is written: "signed" Z'' or "negative", -Z''.
COLUMN_HEADERS = [
    (("freq", "Z'", "Z''"), "signed"),
    (("f", "Zre", "Zim"), "signed"),
    (("freq", "real", "imag"), "signed"),
    (("freq_Hz", "Z'", "-Z''"), "negative"),
    (("freq", "Z'", "-Z''"), "negative"),
    (("freq_Hz", "Z_real", "-Z''"), "negative"),
    (("freq", "Z_real", "-Z_imag"), "negative"),
    (("freq", "Zre", "-Zim"), "negative"),
    (("freq", "real", "-imag"), "negative"),
    (("freq", "Zreal", "-Im(Z)"), "negative"),
    (("freq", "Re(Z)", "Im(Z)"), "signed"),
    (("freq", "Z_prime", "negative_Z_double_prime"), "negative"),
    (("Frequency (Hz)", "Z' (Ohm)", "Z'' (Ohm)"), "signed"),
    (("Frequency (Hz)", "Z' (Ohm)", "-Z'' (Ohm)"), "negative"),
    (("freq / Hz", "Z' / Ohm", "-Z'' / Ohm"), "negative"),
    # More spellings of the same kind.
    (("FREQ_HZ", "Z_Re [Ohm]", "Z_Im [Ohm]"), "signed"),
    (("frequency_hz", "Re Z", "Im Z"), "signed"),
    (("freq", "Z'_ohms", "minus_Z_imag"), "negative"),
    (("freq", "Zre", "- Zim"), "negative"),
    (("freq", "Zre", "−Z''"), "negative"),
    (("freq", "Z′", "-Z″ (Ω)"), "negative"),
    (("freq", "Z_real", "Negative Z_imag"), "negative"),
]
NEGATIVE_HEADERS = [headers for headers, sign in COLUMN_HEADERS if sign == "negative"]


def _measured_csv(path, headers, sign="signed", separator=", "):
    f, z_re, z_im = MEASURED_40.T
    stored = -z_im if sign == "negative" else z_im
    rows = "".join(separator.join(repr(float(value)) for value in row) + "\n" for row in zip(f, z_re, stored))
    return _write(path, separator.join(headers) + "\n" + rows)


@pytest.mark.parametrize(("headers", "sign"), COLUMN_HEADERS, ids=[", ".join(h) for h, _ in COLUMN_HEADERS])
def test_a_header_with_units_and_a_sign_reads_signed_z_double_prime(tmp_path, headers, sign):
    entry = api.load_eis_file(_measured_csv(tmp_path / "data.csv", headers, sign))

    for loaded, reference in zip((entry.freq, entry.Z_prime, entry.Z_double_prime), MEASURED_40.T):
        np.testing.assert_array_equal(loaded, reference)
    expected = ("-Zpp", "header") if sign == "negative" else ("Zpp", "default")
    assert (entry.imaginary, entry.imaginary_source) == expected


@pytest.mark.parametrize("headers", NEGATIVE_HEADERS, ids=[", ".join(h) for h in NEGATIVE_HEADERS])
def test_a_header_that_marks_minus_z_double_prime_contradicts_an_explicit_signed_convention(tmp_path, headers):
    path = _measured_csv(tmp_path / "data.csv", headers, "negative")

    with pytest.raises(EISInputError) as exc_info:
        api.load_eis_file(path, imaginary="Zpp")

    message = str(exc_info.value)
    assert repr(headers[2]) in message and str(path) in message
    assert "imaginary='-Zpp'" in message and "imaginary='Zpp'" in message
    # The explicit -Zpp agrees with the header.
    entry = api.load_eis_file(path, imaginary="-Zpp")
    np.testing.assert_array_equal(entry.Z_double_prime, MEASURED_40[:, 2])
    assert (entry.imaginary, entry.imaginary_source) == ("-Zpp", "argument")


@pytest.mark.parametrize("headers", [("freq", "Z'", "Z''"), ("Frequency (Hz)", "Z' (Ohm)", "Z'' (Ohm)")])
def test_an_explicit_minus_z_double_prime_still_applies_to_a_plain_header(tmp_path, headers):
    path = _measured_csv(tmp_path / "data.csv", headers, "negative")

    entry = api.load_eis_file(path, imaginary="-Zpp")
    np.testing.assert_array_equal(entry.Z_double_prime, MEASURED_40[:, 2])
    assert (entry.imaginary, entry.imaginary_source) == ("-Zpp", "argument")
    with pytest.warns(UserWarning, match="Most imaginary impedance values are positive"):
        explicit = api.load_eis_file(path, imaginary="Zpp")
    np.testing.assert_array_equal(explicit.Z_double_prime, -MEASURED_40[:, 2])
    assert (explicit.imaginary, explicit.imaginary_source) == ("Zpp", "argument")


@pytest.mark.parametrize(
    ("headers", "missing"),
    [
        (("freq", "-Z'", "Z''"), "no real impedance"),
        (("freq", "minus_Z_real", "Z''"), "no real impedance"),
        (("-freq", "Z'", "Z''"), "no frequency"),
        (("freq", "Z'", "-Z'"), "no imaginary impedance"),  # a sign marks the imaginary column only
    ],
)
def test_a_minus_sign_on_the_frequency_or_the_real_column_is_refused(tmp_path, headers, missing):
    with pytest.raises(EISInputError, match=f"Could not identify required impedance columns.*{missing}"):
        api.load_eis_file(_measured_csv(tmp_path / "data.csv", headers))


@pytest.mark.parametrize(
    "headers",
    [("omega", "Z'", "-Z''"), ("angular_frequency (rad/s)", "Z'", "Z''"), ("freq (rad/s)", "Z'", "Z''")],
)
def test_an_angular_frequency_is_refused_with_the_unit_it_needs(tmp_path, headers):
    with pytest.raises(EISInputError) as exc_info:
        api.load_eis_file(_measured_csv(tmp_path / "data.csv", headers))

    message = str(exc_info.value)
    assert "no frequency" in message and "The frequency must be in Hz" in message
    assert f"{headers[0]!r} (column 1)" in message and "angular frequency (rad/s)" in message


@pytest.mark.parametrize("unit", ["kHz", "mHz", "1/s", "rad/s"])
def test_a_frequency_in_another_unit_than_hz_is_refused_with_the_hint(tmp_path, unit):
    headers = (f"Frequency ({unit})", "Z'", "Z''")
    with pytest.raises(EISInputError) as exc_info:
        api.load_eis_file(_measured_csv(tmp_path / "data.csv", headers))

    message = str(exc_info.value)
    assert f"The frequency must be in Hz: {headers[0]!r} (column 1) gives it in another unit" in message


@pytest.mark.parametrize(
    "headers",
    [
        ("Frequency (Hz)", "Z' (Ohm)", "Z'' (mOhm)"),
        ("freq / Hz", "Z' / kOhm", "Z'' / Ohm"),
        ("freq [Hz]", "Z' [V]", "Z'' [Hz]"),
        ("freq", "Z' (MOhm)", "Z'' (mOhm)"),
        ("freq / Hz", "Zreal [Ohm cm^2]", "Zimag [Ohm]"),
        # A prefixed suffix is read as a unit: z_im_mohm is an imaginary column in mOhm.
        ("freq_Hz", "z_re_ohm", "z_im_mohm"),
        ("freq_Hz", "z_re_kOhm", "z_im_MOhm"),
    ],
)
def test_impedance_columns_in_different_or_no_impedance_units_are_refused(tmp_path, headers):
    with pytest.raises(EISInputError) as exc_info:
        api.load_eis_file(_measured_csv(tmp_path / "data.csv", headers))

    message = str(exc_info.value)
    assert f"{headers[1]!r} (column 2)" in message and f"{headers[2]!r} (column 3)" in message
    assert "Removing the units from the header converts nothing" in message and "remove the units" not in message


@pytest.mark.parametrize(
    ("headers", "advice"),
    [
        (("freq", "Zreal (mOhm)", "Zimag (Ohm)"), "divide the mOhm column by 1000 and label it Ohm"),
        (("freq", "Z' (Ohm cm²)", "Z'' (mOhm cm²)"), "divide the mOhm cm² column by 1000 and label it Ohm cm²"),
        (("freq / Hz", "Z' / kOhm", "Z'' / Ohm"), "multiply the kOhm column by 1000 and label it Ohm"),
        (("freq", "Z' (µOhm)", "Z'' (mOhm)"), "divide the µOhm column by 1000 and label it mOhm"),
        (("freq_Hz", "z_re_kOhm", "z_im_MOhm"), "divide the kOhm column by 1000 and label it MOhm"),
        (("freq", "Z' (mOhm)", "Z'' (MOhm)"), "divide the mOhm column by 1e9 and label it MOhm"),
        (("freq", "Z' (Ohm cm2)", "Z'' (Ohm m2)"), "divide the Ohm cm2 column by 10000 and label it Ohm m2"),
        (("freq", "Z' (kOhm mm²)", "Z'' (mOhm cm²)"), "divide the mOhm cm² column by 10000 and label it kOhm mm²"),
        (("freq", "Z' (MOhm mm²)", "Z'' (Ohm m²)"), "the two units are equal, so label the MOhm mm² column Ohm m²"),
        (
            ("freq / Hz", "Zreal [Ohm cm^2]", "Zimag [mOhm]"),
            "convert the mOhm column to Ohm cm^2 with the area of the electrode",
        ),
        (("freq [Hz]", "Z' [V]", "Z'' [Ohm]"), "Label both columns with the one unit of impedance their values are in"),
    ],
)
def test_the_mixed_unit_message_converts_with_the_units_of_the_file(tmp_path, headers, advice):
    """The message builds its example from the two units of the header: removing the units only would read Z' of
    'Zreal (mOhm)', 'Zimag (Ohm)' 1000 times too large."""
    with pytest.raises(EISInputError) as exc_info:
        api.load_eis_file(_measured_csv(tmp_path / "data.csv", headers))

    message = str(exc_info.value)
    assert advice in message


@pytest.mark.parametrize(
    ("headers", "factor", "unit", "source"),
    [
        (("Frequency (Hz)", "Z' (mOhm)", "Z'' (mOhm)"), 1e-3, "Ω", "mΩ"),
        (("Frequency (Hz)", "Z' (Ω)", "Z'' (Ω)"), 1.0, "Ω", "Ω"),
        (("freq", "Z' (Ω)", "Z'' (ohms)"), 1.0, "Ω", "Ω"),  # the ohm sign and the Greek capital omega
        (("freq", "Z' (kOhm)", "-Z'' (k Ω)"), 1e3, "Ω", "kΩ"),
        (("freq", "Z' (Ohm cm²)", "Z'' (ohm cm2)"), 1.0, "Ω cm²", "Ω cm²"),
        (("freq", "Z' (mOhm cm²)", "Z'' (mOhm cm2)"), 1e-3, "Ω cm²", "mΩ cm²"),
        (("Frequency (Hz)", "Z' (Ohm)", "Z''"), 1.0, "Ω", "Ω"),
        (("freq", "Re(Z) (Ohm)", "-Im(Z)"), 1.0, "Ω", "Ω"),  # "(Z)" is part of a name, not a unit
        (("Frequency (Hertz)", "Z'", "Z''"), 1.0, "Ω", ""),
        (("freq_hertz", "Z'", "Z''"), 1.0, "Ω", ""),
        (("freq_Hz", "z_re_ohm", "z_im_ohm"), 1.0, "Ω", "Ω"),
        (("freq_Hz", "z_re_mOhm", "z_im_mohm"), 1e-3, "Ω", "mΩ"),
        (("freq_Hz", "z_re_kohm", "z_im_KOhms"), 1e3, "Ω", "kΩ"),
        (("freq_Hz", "z_re_MOhm", "z_im_MOhm"), 1e6, "Ω", "MΩ"),
        (("freq_Hz", "z_re_uOhm", "z_im_µOhm"), 1e-6, "Ω", "µΩ"),
    ],
)
def test_impedance_columns_in_one_unit_load_in_ohm(tmp_path, headers, factor, unit, source):
    """A prefixed unit is converted to Ohm (an area-specific one keeps its area), and the source unit is recorded."""
    sign = "negative" if headers[2].startswith("-") else "signed"
    entry = api.load_eis_file(_measured_csv(tmp_path / "data.csv", headers, sign))

    assert (entry.impedance_unit, entry.impedance_unit_source) == (unit, source)
    np.testing.assert_array_equal(entry.freq, MEASURED_40[:, 0])
    for loaded, reference in zip((entry.Z_prime, entry.Z_double_prime), MEASURED_40[:, 1:].T):
        np.testing.assert_array_equal(loaded, factor * reference)


@pytest.mark.parametrize(
    ("headers", "factor", "unit", "source", "said"),
    [
        (
            ("freq", "Zreal (mOhm)", "Zimag"),
            1e-3,
            "Ω",
            "mΩ",
            "on the real column only: 'Zreal (mOhm)' (column 2) is in 'mOhm' and 'Zimag' (column 3) has no unit. "
            "pyDRTtools takes mΩ for both columns and converts both to Ω.",
        ),
        (
            ("freq", "Z'", "Z'' / kOhm"),
            1e3,
            "Ω",
            "kΩ",
            "on the imaginary column only: \"Z'' / kOhm\" (column 3) is in 'kOhm' and \"Z'\" (column 2) has no unit. "
            "pyDRTtools takes kΩ for both columns and converts both to Ω.",
        ),
        (("freq", "Z' (Ohm cm²)", "Z''"), 1.0, "Ω cm²", "Ω cm²", "takes Ω cm² for both columns and labels both Ω cm²."),
        (("freq", "Z'", "Z'' (mOhm cm2)"), 1e-3, "Ω cm²", "mΩ cm²", "takes mΩ cm² for both columns and converts both"),
    ],
)
def test_a_unit_on_one_column_that_converts_both_warns(tmp_path, headers, factor, unit, source, said):
    """A unit on one column only is taken for both, as documented, and the conversion of the unlabelled column
    is announced with a warning."""
    path = _measured_csv(tmp_path / "data.csv", headers)
    with pytest.warns(UserWarning, match="unit of impedance on the") as shown:
        entry = api.load_eis_file(path)

    [message] = [str(record.message) for record in shown]
    assert message.startswith(f"The CSV header in '{path}' at row 1 gives a unit of impedance ") and said in message
    assert message.endswith("Write the unit on both columns, or on neither (both are then read in Ohm as written), "
                            "to read the file without this warning.")  # fmt: skip
    assert (entry.impedance_unit, entry.impedance_unit_source) == (unit, source)
    for loaded, reference in zip((entry.Z_prime, entry.Z_double_prime), MEASURED_40[:, 1:].T):
        np.testing.assert_array_equal(loaded, factor * reference)
    assert entry.Z_prime[0] == factor * 0.109963283 and entry.Z_double_prime[0] == factor * 0.003569859


def test_a_one_sided_unit_in_a_txt_header_warns_like_a_csv_one(tmp_path):
    z_im = MEASURED_40[:, 2]
    rows = "".join("\t".join(repr(float(value)) for value in row) + "\n" for row in MEASURED_40)
    path = _write(tmp_path / "data.txt", "freq\tZreal [kOhm]\tZimag\n" + rows)
    with pytest.warns(UserWarning, match=r"The header .* of '.*data\.txt' gives a unit of impedance on the real"):
        entry = api.load_eis_file(path)

    np.testing.assert_array_equal(entry.Z_double_prime, 1e3 * z_im)


@pytest.mark.parametrize(
    "headers",
    [
        ("freq", "Z' (Ohm)", "Z''"),
        ("freq", "Z'", "Z'' (Ω)"),
        ("freq_Hz", "z_re_ohms", "z_im"),
        ("freq", "Z' (mOhm)", "Z'' (mOhm)"),
        ("freq", "Z' (Ohm cm²)", "Z'' (Ohm cm2)"),
        ("freq", "Z'", "Z''"),
    ],
)
def test_a_plain_ohm_on_one_column_or_one_unit_on_both_is_read_without_a_warning(tmp_path, headers):
    """A plain Ohm on one column converts nothing, and a unit on both columns says what both are in: the error
    filter of the tests (pyproject.toml) proves that neither warns."""
    entry = api.load_eis_file(_measured_csv(tmp_path / "data.csv", headers))

    assert entry.impedance_unit in ("Ω", "Ω cm²")


def test_an_ohm_sign_in_the_unit_is_not_taken_for_an_angular_frequency(tmp_path):
    headers = ("Frequenz (Hz)", "Z' (Ω)", "Z'' (Ω)")
    with pytest.raises(EISInputError, match="but no frequency") as exc_info:
        api.load_eis_file(_measured_csv(tmp_path / "data.csv", headers))

    assert "gives it in another unit" not in str(exc_info.value)


def test_two_columns_named_as_the_imaginary_part_are_refused_whatever_their_sign(tmp_path):
    path = _write(tmp_path / "data.csv", "freq,Z',Z'',-Z''\n" + _rows().replace("\n", ",0.5\n"))

    with pytest.raises(EISInputError, match="duplicate semantic columns for imaginary impedance"):
        api.load_eis_file(path)


HEADER_APOSTROPHES = """freq_Hz, Z', -Z''
1000,5.0025323881296515,0.15911463888302921
533.66992312063121,5.0088860493525056,0.29796229904463023
284.80358684358021,5.0311311551907094,0.55708383846920473
151.99110829529332,5.1084595580914947,1.0357760883383731
81.113083078968728,5.3707251323694489,1.8893951942153733
43.287612810830595,6.1908256874098528,3.2388564426821054
23.101297000831604,8.2186999682785604,4.6719343100036417
12.328467394420665,11.24985607931781,4.8412663406377794
6.5793322465756825,13.540492621491962,3.5305682258187532
3.5111917342151346,14.535880691646687,2.1037552973544162
1.873817422860385,14.863278883864858,1.1612572917980619
1,14.960676824071726,0.62584778270571695
"""


def test_the_minus_z_double_prime_header_of_a_reported_file_is_read_as_its_sign_says(tmp_path, recwarn):
    path = _write(tmp_path / "header_apostrophes.csv", HEADER_APOSTROPHES)
    values = np.loadtxt(HEADER_APOSTROPHES.splitlines()[1:], delimiter=",")

    entry = api.load_eis_file(path)

    np.testing.assert_array_equal(entry.freq, values[:, 0])
    np.testing.assert_array_equal(entry.Z_prime, values[:, 1])
    np.testing.assert_array_equal(entry.Z_double_prime, -values[:, 2])
    assert np.all(entry.Z_double_prime < 0.0) and len(recwarn) == 0  # a capacitive arc: no sign warning
    assert (entry.imaginary, entry.imaginary_source) == ("-Zpp", "header")


@pytest.mark.parametrize(
    ("header", "sign"),
    [
        ("Frequency (Hz)\tZ' (Ohm)\t-Z'' (Ohm)", "negative"),  # at tabs a name may hold spaces
        ("freq / Hz\tZ' / Ohm\tnegative Z''", "negative"),
        ("freq_Hz Z'[Ohm] -Z''[Ohm]", "negative"),  # at spaces it may not: units and signs are written without
        ("Freq(Hz) Re(Z) -Im(Z)", "negative"),
        ("f/Hz Z_real/Ohm minus_Z_imag/Ohm", "negative"),
        ("freq_Hz Z'_Ohm Z''_ohms", "signed"),
    ],
)
def test_a_txt_header_carries_units_and_the_sign_within_its_format(tmp_path, header, sign):
    separator = "\t" if "\t" in header else " "
    path = _measured_csv(tmp_path / "data.txt", header.split(separator), sign, separator)

    entry = api.load_eis_file(path)

    np.testing.assert_array_equal(entry.Z_double_prime, MEASURED_40[:, 2])
    assert entry.imaginary == ("-Zpp" if sign == "negative" else "Zpp")


ENCODED_HEADERS = {
    "plain": ["freq", "Z'", "Z''", "I", "T"],
    "symbols": ["freq", "Z'", "Z''", "I/µA", "T/°C"],
    "ohm": ["freq", "Z'", "Z''", "R/Ω", "T/°C"],
}
ENCODINGS = {
    "utf-8": lambda text: text.encode("utf-8"),
    "utf-8 BOM": lambda text: text.encode("utf-8-sig"),
    "cp1252": lambda text: text.encode("cp1252"),
    "utf-16 LE BOM": lambda text: b"\xff\xfe" + text.encode("utf-16-le"),
    "utf-16 BE BOM": lambda text: b"\xfe\xff" + text.encode("utf-16-be"),
}


def _encoded_spectrum(separator, header, newline="\n"):
    rows = _rows(separator).replace("\n", f"{separator}0.001{separator}25\n")
    text = (separator.join(ENCODED_HEADERS[header]) + "\n" if header else "") + rows
    return text.replace("\n", newline)


@pytest.mark.parametrize(("suffix", "separator"), [(".txt", "\t"), (".csv", ",")])
@pytest.mark.parametrize(
    ("encoding", "header", "newline"),
    [
        ("utf-8", "plain", "\n"),
        ("utf-8", "ohm", "\n"),
        ("utf-8 BOM", "plain", "\n"),
        ("utf-8 BOM", None, "\n"),
        ("cp1252", "symbols", "\n"),
        ("cp1252", "symbols", "\r\n"),
        ("utf-16 LE BOM", "plain", "\r\n"),
        ("utf-16 LE BOM", None, "\n"),
        ("utf-16 BE BOM", "symbols", "\n"),
    ],
)
def test_from_file_reads_text_encodings(tmp_path, suffix, separator, encoding, header, newline):
    path = tmp_path / f"data{suffix}"
    path.write_bytes(ENCODINGS[encoding](_encoded_spectrum(separator, header, newline)))

    _check_entry(api.load_eis_file(path))


def test_from_file_reads_text_whatever_the_locale(tmp_path):
    """Only bites on Windows: on macOS and Linux the locale is UTF-8 with and without UTF-8 mode."""
    path = tmp_path / "cp1252.txt"
    path.write_bytes(_encoded_spectrum("\t", "symbols").encode("cp1252"))
    script = (
        "import sys; from pyDRTtools.api import load_eis_file; e = load_eis_file(sys.argv[1]); "
        "print(repr((e.freq.tolist(), e.Z_prime.tolist(), e.Z_double_prime.tolist())))"
    )
    outputs = [run_python(script, str(path), flags=("-X", mode), check=True).stdout for mode in ("utf8", "utf8=0")]

    assert outputs[0] == outputs[1]
    assert outputs[0].strip() == repr((FREQ.tolist(), Z_RE.tolist(), Z_IM.tolist()))


@pytest.mark.parametrize("prefix", ["", "freq real imag\n"])
def test_from_file_reads_txt_without_final_newline(tmp_path, prefix):
    entry = api.load_eis_file(_write(tmp_path / "unterminated.txt", prefix + _rows(" ").rstrip("\n")))

    np.testing.assert_array_equal(entry.Z_exp, Z_RE + 1j * Z_IM)


@pytest.mark.parametrize(
    "content",
    [
        *(
            prefix + bad + "\n10 4 -1\n100 3 -1.5\n"
            for prefix, bad in (("", "BAD 5 -0.5"), ("# export\n\n", "1.0 BAD -0.5"), ("freq real imag\n", "1.0 5 BAD"))
        ),
        "1 5 -0.5\n\n# second point\n10 BAD -1\n100 3 -1.5\n",
        "\n# export\n\nfreq real imag\n1 5 -0.5\n10 BAD -1\n",
        *(bad + "\n10 4 -1\n100 3 -1.5\n" for bad in ("1,0 BAD -0,5", "(1.0) BAD (-0.5)", '"1.0" BAD "-0.5"')),
        "freq real imag\n# units\nHz Ohm Ohm\n1 5 -0.5\n10 4 -1\n",
        "1 5\n10 4 -1\n100 3 -1.5\n",
        "1 5 -0.5\n10 4\n100 3 -1.5\n",
        "1 5 -0.5 999\n10 4 -1\n100 3 -1.5\n",
        "1 5\n10 4\n100 3\n",
        "",
        "\n# comment\n",
        "freq real imag\n\n# no measurements\n",
        *(
            "freq real imag\n" + rows + TAIL
            for rows in (
                "nan 5 -0.5\n10 4 -1\n",
                "1 inf -0.5\n10 4 -1\n",
                "1 5 -inf\n10 4 -1\n",
                "0 5 -0.5\n10 4 -1\n",
                "1 5 -0.5\n1 4 -1\n",
            )
        ),
    ],
)
def test_from_file_rejects_invalid_txt(tmp_path, content):
    path = _write(tmp_path / "invalid.txt", content)

    with pytest.raises(ValueError) as exc_info:
        api.load_eis_file(path)

    assert str(path) in str(exc_info.value)


def test_from_file_quotes_an_invalid_txt_row_as_written(tmp_path):
    path = _write(tmp_path / "invalid.txt", "freq real imag\nFile: C:\\data\\run 1.dta\n1 5 -0.5\n")

    with pytest.raises(EISInputError) as exc_info:
        api.load_eis_file(path)

    # not the repr of the row, which doubles its backslashes
    assert r"at line 2: invalid numeric row 'File: C:\data\run 1.dta';" in str(exc_info.value)


@pytest.mark.parametrize("suffix", [".csv", ".txt"])
@pytest.mark.parametrize(
    "content",
    [b"PK\x03\x04\x14\x00\x06\x00\x08\x00\x00\x00!\x00", b"freq,Z',Z''\n1,2,\x81\x8d\n"],
    ids=["xlsx", "not cp1252"],
)
def test_from_file_names_a_file_that_is_not_text(tmp_path, suffix, content):
    path = tmp_path / f"binary{suffix}"
    path.write_bytes(content)

    with pytest.raises(EISInputError) as exc_info:
        api.load_eis_file(path)

    assert str(exc_info.value).startswith(f"Could not read '{path}' as text: ")


def test_from_file_rejects_unsupported_extension(tmp_path):
    with pytest.raises(ValueError):
        api.load_eis_file(_write(tmp_path / "data.xlsx", "not a spreadsheet"))


@pytest.mark.parametrize(("suffix", "separator"), [("csv", ","), ("txt", "\t")])
def test_from_file_imaginary_sign_conventions(tmp_path, suffix, separator):
    path = _write(tmp_path / f"data.{suffix}", _rows(separator, sign=-1.0))

    _check_entry(api.load_eis_file(str(path), imaginary="-Zpp"))
    with pytest.warns(UserWarning):
        entry = api.load_eis_file(str(path))
    np.testing.assert_allclose(entry.Z_double_prime, -Z_IM)


# ---------------------------------------------------------------------------
# The imaginary convention at the public API
# ---------------------------------------------------------------------------

RUNNERS = {
    "simple": lambda data, **kw: api.run_simple(data, rbf_type="PWL", cv_type="custom", **kw),
    "bayesian": lambda data, **kw: api.run_bayesian(
        data, rbf_type="PWL", cv_type="custom", NMC_sample=8, burn_in=2, n_chains=1, seed=1, **kw
    ),
    "bht": lambda data, **kw: api.run_bht_consistency(data, rbf_type="PWL", **kw),
}


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("batch", [False, True])
def test_imaginary_is_rejected_for_eis_object_inputs_before_any_work(tmp_path, runner, batch):
    entry = api.EIS_object(FREQ, Z_RE, Z_IM)
    path = _write(tmp_path / "data.csv", _rows())
    phases = []

    with pytest.raises(OptionError):
        if batch:
            api.run_batch([path, entry], method=runner, imaginary="-Zpp", progress_callback=phases.append)
        else:
            RUNNERS[runner](entry, imaginary="Zpp", progress_callback=phases.append)

    assert phases == []


@pytest.mark.parametrize("runner", RUNNERS)
def test_path_inputs_honour_imaginary_and_match_an_explicit_entry(tmp_path, runner, recwarn):
    path = _write(tmp_path / "data.csv", _rows(sign=-1.0))

    # On the legacy grid the collocation times are 1/f of the file.
    from_path = RUNNERS[runner](path, imaginary="-Zpp", **LEGACY_GRID)
    from_entry = RUNNERS[runner](api.load_eis_file(path, imaginary="-Zpp"), **LEGACY_GRID)

    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]  # no sign-convention warning
    np.testing.assert_array_equal(from_path.simple.tau if runner == "bayesian" else from_path.tau, 1.0 / FREQ)
    np.testing.assert_array_equal(from_path.b_im if runner != "bayesian" else from_path.simple.b_im, Z_IM)
    if runner == "simple":
        np.testing.assert_array_equal(from_path.gamma, from_entry.gamma)


def test_load_eis_file_wraps_failures_as_eis_input_error(tmp_path):
    txt = _write(tmp_path / "data.txt", _rows("\t"))

    assert isinstance(api.load_eis_file(txt), api.EIS_object)
    with pytest.raises(EISInputError):
        api.load_eis_file(tmp_path / "missing.csv")
    # A bad argument is an OptionError wherever it is passed: to a loader, an EIS_object or a run.
    for call in (
        lambda: api.load_eis_file(txt, imaginary="negative"),
        lambda: api.load_eis_file(tmp_path / "missing.csv", imaginary="negative"),
        lambda: api.EIS_object(FREQ, Z_RE, Z_IM, imaginary="negative"),
        lambda: api.EIS_object.from_file(txt, imaginary="negative"),
        lambda: api.run_simple(txt, imaginary="negative"),
    ):
        with pytest.raises(OptionError, match="imaginary must be None, 'Zpp' or '-Zpp'; got 'negative'"):
            call()


def test_a_leading_tilde_is_the_home_folder_of_inputs_and_exports(tmp_path, monkeypatch):
    # "~/data.csv" is the home folder, not a folder named "~" below the working directory.
    for variable in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(variable, str(tmp_path))
    _write(tmp_path / "data.csv", _rows())
    fixed = dict(rbf_type="PWL", cv_type="custom")
    np.testing.assert_array_equal(api.load_eis_file("~/data.csv").freq, FREQ)
    # The six points peak at 1/(2 pi f_max), in the run and in the batch item.
    band_limit = r"^The DRT peaks at the fast limit of the measured band, 1/\(2 pi f_max\) = 1\.59e-06 s"
    with expected_warnings(band_limit):
        result = api.run_simple("~/data.csv", **fixed)
    export_drt(result, "~/drt.csv")
    with expected_warnings(band_limit):
        batch = api.run_batch(["~/data.csv"], **fixed)
    api.export_batch(batch, "~/batch")
    for written in ("drt.csv", "drt.csv.metadata.json", "batch/batch_summary.csv", "batch/data/drt.csv"):
        assert (tmp_path / written).is_file(), written


@pytest.mark.parametrize("filename", [None, 123, b"input.csv"])
def test_load_eis_file_rejects_invalid_path_types_as_eis_input_error(filename):
    with pytest.raises(EISInputError):
        api.load_eis_file(filename)
