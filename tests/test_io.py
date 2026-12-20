"""Tests for the row order of imported files, the names of the exported tables and the refusal of reimported ones."""

import json
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
from conftest import EPS, EXAMPLE, ROOT, example_subset, expected_warnings, read_table

from pyDRTtools import api, cli, io
from pyDRTtools.exceptions import EISInputError, ExportError

RIDGE = {"cv_type": "custom", "reg_param": 1e-3}


def _example_rows():
    full = api.load_eis_file(EXAMPLE)
    rows = np.column_stack([full.freq, full.Z_prime, full.Z_double_prime])[::3]
    return rows[np.argsort(-rows[:, 0])]


def _write_rows(path, rows):
    separator = "," if path.suffix == ".csv" else " "
    path.write_text("".join(separator.join(map(repr, map(float, row))) + "\n" for row in rows), encoding="utf-8")
    return path


def _scrambled(rows):
    order = np.random.default_rng(0).permutation(len(rows))
    assert not (np.all(np.diff(order) > 0) or np.all(np.diff(order) < 0))
    return rows[order]


@pytest.mark.parametrize("suffix", [".csv", ".txt"])
def test_scrambled_file_is_sorted_in_memory_and_fits_like_the_sorted_spectrum(tmp_path, suffix):
    rows = _example_rows()
    path = _write_rows(tmp_path / f"scrambled{suffix}", _scrambled(rows))
    before = path.read_bytes()
    entry = api.load_eis_file(path)
    assert path.read_bytes() == before
    assert sorted(item.name for item in tmp_path.iterdir()) == [path.name]
    # pandas reads a CSV number to within one unit in the last place, so the sorted file is the exact reference.
    np.testing.assert_allclose(np.column_stack([entry.freq, entry.Z_prime, entry.Z_double_prime]), rows, rtol=1e-13)
    reference = api.load_eis_file(_write_rows(tmp_path / f"sorted{suffix}", rows))
    for name in ("freq", "Z_prime", "Z_double_prime"):
        np.testing.assert_array_equal(getattr(entry, name), getattr(reference, name), err_msg=name)
    fit, expected = (api.run_simple(spectrum, **RIDGE) for spectrum in (entry, reference))
    assert path.read_bytes() == before
    for name in ("out_tau", "gamma", "z_real_fit", "z_imag_fit"):
        np.testing.assert_array_equal(getattr(fit, name), getattr(expected, name), err_msg=name)
    assert fit.resistance == expected.resistance and fit.lambda_value == expected.lambda_value


@pytest.mark.parametrize("suffix", [".csv", ".txt"])
@pytest.mark.parametrize("ascending", [False, True])
def test_monotonic_file_keeps_its_row_order(tmp_path, suffix, ascending):
    rows = _example_rows()[::-1] if ascending else _example_rows()
    entry = api.EIS_object.from_file(_write_rows(tmp_path / f"monotonic{suffix}", rows))
    np.testing.assert_allclose(entry.freq, rows[:, 0], rtol=1e-13)
    np.testing.assert_allclose(entry.Z_double_prime, rows[:, 2], rtol=1e-13)


@pytest.mark.parametrize("suffix", [".csv", ".txt"])
@pytest.mark.parametrize("scramble", [False, True])
def test_duplicate_frequencies_in_a_file_are_rejected(tmp_path, suffix, scramble):
    rows = _example_rows()
    rows = np.vstack([rows, rows[2]])  # a second sweep that repeats one frequency
    path = _write_rows(tmp_path / f"duplicate{suffix}", _scrambled(rows) if scramble else rows)
    before = path.read_bytes()
    with pytest.raises(EISInputError, match="Frequencies must be unique"):
        api.load_eis_file(path)
    assert path.read_bytes() == before


def test_eis_object_arrays_are_not_sorted():
    rows = _scrambled(_example_rows())
    with pytest.raises(EISInputError, match="strictly monotonic"):
        api.EIS_object(*rows.T)


@pytest.fixture(scope="module")
def results():
    rows = _example_rows()[::-1]  # ascending frequency: tau = 1/f descends along the rows
    spectrum = api.EIS_object(*rows.T)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "simple": api.run_simple(spectrum, **RIDGE),
            "bayesian": api.run_bayesian(spectrum, NMC_sample=60, burn_in=10, n_chains=2, seed=1, **RIDGE),
            "bht": api.run_bht_consistency(spectrum),
            "peak": api.run_peak_analysis(spectrum, N_peaks=2, peak_method="combine", **RIDGE),
        }


@pytest.mark.parametrize("method", ["simple", "bayesian", "bht", "peak"])
def test_out_tau_is_strictly_ascending(results, method):
    result = results[method]
    grids = [result.out_tau] if method in ("simple", "bayesian", "bht") else []
    grids += [result.simple.out_tau] if method in ("bayesian", "peak") else []
    for out_tau in grids:
        assert out_tau.size > 1 and np.all(np.diff(out_tau) > 0.0)


@pytest.mark.parametrize("suffix", [".csv", ".txt"])
def test_peak_export_names_its_companion_after_the_stem(results, tmp_path, suffix):
    result = results["peak"]
    written = io.export_drt(result, tmp_path / f"fit{suffix}")
    names = [f"fit{suffix}", f"fit_peaks{suffix}", f"fit{suffix}.metadata.json"]
    assert written == [str(tmp_path / name) for name in names]
    assert sorted(item.name for item in tmp_path.iterdir()) == sorted(names)
    # The table of the fitted peaks, an empty line, then the curves.
    rows = read_table(tmp_path / f"fit_peaks{suffix}")
    peaks = len(result.column_headings)
    assert rows[0] == list(result.peak_table())
    header, *values = rows[peaks + 1 :]
    assert header == ["tau_s", *result.column_headings]
    # The table holds out_tau and the curves themselves, with no second interpolation.
    np.testing.assert_array_equal(
        np.asarray(values, dtype=float), np.column_stack([result.simple.out_tau, *result.component_curves])
    )


@pytest.mark.parametrize("method", ["simple", "bayesian"])
def test_drt_export_writes_out_tau_and_gamma_as_they_are(results, method, tmp_path):
    result = results[method]
    io.export_drt(result, tmp_path / "drt.csv")
    rows = read_table(tmp_path / "drt.csv")
    start = next(index for index, row in enumerate(rows) if "tau" in row)
    table = dict(zip(rows[start], np.asarray(rows[start + 1 :], dtype=float).T))
    np.testing.assert_array_equal(table["tau"], result.out_tau)
    np.testing.assert_array_equal(table["gamma" if method == "simple" else "MAP"], result.ridge.gamma)
    assert not (tmp_path / "drt_peaks.csv").exists()


def test_an_export_whose_rollback_fails_names_the_backup_it_kept(results, tmp_path, monkeypatch):
    # The sidecar cannot replace its file, and the table cannot get its backup back.
    path, sidecar = tmp_path / "drt.csv", tmp_path / "drt.csv.metadata.json"
    path.write_bytes(b"previous table\n")
    sidecar.write_bytes(b"previous metadata\n")
    real_replace = os.replace

    def replace(source, destination):
        if os.path.basename(destination) == sidecar.name or source.endswith(io.BACKUP_SUFFIX):
            raise PermissionError(13, "Access is denied", source, 5, destination)
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(ExportError) as caught:
        io.export_drt(results["simple"], path)

    [backup] = [child for child in tmp_path.iterdir() if child.name.endswith(io.BACKUP_SUFFIX)]
    assert backup.read_bytes() == b"previous table\n" and sidecar.read_bytes() == b"previous metadata\n"
    message = str(caught.value)
    assert message.startswith(f"Could not write JSON output {sidecar}: Access is denied.")
    assert message.endswith(f" The previous {path} is kept as {backup}; rename it back.")


_SIX_ROWS = [(1000.0, 10.0, -1.0), (100.0, 12.0, -1.5), (10.0, 14.0, -2.0), (1.0, 16.0, -2.5), (0.1, 18.0, -3.0)]


@pytest.mark.parametrize("header", ["freq,Z',Z''\n", ""], ids=["header", "headerless"])
def test_an_explicit_nan_row_of_a_csv_is_refused_with_its_line(tmp_path, header):
    """A written ``nan,nan,nan`` row is refused with its line; only the empty rows that Excel leaves are skipped."""
    rows = [",".join(f"{value:g}" for value in row) for row in _SIX_ROWS]
    rows.insert(2, "nan,nan,nan")
    path = tmp_path / "nan_row.csv"
    path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    line = 3 + bool(header)
    with pytest.raises(EISInputError, match=f"at line {line}: invalid numeric row 'nan,nan,nan'"):
        api.load_eis_file(path)


def test_rows_of_empty_cells_in_a_csv_are_still_skipped(tmp_path):
    rows = [",".join(f"{value:g}" for value in row) for row in _SIX_ROWS]
    path = tmp_path / "excel.csv"
    path.write_text(
        "freq,Z',Z''\n" + "\n".join(rows[:2]) + "\n,,\n" + "\n".join(rows[2:]) + "\n;;\n,,\n", encoding="utf-8"
    )
    np.testing.assert_array_equal(api.load_eis_file(path).freq, [row[0] for row in _SIX_ROWS])


def _zarc_rows(scale):
    freq = np.logspace(5.0, -2.0, 51)
    Z = (10.0 + 50.0 / (1 + (1j * 2 * np.pi * freq * 0.1) ** 0.8)) / scale
    return freq, Z


def test_a_prefixed_impedance_unit_is_converted_to_ohm(tmp_path):
    """kOhm values are converted to Ohm and labelled so: R_inf = 0.010 kOhm is 10 Ohm in the results and the plots."""
    from matplotlib.figure import Figure

    from pyDRTtools import plotting

    freq, Z = _zarc_rows(1e3)
    path = tmp_path / "kohm.csv"
    rows = "\n".join(f"{float(f)!r},{float(z.real)!r},{float(z.imag)!r}" for f, z in zip(freq, Z))
    path.write_text("freq (Hz),Z' (kOhm),Z'' (kOhm)\n" + rows + "\n", encoding="utf-8")
    entry = api.load_eis_file(path)
    assert (entry.impedance_unit, entry.impedance_unit_source) == ("Ω", "kΩ")
    np.testing.assert_allclose(entry.Z_prime, 1e3 * Z.real, rtol=1e-15)
    result = api.run_simple(entry, cv_type="custom", reg_param=1e-3)
    assert result.resistance == pytest.approx(10.0, rel=1e-3) and result.impedance_unit == "Ω"
    ax = Figure().subplots()
    plotting.plot_nyquist(ax, result)
    assert ax.get_xlabel().endswith("/ Ω")


def test_an_area_specific_unit_keeps_its_area_in_values_labels_and_metadata(tmp_path):
    from matplotlib.figure import Figure

    from pyDRTtools import plotting

    freq, Z = _zarc_rows(1e-3)  # written in mOhm cm2
    path = tmp_path / "asr.txt"
    rows = "\n".join(f"{float(f)!r}\t{float(z.real)!r}\t{float(z.imag)!r}" for f, z in zip(freq, Z))
    path.write_text("freq (Hz)\tZ' [mOhm cm2]\tZ'' [mOhm cm2]\n" + rows + "\n", encoding="utf-8")
    entry = api.load_eis_file(path)
    assert (entry.impedance_unit, entry.impedance_unit_source) == ("Ω cm²", "mΩ cm²")
    np.testing.assert_allclose(entry.Z_prime, 1e-3 * Z.real, rtol=1e-15)
    for result in (
        api.run_simple(entry, cv_type="custom", reg_param=1e-3),
        api.run_peak_analysis(entry, cv_type="custom", reg_param=1e-3, N_peaks=1),
    ):
        assert result.impedance_unit == "Ω cm²" and result.ridge.impedance_unit == "Ω cm²"
        assert io.export_metadata(result)["impedance_unit"] == "Ω cm²"
        ax = Figure().subplots()
        plotting.plot_drt(ax, result)
        assert ax.get_ylabel().endswith("/ Ω cm²")
        ax = Figure().subplots()
        plotting.plot_bode(ax, result, "magnitude")
        assert ax.get_ylabel().endswith("/ Ω cm²")
    # A spectrum built from arrays, and a copy of a loaded one, keep their unit.
    assert api.EIS_object(entry.freq, entry.Z_prime, entry.Z_double_prime).impedance_unit == "Ω"
    assert entry.copy_input().impedance_unit == "Ω cm²"


def test_an_unprefixed_ohm_header_changes_nothing(tmp_path):
    freq, Z = _zarc_rows(1.0)
    path = tmp_path / "ohm.csv"
    rows = "\n".join(f"{float(f)!r},{float(z.real)!r},{float(z.imag)!r}" for f, z in zip(freq, Z))
    path.write_text("freq (Hz),Z' (Ohm),Z'' (Ohm)\n" + rows + "\n", encoding="utf-8")
    entry = api.load_eis_file(path)
    assert (entry.impedance_unit, entry.impedance_unit_source) == ("Ω", "Ω")
    np.testing.assert_array_equal(entry.Z_prime, Z.real)


# Two single-RC files: A in Ohm/Ohm, B with Z' in mOhm and Z'' in Ohm.
UNIT_FIXTURE_A = Path(__file__).parent / "fixtures" / "A_RC_Ohm_Ohm.csv"
UNIT_FIXTURE_B = Path(__file__).parent / "fixtures" / "B_RC_mOhm_Ohm.csv"


def test_the_unit_fixture_files_load_or_are_refused_for_their_units(tmp_path):
    """A loads as written; B, whose two columns are in different units, is refused and both columns are named.

    MATLAB DRTtools refuses B too (DRTtools:ImpedanceUnitMismatch).
    """
    entry = api.load_eis_file(UNIT_FIXTURE_A)
    i = int(np.argmin(np.abs(entry.freq - 1.591549)))
    assert entry.Z_exp[i] == pytest.approx(15.0 - 10.0j, abs=1e-9)
    assert (entry.impedance_unit, entry.impedance_unit_source) == ("Ω", "Ω")
    with pytest.raises(
        EISInputError, match=r"'Zreal \(mOhm\)' \(column 2\) in 'mOhm' and 'Zimag \(Ohm\)' \(column 3\)"
    ) as refused:
        api.load_eis_file(UNIT_FIXTURE_B)
    # Removing the units from the header would only read Z' 1000 times too large (15000 - 10i Ohm): the message
    # says how to convert.
    message = str(refused.value)
    assert "remove the units" not in message
    assert "Removing the units from the header converts nothing" in message
    assert message.endswith("divide the mOhm column by 1000 and label it Ohm.")

    # A written in mOhm/mOhm reads back in Ohm and gives A's DRT; A's arrays x1000, not converted, give it x1000.
    rows = np.loadtxt(UNIT_FIXTURE_A, delimiter=",", skiprows=1)
    path = tmp_path / "A_mOhm_mOhm.csv"
    path.write_text(
        "freq / Hz,Zreal (mOhm),Zimag (mOhm)\n"
        + "".join(f"{float(f)!r},{float(1e3 * zr)!r},{float(1e3 * zi)!r}\n" for f, zr, zi in rows),
        encoding="utf-8",
    )
    milli = api.load_eis_file(path)
    assert (milli.impedance_unit, milli.impedance_unit_source) == ("Ω", "mΩ")
    options = {"rbf_type": "Gaussian", "coeff": 0.5, "der_used": "1st order", "induct_used": 0, **RIDGE}
    reference = api.run_simple(entry, **options)
    assert reference.resistance == pytest.approx(4.952, abs=1e-3)  # MATLAB DRTtools: 4.952, max gamma 24.09
    assert reference.gamma.max() == pytest.approx(24.09, abs=1e-2)
    np.testing.assert_allclose(api.run_simple(milli, **options).gamma, reference.gamma, rtol=0, atol=1e-9)
    scaled = api.run_simple(api.EIS_object(entry.freq, 1e3 * entry.Z_prime, 1e3 * entry.Z_double_prime), **options)
    np.testing.assert_allclose(scaled.gamma, 1e3 * reference.gamma, rtol=0, atol=1e-9 * 1e3 * reference.gamma.max())


# The message of an EIS fit export: the names that make a spectrum of its fitted columns.
_RENAMES = re.compile(r"rename mu_Z_re to '(?P<real>[^']+)' and mu_Z_im to '(?P<imag>[^']+)'")


def _area_specific_file(tmp_path):
    """A ZARC written in mOhm cm2: its results are in Ohm cm2."""
    freq, Z = _zarc_rows(1e-3)
    path = tmp_path / "asr.csv"
    rows = "".join(f"{float(f)!r},{float(z.real)!r},{float(z.imag)!r}\n" for f, z in zip(freq, Z))
    path.write_text("freq (Hz),Z' (mOhm cm2),Z'' (mOhm cm2)\n" + rows, encoding="utf-8")
    return path


def _spectrum_as_the_message_says(path, message, tmp_path):
    """The EIS fit export ``path`` with the rows above its header deleted and the columns renamed as ``message``
    says."""
    renames = _RENAMES.search(message)
    lines = path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    start = next(index for index, line in enumerate(lines) if line.startswith("freq"))
    header = lines[start].replace("mu_Z_re", renames["real"]).replace("mu_Z_im", renames["imag"])
    rebuilt = tmp_path / f"rebuilt{path.suffix}"
    rebuilt.write_text(header + "".join(lines[start + 1 :]), encoding="utf-8")
    return rebuilt


@pytest.mark.parametrize("suffix", [".csv", ".txt"])
@pytest.mark.parametrize("unit", ["Ω", "Ω cm²"])
def test_an_eis_fit_export_is_refused_with_how_to_make_a_spectrum_of_it(results, tmp_path, suffix, unit):
    """An EIS fit export is refused with a message that says what the file is and how to make a spectrum of it.
    Reimport is unsupported: the fitted spectrum is the model of a run, and the table does not carry its unit."""
    result = results["simple"] if unit == "Ω" else api.run_simple(_area_specific_file(tmp_path), **RIDGE)
    assert result.impedance_unit == unit
    path = tmp_path / f"fit{suffix}"
    io.export_eis(result, path)
    with pytest.raises(EISInputError) as refused:
        api.load_eis_file(path)
    message = str(refused.value)
    assert message.startswith(f"'{path}' is an EIS fit export of pyDRTtools, not a measured impedance spectrum")
    assert "Import the measured spectrum that the run was made from." in message
    label = {"Ω": "Ohm", "Ω cm²": "Ohm cm^2"}[unit]
    assert f"are in {unit}, as fit{suffix}.metadata.json records" in message
    assert _RENAMES.search(message).groupdict() == {"real": f"Zreal ({label})", "imag": f"Zimag ({label})"}
    # The file that the message describes is the fitted spectrum, in the unit of the run. A float that the export
    # writes as repr reads back exactly with NumPy (TXT) and to one unit in the last place with pandas (CSV).
    entry = api.load_eis_file(_spectrum_as_the_message_says(path, message, tmp_path))
    assert (entry.impedance_unit, entry.impedance_unit_source, entry.imaginary) == (unit, unit, "Zpp")
    np.testing.assert_array_equal(entry.freq, result.frequency)
    np.testing.assert_allclose(entry.Z_prime, result.z_real_fit, rtol=EPS, atol=0)
    np.testing.assert_allclose(entry.Z_double_prime, result.z_imag_fit, rtol=EPS, atol=0)


@pytest.mark.parametrize("suffix", [".csv", ".txt"])
@pytest.mark.parametrize("metadata_rows", [True, False])
def test_an_eis_fit_export_without_its_metadata_says_where_its_unit_is(results, tmp_path, suffix, metadata_rows):
    """Without its sidecar the unit of the run is unknown; without its metadata rows the header still names it."""
    path = tmp_path / f"fit{suffix}"
    io.export_eis(results["simple"], path)
    Path(f"{path}.metadata.json").unlink()
    if not metadata_rows:
        lines = path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
        path.write_text("".join(lines[3:]), encoding="utf-8")  # the three lambda rows
        assert path.read_text(encoding="utf-8").startswith("freq")
    with pytest.raises(EISInputError, match="is an EIS fit export of pyDRTtools") as refused:
        api.load_eis_file(path)
    message = str(refused.value)
    assert "are in the unit of the run (Ohm, unless the measured spectrum was area-specific" in message
    assert _RENAMES.search(message).groupdict() == {"real": "Zreal (Ohm)", "imag": "Zimag (Ohm)"}


@pytest.mark.parametrize("method", ["simple", "bayesian", "bht", "peak"])
@pytest.mark.parametrize("suffix", [".csv", ".txt"])
def test_every_export_of_every_method_is_refused_as_what_it_is(results, tmp_path, method, suffix):
    result = results[method]
    expected = {f"drt{suffix}": "a DRT export", f"fit{suffix}": "an EIS fit export"}
    if method == "peak":
        expected[f"drt_peaks{suffix}"] = "the peak companion of a DRT export"
    io.export_drt(result, tmp_path / f"drt{suffix}")
    io.export_eis(result, tmp_path / f"fit{suffix}")
    for name, kind in expected.items():
        with pytest.raises(EISInputError) as refused:
            api.load_eis_file(tmp_path / name)
        message = str(refused.value)
        assert message.startswith(f"'{tmp_path / name}' is {kind} of pyDRTtools, not a measured impedance spectrum")
        assert ("rename mu_Z_re" in message) == (kind == "an EIS fit export")


def test_the_tables_of_a_batch_item_are_refused_as_what_they_are(tmp_path):
    api.export_batch(api.run_batch([_area_specific_file(tmp_path)], **RIDGE), tmp_path / "out")
    folder = tmp_path / "out" / "asr"
    with pytest.raises(EISInputError, match=r"is a DRT export of pyDRTtools.*Import the spectrum that the run"):
        api.load_eis_file(folder / "drt.csv")
    # The item tables have no sidecar of their own: their unit is in the metadata.json of the folder.
    assert not Path(f"{folder / 'eis_fit.csv'}.metadata.json").exists()
    with pytest.raises(EISInputError, match="is an EIS fit export of pyDRTtools") as refused:
        api.load_eis_file(folder / "eis_fit.csv")
    assert "are in Ω cm², as metadata.json records" in str(refused.value)
    assert _RENAMES.search(str(refused.value)).groupdict() == {"real": "Zreal (Ohm cm^2)", "imag": "Zimag (Ohm cm^2)"}


def test_a_stray_metadata_json_does_not_set_the_unit_of_a_standalone_fit_export(results, tmp_path):
    """A metadata.json beside a standalone export is no batch item's: an unrelated one in Ω cm² beside a fit in Ω
    whose sidecar was deleted does not make the refusal advise 'Zreal (Ohm cm^2)'."""
    assert results["simple"].impedance_unit == "Ω"
    path = tmp_path / "fit.csv"
    io.export_eis(results["simple"], path)
    Path(f"{path}.metadata.json").unlink()
    (tmp_path / "metadata.json").write_text('{"impedance_unit": "Ω cm²"}', encoding="utf-8")
    with pytest.raises(EISInputError, match="is an EIS fit export of pyDRTtools") as refused:
        api.load_eis_file(path)
    message = str(refused.value)
    assert "as metadata.json records" not in message
    assert _RENAMES.search(message).groupdict() == {"real": "Zreal (Ohm)", "imag": "Zimag (Ohm)"}
    assert "are in the unit of the run (Ohm, unless the measured spectrum was area-specific" in message


# A fit export of MATLAB DRTtools of area-specific data: _ohm names, the unit in a comment.
_MATLAB_FIT_ROWS = [
    (1000.0, 1.125, -0.0625, 0.01),
    (316.0, 1.25, -0.125, 0.01),
    (100.0, 1.5, -0.375, 0.01),
    (31.6, 1.75, -0.375, 0.01),
    (10.0, 2.0, -0.25, 0.01),
]
_MATLAB_RENAMES = re.compile(
    r"rename observation_frequency_hz to '(?P<freq>[^']+)', "
    r"mu_Z_re_ohm to '(?P<real>[^']+)' and mu_Z_im_ohm to '(?P<imag>[^']+)'"
)


def _matlab_fit_export(path, comments="# impedance_unit: Ohm cm^2\n# impedance_unit_source: mOhm cm^2\n"):
    separator = ", " if path.suffix == ".csv" else "\t"
    header = separator.join(["observation_frequency_hz", "mu_Z_re_ohm", "mu_Z_im_ohm", "sigma_Z_re_ohm"])
    rows = "".join(separator.join(map(repr, row)) + "\n" for row in _MATLAB_FIT_ROWS)
    path.write_text("# DRTtools EIS fit\n" + comments + header + "\n" + rows, encoding="utf-8")
    return path


# The comment as MATLAB DRTtools writes it, and in ASCII; each with the unit it records.
_MATLAB_UNIT_COMMENTS = [
    ("# impedance_unit: Ω cm²\n# impedance_unit_source: mΩ cm²\n", "Ω cm²"),
    ("# impedance_unit: Ohm cm^2\n# impedance_unit_source: mOhm cm^2\n", "Ohm cm^2"),
]


@pytest.mark.parametrize(("comments", "recorded"), _MATLAB_UNIT_COMMENTS, ids=["symbol", "ascii"])
@pytest.mark.parametrize("suffix", [".csv", ".txt"])
def test_a_matlab_2_1_3_fit_export_is_refused_with_the_unit_of_its_comment(tmp_path, suffix, comments, recorded):
    """Its header lies below # comment lines; the refusal names the file as such an export, not as a file without
    a header, and takes the unit from the comment, not from the _ohm names."""
    path = _matlab_fit_export(tmp_path / f"matlab_fit{suffix}", comments=comments)
    with pytest.raises(EISInputError) as refused:
        api.load_eis_file(path)
    message = str(refused.value)
    assert message.startswith(f"'{path}' is an EIS fit export of MATLAB DRTtools, not a measured impedance")
    assert "is not a header" not in message and "Could not identify" not in message
    assert f"are in {recorded}, as its # impedance_unit: comment records" in message
    assert "writes _ohm in these names even for area-specific data (Ohm cm^2)" in message
    assert "take the unit from its # impedance_unit: comment" in message
    renames = _MATLAB_RENAMES.search(message).groupdict()
    assert renames == {"freq": "freq (Hz)", "real": "Zreal (Ohm cm^2)", "imag": "Zimag (Ohm cm^2)"}
    # The file that the message describes reads as the fitted spectrum, in Ω cm².
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    header = lines[3]
    for old, new in zip(["observation_frequency_hz", "mu_Z_re_ohm", "mu_Z_im_ohm"], renames.values()):
        header = header.replace(old, new)
    rebuilt = tmp_path / f"rebuilt{suffix}"
    rebuilt.write_text(header + "".join(lines[4:]), encoding="utf-8")
    entry = api.load_eis_file(rebuilt)
    assert entry.impedance_unit == "Ω cm²"
    np.testing.assert_array_equal(
        np.column_stack([entry.freq, entry.Z_prime, entry.Z_double_prime]), [row[:3] for row in _MATLAB_FIT_ROWS]
    )


def test_a_matlab_2_1_3_fit_export_without_its_unit_comment_points_to_it(tmp_path):
    path = _matlab_fit_export(tmp_path / "matlab_fit.csv", comments="")
    message = io.export_refusal(path)
    assert "are in the unit that its # impedance_unit: comment records" in message
    assert _MATLAB_RENAMES.search(message).groupdict() == {
        "freq": "freq (Hz)",
        "real": "Zreal (<unit>)",
        "imag": "Zimag (<unit>)",
    }


def test_a_file_that_is_no_export_keeps_its_own_error(tmp_path):
    path = tmp_path / "title.csv"
    path.write_text("L,R\n1,2\n", encoding="utf-8")  # names of a DRT export, but not its metadata rows
    with pytest.raises(EISInputError, match="Could not identify required impedance columns"):
        api.load_eis_file(path)
    assert io.export_refusal(tmp_path / "missing.csv") is None


# ---------------------------------------------------------------------------
# what a saved result says about its run: lambda selection, series terms, unit
# ---------------------------------------------------------------------------

# The fallback of mGCV on LIB_data.txt on the default grid: interior there, on the lower end on the grid 1/f.
LIB_FALLBACK = (
    r"^mGCV selected lambda=\S+ on the collocation grid of the run and lambda=1e-08, the lower end of the search "
    r"interval \[1e-08, 100\], on the grid tau = 1/f; blocked-kf-1se was used instead\.$"
)


@pytest.fixture(scope="module")
def fallen_back(tmp_path_factory):
    """LIB_data.txt written in Ohm cm^2 and fitted at the API defaults (mGCV, L fitted): mGCV falls back to
    blocked-kf-1se, and four of the six peaks at the selected lambda are unstable over lambda/10 to 10 lambda."""
    rows = np.loadtxt(ROOT / "tutorial" / "data" / "measured" / "LIB_data.txt")
    path = tmp_path_factory.mktemp("asr") / "LIB_data_asr.csv"
    text = "".join(",".join(map(repr, map(float, row))) + "\n" for row in rows)
    path.write_text("freq (Hz),Zreal (Ohm cm^2),Zimag (Ohm cm^2)\n" + text, encoding="utf-8")
    with expected_warnings(LIB_FALLBACK):
        return api.run_simple(path)


def _sidecar(result, path):
    io.export_drt(result, path)
    return json.loads(Path(f"{path}.metadata.json").read_text(encoding="utf-8"))


def test_the_sidecar_of_a_run_that_fell_back_records_its_selectors_series_terms_and_unstable_peaks(
    fallen_back, tmp_path
):
    # The "Interpretation" acceptance check of the 2.5.1 audit: the saved result names the selector that ran, the
    # series terms and the unstable peaks. Every field is read by key, so a field that goes missing fails here.
    result, selection = fallen_back, fallen_back.lambda_selection
    metadata = _sidecar(result, tmp_path / "drt.csv")
    recorded = metadata["diagnostics"]["lambda_selection"]
    assert (recorded["requested_method"], recorded["effective_method"]) == ("mGCV", "blocked-kf-1se")
    assert (recorded["fallback"], recorded["fallback_trigger"]) == ("used", "legacy_lower_end")
    assert recorded["fallback_reason"] == selection.fallback_reason
    assert re.match(LIB_FALLBACK, recorded["fallback_reason"])
    assert recorded["requested_lambda"] == selection.requested_lambda < metadata["lambda"] == result.lambda_value
    assert metadata["resistance"] == result.resistance > 0.0
    assert metadata["inductance"] == result.inductance > 0.0
    assert metadata["run_options"]["induct_used"] == 1 and metadata["diagnostics"]["inductance_mode"] == "fitted"
    assert metadata["impedance_unit"] == "Ω cm²"
    unstable = metadata["diagnostics"]["lambda_sensitivity"]["unstable_peaks"]
    assert unstable == list(result.lambda_sensitivity["unstable_peaks"]) and len(unstable) == 4


def test_the_summary_says_that_the_fallback_ran_and_names_both_selectors(fallen_back, tmp_path):
    # Every number of the summary is the one of the sidecar.
    metadata = _sidecar(fallen_back, tmp_path / "drt.csv")
    recorded = metadata["diagnostics"]["lambda_selection"]
    sensitivity = metadata["diagnostics"]["lambda_sensitivity"]
    summary = fallen_back.lambda_summary()
    assert summary.startswith(
        f"lambda = {metadata['lambda']:.6g} ({recorded['effective_method']}, by fallback from the requested "
        f"{recorded['requested_method']}, which selected {recorded['requested_lambda']:.6g}). "
        f"{recorded['fallback_reason']} Peak sensitivity: 7, 6 and 4 DRT peaks at lambda/10 = "
        f"{sensitivity['lambda'][0]:.3g}, lambda = {metadata['lambda']:.3g} and 10 lambda = "
        f"{sensitivity['lambda'][2]:.3g}; 4 of the 6 at lambda move by more than 0.1 decades or vanish"
    )
    for low, tau, high in sensitivity["peak_neighbours"]:
        matches = ", ".join("absent" if match is None else f"{match:.3g} s" for match in (low, high))
        assert (f"{tau:.3g} s ({matches})" in summary) is (tau in sensitivity["unstable_peaks"])


def test_the_summary_of_a_run_that_kept_its_selector_names_it_alone(tmp_path, capsys):
    # mGCV keeps its interior lambda on the example: one selector, no fallback; the batch prints the same summary.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = api.run_simple(EXAMPLE)
        assert cli.main(["batch", str(EXAMPLE), "--output-dir", str(tmp_path / "out")]) == cli.EXIT_OK
    metadata = _sidecar(result, tmp_path / "drt.csv")
    recorded = metadata["diagnostics"]["lambda_selection"]
    assert recorded["requested_method"] == recorded["effective_method"] == "mGCV" and recorded["fallback"] == ""
    summary = result.lambda_summary()
    assert summary.startswith(f"lambda = {metadata['lambda']:.6g} (mGCV). Peak sensitivity: ")
    assert "blocked-kf-1se" not in summary and "fallback" not in summary
    assert f": {summary}\n" in capsys.readouterr().out


def test_a_summary_without_a_lambda_sensitivity_or_peaks_says_so():
    from pyDRTtools.grid_diagnostics import lambda_sensitivity_summary

    assert lambda_sensitivity_summary(None) == "Peak sensitivity: not computed, as the run notes say."
    empty = {"lambda": (1e-4, 1e-3, 1e-2), "peaks": ((), (), ()), "peak_neighbours": (), "unstable_peaks": ()}
    assert lambda_sensitivity_summary(empty) == (
        "Peak sensitivity: 0, 0 and 0 DRT peaks at lambda/10 = 0.0001, lambda = 0.001 and 10 lambda = 0.01."
    )


@pytest.mark.parametrize("suffix", [".csv", ".txt"])
def test_the_drt_table_states_the_unit_how_l_was_treated_r_inf_and_the_selectors(fallen_back, tmp_path, suffix):
    # The third cell of the L and R rows, empty before, says how L was treated and the unit of the table; the
    # first column, the header and the numbers are unchanged, and the table is still refused as an import.
    path = tmp_path / f"drt{suffix}"
    metadata = _sidecar(fallen_back, path)
    rows = read_table(path)
    assert rows[0] == ["L", repr(metadata["inductance"]), "fitted", ""]
    assert rows[1] == ["R", repr(metadata["resistance"]), "Ω cm²", ""]
    assert [row[:2] for row in rows[5:8]] == [
        ["lambda_selection_requested_method", "mGCV"],
        ["lambda_selection_effective_method", "blocked-kf-1se"],
        ["lambda_selected", repr(metadata["lambda"])],
    ]
    assert rows[8] == ["L", "R", "tau", "gamma"]
    np.testing.assert_array_equal(np.asarray(rows[9:], dtype=float)[:, 3], fallen_back.gamma)
    with pytest.raises(EISInputError, match="is a DRT export of pyDRTtools"):
        api.load_eis_file(path)


@pytest.mark.parametrize(("induct_used", "mode"), [(0, "excluded"), (2, "discarded")])
def test_the_drt_table_of_every_ridge_method_states_how_l_was_treated_and_the_unit(induct_used, mode, tmp_path):
    ridge = dict(RIDGE, induct_used=induct_used)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = {
            "simple": api.run_simple(example_subset(), **ridge),
            "bayesian": api.run_bayesian(example_subset(), NMC_sample=20, burn_in=5, n_chains=1, seed=1, **ridge),
            "peak": api.run_peak_analysis(example_subset(), N_peaks=2, peak_method="combine", **ridge),
        }
    for name, result in results.items():
        io.export_drt(result, tmp_path / f"{name}.csv")
        rows = read_table(tmp_path / f"{name}.csv")
        assert rows[0][:3] == ["L", "0.0", mode] and rows[1][:3] == ["R", repr(result.ridge.resistance), "Ω"], name


def test_a_text_file_that_the_csv_module_cannot_split_is_refused_as_input_and_does_not_stop_a_batch(tmp_path):
    """A ``.txt`` that opens a quote and never closes it: the readers refuse it, and the check whether it is an export
    of pyDRTtools then met a field longer than the limit of the ``csv`` module. The ``_csv.Error`` escaped
    ``load_eis_file``, which documents ``EISInputError``, and stopped ``run_batch`` at that file."""
    rows = "".join(f"{10.0 ** (5 - 0.25 * k)}\t{1.0 + 0.01 * k}\t{-0.5 + 0.01 * k}\n" for k in range(24))
    broken = tmp_path / "quote.txt"
    broken.write_text('"Sample A\n' + rows * 600, encoding="utf-8", newline="")
    assert broken.stat().st_size > 131072  # the default field limit of the csv module
    with pytest.raises(EISInputError):
        api.load_eis_file(broken)
    with pytest.raises(EISInputError):
        api.EIS_object.from_file(broken)
    batch = api.run_batch([broken, EXAMPLE], cv_type="custom", reg_param=1e-3)
    assert [item.status for item in batch.items] == ["failed", "succeeded"]
    assert batch.items[0].exception_type == "EISInputError" and str(broken) in batch.items[0].error
