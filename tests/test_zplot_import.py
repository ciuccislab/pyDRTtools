"""ZPlot .z files: read by the names of their column header, plain .z files as TXT, and the layouts that are refused."""

import re
import warnings

import numpy as np
import pytest
from conftest import ZPLOT_COLUMNS, expected_warnings, read_table, write_zplot, zarc_impedance

from pyDRTtools import api, cli
from pyDRTtools.exceptions import EISInputError

FREQ = np.logspace(5.0, -1.0, 37)
IMPEDANCE = zarc_impedance(FREQ, elements=((100.0, 1e-3, 0.9),), R_inf=10.0)
ENTRY_ATTRIBUTES = ("imaginary", "imaginary_source", "impedance_unit", "impedance_unit_source")


def _csv(path, freq, Z_prime, Z_double_prime):
    """The same values as a CSV file with a header."""
    rows = "".join(",".join(repr(float(value)) for value in row) + "\n" for row in zip(freq, Z_prime, Z_double_prime))
    path.write_text("freq,Z',Z''\n" + rows, encoding="utf-8")
    return path


def _assert_same_entry(entry, reference):
    for name in ("freq", "Z_prime", "Z_double_prime", "Z_exp", "tau", "tau_fine"):
        np.testing.assert_array_equal(getattr(entry, name), getattr(reference, name), err_msg=name)
    for name in ENTRY_ATTRIBUTES:
        assert getattr(entry, name) == getattr(reference, name), name


def _no_warnings(load, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return load(*args, **kwargs)


LAYOUTS = {
    "tab-separated, with the comment block": {},
    "comma-separated, with the comment block": {"separator": ","},
    "comma-and-space-separated, with the comment block": {"separator": ", "},
    "CRLF line endings": {"newline": "\r\n"},
    "CR line endings": {"newline": "\r"},
    "comment block without a column header": {"column_header": False},
    "ZPlotW: quoted title lines, column header above the rows": {"layout": "zplotw", "separator": ", "},
}


@pytest.mark.parametrize("suffix", [".z", ".Z"])
@pytest.mark.parametrize("layout", LAYOUTS, ids=list(LAYOUTS))
def test_a_zplot_file_loads_its_frequency_and_impedance_and_equals_the_same_spectrum_saved_as_csv(
    tmp_path, layout, suffix
):
    freq, Z_prime, Z_double_prime = write_zplot(tmp_path / f"cell{suffix}", FREQ, IMPEDANCE, **LAYOUTS[layout])
    entry = _no_warnings(api.load_eis_file, tmp_path / f"cell{suffix}")
    np.testing.assert_array_equal(entry.freq, freq)
    np.testing.assert_array_equal(entry.Z_prime, Z_prime)
    np.testing.assert_array_equal(entry.Z_double_prime, Z_double_prime)
    np.testing.assert_allclose(entry.Z_exp, IMPEDANCE, rtol=1e-4)  # ZPlot writes five significant digits
    assert (entry.imaginary, entry.imaginary_source, entry.impedance_unit) == ("Zpp", "default", "Ω")
    _assert_same_entry(entry, api.load_eis_file(_csv(tmp_path / "cell.csv", freq, Z_prime, Z_double_prime)))


def test_the_amplitude_and_the_bias_of_a_zplot_file_would_load_unnoticed_but_are_never_read(tmp_path):
    # The fixture is a real test of the positional misreading: its first three columns are a valid spectrum,
    # which loads without an error or a warning, so no range or sign check could catch the misreading.
    path = tmp_path / "cell.z"
    freq, Z_prime, Z_double_prime = write_zplot(path, FREQ, IMPEDANCE)
    rows = [line.split("\t") for line in path.read_text().splitlines()[-FREQ.size :]]
    first_three = _csv(tmp_path / "first_three.csv", *(np.array([float(row[i]) for row in rows]) for i in range(3)))
    misread = _no_warnings(api.load_eis_file, first_three)
    np.testing.assert_allclose(misread.Z_exp, 2 * IMPEDANCE.real + 3j * IMPEDANCE.imag, rtol=1e-4)
    for kwargs in ({}, {"column_header": False}, {"layout": "zplotw", "separator": ", "}):
        write_zplot(path, FREQ, IMPEDANCE, **kwargs)
        entry = api.load_eis_file(path)
        np.testing.assert_array_equal(entry.Z_prime, Z_prime)
        np.testing.assert_array_equal(entry.Z_double_prime, Z_double_prime)


def test_a_zplot_header_is_read_by_name_in_any_column_order(tmp_path):
    # Columns are found by the names of the header, not at the documented positions.
    path = tmp_path / "cell.z"
    freq, Z_prime, Z_double_prime = write_zplot(path, FREQ, IMPEDANCE)
    lines = path.read_text().splitlines()
    order = [5, 1, 0, 2, 3, 4, 6, 7, 8]
    swapped = [
        "\t".join(line.split("\t")[i] for i in order) if "\t" in line and not line.startswith("  Null") else line
        for line in lines
    ]
    assert swapped[lines.index("End Comments") - 1].split("\t")[0].strip() == "Z''(b)"
    path.write_text("\n".join(swapped) + "\n")
    entry = api.load_eis_file(path)
    np.testing.assert_array_equal(entry.freq, freq)
    np.testing.assert_array_equal(entry.Z_prime, Z_prime)
    np.testing.assert_array_equal(entry.Z_double_prime, Z_double_prime)


def test_a_zplot_file_has_the_sign_convention_sorting_and_imaginary_argument_of_a_csv_file(tmp_path):
    freq, Z_prime, Z_double_prime = write_zplot(tmp_path / "cell.z", FREQ, IMPEDANCE)
    _csv(tmp_path / "cell.csv", freq, Z_prime, Z_double_prime)
    kept = _no_warnings(api.load_eis_file, tmp_path / "cell.z", imaginary="Zpp")
    _assert_same_entry(kept, api.load_eis_file(tmp_path / "cell.csv", imaginary="Zpp"))
    assert (kept.imaginary, kept.imaginary_source) == ("Zpp", "argument")

    # A file that stores -Z'' as positive values warns as a CSV file does, and imaginary="-Zpp" reads it.
    write_zplot(tmp_path / "positive.z", FREQ, IMPEDANCE.conj())
    _csv(tmp_path / "positive.csv", freq, Z_prime, -Z_double_prime)
    with expected_warnings(r"Pass imaginary='-Zpp'") as caught:
        api.load_eis_file(tmp_path / "positive.z")
    with expected_warnings(r"Pass imaginary='-Zpp'") as caught_csv:
        api.load_eis_file(tmp_path / "positive.csv")
    assert [str(w.message) for w in caught] == [str(w.message) for w in caught_csv]
    flipped = _no_warnings(api.load_eis_file, tmp_path / "positive.z", imaginary="-Zpp")
    _assert_same_entry(flipped, api.load_eis_file(tmp_path / "positive.csv", imaginary="-Zpp"))
    assert (flipped.imaginary, flipped.imaginary_source) == ("-Zpp", "argument")
    np.testing.assert_array_equal(flipped.Z_double_prime, Z_double_prime)

    # Rows in no monotonic order (two sweeps) are sorted by descending frequency in memory.
    path = tmp_path / "sweeps.z"
    write_zplot(path, FREQ, IMPEDANCE)
    lines = path.read_text().splitlines()
    data = lines.index("End Comments") + 1
    order = np.r_[0 : FREQ.size : 2, 1 : FREQ.size : 2]
    path.write_text("\n".join(lines[:data] + [lines[data + i] for i in order]) + "\n")
    _assert_same_entry(api.load_eis_file(path), api.load_eis_file(tmp_path / "cell.z"))


PLAIN_FILES = {
    "three columns, no header": "{f} {zr} {zi}",
    "tab-separated, no header": "{f}\t{zr}\t{zi}",
    "header in another order": ("freq Zim Zre", "{f} {zi} {zr}"),
    "header with extra columns": ("freq Zmod Phase Zre Zim", "{f} 1.0 2.0 {zr} {zi}"),
    "header with a unit converted": ("freq_Hz Z'[mOhm] Z''[mOhm]", "{f} {zr} {zi}"),
    "header marking -Z''": ("freq Zre -Zim", "{f} {zr} {nzi}"),
    "comment lines and rows in no monotonic order": ("# a comment", "{f} {zr} {zi}"),
}


@pytest.mark.parametrize("name", PLAIN_FILES, ids=list(PLAIN_FILES))
def test_a_plain_z_file_is_read_as_the_same_text_saved_as_txt(tmp_path, name):
    header, row = PLAIN_FILES[name] if isinstance(PLAIN_FILES[name], tuple) else ("", PLAIN_FILES[name])
    order = np.r_[0 : FREQ.size : 2, 1 : FREQ.size : 2] if "monotonic" in name else np.arange(FREQ.size)
    rows = [row.format(f=FREQ[i], zr=IMPEDANCE[i].real, zi=IMPEDANCE[i].imag, nzi=-IMPEDANCE[i].imag) for i in order]
    text = "\n".join(([header] if header else []) + rows) + "\n"
    (tmp_path / "plain.z").write_text(text, encoding="utf-8")
    (tmp_path / "plain.txt").write_text(text, encoding="utf-8")
    entry = api.load_eis_file(tmp_path / "plain.z")
    _assert_same_entry(entry, api.load_eis_file(tmp_path / "plain.txt"))
    np.testing.assert_allclose(entry.Z_exp * (1e3 if "mOhm" in header else 1.0), IMPEDANCE, rtol=1e-15)


def _zplot_lines(tmp_path, **kwargs):
    write_zplot(tmp_path / "cell.z", FREQ, IMPEDANCE, **kwargs)
    return (tmp_path / "cell.z").read_text().splitlines()


def _replace(lines, old, new):
    return [new if line == old else line for line in lines]


def _refused(tmp_path, lines):
    (tmp_path / "bad.z").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(EISInputError) as raised:
        api.load_eis_file(tmp_path / "bad.z")
    return str(raised.value)


def test_unlabelled_columns_beyond_three_without_a_zplot_header_are_refused(tmp_path):
    # The rows of a ZPlot file without its comment block: the first three columns are freq, Ampl and Bias.
    rows = _zplot_lines(tmp_path)[-FREQ.size :]
    message = _refused(tmp_path, rows)
    assert "has 9 unlabelled columns (first data at line 1)" in message
    assert "exactly three columns" in message and "amplitude" in message
    message = _refused(tmp_path, [" ".join(row.split("\t")[:4]) for row in rows])
    assert "has 4 unlabelled columns" in message
    # A .txt file with the same rows is still read by position, as before.
    (tmp_path / "rows.txt").write_text("\n".join(rows) + "\n")
    np.testing.assert_array_equal(api.load_eis_file(tmp_path / "rows.txt").Z_prime, [float(r.split()[1]) for r in rows])


@pytest.mark.parametrize(
    # An admittance in the two data columns, and a header cut after the time.
    "header",
    ["Freq(Hz)\tAmpl\tBias\tTime(Sec)\tY'(a)\tY''(b)\tGD\tErr\tRange", "Freq(Hz)\tAmpl\tBias\tTime(Sec)"],
)
def test_a_zplot_header_whose_impedance_columns_cannot_be_found_is_refused(tmp_path, header):
    lines = _zplot_lines(tmp_path)
    position = lines.index("End Comments") - 1
    lines[position] = "  " + header
    if header.count("\t") == 3:
        lines = lines[: position + 2] + ["\t".join(row.split("\t")[:4]) for row in lines[position + 2 :]]
    message = _refused(tmp_path, lines)
    assert message.startswith(f"Could not find the impedance columns in the ZPlot column header {header!r} at line ")
    assert "Z'(a) and Z''(b)" in message and "never by position" in message


def test_malformed_rows_of_a_zplot_file_are_refused_with_their_line(tmp_path):
    lines = _zplot_lines(tmp_path)
    data = lines.index("End Comments") + 1
    broken = lines[:]
    broken[data + 3] = broken[data + 3].replace("E+0", "Q+0", 1)
    message = _refused(tmp_path, broken)
    assert message.startswith(f"Could not parse '{tmp_path / 'bad.z'}' as ZPlot data at line {data + 4}: ")
    assert "invalid numeric row" in message
    short = lines[:]
    short[data + 5] = "\t".join(short[data + 5].split("\t")[:6])
    message = _refused(tmp_path, short)
    assert (
        f"at line {data + 6}: expected 9 values, one for each name of the column header at line {data - 1}" in message
    )
    assert message.endswith("got 6.")
    # Without a column header the nine positions of the layout are required.
    lines = _zplot_lines(tmp_path, column_header=False)
    data = lines.index("End Comments") + 1
    lines[data] = "\t".join(lines[data].split("\t")[:6])
    message = _refused(tmp_path, lines)
    assert (
        f"at line {data + 1}: expected 9 values, one for each column of the ZPlot layout ({' '.join(ZPLOT_COLUMNS)})"
        in message
    )
    # Numbers that are not finite pass the parser and are refused by the validation of the spectrum.
    lines = _zplot_lines(tmp_path)
    data = lines.index("End Comments") + 1
    cells = lines[data].split("\t")
    lines[data] = "\t".join([*cells[:4], "nan", *cells[5:]])
    assert _refused(tmp_path, lines).startswith(f"Invalid EIS data in '{tmp_path / 'bad.z'}': ")


@pytest.mark.parametrize("kwargs", [{}, {"layout": "zplotw", "separator": ", "}], ids=["zplot2", "zplotw"])
def test_a_zplot_file_without_rows_is_refused(tmp_path, kwargs):
    lines = _zplot_lines(tmp_path, **kwargs)[: -FREQ.size] + ["", "   "]
    message = _refused(tmp_path, lines)
    after = "its column header" if kwargs else "its line 'End Comments'"
    assert re.search(rf"has no data rows after {after} \(line \d+\): expected one row of 9 numbers", message)


def test_a_file_that_starts_as_zplot_output_but_has_no_end_of_its_settings_is_refused(tmp_path):
    lines = [line for line in _zplot_lines(tmp_path, column_header=False) if line != "End Comments"]
    message = _refused(tmp_path, lines)
    assert "starts as a ZPlot file ('ZPLOT2 ASCII') but has neither the line 'End Comments'" in message


def test_a_batch_of_a_zplot_file_gives_the_tables_of_the_same_spectrum_saved_as_csv(tmp_path, capsys):
    freq, Z_prime, Z_double_prime = write_zplot(tmp_path / "zplot.Z", FREQ, IMPEDANCE)
    _csv(tmp_path / "table.csv", freq, Z_prime, Z_double_prime)
    out = tmp_path / "out"
    flags = ["--cv-type", "custom", "--reg-param", "1e-3"]
    inputs = [str(tmp_path / "zplot.Z"), str(tmp_path / "table.csv")]
    assert cli.main(["batch", *inputs, "--output-dir", str(out), *flags]) == cli.EXIT_OK
    capsys.readouterr()
    for table in ("drt.csv", "eis_fit.csv"):
        assert read_table(out / "zplot" / table) == read_table(out / "table" / table), table
    summary = read_table(out / "batch_summary.csv")
    header = summary[0]
    statuses = [row[header.index("status")] for row in summary[1:]]
    assert statuses == ["succeeded", "succeeded"]
    # The API batch reads the two files to equal spectra too.
    result = api.run_batch(inputs, cv_type="custom", reg_param=1e-3)
    zplot, table = (item.result for item in result.items)
    for name in ("frequency", "gamma", "z_real_fit", "z_imag_fit"):
        np.testing.assert_array_equal(getattr(zplot, name), getattr(table, name), err_msg=name)
