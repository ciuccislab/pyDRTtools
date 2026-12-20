"""Result exports, headless batches and their export, and the command-line interface."""

import csv
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import tomllib
import warnings
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import threadpoolctl
from boundary20 import LEGACY_GRID, STUDY_OPTIONS, boundary20_spectrum
from conftest import EPS, EXAMPLE, FEW_DRAWS, ROOT, example_subset, expected_warnings, read_table

import pyDRTtools
from pyDRTtools import __version__, api, batch, cli, grid_diagnostics, io, ridge_core
from pyDRTtools.about import AUTHORS, HOMEPAGE, ISSUES
from pyDRTtools.exceptions import (
    CancelledByCallback,
    EISInputError,
    ExportError,
    OptionError,
    ProgressCallbackError,
)
from pyDRTtools.options import RidgeOptions
from pyDRTtools.results import GridSensitivity

FAST = dict(rbf_type="PWL", cv_type="custom", reg_param=1e-3)
SELECTOR_LABELS = ["lambda_selection_requested_method", "lambda_selection_effective_method", "lambda_selected"]
SHAPE_LABELS = ["rbf_shape_control", "rbf_shape_value", "effective_epsilon"]
FIT_HEADER = ["freq", "mu_Z_re", "mu_Z_im", "Z_re_res", "Z_im_res"]
# First-column labels of the metadata rows above each table of a Simple run.
METADATA_ROWS = {
    "gui_drt": ["L", "R", *SHAPE_LABELS, *SELECTOR_LABELS],
    "gui_eis": SELECTOR_LABELS,
    "batch_drt": SELECTOR_LABELS,
    "batch_eis_fit": SELECTOR_LABELS,
}
# Column headers of the GUI exports; BHT's DRT table holds its branch coefficients.
EXPORT_HEADERS = {
    ("simple", "drt"): ["L", "R", "tau", "gamma"],
    ("bayesian", "drt"): ["tau", "MAP", "Mean", "Upperbound", "Lowerbound"],
    ("peak", "drt"): ["tau", "gamma", "gamma_fit_tot"],
    ("peak", "peaks"): ["tau_s", "Gaussian_1", "Gaussian_2"],
    ("simple", "eis"): FIT_HEADER,
    ("bayesian", "eis"): FIT_HEADER,
    ("peak", "eis"): FIT_HEADER,
    ("bht", "eis"): [
        "freq",
        "mu_Z_re",
        "mu_Z_im",
        "mu_H_re",
        "mu_H_im",
        "Z_H_re_band",
        "Z_H_im_band",
        "Z_H_re_res",
        "Z_H_im_res",
    ],
    ("bht", "drt"): ["tau_s", "bht_real_branch_coeff_diagnostic", "bht_imag_branch_coeff_diagnostic"],
}
FAST_BAYES = dict(FAST, NMC_sample=10, burn_in=2, n_chains=2, seed=3)


@pytest.fixture
def spectra(tmp_path):
    """Two valid CSV inputs (one with a space and a non-ASCII name) and a missing file."""
    frequencies = np.logspace(-1.0, 4.0, 30)
    impedance = 1.0 + 4.0 / (1.0 + 2j * np.pi * frequencies * 1e-2)
    rows = "freq,real,imag\n" + "".join(f"{f},{z.real},{z.imag}\n" for f, z in zip(frequencies, impedance))
    first, second = tmp_path / "cell a.csv", tmp_path / "zelle_ä.csv"
    first.write_text(rows, encoding="utf-8")
    second.write_text(rows, encoding="utf-8")
    return first, second, tmp_path / "missing.csv"


def _rows(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------------------
# result exports
# ---------------------------------------------------------------------------


def _layout(path, last_columns=("gamma", "Z_im_res", "Lowerbound", "gamma_fit_tot", "Z_H_im_res")):
    rows = read_table(path)
    header = next(index for index, row in enumerate(rows) if row[-1] in last_columns or row[0] == "tau_s")
    return [row[0] for row in rows[:header]], rows[header], np.asarray(rows[header + 1 :], dtype=float)


@pytest.fixture(scope="module")
def simple_result():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return api.run_simple(example_subset(), cv_type="custom", reg_param=1e-3)


@pytest.fixture(scope="module")
def results(simple_result):
    ridge = {"cv_type": "custom", "reg_param": 1e-3}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "simple": simple_result,
            "bayesian": api.run_bayesian(example_subset(), NMC_sample=60, burn_in=10, n_chains=2, seed=1, **ridge),
            "peak": api.run_peak_analysis(example_subset(), N_peaks=2, peak_method="combine", **ridge),
            "bht": api.run_bht_consistency(example_subset()),
        }


def test_export_csv_layouts_and_numbers_are_unchanged(simple_result, tmp_path):
    io.export_drt(simple_result, tmp_path / "drt.csv")
    io.export_eis(simple_result, tmp_path / "eis.csv")
    result = api.run_batch([EXAMPLE], method="simple", cv_type="custom", reg_param=1e-3)
    folder = Path(batch.export_batch(result, tmp_path / "batch")[0]["output_dir"])
    paths = {
        "gui_drt": tmp_path / "drt.csv",
        "gui_eis": tmp_path / "eis.csv",
        "batch_drt": folder / "drt.csv",
        "batch_eis_fit": folder / "eis_fit.csv",
    }

    for name, path in paths.items():
        labels, header, _values = _layout(path)
        assert labels == METADATA_ROWS[name] and header[-2:] in (["tau", "gamma"], FIT_HEADER[-2:]), name
    _, _, drt = _layout(paths["gui_drt"])
    np.testing.assert_allclose(drt[:, 2:], np.column_stack((simple_result.out_tau, simple_result.gamma)), rtol=1e-12)
    _, _, fit = _layout(paths["batch_eis_fit"])
    np.testing.assert_allclose(fit[:, 1], result.items[0].result.z_real_fit, rtol=1e-12)
    with (tmp_path / "batch" / "batch_summary.csv").open(newline="", encoding="utf-8-sig") as handle:
        assert tuple(next(csv.reader(handle))) == batch.SUMMARY_COLUMNS
    # UTF-8 with a BOM, as Excel needs to decode a path such as ...Universität...
    for path in (*paths.values(), tmp_path / "batch" / "batch_summary.csv"):
        assert path.read_bytes().startswith(b"\xef\xbb\xbf"), path


@pytest.mark.parametrize("suffix", [".csv", ".txt"])
@pytest.mark.parametrize("method", ["simple", "bayesian", "peak", "bht"])
def test_export_column_headers(results, method, suffix, tmp_path):
    result = results[method]
    io.export_drt(result, tmp_path / f"drt{suffix}")
    io.export_eis(result, tmp_path / f"eis{suffix}")
    tables = {"drt": tmp_path / f"drt{suffix}", "eis": tmp_path / f"eis{suffix}"}
    if method == "peak":
        tables["peaks"] = tmp_path / f"drt_peaks{suffix}"
    for kind, path in tables.items():
        _labels, header, values = _layout(path)
        assert header == EXPORT_HEADERS[method, kind]
        assert values.shape[1] == len(header) and np.isfinite(values).all()
    assert json.loads((tmp_path / f"drt{suffix}.metadata.json").read_text(encoding="utf-8"))["method"] == result.method


def _exported_columns(result):
    """The arrays that the DRT, impedance-fit and peak tables of ``result`` hold, column by column."""
    if result.method == "bht_consistency":
        fit = ("frequency", "z_real_fit", "z_imag_fit", "mu_Z_H_re_agm", "mu_Z_H_im_agm")
        fit += ("band_re_agm", "band_im_agm", "res_H_re", "res_H_im")
        drt = [result.out_tau, result.mu_gamma_fine_re, result.mu_gamma_fine_im]
        return {"drt": drt, "eis": [getattr(result, name) for name in fit]}
    ridge = result.ridge
    fit = [ridge.frequency, ridge.z_real_fit, ridge.z_imag_fit, ridge.residual_real, ridge.residual_imag]
    if result.method == "bayesian":
        return {"drt": [result.out_tau, ridge.gamma, result.mean, result.upper_bound, result.lower_bound], "eis": fit}
    if result.method == "peak_analysis":
        peaks = [ridge.out_tau, *result.component_curves]
        return {"drt": [ridge.out_tau, ridge.gamma, result.gamma_fit_tot], "eis": fit, "peaks": peaks}
    constant = np.ones_like(ridge.out_tau)
    return {"drt": [ridge.inductance * constant, ridge.resistance * constant, ridge.out_tau, ridge.gamma], "eis": fit}


@pytest.mark.parametrize("suffix", [".csv", ".txt"])
@pytest.mark.parametrize("method", ["simple", "bayesian", "peak", "bht"])
def test_every_exported_column_reads_back_as_the_array_of_the_result(results, method, suffix, tmp_path):
    result = results[method]
    io.export_drt(result, tmp_path / f"drt{suffix}")
    io.export_eis(result, tmp_path / f"eis{suffix}")
    expected = _exported_columns(result)
    tables = {"drt": tmp_path / f"drt{suffix}", "eis": tmp_path / f"eis{suffix}"}
    if method == "peak":
        tables["peaks"] = tmp_path / f"drt_peaks{suffix}"
    assert set(tables) == set(expected)
    for kind, path in tables.items():
        _labels, _header, values = _layout(path)
        # The csv module writes a float by its repr, which reads back as the same double.
        np.testing.assert_array_equal(values, np.column_stack(expected[kind]), err_msg=f"{method} {kind}")


def _assert_table_bytes(path, byte_order_mark):
    data = Path(path).read_bytes()
    assert data.startswith(b"\xef\xbb\xbf") is byte_order_mark, path
    # Every line ends in CRLF: no bare LF, as os.linesep gives on macOS and Linux, and no bare CR.
    assert data.endswith(b"\r\n") and data.count(b"\r\n") == data.count(b"\n") == data.count(b"\r") > 1, path


@pytest.mark.parametrize("suffix", [".csv", ".txt"])
@pytest.mark.parametrize("method", ["simple", "bayesian", "peak", "bht"])
def test_every_exported_table_ends_its_lines_in_crlf_and_only_csv_has_a_byte_order_mark(
    results, method, suffix, tmp_path
):
    written = io.export_drt(results[method], tmp_path / f"drt{suffix}")
    written += io.export_eis(results[method], tmp_path / f"eis{suffix}")
    tables = [path for path in written if not path.endswith(".json")]
    assert [Path(path).name for path in tables] == (
        [f"drt{suffix}", f"drt_peaks{suffix}", f"eis{suffix}"] if method == "peak" else [f"drt{suffix}", f"eis{suffix}"]
    )
    for path in tables:
        _assert_table_bytes(path, byte_order_mark=path.endswith(".csv"))


def test_every_batch_table_ends_its_lines_in_crlf_and_has_a_byte_order_mark(spectra, tmp_path):
    first, _, missing = spectra
    out = tmp_path / "out"
    api.export_batch(api.run_batch([first, missing], **FAST), out)
    for path in (
        out / "batch_summary.csv",
        out / "failures.csv",
        out / "cell_a" / "drt.csv",
        out / "cell_a" / "eis_fit.csv",
    ):
        _assert_table_bytes(path, byte_order_mark=True)


def test_bayesian_drt_export_lists_the_band_and_its_diagnostics(results, tmp_path):
    result = results["bayesian"]
    io.export_drt(result, tmp_path / "drt.csv")
    labels, _header, values = _layout(tmp_path / "drt.csv")
    assert {"credible_level", "bayesian_rhat_max", "bayesian_seed", "bayesian_warnings"} <= set(labels)
    np.testing.assert_allclose(values[:, 2:], np.column_stack((result.mean, result.upper_bound, result.lower_bound)))


def test_failed_bht_exports_only_its_status(results, tmp_path):
    failed = dataclasses.replace(results["bht"], status="failed", message="=HT estimation diverged")
    io.export_eis(failed, tmp_path / "eis.csv")
    rows = read_table(tmp_path / "eis.csv")
    assert "bht_status" in [row[0] for row in rows] and not set(FIT_HEADER) & {row[0] for row in rows}
    assert rows[-1][1] == "'=HT estimation diverged"  # formula injection is neutralized


def test_gui_export_writes_one_flat_metadata_dict(simple_result, tmp_path):
    path = tmp_path / "drt.csv"
    written = io.export_drt(simple_result, path)
    metadata = json.loads((tmp_path / "drt.csv.metadata.json").read_text(encoding="utf-8"))

    assert written == [str(path), str(path) + ".metadata.json"]
    assert metadata["package_version"] == pyDRTtools.__version__
    assert metadata["method"] == "simple"
    assert metadata["run_options"]["rbf_type"] == "Gaussian"
    assert metadata["run_options"]["cv_type"] == "custom"
    assert metadata["lambda"] == pytest.approx(1e-3)
    assert metadata["diagnostics"]["lambda_selection"]["effective_method"] == "custom"
    datetime.fromisoformat(metadata["timestamp"])


def _unit_spectrum(path, unit=None):
    """A 30-point RC spectrum as a CSV file whose header gives the impedance in ``unit`` (no unit for ``None``)."""
    frequencies = np.logspace(-1.0, 4.0, 30)
    impedance = 1.0 + 4.0 / (1.0 + 2j * np.pi * frequencies * 1e-2)
    named = f" ({unit})" if unit else ""
    rows = "".join(f"{f},{z.real},{z.imag}\n" for f, z in zip(frequencies, impedance))
    path.write_text(f"freq,Zreal{named},Zimag{named}\n" + rows, encoding="utf-8")
    return path


def _exported_units(path):
    """The method and impedance_unit embedded in an exported PNG and those of its sidecar, read from disk."""
    from PIL import Image

    embedded = json.loads(Image.open(path).text["pyDRTtools.ExportMetadata"])
    sidecar = json.loads(Path(f"{path}.metadata.json").read_text(encoding="utf-8"))
    return [(metadata["method"], metadata["impedance_unit"]) for metadata in (embedded, sidecar)]


def test_a_figure_of_data_only_records_the_unit_of_its_spectrum_and_a_fitted_one_that_of_its_result(tmp_path):
    from matplotlib.figure import Figure

    figure = Figure()
    figure.add_subplot().plot([1, 2], [3, 4])
    asr = api.load_eis_file(_unit_spectrum(tmp_path / "asr.csv", "Ohm cm2"))
    plain = api.load_eis_file(_unit_spectrum(tmp_path / "plain.csv"))
    assert (asr.impedance_unit, plain.impedance_unit) == ("Ω cm²", "Ω")

    io.export_figure(figure, tmp_path / "raw.png", None, {"imaginary": "Zpp"}, impedance_unit=asr.impedance_unit)
    assert _exported_units(tmp_path / "raw.png") == [("none", "Ω cm²")] * 2
    io.export_figure(figure, tmp_path / "old_call.png")  # a call without the unit records Ohm, as before
    assert _exported_units(tmp_path / "old_call.png") == [("none", "Ω")] * 2
    # A fitted result records the unit it was fitted in, whatever unit is passed beside it.
    for spectrum, other in ((asr, "Ω"), (plain, "Ω cm²")):
        result = api.run_simple(spectrum, **FAST)
        io.export_figure(figure, tmp_path / "fit.png", result, impedance_unit=other)
        assert _exported_units(tmp_path / "fit.png") == [("simple", spectrum.impedance_unit)] * 2
        assert io.export_metadata(result, impedance_unit=other)["impedance_unit"] == spectrum.impedance_unit


@pytest.mark.parametrize("unit", ["Ohm", "kΩ", "mΩ cm²", "Ω cm^2", "", 1.0])
def test_a_figure_export_refuses_a_unit_that_no_spectrum_records(tmp_path, unit):
    from matplotlib.figure import Figure

    with pytest.raises(ValueError, match="impedance_unit must be the impedance_unit of a spectrum"):
        io.export_figure(Figure(), tmp_path / "raw.png", impedance_unit=unit)
    assert not list(tmp_path.iterdir())


def test_figure_export_embeds_the_metadata(simple_result, tmp_path):
    from matplotlib.figure import Figure
    from PIL import Image

    figure = Figure()
    figure.add_subplot().plot([1, 2], [3, 4])
    path = tmp_path / "figure.png"
    io.export_figure(figure, path, simple_result)
    embedded = json.loads(Image.open(path).text["pyDRTtools.ExportMetadata"])
    assert embedded["method"] == "simple"
    assert (
        json.loads((tmp_path / "figure.png.metadata.json").read_text(encoding="utf-8"))["lambda"] == embedded["lambda"]
    )


def test_export_rejects_unknown_suffixes(simple_result, tmp_path):
    with pytest.raises(pyDRTtools.ExportError):
        io.export_drt(simple_result, tmp_path / "drt.xlsx")
    assert not list(tmp_path.iterdir())


def test_failed_export_leaves_previous_file_and_no_partial_file(simple_result, tmp_path, monkeypatch):
    path = tmp_path / "drt.csv"
    path.write_text("previous export\n", encoding="utf-8")
    real_safe_row = io.spreadsheet_safe_row
    calls = []

    def fail_after_rows(row):
        calls.append(row)
        if len(calls) > 2:
            raise OSError("disk full")
        return real_safe_row(row)

    monkeypatch.setattr(io, "spreadsheet_safe_row", fail_after_rows)
    with pytest.raises(pyDRTtools.ExportError, match="disk full"):
        io.export_drt(simple_result, path)

    assert path.read_text(encoding="utf-8") == "previous export\n"
    assert [child.name for child in tmp_path.iterdir()] == ["drt.csv"]


# The exports of a file and its sidecar: the GUI's DRT, impedance-fit and figure exports, and the DRT export of a peak
# analysis, which adds the peak companion.
PAIR_EXPORTS = ["drt", "eis", "figure", "peak"]


@pytest.fixture(scope="module")
def refits():
    """The Simple and peak runs of ``results`` at lambda = 0.1 instead of 1e-3."""
    ridge = {"cv_type": "custom", "reg_param": 0.1}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "simple": api.run_simple(example_subset(), **ridge),
            "peak": api.run_peak_analysis(example_subset(), N_peaks=2, peak_method="combine", **ridge),
        }


def _export_pair(kind, runs, folder):
    """Export the run of ``kind`` in ``runs`` to ``folder`` under a fixed name; return the files written."""
    from matplotlib.figure import Figure

    result = runs["peak" if kind == "peak" else "simple"]
    if kind == "figure":
        figure = Figure()
        figure.add_subplot().plot(result.out_tau, result.gamma)
        return io.export_figure(figure, folder / "export.png", result)
    return (io.export_eis if kind == "eis" else io.export_drt)(result, folder / "export.csv")


def _fail_replacing(monkeypatch, name, call="replace"):
    """Make ``os.<call>`` fail on the target ``name``, as on a file another program holds open; return its errors."""
    real, raised = getattr(os, call), []

    def fail(path, *rest):
        destination = rest[0] if rest else path
        if os.path.basename(destination) == name:
            raised.append(PermissionError(13, "Access is denied", os.fspath(path), 5, os.fspath(destination)))
            raise raised[-1]
        return real(path, *rest)

    monkeypatch.setattr(os, call, fail)
    return raised


def _folder_bytes(folder):
    return {child.name: child.read_bytes() for child in folder.iterdir() if child.is_file()}


@pytest.mark.parametrize("kind", PAIR_EXPORTS)
def test_an_export_that_cannot_replace_its_sidecar_keeps_the_previous_pair(
    results, refits, kind, tmp_path, monkeypatch
):
    # A sidecar that cannot be replaced fails the export: the CSV must not take the fit at 0.1 beside a sidecar of 1e-3.
    written = _export_pair(kind, results, tmp_path)
    sidecar = written[-1]
    previous = _folder_bytes(tmp_path)
    assert len(previous) == len(written) == (3 if kind == "peak" else 2)
    raised = _fail_replacing(monkeypatch, os.path.basename(sidecar))

    with pytest.raises(ExportError) as caught:
        _export_pair(kind, refits, tmp_path)

    assert str(caught.value) == f"Could not write JSON output {sidecar}: {io.os_error_text(raised[0], path=False)}"
    assert caught.value.__cause__ is raised[0] and len(raised) == 1
    # Byte for byte, and no temporary or backup file is left.
    assert _folder_bytes(tmp_path) == previous
    assert sorted(child.name for child in tmp_path.iterdir()) == sorted(previous)


@pytest.mark.parametrize("kind", PAIR_EXPORTS)
def test_an_export_to_a_new_name_writes_every_file_or_none(results, kind, tmp_path, monkeypatch):
    (tmp_path / "new").mkdir()
    written = _export_pair(kind, results, tmp_path / "new")
    assert sorted(child.name for child in (tmp_path / "new").iterdir()) == sorted(map(os.path.basename, written))
    assert json.loads(Path(written[-1]).read_text(encoding="utf-8"))["lambda"] == pytest.approx(1e-3)

    (tmp_path / "failed").mkdir()
    _fail_replacing(monkeypatch, os.path.basename(written[-1]))
    with pytest.raises(ExportError, match="^Could not write JSON output"):
        _export_pair(kind, results, tmp_path / "failed")
    assert not list((tmp_path / "failed").iterdir())


def test_an_export_that_cannot_replace_its_table_names_the_table(simple_result, tmp_path, monkeypatch):
    written = io.export_drt(simple_result, tmp_path / "drt.csv")
    previous = _folder_bytes(tmp_path)
    raised = _fail_replacing(monkeypatch, "drt.csv")

    with pytest.raises(ExportError) as caught:
        io.export_drt(simple_result, tmp_path / "drt.csv")

    assert str(caught.value) == f"Could not write {written[0]}: {io.os_error_text(raised[0], path=False)}"
    assert _folder_bytes(tmp_path) == previous and len(previous) == len(list(tmp_path.iterdir()))


def test_a_backup_that_cannot_be_put_back_stays_beside_its_target(tmp_path, monkeypatch):
    first, second = tmp_path / "data.csv", tmp_path / "data.csv.metadata.json"
    first.write_text("old data\n")
    second.write_text("old metadata\n")
    real_replace = os.replace

    def replace(source, destination):
        # The new data file goes in, the sidecar cannot, and neither can the backup of the data file.
        if os.path.basename(destination) == second.name or source.endswith(io.BACKUP_SUFFIX):
            raise PermissionError(13, "Access is denied", source, 5, destination)
        return real_replace(source, destination)

    def write(text):
        return lambda temporary: Path(temporary).write_text(text)

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(ExportError) as caught:
        io.write_together(
            [
                (first, write("new data\n"), lambda exc: ExportError("data")),
                (second, write("new metadata\n"), lambda exc: ExportError("sidecar")),
            ]
        )

    kept = [child for child in tmp_path.iterdir() if child.name.endswith(io.BACKUP_SUFFIX)]
    assert [path.read_text() for path in kept] == ["old data\n"]
    assert second.read_text() == "old metadata\n" and len(list(tmp_path.iterdir())) == 3
    # The error of the file that failed, then the backup that stayed.
    assert str(caught.value) == f"sidecar The previous {first} is kept as {kept[0]}; rename it back."


def test_a_batch_item_that_cannot_write_its_metadata_leaves_its_folder_empty(simple_result, tmp_path, monkeypatch):
    item = api.BatchItemResult(input="cell.csv", method="simple", status="succeeded", result=simple_result)
    raised = _fail_replacing(monkeypatch, "metadata.json")

    with pytest.raises(ExportError) as caught:
        api.export_batch(api.BatchResult((item,)), tmp_path)

    metadata = io.normalize_filesystem_path(tmp_path) / "cell" / "metadata.json"
    assert str(caught.value) == f"Could not write JSON output {metadata}: {io.os_error_text(raised[0], path=False)}"
    assert [child.name for child in tmp_path.iterdir()] == ["cell"] and not list((tmp_path / "cell").iterdir())


def test_a_batch_summary_and_its_failures_are_replaced_together(simple_result, tmp_path, monkeypatch):
    failed = api.BatchItemResult(input="missing.csv", method="simple", status="failed", error="missing input")
    succeeded = api.BatchItemResult(input="cell.csv", method="simple", status="succeeded", result=simple_result)
    api.export_batch(api.BatchResult((failed,)), tmp_path)
    previous = _folder_bytes(tmp_path)
    assert sorted(previous) == ["batch_summary.csv", "failures.csv"]

    # Without failures the failures.csv of the earlier batch goes, which a program holding it open prevents.
    _fail_replacing(monkeypatch, "failures.csv", call="unlink")
    with pytest.raises(ExportError, match="^Could not write batch outputs in"):
        api.export_batch(api.BatchResult((succeeded,)), tmp_path)
    assert _folder_bytes(tmp_path) == previous
    monkeypatch.undo()

    _fail_replacing(monkeypatch, "failures.csv")
    with pytest.raises(ExportError, match="^Could not write batch outputs in"):
        api.export_batch(api.BatchResult((failed, succeeded)), tmp_path)
    assert _folder_bytes(tmp_path) == previous
    monkeypatch.undo()

    api.export_batch(api.BatchResult((succeeded,)), tmp_path)
    assert not (tmp_path / "failures.csv").exists()
    assert [row["status"] for row in _rows(tmp_path / "batch_summary.csv")] == ["succeeded"]


def test_csv_cells_that_start_formulas_are_quoted():
    assert io.spreadsheet_safe_row(["=SUM(A1)", "+1", "@x", "-2", -2.0, "text"]) == [
        "'=SUM(A1)",
        "'+1",
        "'@x",
        "'-2",
        -2.0,
        "text",
    ]


def test_json_safe_returns_strict_json_values():
    @dataclasses.dataclass(frozen=True)
    class Record:
        value: float

    converted = io.json_safe(
        {
            "array": np.array([1.0, np.nan]),
            "scalar": np.float32(2.5),
            "tuple": (1, np.inf),
            "set": {"b", "a"},
            "record": Record(3.0),
            "rng": np.random.default_rng(1),
            "legacy_rng": np.random.RandomState(1),
            7: "key",
        }
    )

    assert converted["array"] == [1.0, None] and converted["tuple"] == [1, None]
    assert (converted["scalar"], converted["set"], converted["record"]) == (2.5, ["a", "b"], {"value": 3.0})
    assert converted["rng"] == converted["legacy_rng"] == "provided" and converted["7"] == "key"
    json.dumps(converted, allow_nan=False)


def test_about_reports_versions():
    info = pyDRTtools.about()

    assert info["pyDRTtools"] == pyDRTtools.__version__
    assert info["numpy"] == np.__version__
    assert info["threadpoolctl"] == threadpoolctl.__version__
    assert {"python", "platform", "scipy", "pandas"} <= set(info)


def test_about_credits_match_pyproject_and_citation():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert AUTHORS == tuple(author["name"] for author in project["authors"])
    assert (HOMEPAGE, ISSUES) == (project["urls"]["Homepage"], project["urls"]["Bug Tracker"])
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    for name in AUTHORS:
        given, family = name.rsplit(" ", 1)
        assert f"given-names: {given}\n    family-names: {family}" in citation


# ---------------------------------------------------------------------------
# run_batch
# ---------------------------------------------------------------------------


def test_run_batch_records_failures_in_order_without_stopping(spectra):
    first, second, missing = spectra

    result = api.run_batch([first, missing, second], **FAST)

    assert [item.status for item in result.items] == ["succeeded", "failed", "succeeded"]
    assert [item.input for item in result.items] == [str(first), str(missing), str(second)]
    assert (result.total, result.succeeded, result.failed) == (3, 2, 1)
    failed = result.items[1]
    assert failed.result is None and failed.exception_type == "EISInputError" and str(missing) in failed.error
    np.testing.assert_array_equal(result.items[0].result.gamma, api.run_simple(first, **FAST).gamma)


def test_run_batch_shares_one_options_object_and_records_item_warnings(spectra):
    first, second, _ = spectra
    options = RidgeOptions(rbf_type="PWL", cv_type="custom", reg_param=1.0)

    result = api.run_batch([first, api.load_eis_file(second)], options=options, lambda_interval=(1e-3, 1.0))

    assert all(item.result.options.reg_param == 1.0 for item in result.items)
    assert all(item.result.options.lambda_interval == (1e-3, 1.0) for item in result.items)
    assert result.items[1].input == "EIS_object"
    with pytest.raises(OptionError):
        api.run_batch([first], method="bayesian", options=options)


def test_run_batch_stop_on_error_reraises_and_stops(spectra):
    first, second, missing = spectra
    phases = []

    with pytest.raises(EISInputError):
        api.run_batch([first, missing, second], stop_on_error=True, progress_callback=phases.append, **FAST)
    assert [event.phase for event in phases].count("simple_start") == 1


@pytest.mark.parametrize("stop_on_error", [False, True])
def test_unexpected_and_callback_exceptions_stop_the_batch(spectra, monkeypatch, stop_on_error):
    first, second, _ = spectra
    with pytest.raises(CancelledByCallback):
        api.run_batch([first, second], stop_on_error=stop_on_error, progress_callback=lambda e: False, **FAST)

    failure = TypeError("programming error")

    def broken(*args):
        raise failure

    monkeypatch.setattr(ridge_core, "prepare_ridge_system", broken)
    with pytest.raises(TypeError) as caught:
        api.run_batch([first, second], stop_on_error=stop_on_error, **FAST)
    assert caught.value is failure


def _raise(exception):
    raise exception


def _at_the_second_start(action):
    """A progress callback that calls ``action`` when the second item of a batch starts."""
    starts = []

    def callback(event):
        if event.phase == "simple_start":
            starts.append(event)
            if len(starts) == 2:
                return action()
        return None

    return callback


def _fail_the_second_preparation(monkeypatch, exception):
    """Raise ``exception`` in the second ridge preparation of a run: the second item of a batch of fixed-lambda Simple
    runs. The preparation of each run's grid comparison is not counted."""
    prepare, calls = ridge_core.prepare_ridge_system, []

    def failing(*args, **kwargs):
        if sys._getframe(1).f_globals["__name__"] == "pyDRTtools.simple_run":
            calls.append(args)
        if len(calls) == 2:
            raise exception
        return prepare(*args, **kwargs)

    monkeypatch.setattr(ridge_core, "prepare_ridge_system", failing)


@pytest.mark.parametrize(
    ("action", "error"),
    [
        (lambda: _raise(KeyboardInterrupt()), KeyboardInterrupt),
        (lambda: False, CancelledByCallback),
        (lambda: _raise(ValueError("callback bug")), ProgressCallbackError),
    ],
    ids=["ctrl-c", "cancelled", "callback-error"],
)
def test_a_batch_stopped_in_its_second_item_carries_the_first_as_its_partial_result(spectra, action, error):
    first, second, _ = spectra
    with pytest.raises(error) as caught:
        api.run_batch([first, second, first], progress_callback=_at_the_second_start(action), **FAST)
    partial = caught.value.partial_result
    assert isinstance(partial, api.BatchResult) and (partial.total, partial.succeeded) == (1, 1)
    assert partial.items[0].input == str(first)
    np.testing.assert_array_equal(partial.items[0].result.gamma, api.run_simple(first, **FAST).gamma)


def test_an_unexpected_error_and_a_stop_on_error_failure_carry_the_items_finished_before_them(spectra, monkeypatch):
    first, second, missing = spectra
    with pytest.raises(EISInputError) as caught:
        api.run_batch([first, second, missing, first], stop_on_error=True, **FAST)
    assert [item.input for item in caught.value.partial_result.items] == [str(first), str(second)]

    failure = TypeError("programming error")
    _fail_the_second_preparation(monkeypatch, failure)
    with pytest.raises(TypeError) as caught:
        api.run_batch([first, second, first], **FAST)
    assert caught.value is failure
    assert [(item.input, item.status) for item in failure.partial_result.items] == [(str(first), "succeeded")]


def test_a_batch_stopped_in_its_first_item_has_an_empty_partial_result_and_a_rejected_request_has_none(spectra):
    with pytest.raises(CancelledByCallback) as caught:
        api.run_batch([spectra[0], spectra[1]], progress_callback=lambda event: False, **FAST)
    assert isinstance(caught.value.partial_result, api.BatchResult) and caught.value.partial_result.total == 0
    with pytest.raises(OptionError) as caught:  # rejected before any item started
        api.run_batch([spectra[0]], method="unknown")
    assert not hasattr(caught.value, "partial_result")


def test_the_partial_result_of_a_stopped_batch_exports_like_a_complete_one(spectra, tmp_path):
    first, second, _ = spectra
    with pytest.raises(KeyboardInterrupt) as caught:
        api.run_batch(
            [first, second], progress_callback=_at_the_second_start(lambda: _raise(KeyboardInterrupt())), **FAST
        )
    api.export_batch(caught.value.partial_result, tmp_path / "out")
    assert [row["input_file"] for row in _rows(tmp_path / "out" / "batch_summary.csv")] == [str(first)]
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["batch_summary.csv", "cell_a"]


def test_numerical_failures_are_solver_errors_with_their_method(spectra, monkeypatch):
    first, second, _ = spectra

    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(ridge_core, "solve_prepared_ridge", broken)
    items = api.run_batch([first, second], **FAST).items  # a fixed lambda: the solve is the first numerical step
    assert [item.exception_type for item in items] == ["SolverError", "SolverError"]
    assert all(item.result is None and "singular" in item.error for item in items)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "unknown"},
        {"cv_type": "unknown"},
        {"stop_on_error": "yes"},
        {"progress_callback": 3},
        {"options": "not options"},
        {"n_chains": 2},
    ],
)
def test_run_batch_rejects_invalid_requests_before_any_item(spectra, kwargs):
    calls = []
    kwargs.setdefault("progress_callback", calls.append)
    with pytest.raises(OptionError):
        api.run_batch([spectra[0]], **kwargs)
    assert calls == []


@pytest.mark.parametrize(("alias", "method"), [("bht", "bht_consistency"), ("Bayesian", "bayesian")])
def test_run_batch_accepts_method_aliases(spectra, alias, method):
    options = FAST_BAYES if method == "bayesian" else {"rbf_type": "PWL"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert api.run_batch(spectra[0], method=alias, **options).items[0].method == method


def test_run_batch_rejects_a_non_iterable_input():
    with pytest.raises(EISInputError):
        api.run_batch(3.0)


# ---------------------------------------------------------------------------
# export_batch
# ---------------------------------------------------------------------------


def test_export_batch_writes_items_summary_and_failures(spectra, tmp_path):
    first, _, missing = spectra
    out = tmp_path / "out"

    # On the legacy grid, one collocation time per frequency.
    batch_result = api.run_batch([first, missing, first], **FAST, **LEGACY_GRID)
    rows = api.export_batch(batch_result, out, run_options={"imaginary": "Zpp"})

    names = sorted(path.name for path in out.iterdir())
    assert names == ["batch_summary.csv", "cell_a", "cell_a_2", "failures.csv", "missing"]
    assert [row["status"] for row in _rows(out / "batch_summary.csv")] == ["succeeded", "failed", "succeeded"]
    assert [row["input_file"] for row in _rows(out / "failures.csv")] == [str(missing)]
    assert rows[0]["lambda"] == pytest.approx(1e-3) and rows[1]["lambda"] == rows[1]["lambda_selection_method"] == ""
    assert sorted(path.name for path in (out / "cell_a").iterdir()) == ["drt.csv", "eis_fit.csv", "metadata.json"]
    assert sorted(path.name for path in (out / "missing").iterdir()) == ["metadata.json"]
    metadata = json.loads((out / "cell_a" / "metadata.json").read_text())
    assert metadata["run_options"]["imaginary"] == "Zpp" and metadata["run_options"]["reg_param"] == 1e-3
    assert metadata["method"] == "simple" and metadata["lambda"] == pytest.approx(1e-3)
    fitted = batch_result.items[0].result
    summary = _rows(out / "batch_summary.csv")[0]
    for key in ("resistance", "inductance"):
        assert metadata[key] == getattr(fitted, key) and float(summary[key]) == getattr(fitted, key)
    assert _rows(out / "batch_summary.csv")[1]["resistance"] == ""
    failure = json.loads((out / "missing" / "metadata.json").read_text())
    assert failure["exception_type"] == "EISInputError" and failure["method"] == "simple"
    _labels, header, values = _layout(out / "cell_a" / "drt.csv")
    assert header == ["tau", "gamma"] and len(values) == 300  # ten output times per frequency


def test_a_failed_batch_item_records_the_requested_run_options(spectra, tmp_path, capsys):
    # Its metadata.json holds the requested run options in full, not only {"imaginary": null}.
    first, _, _ = spectra
    title = tmp_path / "title.csv"
    title.write_text("not,a\nspectrum,file\n", encoding="utf-8")
    flags = ["--cv-type", "custom", "--reg-param", "1e-3"]
    out = tmp_path / "out"
    assert cli.main(["batch", str(first), str(title), "--output-dir", str(out), *flags]) == cli.EXIT_BATCH_FAILURE
    capsys.readouterr()
    succeeded, failed = (json.loads((out / name / "metadata.json").read_text()) for name in ("cell_a", "title"))
    assert failed["status"] == "failed" and failed["exception_type"] == "EISInputError" and failed["error"]
    assert failed["run_options"]["cv_type"] == "custom" and failed["run_options"]["reg_param"] == 1e-3
    # The block of a successful item; the imaginary convention of a file that was not read stays the requested one.
    expected = {key: value for key, value in succeeded["run_options"].items() if key != "imaginary_source"}
    assert failed["run_options"] == {**expected, "imaginary": None}

    # A run that fails on a read spectrum (blocked-kf-1se needs 40 frequencies, the file has 30).
    batch_result = api.run_batch(first, cv_type="blocked-kf-1se")
    assert batch_result.options.cv_type == "blocked-kf-1se"
    api.export_batch(batch_result, tmp_path / "short", run_options={"imaginary": None})
    failed = json.loads((tmp_path / "short" / "cell_a" / "metadata.json").read_text())
    assert failed["error"] == "blocked-kf-1se needs at least 40 frequencies; this spectrum has 30."
    assert set(failed["run_options"]) == {*RidgeOptions.__dataclass_fields__, "imaginary", "imaginary_source"}
    assert (failed["run_options"]["cv_type"], failed["run_options"]["imaginary"]) == ("blocked-kf-1se", "Zpp")


@pytest.mark.parametrize(
    "data_used, missing, label, fit_columns",
    [("Im Data", "resistance", "R", ("mu_Z_re", "Z_re_res")), ("Re Data", "inductance", "L", ("mu_Z_im", "Z_im_res"))],
)
def test_a_series_element_the_fitted_part_does_not_determine_is_exported_as_unknown(
    spectra, tmp_path, data_used, missing, label, fit_columns
):
    # The imaginary part does not determine R_inf, nor the real part a fitted L: each is exported as unknown, not 0.
    batch_result = api.run_batch(spectra[0], **FAST, data_used=data_used, induct_used=1)
    fitted = batch_result.items[0].result
    assert np.isnan(getattr(fitted, missing))
    api.export_batch(batch_result, tmp_path / "batch")
    assert json.loads((tmp_path / "batch" / "cell_a" / "metadata.json").read_text())[missing] is None
    assert _rows(tmp_path / "batch" / "batch_summary.csv")[0][missing] == "nan"
    io.export_drt(fitted, tmp_path / "drt.csv")
    labels, header, values = _layout(tmp_path / "drt.csv")
    assert read_table(tmp_path / "drt.csv")[labels.index(label)][1] == "nan"
    assert np.all(np.isnan(values[:, header.index(label)]))
    io.export_eis(fitted, tmp_path / "eis_fit.csv")
    _labels, header, values = _layout(tmp_path / "eis_fit.csv")
    assert all(np.all(np.isnan(values[:, header.index(column)])) for column in fit_columns)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_export_batch_writes_the_bayesian_band_and_the_bht_metadata(spectra, tmp_path):
    first = spectra[0]
    bayesian = api.run_batch(first, method="bayesian", **FAST_BAYES)

    row = api.export_batch(bayesian, tmp_path / "bayes")[0]
    api.export_batch(api.run_batch(first, method="bht", rbf_type="PWL"), tmp_path / "bht")

    _labels, header, values = _layout(tmp_path / "bayes" / "cell_a" / "drt.csv")
    assert header == ["tau", "MAP", "Mean", "Upperbound", "Lowerbound"]
    np.testing.assert_allclose(values[:, 3], bayesian.items[0].result.upper_bound)
    assert row["bayesian_seed"] == 3 and row["bayesian_n_chains"] == 2
    assert sorted(path.name for path in (tmp_path / "bht" / "cell_a").iterdir()) == ["metadata.json"]
    metadata = json.loads((tmp_path / "bht" / "cell_a" / "metadata.json").read_text())
    assert metadata["diagnostics"]["status"] == "ok" and set(metadata["diagnostics"]["scores"]) >= {"s_mu_re"}


def test_export_batch_keeps_existing_folders_and_clears_stale_failures(spectra, tmp_path):
    out = tmp_path / "out"
    (out / "cell_a").mkdir(parents=True)
    (out / "cell_a" / "keep.txt").write_text("user file")
    (out / "failures.csv").write_text("stale")

    api.export_batch(api.run_batch(spectra[0], **FAST), out)

    assert (out / "cell_a" / "keep.txt").read_text() == "user file"
    assert (out / "cell_a_2" / "drt.csv").exists() and not (out / "failures.csv").exists()


def test_export_folder_names_are_safe_and_unique():
    labels = ["C:\\data\\run.csv", "/data/run.csv", "CON.csv", "../..", "a b?.txt", "con.backup.csv", "LPT1.run.txt"]
    names = [path.name for path in batch._output_dirs(Path("/nonexistent-root"), labels)]
    assert names == ["run", "run_2", "CON_file", "eis", "a_b", "con_file.backup", "LPT1_file.run"]


def test_export_batch_uses_writable_names_for_reserved_device_stems(tmp_path):
    result = api.BatchResult(
        (api.BatchItemResult(input="CON.backup.csv", method="simple", status="failed", error="missing input"),)
    )

    row = api.export_batch(result, tmp_path)[0]

    folder = Path(row["output_dir"])
    assert folder.name == "CON_file.backup"
    assert json.loads((folder / "metadata.json").read_text())["error"] == "missing input"


def test_a_peak_item_of_a_batch_writes_the_peak_table_and_no_new_summary_column(results, tmp_path):
    result = results["peak"]
    item = api.BatchItemResult(input="cell.csv", method="peak_analysis", status="succeeded", result=result)
    row = api.export_batch(api.BatchResult((item,)), tmp_path)[0]

    folder = Path(row["output_dir"])
    table = result.peak_table()
    rows = read_table(folder / "drt_peaks.csv")
    assert rows[0] == list(table) and rows[3] == ["tau_s", "Gaussian_1", "Gaussian_2"]
    # The numeric columns, then the seed origin of each peak, last.
    numbers = [column for name, column in table.items() if name != "seed_origin"]
    np.testing.assert_array_equal(np.asarray([row[:-1] for row in rows[1:3]], dtype=float), np.column_stack(numbers))
    assert [row[-1] for row in rows[1:3]] == table["seed_origin"].tolist()
    peaks = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))["diagnostics"]["peaks"]
    np.testing.assert_array_equal([peak["tau_peak_s"] for peak in peaks], table["tau_peak_s"])
    assert [peak["seed_origin"] for peak in peaks] == table["seed_origin"].tolist()
    assert tuple(read_table(tmp_path / "batch_summary.csv")[0]) == batch.SUMMARY_COLUMNS
    _assert_table_bytes(folder / "drt_peaks.csv", byte_order_mark=True)


# The grid state of three Boundary20 fixtures on the legacy grid at lambda = 1e-3: a target inside the grid (C01), one
# pinned to the first node (C06) and a weak one beside 10 Ohm that only the grid comparison sees (C10).
BOUNDARY20_RIDGE = dict(STUDY_OPTIONS, cv_type="custom", reg_param=1e-3, **LEGACY_GRID)
EDGE_PEAK = r"The DRT peaks at tau = .* within 2 basis FWHM of the fastest collocation time"
GRID_COMPARISON = r"^Grid comparison: A refit at the same lambda and basis width"
R_INF_SPREAD = r"R_inf = .* at lambda = .*: its spread"
# The diagnostics that metadata.json gained for the grid; every ridge-based run writes them.
GRID_METADATA_KEYS = {
    "edge_peak",
    "edge_level",
    "suggested_tau_extension",
    "notes",
    "lambda_sensitivity",
    "grid_sensitivity",
}


def _strict_json(path):
    """The JSON of ``path``, refusing the NaN and Infinity that strict JSON has no words for."""

    def refuse(constant):
        raise AssertionError(f"{path} writes {constant}")

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=refuse)


@pytest.fixture(scope="module")
def boundary20_batch(tmp_path_factory):
    with expected_warnings(EDGE_PEAK, GRID_COMPARISON, allowed=(R_INF_SPREAD,)):
        result = api.run_batch([boundary20_spectrum(case) for case in ("C01", "C06", "C10")], **BOUNDARY20_RIDGE)
    out = tmp_path_factory.mktemp("boundary20") / "out"
    rows = api.export_batch(result, out)
    return result, rows, _rows(out / "batch_summary.csv")


def test_metadata_json_records_the_grid_state_of_each_item(boundary20_batch):
    result, rows, _summary = boundary20_batch
    diagnostics = {}
    for case, item, row in zip(("C01", "C06", "C10"), result.items, rows, strict=True):
        simple = item.result
        metadata = _strict_json(Path(row["output_dir"]) / "metadata.json")
        found = diagnostics[case] = metadata["diagnostics"]
        assert GRID_METADATA_KEYS <= set(found)
        assert found["edge_peak"] is simple.edge_peak and found["edge_level"] == list(simple.edge_level)
        assert found["notes"] == list(simple.notes) and found["warnings"] == list(simple.warnings)
        # Every field of the comparison, pairs as lists; the lambda block names the lambda of the requested selector.
        assert set(found["grid_sensitivity"]) == {field.name for field in dataclasses.fields(GridSensitivity)}
        assert found["grid_sensitivity"] == io.json_safe(simple.grid_sensitivity)
        assert found["lambda_sensitivity"] == io.json_safe(dict(simple.lambda_sensitivity))
        selection = found["lambda_selection"]
        assert (selection["requested_method"], selection["effective_method"]) == ("custom", "custom")
        assert selection["requested_lambda"] == selection["lambda"] == 1e-3
    c01, c06, c10 = diagnostics["C01"], diagnostics["C06"], diagnostics["C10"]
    # C01: nothing flagged; the refit is the fit of the run up to the roundoff of its 141 coefficients.
    assert (c01["edge_peak"], c01["suggested_tau_extension"], c01["notes"], c01["warnings"]) == (False, None, [], [])
    assert max(c01["grid_sensitivity"]["moved_fraction"]) <= 10 * 141 * EPS
    assert c01["grid_sensitivity"]["fast_peak_tau"] is None and c01["lambda_sensitivity"]["unstable_peaks"] == []
    # C06: the target piles up at the first node.
    assert c06["edge_peak"] is True and c06["suggested_tau_extension"] == [0.8, 0.0]
    assert c06["edge_level"][0] >= grid_diagnostics.EDGE_LEVEL_MIN_FRACTION
    # C10: no edge flag; the comparison warns, 1.14 % moved (rounded to 0.01 %) and a peak shifted past 0.1 decades.
    grid = c10["grid_sensitivity"]
    assert c10["edge_peak"] is False and grid["level"] == "warning" and c10["suggested_tau_extension"] == [0.8, 0.0]
    assert grid["moved_fraction"][0] == pytest.approx(0.0114, abs=5e-5)
    assert grid["peak_shift_decades"] > grid_diagnostics.GRID_CHECK_PEAK_SHIFT_DECADES
    # Its first-node peak vanishes at 10 lambda: one unstable peak, and its note.
    assert len(c10["lambda_sensitivity"]["unstable_peaks"]) == 1 and len(c10["notes"]) == 1


def test_batch_summary_appends_the_scalar_grid_state(boundary20_batch):
    result, rows, summary = boundary20_batch
    grid_columns = (
        "edge_peak",
        "edge_level_fast",
        "grid_moved_fraction_fast",
        "grid_moved_resistance_fast",
        "grid_peak_shift_decades",
        "unstable_peaks",
        "requested_lambda",
        "n_notes",
    )
    # Appended, then impedance_unit and the series terms after them: the columns before each keep their positions.
    later = ("impedance_unit", "inductance_mode", "discarded_inductive_points", "relative_residual")
    assert batch.SUMMARY_COLUMNS[-len(later) :] == later
    end = -len(later)
    assert batch.GRID_SUMMARY_COLUMNS == grid_columns == batch.SUMMARY_COLUMNS[end - len(grid_columns) : end]
    assert batch.SUMMARY_COLUMNS[: end - len(grid_columns)][-1] == "bayesian_warnings"
    assert tuple(summary[0]) == batch.SUMMARY_COLUMNS
    for item, row, written in zip(result.items, rows, summary, strict=True):
        simple, comparison = item.result, item.result.grid_sensitivity
        shift = comparison.peak_shift_decades
        expected = {
            "edge_peak": str(simple.edge_peak),
            "edge_level_fast": repr(simple.edge_level[0]),
            "grid_moved_fraction_fast": repr(comparison.moved_fraction[0]),
            "grid_moved_resistance_fast": repr(comparison.moved_resistance[0]),
            "grid_peak_shift_decades": "" if shift is None else repr(shift),  # empty without a fast-end peak
            "unstable_peaks": str(len(simple.lambda_sensitivity["unstable_peaks"])),
            "requested_lambda": repr(simple.lambda_selection.requested_lambda),
            "n_notes": str(len(simple.notes)),
        }
        assert {key: written[key] for key in batch.GRID_SUMMARY_COLUMNS} == expected
        assert row["edge_peak"] is simple.edge_peak
    assert [row["edge_peak"] for row in summary] == ["False", "True", "False"]
    assert [row["unstable_peaks"] for row in summary] == ["0", "0", "1"]
    assert summary[0]["grid_peak_shift_decades"] == ""


def test_a_failed_item_leaves_the_grid_columns_empty(spectra, tmp_path):
    api.export_batch(api.run_batch(spectra[2], **FAST, **LEGACY_GRID), tmp_path / "out")
    [row] = _rows(tmp_path / "out" / "batch_summary.csv")
    assert row["status"] == "failed" and {row[key] for key in batch.GRID_SUMMARY_COLUMNS} == {""}


def test_a_batch_item_records_the_unit_of_its_file_also_when_it_fails_after_reading(tmp_path):
    asr = _unit_spectrum(tmp_path / "asr.csv", "Ohm cm2")
    plain = _unit_spectrum(tmp_path / "plain.csv")
    result = api.run_batch([asr, plain, tmp_path / "missing.csv"], **FAST)
    assert [item.impedance_unit for item in result.items] == ["Ω cm²", "Ω", None]
    api.export_batch(result, tmp_path / "out")
    summary = _rows(tmp_path / "out" / "batch_summary.csv")
    assert [row["impedance_unit"] for row in summary] == ["Ω cm²", "Ω", ""]
    assert [row["status"] for row in summary] == ["succeeded", "succeeded", "failed"]
    for name, unit in (("asr", "Ω cm²"), ("plain", "Ω")):
        assert json.loads((tmp_path / "out" / name / "metadata.json").read_text("utf-8"))["impedance_unit"] == unit

    # blocked-kf-1se needs 40 frequencies: the item fails on the spectrum it read, without a result.
    failed = api.run_batch(asr, cv_type="blocked-kf-1se")
    [item] = failed.items
    assert item.status == "failed" and item.result is None and item.impedance_unit == "Ω cm²"
    api.export_batch(failed, tmp_path / "failed")
    assert json.loads((tmp_path / "failed" / "asr" / "metadata.json").read_text("utf-8"))["impedance_unit"] == "Ω cm²"
    for table in ("batch_summary.csv", "failures.csv"):
        [row] = _rows(tmp_path / "failed" / table)
        assert row["impedance_unit"] == "Ω cm²"


def _rc_file(path, unit, points):
    """An RC spectrum of ``points`` frequencies as a CSV file whose header gives the impedance in ``unit``."""
    frequencies = np.logspace(-1.0, 4.0, points)
    impedance = 1.0 + 4.0 / (1.0 + 2j * np.pi * frequencies * 1e-2)
    rows = "".join(f"{f},{z.real},{z.imag}\n" for f, z in zip(frequencies, impedance))
    path.write_text(f"freq,Zreal ({unit}),Zimag ({unit})\n" + rows, encoding="utf-8")
    return path


def _assert_identical(first, second, where="result"):
    """Every field of two results, recursively: arrays and floats bit for bit (NaN equal to NaN)."""
    if dataclasses.is_dataclass(first) and not isinstance(first, type):
        assert type(first) is type(second), where
        for field in dataclasses.fields(first):
            _assert_identical(getattr(first, field.name), getattr(second, field.name), f"{where}.{field.name}")
    elif isinstance(first, dict):
        assert first.keys() == second.keys(), where
        for key in first:
            _assert_identical(first[key], second[key], f"{where}[{key!r}]")
    elif isinstance(first, (list, tuple)):
        assert type(first) is type(second) and len(first) == len(second), where
        for index, (a, b) in enumerate(zip(first, second)):
            _assert_identical(a, b, f"{where}[{index}]")
    elif isinstance(first, (np.ndarray, float, np.floating)):
        assert np.array_equal(first, second, equal_nan=True), where
    else:
        assert first == second, where


def test_a_batch_item_after_a_failed_item_keeps_its_unit_and_equals_the_same_file_run_alone(tmp_path):
    """T2. Three items in three units: the first succeeds, the second is read and then fails, the third succeeds.
    The third keeps the unit of its own file, and its result and its exported files are those of the same file
    run alone, bit for bit."""
    first = _rc_file(tmp_path / "first.csv", "Ohm cm2", 41)
    failing = _rc_file(tmp_path / "failing.csv", "mOhm cm2", 30)  # blocked-kf-1se needs 40 frequencies
    third = _rc_file(tmp_path / "third.csv", "kOhm", 41)  # converted to Ω by 1000
    options = dict(cv_type="blocked-kf-1se")
    trio = api.run_batch([first, failing, third], **options)
    alone = api.run_batch([third], **options)
    assert [item.status for item in trio.items] == ["succeeded", "failed", "succeeded"]
    assert [item.impedance_unit for item in trio.items] == ["Ω cm²", "Ω cm²", "Ω"]
    assert trio.items[2].result.impedance_unit == alone.items[0].result.impedance_unit == "Ω"
    _assert_identical(trio.items[2].result, alone.items[0].result)

    api.export_batch(trio, tmp_path / "trio")
    api.export_batch(alone, tmp_path / "alone")
    exported = sorted(path.name for path in (tmp_path / "alone" / "third").iterdir())
    assert exported == sorted(path.name for path in (tmp_path / "trio" / "third").iterdir())
    for name in exported:
        trio_file, alone_file = tmp_path / "trio" / "third" / name, tmp_path / "alone" / "third" / name
        if name == "metadata.json":  # the time of the export is the only difference
            trio_metadata, alone_metadata = (json.loads(path.read_text("utf-8")) for path in (trio_file, alone_file))
            for metadata in (trio_metadata, alone_metadata):
                del metadata["timestamp"]
            assert trio_metadata == alone_metadata and trio_metadata["impedance_unit"] == "Ω"
        else:
            assert trio_file.read_bytes() == alone_file.read_bytes(), name
    [trio_row] = [row for row in _rows(tmp_path / "trio" / "batch_summary.csv") if row["input_file"] == str(third)]
    [alone_row] = _rows(tmp_path / "alone" / "batch_summary.csv")
    for row, folder in ((trio_row, "trio"), (alone_row, "alone")):  # each batch was exported to its own folder
        assert row.pop("output_dir") == str(tmp_path / folder / "third")
    assert trio_row == alone_row and trio_row["impedance_unit"] == "Ω"


@pytest.mark.parametrize("method", ["bayesian", "peak"])
def test_bayesian_and_peak_exports_carry_the_diagnostics_of_their_ridge_run(method, tmp_path):
    entry = boundary20_spectrum("C10")
    if method == "bayesian":
        with expected_warnings(GRID_COMPARISON, *FEW_DRAWS["required"], allowed=FEW_DRAWS["allowed"]):
            result = api.run_bayesian(entry, **BOUNDARY20_RIDGE, NMC_sample=10, burn_in=2, n_chains=2, seed=3)
    else:
        with expected_warnings(GRID_COMPARISON):
            result = api.run_peak_analysis(entry, **BOUNDARY20_RIDGE, N_peaks=2, peak_method="combine")
    io.export_drt(result, tmp_path / "drt.csv")
    diagnostics = _strict_json(tmp_path / "drt.csv.metadata.json")["diagnostics"]
    simple = result.simple
    expected = io.json_safe(io.ridge_diagnostics(simple, result.warnings))
    assert GRID_METADATA_KEYS <= set(expected) and {key: diagnostics[key] for key in expected} == expected
    assert diagnostics["grid_sensitivity"]["level"] == "warning" and diagnostics["notes"] == list(simple.notes)
    # The method's own diagnostics stay beside them.
    assert {"peak": "peaks", "bayesian": "rhat_max"}[method] in diagnostics


def test_a_bht_export_records_its_own_series_terms(tmp_path):
    # Its R_inf and L_0 are recorded in the diagnostics; the top-level fields stay those of a ridge fit.
    result = api.run_bht_consistency(example_subset(), rbf_type="PWL", **LEGACY_GRID)
    io.export_eis(result, tmp_path / "eis.csv")
    metadata = _strict_json(tmp_path / "eis.csv.metadata.json")
    assert metadata["resistance"] is None and metadata["inductance"] is None
    diagnostics = metadata["diagnostics"]
    assert (diagnostics["resistance"], diagnostics["inductance"]) == (result.resistance, result.inductance)
    assert (diagnostics["resistance_var"], diagnostics["inductance_var"]) == (
        result.resistance_var,
        result.inductance_var,
    )


def test_export_batch_escapes_spreadsheet_formulas_in_the_summary(spectra, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("=HYPERLINK(1).csv").write_text(spectra[0].read_text())

    api.export_batch(api.run_batch("=HYPERLINK(1).csv", **FAST), tmp_path / "out")

    assert _rows(tmp_path / "out" / "batch_summary.csv")[0]["input_file"].startswith("'=")


def test_export_batch_rejects_foreign_results_and_reports_unwritable_roots(spectra, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    with pytest.raises(TypeError):
        api.export_batch(SimpleNamespace(items=()), tmp_path)
    with pytest.raises(ExportError):
        api.export_batch(api.run_batch(spectra[0], **FAST), blocker / "out")


def test_write_json_failure_keeps_the_previous_file(tmp_path, monkeypatch):
    target = tmp_path / "metadata.json"
    target.write_text('{"status": "old"}\n')

    def fail_replace(source, destination):
        raise OSError("injected replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(ExportError, match="injected replace failure"):
        io.write_json(target, {"status": "new"})

    assert json.loads(target.read_text()) == {"status": "old"}
    assert [path.name for path in tmp_path.iterdir()] == ["metadata.json"]


def test_write_json_accepts_a_long_valid_filename(tmp_path):
    target = tmp_path / ("a" * 235 + ".json")
    # MAX_PATH and the limit on one path component are separate on Windows.
    accessible = Path(io._extended_length_path(str(target))) if sys.platform == "win32" else target
    accessible.write_text('{"status": "old"}')

    io.write_json(target, {"status": "new"})

    assert json.loads(accessible.read_text()) == {"status": "new"}
    assert [path.name for path in tmp_path.iterdir()] == [target.name]


def test_os_errors_are_reported_with_their_path_as_typed():
    # str(error) shows the path through repr: 'C:\\data\\cell 1.csv'
    error = PermissionError(13, "Permission denied", r"C:\data\cell 1.csv")
    assert io.os_error_text(error) == r"Permission denied: 'C:\data\cell 1.csv'."
    assert io.os_error_text(error, path=False) == "Permission denied."
    unc = FileNotFoundError(2, "No such file or directory", r"\\server\share\Zelle Größe 1.csv")
    assert io.os_error_text(unc) == r"No such file or directory: '\\server\share\Zelle Größe 1.csv'."
    assert io.os_error_text(OSError("disk full")) == "disk full."
    assert io.os_error_text(OSError()) == "OSError."


def test_only_a_permission_error_on_an_existing_file_suggests_another_program(tmp_path):
    held = tmp_path / "drt.csv"
    held.write_text("x")
    hint = " Close the file if another program, such as Excel, has it open." if sys.platform == "win32" else ""
    assert io.os_error_text(PermissionError(13, "Permission denied", str(held)), path=False) == (
        "Permission denied." + hint
    )
    # os.replace names the temporary file first and the file it could not replace second.
    replaced = PermissionError(13, "Access is denied", str(tmp_path / ".drt.tmp"), 5, str(held))
    assert io.os_error_text(replaced) == f"Access is denied: '{held}'." + hint
    # A folder without write permission: the file named does not exist yet, so no program holds it.
    for error in (
        PermissionError(13, "Permission denied", str(tmp_path / "new.csv")),
        PermissionError(13, "Access is denied", str(tmp_path / ".new.tmp"), 5, str(tmp_path / "new.csv")),
        PermissionError(13, "Permission denied", str(tmp_path)),  # a folder where a file was expected
        PermissionError(13, "Permission denied"),
        PermissionError("not allowed"),
    ):
        assert "another program" not in io.os_error_text(error)


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------


def _run_module(*arguments, cwd=ROOT):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    command = [sys.executable, "-B", "-m", *arguments]
    return subprocess.run(command, capture_output=True, text=True, env=env, cwd=str(cwd), timeout=300)


def _fake_gui(monkeypatch, *, launch_gui=None, import_error=None):
    # Through the module's namespace: getattr or hasattr on the package would import the real GUI, and PyQt5.
    if import_error is None:
        monkeypatch.setitem(vars(pyDRTtools), "GUI", SimpleNamespace(launch_gui=launch_gui))
        return
    monkeypatch.delitem(vars(pyDRTtools), "GUI", raising=False)
    monkeypatch.delitem(sys.modules, "pyDRTtools.GUI", raising=False)
    monkeypatch.setattr(pyDRTtools, "__getattr__", lambda name: (_ for _ in ()).throw(import_error))
    # Every GUI dependency counts as installed, whether or not PyQt5 is, unless a test stubs find_spec again.
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace(name=name))


def test_cli_sigma_n_help_states_its_unit(capsys):
    parser, _ = cli._build_parser()
    commands = [
        name
        for action in parser._subparsers._group_actions
        for name, subparser in action.choices.items()
        if any("--sigma-n" in option.option_strings for option in subparser._actions)
    ]
    assert commands == ["batch"]
    for command in commands:
        assert cli.main([command, "--help"]) == cli.EXIT_OK
        text = " ".join(capsys.readouterr().out.split())
        assert "in the impedance unit after the import's conversion" in text and "is not converted" in text


def test_cli_version_help_and_about(capsys):
    assert cli.main(["--version"]) == cli.EXIT_OK
    assert capsys.readouterr().out == f"pyDRTtools {__version__}\n"
    assert cli.main(["--help"]) == cli.EXIT_OK and "usage: pyDRTtools" in capsys.readouterr().out
    assert cli.main(["--about"]) == cli.EXIT_OK
    lines = dict(line.split(": ", 1) for line in capsys.readouterr().out.splitlines())
    assert lines["pyDRTtools"] == __version__ and lines["numpy"] == np.__version__
    assert cli.main(["--no-such-flag"]) == cli.EXIT_USAGE_ERROR


@pytest.mark.parametrize("module", ["pyDRTtools", "pyDRTtools.cli"])
def test_python_dash_m_runs_the_cli(module):
    completed = _run_module(module, "--version")
    assert (completed.returncode, completed.stdout, completed.stderr) == (0, f"pyDRTtools {__version__}\n", "")


def _batch_with_output_encoding(source, tmp_path, encoding):
    command = [sys.executable, "-B", "-m", "pyDRTtools", "batch", str(source), "--output-dir", str(tmp_path / "out")]
    command += ["--cv-type", "custom", "--reg-param", "1e-3"]
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING=encoding)
    env.pop("PYTHONUTF8", None)
    return subprocess.run(command, capture_output=True, env=env, cwd=tmp_path, timeout=300)


# On Windows, output into a pipe or a file is encoded with the ANSI code page, which has no Greek or CJK letters,
# and its error handler can be "surrogateescape" rather than "strict": printing such a letter can raise a
# UnicodeEncodeError after the batch has finished. These two encodings stand for it everywhere.
OUTPUT_ENCODINGS = ["ascii", "cp1252:surrogateescape"]


@pytest.mark.parametrize("encoding", OUTPUT_ENCODINGS)
def test_a_file_name_the_output_encoding_cannot_hold_is_printed_escaped(tmp_path, encoding):
    source = tmp_path / "zarc_Ω_数据.csv"
    source.write_bytes(EXAMPLE.read_bytes())
    done = _batch_with_output_encoding(source, tmp_path, encoding)
    assert done.returncode == cli.EXIT_OK, done.stderr.decode("ascii", "replace")
    assert b"zarc_\\u03a9_\\u6570\\u636e.csv: lambda = 0.001 (custom)" in done.stdout


@pytest.mark.parametrize("encoding", OUTPUT_ENCODINGS)
def test_a_unit_warning_the_output_encoding_cannot_hold_is_printed_escaped(tmp_path, encoding):
    # The warning of a unit on one column names the unit with its symbol ("takes mΩ for both columns").
    rows = EXAMPLE.read_text(encoding="utf-8").splitlines()[1:]
    source = tmp_path / "one_sided.csv"
    source.write_text("\n".join(["freq,Zreal (mOhm),Zimag", *rows]) + "\n", encoding="utf-8")
    done = _batch_with_output_encoding(source, tmp_path, encoding)
    assert done.returncode == cli.EXIT_OK, done.stderr.decode("ascii", "replace")
    assert b"takes m\\u03a9 for both columns and converts both to \\u03a9" in done.stdout
    assert b"processed 1 file: 1 succeeded (1 with warnings), 0 failed" in done.stdout


@pytest.mark.parametrize(
    ("failure", "launch", "code", "text"),
    [
        (ModuleNotFoundError("blocked", name="PyQt5.QtWidgets"), None, cli.EXIT_GUI_IMPORT_ERROR, "PyQt5"),
        (ModuleNotFoundError("blocked", name="matplotlib.pyplot"), None, cli.EXIT_GUI_IMPORT_ERROR, "Matplotlib"),
        (OSError("shared library unavailable"), None, cli.EXIT_GUI_RUNTIME_ERROR, "shared library unavailable"),
        (None, RuntimeError("no display"), cli.EXIT_GUI_RUNTIME_ERROR, "no display"),
        (
            None,
            FileNotFoundError(2, "No such file or directory", r"C:\Qt\plugins\qwindows.dll"),
            cli.EXIT_GUI_RUNTIME_ERROR,
            r"failed to start: No such file or directory: 'C:\Qt\plugins\qwindows.dll'.",
        ),
        (None, None, cli.EXIT_OK, ""),
    ],
)
def test_cli_gui_launch_outcomes(monkeypatch, capsys, failure, launch, code, text):
    def launch_gui():
        if launch is not None:
            raise launch

    _fake_gui(monkeypatch, launch_gui=launch_gui, import_error=failure)
    assert cli.main([]) == code
    assert text in capsys.readouterr().err


def test_cli_names_every_missing_gui_dependency(monkeypatch, capsys):
    _fake_gui(monkeypatch, import_error=ModuleNotFoundError("blocked", name="matplotlib"))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert cli.main([]) == cli.EXIT_GUI_IMPORT_ERROR
    err = capsys.readouterr().err
    assert "PyQt5" in err and "Matplotlib" in err


@pytest.mark.parametrize("failure", [ImportError("internal", name="pyDRTtools.helper"), NameError("bug")])
def test_cli_propagates_unexpected_gui_errors(monkeypatch, failure):
    if isinstance(failure, ImportError):
        _fake_gui(monkeypatch, import_error=failure)
    else:
        _fake_gui(monkeypatch, launch_gui=lambda: (_ for _ in ()).throw(failure))
    with pytest.raises(type(failure)) as caught:
        cli.main([])
    assert caught.value is failure


def test_cli_batch_maps_every_flag_to_run_batch(monkeypatch, tmp_path):
    captured = {}

    def fake_run_batch(inputs, **kwargs):
        captured.update(kwargs, inputs=inputs)
        return api.BatchResult(())

    monkeypatch.setattr(api, "run_batch", fake_run_batch)
    monkeypatch.setattr(batch, "export_batch", lambda result, out, run_options: captured.update(extra=run_options))
    arguments = ["batch", "a.csv", "--output-dir", str(tmp_path), "--method", "bayesian", "--imaginary", "minus-Zpp"]
    arguments += ["--rbf-type", "C2 Matern", "--der-used", "2nd order", "--induct-used", "0", "--sigma-n", "1,2"]
    arguments += ["--chains", "3", "--seed", "5", "--nmc-sample", "40"]
    arguments += ["--burn-in", "10", "--tau-extension", "1", "0.5"]  # checked before the output folder is made
    arguments += ["--tau-mode", "1/(2pi f)"]

    assert cli.main(arguments) == cli.EXIT_OK
    assert captured["inputs"] == ["a.csv"] and captured["method"] == "bayesian"
    assert captured["imaginary"] == "-Zpp" and captured["extra"] == {"imaginary": "-Zpp"}
    assert captured["rbf_type"] == "C2 Matern" and captured["der_used"] == "2nd order"
    assert (captured["induct_used"], captured["sigma_n"]) == (0, (1.0, 2.0))
    assert "rbf_forward_window" not in captured
    assert (captured["n_chains"], captured["seed"], captured["NMC_sample"], captured["burn_in"]) == (3, 5, 40, 10)
    assert captured["tau_extension"] == (1.0, 0.5) and captured["tau_mode"] == "1/(2pi f)"
    assert "cv_type" not in captured


@pytest.mark.parametrize(
    ("flags", "sigma_n"),
    [(["--sigma-n", "0.1"], 0.1), (["--sigma-n", "1,2"], (1.0, 2.0)), (["--sigma-n=1,2"], (1.0, 2.0))],
)
def test_cli_sigma_n_before_the_inputs_leaves_them_inputs(monkeypatch, tmp_path, flags, sigma_n):
    captured = {}

    def fake_run_batch(inputs, **kwargs):
        captured.update(kwargs, inputs=inputs)
        return api.BatchResult(())

    monkeypatch.setattr(api, "run_batch", fake_run_batch)
    monkeypatch.setattr(batch, "export_batch", lambda result, out, run_options: None)

    assert cli.main(["batch", *flags, "a.csv", "b.txt", "--output-dir", str(tmp_path)]) == cli.EXIT_OK
    assert captured["inputs"] == ["a.csv", "b.txt"] and captured["sigma_n"] == sigma_n


@pytest.mark.parametrize(
    ("between", "sigma_n"),
    [
        (["--output-dir", "OUT"], None),
        (["--sigma-n", "0.1"], 0.1),
        (["--sigma-n=0.1,0.2"], (0.1, 0.2)),
        (["--sigma", "0.1,0.2"], (0.1, 0.2)),
        (["--tau-extension", "1", "0"], None),
    ],
)
def test_cli_batch_options_between_the_inputs_leave_them_inputs(monkeypatch, tmp_path, between, sigma_n):
    captured = {}

    def fake_run_batch(inputs, **kwargs):
        captured.update(kwargs, inputs=inputs)
        return api.BatchResult(())

    monkeypatch.setattr(api, "run_batch", fake_run_batch)
    monkeypatch.setattr(batch, "export_batch", lambda result, out, run_options: captured.update(out=out))
    out = str(tmp_path)
    arguments = ["batch", "a.csv", *(out if token == "OUT" else token for token in between), "b.txt"]
    arguments += [] if "OUT" in between else ["--output-dir", out]

    assert cli.main(arguments) == cli.EXIT_OK
    assert captured["inputs"] == ["a.csv", "b.txt"] and captured["out"] == out
    assert captured.get("sigma_n") == sigma_n


def test_cli_batch_usage_errors_show_the_batch_usage(capsys):
    assert cli.main(["batch", "a.csv", "--output-dir", "out", "--no-such-flag"]) == cli.EXIT_USAGE_ERROR
    assert "usage: pyDRTtools batch" in capsys.readouterr().err


def test_cli_batch_runs_reports_failures_and_writes_outputs(spectra, tmp_path, capsys):
    first, _, missing = spectra
    arguments = ["batch", str(first), str(missing), "--output-dir", str(tmp_path / "out"), "--cv-type", "custom"]

    assert cli.main(arguments) == cli.EXIT_BATCH_FAILURE
    captured = capsys.readouterr()
    assert "processed 2 files: 1 succeeded, 1 failed" in captured.out
    assert f"FAILED {missing}" in captured.err
    # The same batch into another folder (the later --output-dir counts), with its failure allowed.
    assert cli.main([*arguments, "--output-dir", str(tmp_path / "again"), "--allow-failures"]) == cli.EXIT_OK
    for folder in ("out", "again"):
        assert (tmp_path / folder / "cell_a" / "drt.csv").exists()


def _wrong_sign_example(folder):
    """The example spectrum without its header and with Z'' negated: most imaginary values are positive."""
    rows = [line.split(",") for line in EXAMPLE.read_text(encoding="utf-8").splitlines()[1:] if line]
    path = folder / "pos_noheader.csv"
    path.write_text("".join(f"{f},{re},{-float(im)!r}\n" for f, re, im in rows), encoding="utf-8")
    return path


def test_batch_summary_lists_the_warnings_of_a_simple_item(tmp_path):
    # batch_summary.csv has a warnings column for every method, not only the Bayesian one. The example raises no
    # warning, on the default grid as on the legacy one: its grid comparison is a note there.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = api.run_batch([_wrong_sign_example(tmp_path), EXAMPLE], **FAST)
    rows = _rows(Path(batch.export_batch(result, tmp_path / "out")[0]["output_dir"]).parent / "batch_summary.csv")
    assert [row["status"] for row in rows] == ["succeeded", "succeeded"]
    assert "Most imaginary" in rows[0]["warnings"] and rows[1]["warnings"] == ""


def test_batch_summary_lists_the_warning_of_a_unit_on_one_column(tmp_path):
    """The warning of the import reaches the item and the summary like the sign warning above."""
    path = tmp_path / "asr.csv"
    lines = EXAMPLE.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(["Freq,Real (Ohm cm2),Imag", *lines[1:]]) + "\n", encoding="utf-8")
    with expected_warnings(r"gives a unit of impedance on the real column only: 'Real \(Ohm cm2\)'"):
        result = api.run_batch([path, EXAMPLE], **FAST)
    (item, plain) = result.items
    assert item.result.impedance_unit == "Ω cm²" and plain.warnings == ()
    assert [text for text in item.warnings if "on the real column only" in text] == list(item.warnings[:1])
    rows = _rows(Path(batch.export_batch(result, tmp_path / "out")[0]["output_dir"]).parent / "batch_summary.csv")
    assert "on the real column only" in rows[0]["warnings"] and rows[1]["warnings"] == ""


def test_batch_summary_lists_a_bayesian_convergence_warning_in_both_columns(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = api.run_batch([EXAMPLE], method="bayesian", **FAST_BAYES)
    (row,) = _rows(Path(batch.export_batch(result, tmp_path / "out")[0]["output_dir"]).parent / "batch_summary.csv")
    assert "Bulk ESS is" in row["bayesian_warnings"] and "Bulk ESS is" in row["warnings"]


def test_module_cli_names_the_file_of_each_warning_and_counts_them(tmp_path):
    # Each warning is reported with its file, not once on stderr as "<frozen runpy>:88: UserWarning: ...".
    # On the default grid the example raises no warning: its grid comparison is a note.
    wrong = _wrong_sign_example(tmp_path)
    completed = _run_module(
        "pyDRTtools", "batch", str(wrong), str(EXAMPLE), "--output-dir", str(tmp_path / "out"),
        "--cv-type", "custom", "--reg-param", "1e-3", cwd=tmp_path,
    )  # fmt: skip
    assert completed.returncode == cli.EXIT_OK, completed.stderr
    lines = completed.stdout.splitlines()
    assert any("WARNING" in line and wrong.name in line and "Most imaginary" in line for line in lines)
    assert not any("WARNING" in line and EXAMPLE.name in line for line in lines)
    assert lines[-1] == "processed 2 files: 2 succeeded (1 with warnings), 0 failed"
    assert "Most imaginary" not in completed.stderr


def test_cli_batch_tau_mode_runs_on_the_1_over_2_pi_f_grid_and_records_it(spectra, tmp_path, capsys):
    first = spectra[0]
    out = tmp_path / "out"
    # The unextended grid tau = 1/(2 pi f), DRTtools' 'characteristic_time': the mode alone keeps the default extension.
    arguments = ["batch", str(first), "--output-dir", str(out), "--cv-type", "custom", "--tau-mode", "1/(2pi f)"]
    arguments += ["--tau-extension", "0", "0"]
    assert cli.main(arguments) == cli.EXIT_OK
    capsys.readouterr()
    expected = api.run_simple(first, cv_type="custom", tau_mode="1/(2pi f)", tau_extension=(0, 0))
    np.testing.assert_allclose(expected.tau, 1.0 / (2.0 * np.pi * expected.frequency))
    _labels, header, values = _layout(out / "cell_a" / "drt.csv")
    assert header == ["tau", "gamma"]
    np.testing.assert_array_equal(values[:, 0], expected.out_tau)
    np.testing.assert_array_equal(values[:, 1], expected.gamma)
    # Not the output times of the 1/f grid of the same size.
    assert not np.allclose(values[:, 0], api.run_simple(first, cv_type="custom", **LEGACY_GRID).out_tau)
    metadata = json.loads((out / "cell_a" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["run_options"]["tau_mode"] == "1/(2pi f)"
    assert metadata["run_options"]["tau_extension"] == [0, 0]


def test_cli_batch_takes_the_drttools_spellings_and_records_the_option_values(spectra, tmp_path, capsys):
    first = spectra[0]
    out = tmp_path / "out"
    arguments = ["batch", str(first), "--output-dir", str(out), "--cv-type", "custom"]
    arguments += ["--rbf-type", "Piecewise linear", "--der-used", "2nd-order L2"]
    assert cli.main(arguments) == cli.EXIT_OK
    capsys.readouterr()
    expected = api.run_simple(first, cv_type="custom", rbf_type="PWL", der_used="2nd order")
    _labels, _header, values = _layout(out / "cell_a" / "drt.csv")
    np.testing.assert_array_equal(values[:, 1], expected.gamma)
    metadata = json.loads((out / "cell_a" / "metadata.json").read_text(encoding="utf-8"))
    assert (metadata["run_options"]["rbf_type"], metadata["run_options"]["der_used"]) == ("PWL", "2nd order")


def test_cli_batch_names_the_option_values_of_an_unknown_spelling(spectra, tmp_path, capsys):
    arguments = ["batch", str(spectra[0]), "--output-dir", str(tmp_path / "out"), "--der-used", "1st-Order"]
    assert cli.main(arguments) == cli.EXIT_USAGE_ERROR
    assert "der_used must be '0th order'" in capsys.readouterr().err


def test_cli_batch_stopped_by_ctrl_c_keeps_the_finished_files_and_returns_130(spectra, tmp_path, capsys, monkeypatch):
    first, second, _ = spectra
    out = tmp_path / "out"
    _fail_the_second_preparation(monkeypatch, KeyboardInterrupt())
    arguments = ["batch", str(first), str(second), str(first), "--output-dir", str(out), "--cv-type", "custom"]

    assert cli.main(arguments) == cli.EXIT_INTERRUPTED == 130
    captured = capsys.readouterr()
    assert f"pyDRTtools batch: stopped after 1 of 3 files; their results are in {out}" in captured.err
    assert "processed" not in captured.out
    assert [row["input_file"] for row in _rows(out / "batch_summary.csv")] == [str(first)]
    assert sorted(path.name for path in out.iterdir()) == ["batch_summary.csv", "cell_a"]
    _labels, header, values = _layout(out / "cell_a" / "drt.csv")
    assert header == ["tau", "gamma"]
    np.testing.assert_array_equal(values[:, 1], api.run_simple(first, cv_type="custom").gamma)


def test_cli_batch_stopped_by_an_unexpected_error_exports_the_finished_files_and_reraises_it(
    spectra, tmp_path, capsys, monkeypatch
):
    first, second, _ = spectra
    out = tmp_path / "out"
    failure = TypeError("programming error")
    _fail_the_second_preparation(monkeypatch, failure)
    with pytest.raises(TypeError) as caught:
        cli.main(["batch", str(first), str(second), "--output-dir", str(out), "--cv-type", "custom"])
    assert caught.value is failure
    assert "stopped after 1 of 2 files" in capsys.readouterr().err
    assert [row["input_file"] for row in _rows(out / "batch_summary.csv")] == [str(first)]


def test_cli_batch_stopped_in_its_first_file_writes_no_table(spectra, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ridge_core, "prepare_ridge_system", lambda *args, **kwargs: _raise(KeyboardInterrupt()))
    out = tmp_path / "out"
    code = cli.main(["batch", str(spectra[0]), str(spectra[1]), "--output-dir", str(out), "--cv-type", "custom"])
    assert code == cli.EXIT_INTERRUPTED
    assert "stopped after" not in capsys.readouterr().err and not list(out.iterdir())


def test_cli_imaginary_flag_reads_a_minus_zpp_column_as_the_same_spectrum(tmp_path, capsys):
    # The example with the sign of its imaginary column changed, as instruments that export -Z'' write it.
    example = api.load_eis_file(EXAMPLE)
    flipped = tmp_path / "minus_zpp.csv"
    rows = zip(example.freq, example.Z_prime, -example.Z_double_prime)
    # 17 significant digits read back as the same double.
    text = "Freq,Real,Imag\n" + "".join(f"{f:.17g},{re:.17g},{im:.17g}\n" for f, re, im in rows)
    flipped.write_text(text, encoding="utf-8")
    common = ["--cv-type", "custom", "--reg-param", "1e-3"]
    assert cli.main(["batch", str(EXAMPLE), "--output-dir", str(tmp_path / "signed"), *common]) == cli.EXIT_OK
    flags = ["--imaginary", "minus-Zpp", *common]
    assert cli.main(["batch", str(flipped), "--output-dir", str(tmp_path / "minus"), *flags]) == cli.EXIT_OK
    capsys.readouterr()

    for table in ("drt.csv", "eis_fit.csv"):
        signed = _layout(tmp_path / "signed" / "1ZARC" / table)
        minus = _layout(tmp_path / "minus" / "minus_zpp" / table)
        assert signed[:2] == minus[:2]
        np.testing.assert_array_equal(minus[2], signed[2], err_msg=table)
    assert _layout(tmp_path / "signed" / "1ZARC" / "drt.csv")[2][:, 1].max() > 0.0
    metadata = json.loads((tmp_path / "minus" / "minus_zpp" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["run_options"]["imaginary"] == "-Zpp"
    # Read as signed Z'' instead, the flipped column is an arc that no nonnegative DRT has: the imaginary residual
    # is 27 ohm, more than the arc's 18 ohm, against 0.15 ohm (three times the 0.05 ohm noise) with the flag.
    # The command line names the file of the warning on standard output instead of showing the Python warning.
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        assert cli.main(["batch", str(flipped), "--output-dir", str(tmp_path / "wrong"), *common]) == cli.EXIT_OK
    captured = capsys.readouterr()
    assert f"WARNING {flipped}: Most imaginary impedance values are positive" in captured.out
    assert "Most imaginary" not in captured.err
    arc = np.max(np.abs(example.Z_double_prime))
    residual = {
        name: np.max(np.abs(_layout(tmp_path / name / "minus_zpp" / "eis_fit.csv")[2][:, 4]))
        for name in ("minus", "wrong")
    }
    assert residual["minus"] < 0.05 * arc and residual["wrong"] > 0.5 * arc


def test_cli_auto_imaginary_takes_the_sign_from_the_header_and_records_it(tmp_path, capsys):
    example = api.load_eis_file(EXAMPLE)
    marked = tmp_path / "marked.csv"
    rows = zip(example.freq, example.Z_prime, -example.Z_double_prime)
    text = "freq_Hz, Z' (Ohm), -Z'' (Ohm)\n" + "".join(f"{f:.17g},{re:.17g},{im:.17g}\n" for f, re, im in rows)
    marked.write_text(text, encoding="utf-8")
    common = ["--cv-type", "custom", "--reg-param", "1e-3"]
    out = tmp_path / "auto"
    assert cli.main(["batch", str(EXAMPLE), str(marked), "--output-dir", str(out), *common]) == cli.EXIT_OK
    capsys.readouterr()

    for table in ("drt.csv", "eis_fit.csv"):
        np.testing.assert_array_equal(_layout(out / "marked" / table)[2], _layout(out / "1ZARC" / table)[2])
    recorded = {
        name: json.loads((out / name / "metadata.json").read_text(encoding="utf-8"))["run_options"]
        for name in ("1ZARC", "marked")
    }
    assert (recorded["marked"]["imaginary"], recorded["marked"]["imaginary_source"]) == ("-Zpp", "header")
    assert (recorded["1ZARC"]["imaginary"], recorded["1ZARC"]["imaginary_source"]) == ("Zpp", "default")
    # A text cell that starts with '-' gets the apostrophe that keeps a spreadsheet from reading a formula.
    assert [row["imaginary"] for row in _rows(out / "batch_summary.csv")] == ["Zpp", "'-Zpp"]

    # Zpp contradicts the header: the item fails and names the column.
    flags = ["--imaginary", "Zpp", *common]
    assert cli.main(["batch", str(marked), "--output-dir", str(tmp_path / "zpp"), *flags]) == cli.EXIT_BATCH_FAILURE
    capsys.readouterr()
    [row] = _rows(tmp_path / "zpp" / "batch_summary.csv")
    assert row["status"] == "failed" and row["exception_type"] == "EISInputError" and row["imaginary"] == ""
    assert "\"-Z'' (Ohm)\"" in row["error"] and "imaginary='Zpp'" in row["error"]


def test_cli_batch_expands_a_quoted_pattern(spectra, tmp_path, capsys):
    # cmd.exe and PowerShell pass a pattern on unexpanded; quoted, it arrives like that in every shell.
    first, second, _ = spectra
    arguments = ["batch", str(tmp_path / "*.csv"), "--output-dir", str(tmp_path / "out"), "--cv-type", "custom"]
    assert cli.main(arguments) == cli.EXIT_OK
    assert [row["input_file"] for row in _rows(tmp_path / "out" / "batch_summary.csv")] == [str(first), str(second)]

    # an existing file is taken literally, although [1] would also be a pattern matching a1.csv
    literal = tmp_path / "set" / "a[1].csv"
    literal.parent.mkdir()
    for name in ("a[1].csv", "a1.csv"):
        (literal.parent / name).write_text(first.read_text(), encoding="utf-8")
    arguments = ["batch", str(literal), "--output-dir", str(tmp_path / "literal"), "--cv-type", "custom"]
    assert cli.main(arguments) == cli.EXIT_OK
    assert [row["input_file"] for row in _rows(tmp_path / "literal" / "batch_summary.csv")] == [str(literal)]

    # a pattern that matches nothing is passed on, so the error names it
    nothing = str(tmp_path / "*.dat")
    capsys.readouterr()
    assert cli.main(["batch", nothing, "--output-dir", str(tmp_path / "none")]) == cli.EXIT_BATCH_FAILURE
    assert f"FAILED {nothing}" in capsys.readouterr().err


def test_cli_batch_pattern_stands_for_files_below_a_folder_taken_as_typed(spectra, tmp_path, capsys):
    first, second, _ = spectra
    # a folder that the pattern also matches is not an input
    (tmp_path / "folder").mkdir()
    arguments = ["batch", str(tmp_path / "*"), "--output-dir", str(tmp_path / "out"), "--cv-type", "custom"]
    assert cli.main(arguments) == cli.EXIT_OK
    assert [row["input_file"] for row in _rows(tmp_path / "out" / "batch_summary.csv")] == [str(first), str(second)]

    # a pattern that matches folders only is passed on, so the error names it
    only_folders = str(tmp_path / "fold*")
    capsys.readouterr()
    assert cli.main(["batch", only_folders, "--output-dir", str(tmp_path / "none")]) == cli.EXIT_BATCH_FAILURE
    assert f"FAILED {only_folders}" in capsys.readouterr().err

    # the folder exists as typed, so its [old] is no character class; run o would match it as one
    bracket = tmp_path / "run [old]"
    for folder in (bracket, tmp_path / "run o"):
        folder.mkdir()
        (folder / "cell.csv").write_text(first.read_text(), encoding="utf-8")
    arguments = ["batch", str(bracket / "*.csv"), "--output-dir", str(tmp_path / "bracket"), "--cv-type", "custom"]
    assert cli.main(arguments) == cli.EXIT_OK
    rows = _rows(tmp_path / "bracket" / "batch_summary.csv")
    assert [row["input_file"] for row in rows] == [str(bracket / "cell.csv")]


@pytest.mark.parametrize(
    "flags",
    [
        ["--cv-type", "bogus"],
        ["--induct-used", "5"],
        ["--sigma-n", "1,2,3"],
        ["--sigma-n", "1", "2"],
        ["--sigma-n", "-1"],
        ["--chains", "2"],
        ["--burn-in", "10", "--seed", "3"],
        ["--der-used", "3rd order"],
        ["--method", "bayesian", "--nmc-sample", "4", "--burn-in", "2"],
        ["--reg-param", "1e-3"],
        ["--cv-type", "GCV", "--reg-param", "1e-3"],
        ["--tau-extension", "10.5", "0"],
        ["--tau-extension", "0", "11"],
        ["--tau-grid", "1e-6", "1e-6", "11"],
        ["--tau-grid", "1e-6", "1", "11", "--tau-extension", "1", "0"],
        ["--tau-mode", "1/(2pi f)", "--tau-grid", "1e-6", "1", "11"],
        ["--tau-mode", "bogus"],
    ],
)
def test_cli_invalid_options_are_usage_errors_without_traceback(spectra, tmp_path, capsys, flags):
    out = tmp_path / "out"
    assert cli.main(["batch", str(spectra[0]), "--output-dir", str(out), *flags]) == cli.EXIT_USAGE_ERROR
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err and "error" in captured.err
    assert not out.exists()


@pytest.mark.parametrize("count", ["nan", "inf", "1.5", "2001"])
def test_cli_tau_grid_needs_a_whole_count_from_2_to_2000(tmp_path, capsys, count):
    out = tmp_path / "out"
    arguments = ["batch", str(EXAMPLE), "--output-dir", str(out), "--cv-type", "custom", "--reg-param", "1e-3"]
    assert cli.main([*arguments, "--tau-grid", "1e-6", "1e2", count]) == cli.EXIT_USAGE_ERROR
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err and "a whole number N from 2 to 2000" in captured.err
    assert not out.exists()


def test_cli_tau_grid_takes_up_to_2000_finite_timescales():
    np.testing.assert_allclose(cli._log_tau_grid(1e-6, 1e2, 2000.0), np.geomspace(1e-6, 1e2, 2000), rtol=1e-15)
    for bad in ((float("nan"), 1e2, 11.0), (1e-6, float("inf"), 11.0)):
        with pytest.raises(OptionError, match="finite"):
            cli._log_tau_grid(*bad)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--sigma-n", "1", "2", "a.csv"],
        ["a.csv", "--sigma-n", "1", "2"],
        ["--sigma-n=1", "2", "a.csv"],
        ["--si", "1", "2", "a.csv"],
    ],
)
def test_cli_space_separated_sigma_n_is_refused(monkeypatch, tmp_path, capsys, arguments):
    monkeypatch.setattr(api, "run_batch", lambda *args, **kwargs: pytest.fail("the batch ran"))
    out = tmp_path / "out"
    assert cli.main(["batch", *arguments, "--output-dir", str(out)]) == cli.EXIT_USAGE_ERROR
    err = capsys.readouterr().err
    assert "input '2' is a number" in err and "'--sigma-n 1,2'" in err and "is not available;" in err
    assert not out.exists()


def test_cli_batch_counts_one_file_in_the_singular(spectra, tmp_path, capsys):
    arguments = ["batch", str(spectra[2]), "--output-dir", str(tmp_path / "out")]

    assert cli.main(arguments) == cli.EXIT_BATCH_FAILURE
    assert "processed 1 file: 0 succeeded, 1 failed" in capsys.readouterr().out


def test_cli_unwritable_output_is_an_infrastructure_error_before_any_run(spectra, tmp_path, capsys, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setattr(api, "run_batch", lambda *args, **kwargs: pytest.fail("the batch ran"))
    code = cli.main(["batch", str(spectra[0]), "--output-dir", str(blocker / "out"), "--cv-type", "custom"])
    assert code == cli.EXIT_BATCH_INFRASTRUCTURE_ERROR
    assert "batch infrastructure error" in capsys.readouterr().err


def test_module_cli_bayesian_run_writes_the_band_and_prints_the_summary(tmp_path):
    completed = _run_module(
        "pyDRTtools", "batch", str(EXAMPLE), "--output-dir", str(tmp_path / "out"),
        "--method", "bayesian", "--nmc-sample", "20", "--burn-in", "4", "--chains", "2", "--seed", "1",
        cwd=tmp_path,
    )  # fmt: skip
    assert completed.returncode == cli.EXIT_OK, completed.stderr
    assert "R-hat" in completed.stdout and "processed 1 file: 1 succeeded" in completed.stdout
    with open(tmp_path / "out" / "1ZARC" / "drt.csv", newline="") as handle:
        assert ["tau", "MAP", "Mean", "Upperbound", "Lowerbound"] in list(csv.reader(handle))


def _inductive_zarc_file(tmp_path):
    """The ZARC of the inductive-tail checks with 20 uH in series and 0.1 % seeded noise: 26 points have Z'' > 0."""
    rng = np.random.default_rng(3)
    freq = np.logspace(6.0, -2.0, 65)
    z = 0.8 + 3.0 / (1.0 + (2j * np.pi * freq * 0.02) ** 0.8) + 2j * np.pi * freq * 20e-6
    z = z + 1e-3 * np.abs(z) * (rng.standard_normal(freq.size) + 1j * rng.standard_normal(freq.size))
    path = tmp_path / "zarc_20uH.csv"
    np.savetxt(path, np.column_stack((freq, z.real, z.imag)), delimiter=",", header="freq,Zreal,Zimag", comments="")
    return path


@pytest.mark.parametrize("selection", ["fixed", "automatic"])
def test_matched_runs_summarise_the_series_terms_as_their_metadata_records_them(tmp_path, selection):
    # Only induct_used changes between the runs: the summary row of each gives its inductance mode, L, R_inf, lambda
    # and relative residual, equal to its metadata.json, and only the run without L warns about the tail.
    path = _inductive_zarc_file(tmp_path)
    lambda_options = dict(cv_type="custom", reg_param=1e-3) if selection == "fixed" else dict(cv_type="mGCV")
    rows = {}
    for induct_used in (0, 1, 2):
        # Without L, mGCV ends on the lower end of its interval, which it says.
        allowed = (r"selected lambda=",) if induct_used == 0 and selection == "automatic" else ()
        required = (r"inductive tail",) if induct_used == 0 else ()
        with expected_warnings(*required, allowed=allowed):
            result = api.run_batch([path], induct_used=induct_used, **lambda_options)
        folder = tmp_path / f"{selection}_{induct_used}"
        batch.export_batch(result, folder)
        [row] = _rows(folder / "batch_summary.csv")
        metadata = _strict_json(folder / "zarc_20uH" / "metadata.json")
        diagnostics = metadata["diagnostics"]
        assert (
            row["inductance_mode"] == diagnostics["inductance_mode"] == ("excluded", "fitted", "discarded")[induct_used]
        )
        assert int(row["discarded_inductive_points"]) == diagnostics["discarded_inductive_points"]
        for column, recorded in (
            ("inductance", metadata["inductance"]),
            ("resistance", metadata["resistance"]),
            ("lambda", metadata["lambda"]),
            ("relative_residual", diagnostics["relative_residual"]),
        ):
            assert float(row[column]) == recorded, column
        assert any("inductive tail" in text for text in diagnostics["warnings"]) == (induct_used == 0)
        assert ("inductive tail" in row["warnings"]) == (induct_used == 0)
        rows[induct_used] = row
    assert [int(rows[k]["discarded_inductive_points"]) for k in (0, 1, 2)] == [0, 0, 26]
    assert float(rows[0]["inductance"]) == float(rows[2]["inductance"]) == 0.0
    assert float(rows[1]["inductance"]) == pytest.approx(20e-6, rel=1e-3)
    assert float(rows[0]["relative_residual"]) > 0.99 and float(rows[1]["relative_residual"]) < 0.005
    # At a fixed lambda only L differs; automatic selection picks another lambda in each mode.
    lambdas = {float(rows[k]["lambda"]) for k in (0, 1, 2)}
    assert lambdas == ({1e-3} if selection == "fixed" else lambdas) and len(lambdas) == (
        1 if selection == "fixed" else 3
    )


def test_a_bht_item_summarises_its_own_series_terms_as_its_metadata_records_them(tmp_path):
    path = _inductive_zarc_file(tmp_path)
    for induct_used, discarded in ((0, 0), (2, 26)):
        result = api.run_batch([path], method="bht", induct_used=induct_used)
        folder = tmp_path / f"bht_{induct_used}"
        batch.export_batch(result, folder)
        [row] = _rows(folder / "batch_summary.csv")
        metadata = _strict_json(folder / "zarc_20uH" / "metadata.json")
        diagnostics = metadata["diagnostics"]
        # Every BHT run fits L_0; its lambda and relative residual are those of no ridge fit.
        assert row["inductance_mode"] == diagnostics["inductance_mode"] == "fitted"
        assert int(row["discarded_inductive_points"]) == diagnostics["discarded_inductive_points"] == discarded
        assert float(row["inductance"]) == diagnostics["inductance"]
        if not discarded:  # without the tail, L_0 rests on the points near the arc only
            assert diagnostics["inductance"] == pytest.approx(20e-6, rel=1e-2)
        assert float(row["resistance"]) == diagnostics["resistance"]
        assert row["lambda"] == row["relative_residual"] == "" and diagnostics["relative_residual"] is None
        assert metadata["resistance"] is None and metadata["inductance"] is None


def _perturbed_tail_file(tmp_path):
    """The reference example of the bound warning (2.5.4, U1), as a CSV file.

    65 points with 20 uH in series, the second frequency 0.01 % below the first and its Z'' times 1.0002: the run
    rule of 2.5.3 is silent on it.
    """
    freq = np.logspace(6.0, -2.0, 65)
    freq[1] = 0.9999 * freq[0]
    z = 0.8 + 3.0 / (1.0 + (2j * np.pi * freq * 0.02) ** 0.8) + 2j * np.pi * freq * 20e-6
    z_imag = z.imag.copy()
    z_imag[1] *= 1.0002
    path = tmp_path / "perturbed_20uH.csv"
    np.savetxt(path, np.column_stack((freq, z.real, z_imag)), delimiter=",", header="freq,Zreal,Zimag", comments="")
    return path


def test_a_batch_and_the_command_line_carry_the_bound_warning_and_keep_their_outcome(tmp_path):
    # Regression (2.5.4, U1): the item, its metadata and its summary row carry the warning. The status, the exit code
    # and the summary line are those of 2.5.3, as is the residual.
    path = _perturbed_tail_file(tmp_path)
    with expected_warnings(r"lower bound on its relative residual"):
        result = api.run_batch([path], induct_used=0, cv_type="custom", reg_param=1e-3)
    batch.export_batch(result, tmp_path / "api")
    completed = _run_module(
        "pyDRTtools", "batch", str(path), "--output-dir", str(tmp_path / "cli"),
        "--induct-used", "0", "--cv-type", "custom", "--reg-param", "1e-3",
        cwd=tmp_path,
    )  # fmt: skip
    assert completed.returncode == cli.EXIT_OK, completed.stderr
    assert "processed 1 file: 1 succeeded" in completed.stdout
    for folder in ("api", "cli"):
        [row] = _rows(tmp_path / folder / "batch_summary.csv")
        diagnostics = _strict_json(tmp_path / folder / "perturbed_20uH" / "metadata.json")["diagnostics"]
        assert row["status"] == "succeeded" and row["error"] == ""
        [message] = [text for text in diagnostics["warnings"] if "inductive tail" in text]
        assert "lower bound on its relative residual" in message and message in row["warnings"]
        assert float(row["relative_residual"]) == pytest.approx(0.995925, abs=5e-7)
