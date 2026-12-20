"""The real main window, offscreen (import, options, runs, cancel, exports, dialogs, errors), and the plot views.

The plot views are Qt-free and run headless; every test that needs the ``app``
fixture is marked ``gui`` by conftest.py and skipped without PyQt5.
"""

import dataclasses
import importlib.util
import json
import logging
import multiprocessing
import os
import subprocess
import sys
import threading
import time
import warnings
from functools import partial

import matplotlib
import numpy as np
import pytest
from boundary20 import LEGACY_GRID, STUDY_OPTIONS, boundary20_spectrum
from conftest import ROOT, example_subset, read_table, refuse_worker_processes, write_zplot, zarc_impedance
from matplotlib.figure import Figure

import pyDRTtools
from pyDRTtools import BHT, api, bht_run, grid_diagnostics, io, plotting, rbf_kernels, run_warnings
from pyDRTtools.about import AUTHORS, CITATION, HOMEPAGE, ISSUES
from pyDRTtools.exceptions import OptionError
from pyDRTtools.lambda_selection import suggest_lambda_by_envelope
from pyDRTtools.options import MAX_COLLOCATION_NODES, BayesianOptions, BHTOptions, PeakOptions
from pyDRTtools.results import SimpleResult
from pyDRTtools.spectrum import collocation_tau

try:
    from PyQt5 import QtCore, QtGui, QtTest, QtWidgets
    from PyQt5.QtWidgets import QFileDialog, QMessageBox

    from pyDRTtools import GUI, gui_style, layout
except ImportError:
    GUI = None

EXAMPLE = str(pyDRTtools.example_eis_path())
# The summary of a Simple run of the example at the window's start values: lambda, series terms, relative residual.
EXAMPLE_SUMMARY = (
    "lambda = 0.001 (custom). Series terms: L not fitted (Fitting w/o Inductance), R_inf = 10.00448 Ohm. "
    "Relative residual 0.22 %"
)
MEASURED = ROOT / "tutorial" / "data" / "measured"
# The options that set_ridge_widgets_off_default enters: every one differs from the value its widget starts at.
RIDGE_OFF_DEFAULT = {
    "rbf_type": "C2 Matern",
    "data_used": "Re Data",
    "induct_used": 1,
    "der_used": "2nd order",
    "cv_type": "custom",
    "reg_param": 0.01,
    "shape_control": "Shape Factor",
    "coeff": 2.5,
    "sigma_n": (0.1, 0.2),
}
BASIS_OPTIONS = ("rbf_type", "der_used", "shape_control", "coeff")


@pytest.fixture(scope="module")
def app():
    if GUI is None:
        pytest.skip("the GUI needs PyQt5")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def dialogs(app, monkeypatch):
    """Answer file dialogs from queues and record message boxes instead of blocking."""
    record = {"open": [EXAMPLE], "save": [], "errors": [], "warnings": [], "shown": [], "answer": QMessageBox.Close}
    record["filter"] = "CSV files (*.csv)"  # the name filter selected in the save dialog
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (record["open"].pop(0), ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (record["save"].pop(0), record["filter"]))
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, title, text: record["errors"].append((title, text)))
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, title, text: record["warnings"].append((title, text)))
    monkeypatch.setattr(GUI._MessageBox, "critical", QMessageBox.critical)  # the window's error and warning boxes
    monkeypatch.setattr(GUI._MessageBox, "warning", QMessageBox.warning)

    def exec_(box):
        record["shown"].append((box.windowTitle(), box.text(), box.informativeText()))
        return record["answer"]

    monkeypatch.setattr(QMessageBox, "exec_", exec_)
    return record


@pytest.fixture
def window(app, dialogs):
    window = GUI.GUI()
    window.resize(1200, 850)
    window.show()
    app.processEvents()
    yield window
    if window._worker is not None:
        window.cancel_run()
        wait(app, window)
    window.close()
    window.deleteLater()
    app.processEvents()


def wait(app, window, timeout=300):
    deadline = time.monotonic() + timeout
    while window._worker is not None:
        assert time.monotonic() < deadline, "the worker did not finish"
        app.processEvents(QtCore.QEventLoop.AllEvents, 50)
        time.sleep(0.01)
    app.processEvents()


def run(app, window, callback):
    callback()
    wait(app, window)
    return window.result


def choose(combo, value):
    combo.setCurrentIndex(combo.findData(value))


def drawn(window):
    """y data of every line on the canvas."""
    return [np.asarray(line.get_ydata(), dtype=float) for line in window._canvas.axes.get_lines()]


def loaded(app, window, dialogs, path=EXAMPLE):
    dialogs["open"] = [path]
    window.import_file()
    app.processEvents()
    assert window.data is not None
    return window


def subset_file(tmp_path):
    """Every third point of the example as a CSV file: the runs that only have to start and finish are short."""
    subset = example_subset()
    path = tmp_path / "every_third_point.csv"
    np.savetxt(path, np.column_stack((subset.freq, subset.Z_prime, subset.Z_double_prime)), delimiter=",")
    return str(path)


def set_ridge_widgets_off_default(ui):
    """Enter :data:`RIDGE_OFF_DEFAULT` in the widgets of the basis and ridge options."""
    choose(ui.discre_choice, "C2 Matern")
    choose(ui.data_used_choice, "Re Data")
    choose(ui.induct_choice, 1)
    choose(ui.der_choice, "2nd order")
    choose(ui.lambda_choice, "custom")
    ui.reg_param_entry.setText("0.01")
    choose(ui.shape_control_choice, "Shape Factor")
    ui.shape_value_entry.setText("2.5")  # after the mode: switching it converts the value
    ui.sigma_n_externally_justified.setChecked(True)
    ui.sigma_n_entry.setText("0.1; 0.2")


def options_received(monkeypatch, run_name):
    """Record the options of every ``api.<run_name>`` run that the window starts."""
    received, real = [], getattr(api, run_name)

    def record_then_run(data, options, **kwargs):
        received.append(options)
        return real(data, options, **kwargs)

    monkeypatch.setattr(api, run_name, record_then_run)
    return received


def test_high_dpi_attributes_are_only_set_before_the_application_exists(app):
    assert GUI.configure_qt_high_dpi_attributes() is False


def test_the_window_sets_its_own_font_and_leaves_the_application_font_alone(app):
    # The application may belong to a host program; launch_gui styles only one that it created.
    def fonts():
        window = GUI.GUI()
        widgets = [window, *(child for child in window.findChildren(QtWidgets.QWidget) if not child.isWindow())]
        described = [(type(widget).__name__, widget.objectName(), widget.font().toString()) for widget in widgets]
        window.close()
        window.deleteLater()
        return described

    original = app.font()
    host = QtGui.QFont(original)
    host.setPointSize(gui_style.UI_FONT_POINT_SIZE + 5)
    try:
        app.setFont(host)
        embedded = fonts()
        assert app.font().toString() == host.toString()
        assert embedded[0][2] == gui_style.ui_font(host).toString()
        gui_style.configure_gui_typography(app)  # as launch_gui does for its own application
        assert fonts() == embedded  # the widgets of the window look the same in both
    finally:
        app.setFont(original)
        app.processEvents()


def test_the_window_keeps_dark_text_on_light_backgrounds_when_the_desktop_is_in_dark_mode(app):
    # The stylesheet's backgrounds are light: with the white text of macOS in Dark Mode the form would be white on
    # white.
    original, dark = app.palette(), QtGui.QPalette(QtGui.QColor("#323232"))
    text_roles = (QtGui.QPalette.WindowText, QtGui.QPalette.Text, QtGui.QPalette.ButtonText)
    try:
        app.setPalette(dark)
        app.setPalette(dark, "QLabel")  # macOS has palettes for single widget classes, which a window's does not reach
        window = GUI.GUI()
        toolbar = window.ui.toolbar_container.findChild(QtWidgets.QToolBar)
        widgets = [w for w in (window, *window.findChildren(QtWidgets.QWidget)) if not toolbar.isAncestorOf(w)]
        assert {type(w) for w in widgets} >= {QtWidgets.QLabel, QtWidgets.QLineEdit, QtWidgets.QComboBox}
        colours = lambda roles: [w.palette().color(dark.Active, role).lightness() for w in widgets for role in roles]
        assert max(colours(text_roles)) < 128 < min(colours((dark.Window, dark.Base)))
        # Matplotlib chose light toolbar icons for the dark palette, so the toolbar keeps that palette.
        assert toolbar.palette().color(dark.Window) == dark.color(dark.Window)
        window.close()
        window.deleteLater()
    finally:
        app.setPalette(original)
        app.processEvents()


def test_every_labelled_choice_shows_the_label_of_the_option_it_sends(window):
    # The runs read the item data, the user reads the item text: a swapped label would send the other option.
    ui = window.ui
    labelled = {
        "imaginary_choice": {
            None: "Auto (from header)",
            "Zpp": "Z'' (signed)",
            "-Zpp": "-Z'' (positive Nyquist convention)",
        },
        "induct_choice": {0: "Fitting w/o Inductance", 1: "Fitting with Inductance", 2: "Discard Inductive Data"},
        "peak_method_choice": {"separate": "Separate peaks", "combine": "Combined fit"},
        "peak_selection_policy_choice": {
            "most_prominent": "Most prominent",
            "high_frequency_first": "High freq. first",
            "low_frequency_first": "Low freq. first",
        },
        "credible_level_choice": {0.95: "95%", 0.99: "99%"},
        "window_markers_choice": {"off": "Off", "1/f": "1/f", "1/(2pi f)": "1/(2πf)", "both": "Both"},
        "tau_mode_choice": {"1/f": "τ = 1/f (legacy)", "1/(2pi f)": "τ = 1/(2πf)", "custom": "Custom range"},
        # The words of MATLAB DRTtools for the option values that pyDRTtools keeps.
        "discre_choice": {
            "Gaussian": "Gaussian",
            "C0 Matern": "C0 Matern",
            "C2 Matern": "C2 Matern",
            "C4 Matern": "C4 Matern",
            "C6 Matern": "C6 Matern",
            "Inverse Quadratic": "Inverse quadratic",
            "PWL": "Piecewise linear",
        },
        "der_choice": {"0th order": "0th-order", "1st order": "1st-order", "2nd order": "2nd-order"},
    }
    for name, labels in labelled.items():
        combo = getattr(ui, name)
        assert {combo.itemData(i): combo.itemText(i) for i in range(combo.count())} == labels, name
    # The other choices show the option value itself; Fitted Data lists Re Data before Im Data, as MATLAB DRTtools.
    unlabelled = {
        "data_used_choice": ("Combined Re-Im Data", "Re Data", "Im Data"),
        "lambda_choice": pyDRTtools.options.CV_TYPE_OPTIONS,
        "shape_control_choice": pyDRTtools.options.SHAPE_CONTROL_OPTIONS,
    }
    assert set(unlabelled["data_used_choice"]) == set(pyDRTtools.options.DATA_USED_OPTIONS)
    for name, values in unlabelled.items():
        combo = getattr(ui, name)
        assert [combo.itemText(i) for i in range(combo.count())] == list(values), name
        assert [combo.itemData(i) for i in range(combo.count())] == list(values), name
    every_choice = {combo.objectName() for combo in window.findChildren(QtWidgets.QComboBox)}
    assert every_choice == {*labelled, *unlabelled}  # a new choice needs a row above


def test_window_starts_with_canonical_defaults_and_data_actions_disabled(window):
    ui = window.ui
    assert ui.discre_choice.currentText() == "Gaussian"
    # The GUI starts at a custom lambda, not at the mGCV of RidgeOptions, which the API keeps.
    assert ui.lambda_choice.currentText() == GUI.GUI_DEFAULT_CV_TYPE == "custom"
    assert pyDRTtools.options.RidgeOptions().cv_type == "mGCV"
    # Without inductance, as MATLAB DRTtools starts; RidgeOptions keeps induct_used=1.
    assert ui.induct_choice.currentData() == GUI.GUI_DEFAULT_INDUCT_USED == 0
    assert ui.induct_choice.currentText() == "Fitting w/o Inductance"
    assert pyDRTtools.options.RidgeOptions().induct_used == 1
    # The credible level of BayesianOptions and the fixed level of MATLAB DRTtools.
    assert ui.credible_level_choice.currentData() == GUI.GUI_CREDIBLE_LEVEL == BayesianOptions().credible_level == 0.99
    assert ui.credible_level_choice.currentText() == "99%"
    assert ui.data_used_choice.currentData() == "Combined Re-Im Data"
    assert ui.der_choice.currentData() == "1st order" and ui.der_choice.currentText() == "1st-order"
    assert [ui.lambda_choice.itemData(i) for i in range(ui.lambda_choice.count())] == list(
        pyDRTtools.options.CV_TYPE_OPTIONS
    )
    assert ui.reg_param_entry.isEnabled()  # 'custom' uses the entered lambda
    assert float(ui.reg_param_entry.text()) == pyDRTtools.options.RidgeOptions().reg_param == 1e-3
    assert ui.window_markers_choice.currentData() == GUI.GUI_DEFAULT_WINDOW_MARKERS == "1/(2pi f)"
    # The default grid: 1/(2 pi f), continued 0.8 decades toward slow times.
    assert ui.tau_mode_choice.currentData() == pyDRTtools.options.RidgeOptions().tau_mode == "1/(2pi f)"
    assert ui.tau_mode_choice.currentText() == "τ = 1/(2πf)"
    assert ui.tau_extension_entry.text() == "0; 0.8"
    # Peak analysis starts at the joint refit of MATLAB DRTtools.
    assert ui.peak_method_choice.currentData() == PeakOptions().peak_method == "combine"
    assert ui.peak_method_choice.currentText() == "Combined fit"
    assert [ui.tau_mode_choice.itemData(i) for i in range(ui.tau_mode_choice.count())] == [
        *pyDRTtools.options.TAU_MODE_OPTIONS,
        GUI.CUSTOM_TAU_GRID,  # a choice of the GUI: its runs send a tau_grid, which replaces the default grid
    ]
    with pytest.raises(ValueError):
        float(ui.effective_epsilon_entry.text())  # no grid to compute epsilon on yet
    for name in GUI.DATA_DEPENDENT_WIDGETS:
        assert not getattr(ui, name).isEnabled(), name
    assert window._canvas.axes.texts and not window._canvas.axes.lines  # an import hint


def test_lambda_and_inductance_start_as_in_drttools_and_the_legacy_grid_restores_its_drt(app, window, dialogs):
    # At start-up the window differs from MATLAB DRTtools only by the grid: its run is the API run at the DRTtools
    # start-up choices on the default grid, and with "τ = 1/f (legacy)" and the extension 0; 0 on the legacy grid.
    loaded(app, window, dialogs)
    drttools = dict(cv_type="custom", reg_param=1e-3, induct_used=0)
    start = run(app, window, window.simple_run_callback)
    np.testing.assert_array_equal(start.gamma, api.run_simple(EXAMPLE, **drttools).gamma)
    choose(window.ui.tau_mode_choice, "1/f")
    window.ui.tau_extension_entry.setText("0; 0")
    legacy = run(app, window, window.simple_run_callback)
    reference = api.run_simple(EXAMPLE, **drttools, **LEGACY_GRID)
    np.testing.assert_array_equal(legacy.gamma, reference.gamma)
    assert legacy.resistance == reference.resistance and start.tau.size != legacy.tau.size


def test_the_window_title_names_the_version_of_the_package(app, window, monkeypatch):
    assert window.windowTitle() == f"pyDRTtools {pyDRTtools._version.__version__}"
    monkeypatch.setattr(pyDRTtools.layout, "__version__", "9.8.7")  # read from the package, not typed in
    other = GUI.GUI()
    try:
        assert other.windowTitle() == "pyDRTtools 9.8.7"
    finally:
        other.close()
        other.deleteLater()
        app.processEvents()


def test_the_window_uses_the_words_of_drttools(window):
    ui = window.ui
    labels = {
        "discre_label": "Discretization",
        "data_used_label": "Fitted Data",
        "der_label": "Derivative Order",
        "reg_param_label": "Regularization (λ)",
        "shape_control_label": "Shape Control",
        "peak_num_label": "Peak Count",
    }
    assert {name: getattr(ui, name).text() for name in labels} == labels
    buttons = {
        "simple_run_button": "Simple DRT",
        "bayesian_button": "Bayesian DRT",
        "HT_button": "Hilbert Transform",
        "peak_decon_button": "Peak Fit",
        "show_re_res": "Residual-Re",
        "show_im_res": "Residual-Im",
        "show_score": "EIS Scores",
        "import_button": "Import",
    }
    assert {name: getattr(ui, name).text() for name in buttons} == buttons
    assert (ui.rbf_box.title(), ui.export_box.title()) == ("RBF Options", "Export")


@pytest.mark.parametrize(
    ("combo", "text", "name", "value"),
    [
        ("discre_choice", "Inverse quadratic", "rbf_type", "Inverse Quadratic"),
        ("discre_choice", "Piecewise linear", "rbf_type", "PWL"),
        ("der_choice", "0th-order", "der_used", "0th order"),
        ("der_choice", "1st-order", "der_used", "1st order"),
        ("der_choice", "2nd-order", "der_used", "2nd order"),
        ("data_used_choice", "Re Data", "data_used", "Re Data"),
        ("data_used_choice", "Im Data", "data_used", "Im Data"),
    ],
)
def test_a_relabelled_entry_sends_its_unchanged_option_value(window, combo, text, name, value):
    # Picked by the text the user reads; the runs and the envelope scan read the option value behind it.
    choice = getattr(window.ui, combo)
    index = choice.findText(text)
    assert index >= 0, f"{combo} has no entry {text!r}"
    choice.setCurrentIndex(index)
    assert window._ridge_options()[name] == value
    assert getattr(PeakOptions.build(**window._ridge_options()), name) == value


@pytest.mark.parametrize("size", [(1320, 900), (1, 1)], ids=["start-up", "minimum"])
def test_every_button_shows_its_whole_label(app, window, size):
    # The three run buttons in one row are wider together than the left panel, so the row wraps.
    if not QtGui.QFontDatabase().families():  # Qt's offscreen platform on Windows without QT_QPA_FONTDIR
        pytest.skip("Qt found no fonts, so the widget sizes mean nothing")
    window.resize(*size)
    app.processEvents()
    for button in window.ui.left_panel.findChildren(QtWidgets.QPushButton):
        if button.isVisible():
            assert button.width() >= button.minimumSizeHint().width(), button.text()


def test_import_plots_the_data_and_enables_actions(app, window, dialogs):
    loaded(app, window, dialogs)
    entry = api.load_eis_file(EXAMPLE)
    np.testing.assert_array_equal(window.data.freq, entry.freq)
    np.testing.assert_allclose(drawn(window)[0], -entry.Z_double_prime)
    assert window.ui.simple_run_button.isEnabled()
    assert float(window.ui.effective_epsilon_entry.text()) == pytest.approx(
        rbf_kernels.compute_epsilon(entry.freq, 0.5, "Gaussian", "FWHM Coefficient")
    )


def test_imaginary_convention_flips_the_sign_at_import(app, window, dialogs):
    choose(window.ui.imaginary_choice, "-Zpp")
    loaded(app, window, dialogs)
    np.testing.assert_allclose(window.data.Z_double_prime, -api.load_eis_file(EXAMPLE).Z_double_prime)


def test_a_mostly_positive_imaginary_column_warns_at_import(app, window, dialogs, tmp_path):
    entry = api.load_eis_file(EXAMPLE)
    path = tmp_path / "minus_zpp.csv"
    np.savetxt(path, np.column_stack((entry.freq, entry.Z_prime, -entry.Z_double_prime)), delimiter=",")
    loaded(app, window, dialogs, str(path))  # the default convention reads the column as signed Z''
    [(_title, text)] = dialogs["warnings"]
    assert text.count("Most imaginary impedance values are positive") == 1  # the GUI's message, not the API's too
    assert "Check the 'Imaginary Column'" in text
    loaded(app, window, dialogs)
    assert len(dialogs["warnings"]) == 1


def test_the_imaginary_column_starts_at_auto_and_lists_the_conventions_after_it(window):
    choice = window.ui.imaginary_choice
    entries = [(choice.itemText(i), choice.itemData(i)) for i in range(choice.count())]
    assert entries == [
        ("Auto (from header)", None),
        ("Z'' (signed)", "Zpp"),
        ("-Z'' (positive Nyquist convention)", "-Zpp"),
    ]
    assert choice.currentIndex() == 0 and choice.currentData() is None


def test_settings_labels_use_the_words_of_drttools(window):
    ui = window.ui
    labels = {name: getattr(ui, name).text() for name in ("import_label", "imaginary_label", "tau_mode_label")}
    assert labels == {"import_label": "Data File", "imaginary_label": "Imaginary Column", "tau_mode_label": "τ grid"}


def _minus_zpp_header_file(tmp_path):
    """The example with its imaginary column stored as -Z'' under a header that says so."""
    entry = api.load_eis_file(EXAMPLE)
    path = tmp_path / "minus_zpp_header.csv"
    rows = zip(entry.freq, entry.Z_prime, -entry.Z_double_prime)
    text = "".join(f"{f:.17g},{re:.17g},{im:.17g}\n" for f, re, im in rows)  # read back as the same doubles
    path.write_text("freq_Hz, Z' (Ohm), -Z'' (Ohm)\n" + text, encoding="utf-8")
    return entry, path


def test_auto_reads_a_minus_z_double_prime_header_and_records_the_convention(app, window, dialogs, tmp_path):
    entry, path = _minus_zpp_header_file(tmp_path)
    loaded(app, window, dialogs, str(path))

    for name in ("freq", "Z_prime", "Z_double_prime"):
        np.testing.assert_array_equal(getattr(window.data, name), getattr(entry, name))
    status = window.statusBar().currentMessage()
    assert status.startswith("Imported file:") and "minus_zpp_header.csv" in status
    assert status.endswith("Imaginary Column from the header: -Z'' (positive Nyquist convention)")
    assert not dialogs["warnings"] and not dialogs["errors"]
    choose(window.ui.lambda_choice, "custom")
    run(app, window, window.simple_run_callback)
    dialogs["save"] = [str(tmp_path / "drt.csv")]
    window.export_DRT()
    options = json.loads((tmp_path / "drt.csv.metadata.json").read_text(encoding="utf-8"))["run_options"]
    assert (options["imaginary"], options["imaginary_source"]) == ("-Zpp", "header")

    loaded(app, window, dialogs)  # a header without a sign: the values are kept and the status line is plain
    assert "Imaginary Column" not in window.statusBar().currentMessage()
    assert (window._imaginary, window._imaginary_source) == ("Zpp", "default")


def test_a_signed_imaginary_column_contradicting_the_header_is_refused_in_the_words_of_the_window(
    app, window, dialogs, tmp_path
):
    _entry, path = _minus_zpp_header_file(tmp_path)
    choose(window.ui.imaginary_choice, "Zpp")
    dialogs["open"] = [str(path)]
    window.import_file()

    [(title, text)] = dialogs["errors"]
    assert title == "Import Error" and window.data is None
    assert "\"-Z'' (Ohm)\"" in text and "Imaginary Column is set to Z'' (signed)" in text
    assert "Auto (from header)" in text and "imaginary=" not in text


def test_a_refused_change_of_the_imaginary_column_puts_the_menu_back_and_keeps_the_data(app, window, dialogs, tmp_path):
    # A refused change puts the menu back, so the menu always names the reading that the data and the fit use.
    entry, path = _minus_zpp_header_file(tmp_path)
    loaded(app, window, dialogs, str(path))
    choose(window.ui.lambda_choice, "custom")
    result = run(app, window, window.simple_run_callback)
    data = window.data

    choose(window.ui.imaginary_choice, "Zpp")
    app.processEvents()
    [(title, text)] = dialogs["errors"]
    assert title == "Import Error" and "Imaginary Column is set to Z'' (signed)" in text
    assert window.ui.imaginary_choice.currentData() is None and not dialogs["open"]  # one import, no second
    assert window.data is data and window.result is result
    np.testing.assert_array_equal(window.data.Z_double_prime, entry.Z_double_prime)
    assert (window._imaginary, window._imaginary_source) == ("-Zpp", "header")


def test_changing_the_imaginary_column_imports_the_loaded_file_again(app, window, dialogs):
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "custom")
    assert run(app, window, window.simple_run_callback) is not None
    signed = window.data.Z_double_prime.copy()

    choose(window.ui.imaginary_choice, "-Zpp")
    app.processEvents()
    assert not dialogs["errors"] and window.result is None and window.ui.lambda_used_entry.text() == ""
    np.testing.assert_allclose(window.data.Z_double_prime, -signed)
    np.testing.assert_allclose(drawn(window)[0], signed)  # the Nyquist plot shows -Z''
    assert (window._imaginary, window._imaginary_source) == ("-Zpp", "argument")
    [(title, text)] = dialogs["warnings"]  # the import's own warning: the flipped column is mostly positive
    assert title == "Import warning" and "Check the 'Imaginary Column'" in text


def test_changing_the_imaginary_column_without_a_file_imports_nothing(app, window, dialogs):
    choose(window.ui.imaginary_choice, "-Zpp")
    app.processEvents()
    assert window.data is None and dialogs["open"] == [EXAMPLE] and not dialogs["errors"]
    assert window.ui.imaginary_choice.currentData() == "-Zpp"


def test_discard_inductive_data_drops_the_inductive_high_frequency_points(app, window, dialogs, tmp_path):
    freq = np.logspace(5, -1, 30)
    z = 10 + 1j * 2 * np.pi * freq * 1e-5 + 20 / (1 + 2j * np.pi * freq * 0.01)
    path = tmp_path / "inductive.csv"
    np.savetxt(path, np.column_stack((freq, z.real, z.imag)), delimiter=",")
    loaded(app, window, dialogs, str(path))
    choose(window.ui.induct_choice, 2)
    app.processEvents()
    assert window.data.freq.size == np.count_nonzero(z.imag < 0) < freq.size
    choose(window.ui.induct_choice, 0)
    assert window.data.freq.size == freq.size


@pytest.mark.parametrize(
    "path, dropped", [(EXAMPLE, 2), (MEASURED / "zarc_data.txt", 0), (MEASURED / "LIB_data.txt", 7)]
)
def test_discard_inductive_data_keeps_the_positive_points_of_the_capacitive_arcs(app, window, dialogs, path, dropped):
    # The bundled example has 12 points with Z'' >= 0, zarc_data.txt one: only those at the fast end are inductive.
    loaded(app, window, dialogs, str(path))
    raw = api.load_eis_file(path)
    fast_first = np.argsort(-raw.freq)
    choose(window.ui.induct_choice, 2)
    app.processEvents()
    np.testing.assert_array_equal(window.data.freq, raw.freq[np.sort(fast_first[dropped:])])
    assert np.all(raw.Z_double_prime[fast_first[:dropped]] >= 0) and raw.Z_double_prime[fast_first[dropped]] < 0
    assert window.data.freq.size == api.run_simple(raw, induct_used=2, cv_type="custom").frequency.size
    assert window._export_options().get("discarded_inductive_points") == dropped and not dialogs["errors"]


def test_importing_a_missing_file_reports_its_path_as_typed(app, window, dialogs, tmp_path):
    missing = str(tmp_path / "cell 1" / "missing.csv")
    dialogs["open"] = [missing]
    window.import_file()
    [(title, text)] = dialogs["errors"]
    # str(error) reads "[Errno 2] ..." and shows the repr of the path, with doubled backslashes on Windows
    assert title == "Import Error" and "[Errno" not in text
    assert text == f"No such file or directory: '{missing}'."
    assert window.data is None


def test_file_dialog_paths_are_shown_with_native_separators(app, window, dialogs, tmp_path):
    # Qt's file dialogs return forward slashes on Windows too.
    dialogs["open"] = [(tmp_path / "missing.xlsx").as_posix()]
    window.import_file()
    assert f"'{tmp_path / 'missing.xlsx'}'" in dialogs["errors"][0][1]
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "custom")
    run(app, window, window.simple_run_callback)
    dialogs["save"] = [(tmp_path / "no such folder" / "drt.csv").as_posix()]
    window.export_DRT()
    assert f"Could not write {tmp_path / 'no such folder' / 'drt.csv'}:" in dialogs["errors"][1][1]


def test_import_status_names_the_file_before_its_folder(app, window, dialogs, tmp_path):
    # The status bar cuts a long message at its end: the file name comes first, so a long folder cannot hide it.
    folder = tmp_path / "a folder"
    folder.mkdir()
    (folder / "spectrum.csv").write_bytes(pyDRTtools.example_eis_path().read_bytes())
    loaded(app, window, dialogs, (folder / "spectrum.csv").as_posix())
    assert window.statusBar().currentMessage() == f"Imported file: spectrum.csv in {folder}"


def test_a_zplot_file_imports_like_the_same_spectrum_saved_as_csv(app, window, dialogs, tmp_path, monkeypatch):
    # The dialog offers .z files, and a ZPlot file shows the spectrum of its Z'(a) and Z''(b), not Ampl and Bias.
    filters = []

    def open_file(_parent, _caption, _folder, name_filter, *args, **kwargs):
        filters.append(name_filter)
        return dialogs["open"].pop(0), ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", open_file)
    freq = np.logspace(5.0, -1.0, 37)
    columns = write_zplot(tmp_path / "cell.z", freq, zarc_impedance(freq, elements=((100.0, 1e-3, 0.9),)))
    rows = "".join(",".join(repr(float(value)) for value in row) + "\n" for row in zip(*columns))
    (tmp_path / "cell.csv").write_text("freq,Z',Z''\n" + rows, encoding="utf-8")
    shown = {}
    for name in ("cell.z", "cell.csv"):
        loaded(app, window, dialogs, str(tmp_path / name))
        data = window.data
        shown[name] = [data.freq, data.Z_prime, data.Z_double_prime, data.Z_exp, data.tau, data.tau_fine, drawn(window)]
        assert (data.imaginary_source, data.impedance_unit) == ("default", "Ω")
        assert window.statusBar().currentMessage() == f"Imported file: {name} in {tmp_path}"
    assert "*.z" in filters[0].split(";;")[0].partition("(")[2].rstrip(")").split()
    np.testing.assert_array_equal(shown["cell.z"][1], columns[1])
    for z_value, csv_value in zip(shown["cell.z"], shown["cell.csv"]):
        np.testing.assert_array_equal(z_value, csv_value)
    assert not dialogs["errors"] and not dialogs["warnings"]


def test_export_status_names_the_files_before_their_folder(app, window, dialogs, tmp_path):
    # Up to 151 characters, but without long-path support Windows creates no folder whose path exceeds 247.
    room = min(151, 247 - len(str(tmp_path)) - 1)
    folder = tmp_path / ("a long folder name " * 8)[:room].strip()
    folder.mkdir()
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "custom")
    run(app, window, window.peak_analysis_run_callback)
    dialogs["save"] = [(folder / name).as_posix() for name in ("drt.csv", "eis.txt", "plot.png")]
    window.export_DRT()
    assert window.statusBar().currentMessage() == (
        f"DRT data saved: drt.csv, drt_peaks.csv and drt.csv.metadata.json in {folder}"
    )
    window.export_EIS()
    assert window.statusBar().currentMessage() == f"EIS data saved: eis.txt and eis.txt.metadata.json in {folder}"
    window.export_fig()
    assert window.statusBar().currentMessage() == f"Figure saved: plot.png and plot.png.metadata.json in {folder}"
    assert not dialogs["errors"]


def _draw_every_view_and_export(app, window, dialogs, path, inspect=lambda view, ax: None):
    """Load the example, run Simple DRT, draw every view (``inspect`` it while it is shown) and export a figure."""
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "custom")
    run(app, window, window.simple_run_callback)
    for view in GUI.VIEWS:
        window.plotting_callback(view)
        window._canvas.draw()
        app.processEvents()
        inspect(view, window._canvas.axes)
    dialogs["save"] = [path]
    window.export_fig()
    assert not dialogs["errors"]


def test_the_window_leaves_the_matplotlib_settings_of_the_process_alone(app, dialogs, tmp_path):
    # A script that calls launch_gui(), or a program that embeds the window, keeps the look of its own figures.
    before = dict(matplotlib.rcParams)
    window = GUI.GUI()
    window.show()
    _draw_every_view_and_export(app, window, dialogs, (tmp_path / "plot.png").as_posix())
    window.close()
    window.deleteLater()
    app.processEvents()
    assert [key for key in before if before[key] != matplotlib.rcParams[key]] == []


def test_the_views_of_the_window_keep_their_look_whatever_the_settings_of_the_process(app, dialogs, tmp_path):
    host = {"font.size": 7.0, "axes.grid": False, "axes.spines.top": True, "axes.edgecolor": "red"}
    with matplotlib.rc_context(host):
        window = GUI.GUI()
        window.show()

        def inspect(view, ax):
            # The look recorded while the window still set it in the rcParams of the process.
            tick = ax.xaxis.get_major_ticks()[0]
            assert ax.xaxis.label.get_fontsize() == 14.0, view
            assert tick.label1.get_fontsize() == 12.0, view
            assert ax.xaxis.label.get_fontfamily() == ["sans-serif"], view
            assert matplotlib.colors.to_hex(ax.xaxis.label.get_color()) == "#1f242b", view
            assert matplotlib.colors.to_hex(tick.label1.get_color()) == "#3a3f47", view
            assert matplotlib.colors.to_hex(tick.tick1line.get_color()) == "#3a3f47", view
            assert tick.gridline.get_visible(), view
            assert matplotlib.colors.to_hex(tick.gridline.get_color()) == "#d0d4da", view
            assert (tick.gridline.get_linewidth(), tick.gridline.get_alpha()) == (0.6, 0.6), view
            assert ax.get_axisbelow() is True, view
            spines = {
                name: (spine.get_visible(), matplotlib.colors.to_hex(spine.get_edgecolor()))
                for name, spine in ax.spines.items()
            }
            assert spines == {
                "left": (True, "#3a3f47"),
                "right": (False, "#3a3f47"),
                "bottom": (True, "#3a3f47"),
                "top": (False, "#3a3f47"),
            }, view
            legend = ax.get_legend()
            if legend is not None and legend.get_bbox_to_anchor().y0 <= ax.bbox.y1:  # not the one above the axes
                # Inside the axes a white box without a border, so the grid lines stop at the labels.
                frame = legend.get_frame()
                assert legend.get_frame_on() and matplotlib.colors.to_hex(frame.get_facecolor()) == "#ffffff", view
                assert frame.get_edgecolor()[3] == 0, view

        _draw_every_view_and_export(app, window, dialogs, (tmp_path / "plot.png").as_posix(), inspect)
        window.close()
        window.deleteLater()
        app.processEvents()
        assert {key: matplotlib.rcParams[key] for key in host} == host


@pytest.mark.gui
@pytest.mark.skipif(GUI is None, reason="the GUI needs PyQt5")
def test_files_in_one_folder_are_named_before_it_and_others_keep_their_paths(tmp_path):
    assert GUI._files_and_folder([str(tmp_path / "a.csv")]) == f"a.csv in {tmp_path}"
    elsewhere = [str(tmp_path / "a.csv"), str(tmp_path / "b" / "a.csv.metadata.json")]
    assert GUI._files_and_folder(elsewhere) == ", ".join(elsewhere)


def test_lambda_entry_follows_the_selection_method(window):
    choose(window.ui.lambda_choice, "custom")
    assert window.ui.reg_param_entry.isEnabled()
    choose(window.ui.lambda_choice, "LC")
    assert not window.ui.reg_param_entry.isEnabled()


def test_pwl_disables_shape_controls_and_some_kernels_forbid_second_derivatives(window):
    ui = window.ui
    choose(ui.discre_choice, "PWL")
    assert not ui.shape_value_entry.isEnabled() and not ui.shape_control_choice.isEnabled()
    with pytest.raises(ValueError):
        float(ui.effective_epsilon_entry.text())
    choose(ui.discre_choice, "Gaussian")
    assert ui.shape_value_entry.isEnabled()
    for rbf in rbf_kernels.SECOND_DERIVATIVE_UNDEFINED_RBFS:
        choose(ui.der_choice, "2nd order")
        choose(ui.discre_choice, rbf)
        assert ui.der_choice.currentData() == "1st order"
        assert not ui.der_choice.model().item(ui.der_choice.findData("2nd order")).isEnabled()


def test_shape_mode_switching_preserves_the_effective_epsilon(app, window, dialogs, tmp_path):
    def spectrum(freq):
        path = tmp_path / f"spectrum_{freq.size}_{freq.max():g}.csv"
        z = 5.0 + 20.0 / (1.0 + 1j * 2.0 * np.pi * freq * 0.1)
        np.savetxt(path, np.column_stack((freq, z.real, z.imag)), delimiter=",")
        return str(path)

    ui = window.ui
    loaded(app, window, dialogs, spectrum(np.geomspace(1000.0, 1.0, 7)))
    first = float(ui.effective_epsilon_entry.text())
    choose(ui.shape_control_choice, "Shape Factor")
    assert float(ui.shape_value_entry.text()) == pytest.approx(first)
    assert float(ui.effective_epsilon_entry.text()) == pytest.approx(first)
    choose(ui.shape_control_choice, "FWHM Coefficient")
    assert float(ui.shape_value_entry.text()) == pytest.approx(0.5)

    loaded(app, window, dialogs, spectrum(np.geomspace(1e6, 1.0, 7)))
    second = float(ui.effective_epsilon_entry.text())
    assert second != pytest.approx(first)
    for _ in range(5):
        choose(ui.shape_control_choice, "Shape Factor")
        choose(ui.shape_control_choice, "FWHM Coefficient")
    assert float(ui.effective_epsilon_entry.text()) == pytest.approx(second, rel=1e-12)
    ui.shape_value_entry.setText("-1")
    with pytest.raises(ValueError):
        float(ui.effective_epsilon_entry.text())


def test_simple_run_uses_every_option_widget_and_matches_the_api(app, window, dialogs):
    loaded(app, window, dialogs)
    ui = window.ui
    choose(ui.discre_choice, "C2 Matern")
    choose(ui.data_used_choice, "Re Data")
    choose(ui.induct_choice, 1)
    choose(ui.der_choice, "2nd order")
    choose(ui.lambda_choice, "custom")
    ui.reg_param_entry.setText("0.01")
    choose(ui.shape_control_choice, "Shape Factor")
    ui.shape_value_entry.setText("2.5")
    ui.sigma_n_externally_justified.setChecked(True)
    ui.sigma_n_entry.setText("0.1; 0.2")
    result = run(app, window, window.simple_run_callback)

    expected = pyDRTtools.api.run_simple(
        EXAMPLE,
        rbf_type="C2 Matern",
        data_used="Re Data",
        induct_used=1,
        der_used="2nd order",
        cv_type="custom",
        reg_param=0.01,
        shape_control="Shape Factor",
        coeff=2.5,
        sigma_n=(0.1, 0.2),
        imaginary="Zpp",
    )
    np.testing.assert_allclose(result.gamma, expected.gamma)
    assert result.options == expected.options
    assert ui.lambda_used_entry.text().endswith("(custom)")
    assert float(ui.lambda_used_entry.text().split()[0]) == pytest.approx(0.01)
    assert float(ui.r_inf_entry.text()) == pytest.approx(result.resistance, rel=1e-6)
    np.testing.assert_allclose(drawn(window)[0], result.gamma)  # the DRT view is shown
    assert ui.show_DRT.isChecked()
    assert window._details_button.isVisible()
    # Window markers start at 1/(2πf), both of its ends; a choice redraws the DRT shown with both ends of each window.
    assert ui.window_markers_choice.currentData() == "1/(2pi f)" and len(drawn(window)) == 3
    choose(ui.window_markers_choice, "both")
    assert len(drawn(window)) == 5 and window._canvas.axes.get_legend() is not None
    choose(ui.window_markers_choice, "off")
    assert len(drawn(window)) == 1

    choose(ui.data_used_choice, "Im Data")  # the imaginary part does not determine R_inf
    assert np.isnan(run(app, window, window.simple_run_callback).resistance)
    assert ui.r_inf_entry.text() == "n/a (Im Data)"
    ui.show_EIS.click()  # the Nyquist view needs the fitted Z' too: the data alone, and a note that says why
    assert window._canvas.axes.get_title() == plotting.UNDETERMINED_PART_NOTES["real"] and len(drawn(window)) == 1


@pytest.mark.filterwarnings("ignore:R-hat is", "ignore:Bulk ESS is", "ignore:Tail ESS is")  # 40 draws per chain
@pytest.mark.parametrize(("label", "level"), [("95%", 0.95), ("99%", 0.99)])
def test_bayesian_run_sends_the_option_of_every_widget(app, window, dialogs, monkeypatch, tmp_path, label, level):
    loaded(app, window, dialogs, subset_file(tmp_path))
    ui = window.ui
    set_ridge_widgets_off_default(ui)
    ui.sample_no_entry.setText("60")
    ui.burn_in_entry.setText("20")
    ui.bayesian_chains_entry.setText("3")
    ui.bayesian_seed_entry.setText("11")
    ui.credible_level_choice.setCurrentText(label)  # the GUI and the options class start at 99%
    received = options_received(monkeypatch, "run_bayesian")
    run(app, window, window.bayesian_run_callback)
    sampling = {"NMC_sample": 60, "burn_in": 20, "n_chains": 3, "seed": 11, "credible_level": level, "parallel": True}
    assert received == [BayesianOptions(**RIDGE_OFF_DEFAULT, **sampling)]
    assert not dialogs["errors"] and window.result.options == received[0]


def test_bht_run_sends_the_option_of_every_basis_widget(app, window, dialogs, monkeypatch, tmp_path):
    loaded(app, window, dialogs, subset_file(tmp_path))
    set_ridge_widgets_off_default(window.ui)
    received = options_received(monkeypatch, "run_bht_consistency")
    run(app, window, window.BHT_run_callback)
    # BHT fits both parts with its own noise and regularization: only the basis and inductance widgets apply.
    basis = {name: RIDGE_OFF_DEFAULT[name] for name in BASIS_OPTIONS}
    assert received == [BHTOptions(**basis, induct_used=RIDGE_OFF_DEFAULT["induct_used"])]
    assert not dialogs["errors"] and window.result.options == received[0]


def test_bht_run_sends_the_inductance_and_the_tau_grid_extension(app, window, dialogs, monkeypatch, tmp_path):
    loaded(app, window, dialogs, subset_file(tmp_path))
    ui = window.ui
    choose(ui.induct_choice, 1)
    ui.tau_extension_entry.setText("1; 0.5")
    received = options_received(monkeypatch, "run_bht_consistency")
    result = run(app, window, window.BHT_run_callback)
    # An extension entered: the run takes the grid shown, with the tau_mode that BHT does not default to.
    assert received == [BHTOptions(induct_used=1, tau_mode="1/(2pi f)", tau_extension=(1.0, 0.5))]
    assert not dialogs["errors"] and result.options == received[0]
    ui.tau_extension_entry.setText("1")
    window.BHT_run_callback()
    assert "τ grid extension" in dialogs["errors"].pop()[1] and len(received) == 1


@pytest.mark.filterwarnings("ignore:Peak fit relative L2 error")  # two slow components leave the fast arc unfitted
def test_peak_run_sends_the_option_of_every_widget(app, window, dialogs, monkeypatch, tmp_path):
    loaded(app, window, dialogs, subset_file(tmp_path))
    ui = window.ui
    set_ridge_widgets_off_default(ui)
    ui.peak_num_entry.setText("2")
    choose(ui.peak_method_choice, "separate")
    choose(ui.peak_selection_policy_choice, "low_frequency_first")
    received = options_received(monkeypatch, "run_peak_analysis")
    run(app, window, window.peak_analysis_run_callback)
    peaks = {"peak_method": "separate", "N_peaks": 2, "selection_policy": "low_frequency_first"}
    assert received == [PeakOptions(**RIDGE_OFF_DEFAULT, **peaks)]
    assert not dialogs["errors"] and window.result.options == received[0]


@pytest.mark.parametrize(
    ("induct_used", "points", "kept"),
    [(1, slice(None, None, 3), 27), (2, slice(51, None), 28)],  # the last 30 points hold the two inductive ones
)
def test_a_peak_count_above_the_limit_shows_a_dialog_and_starts_no_run(
    app, window, dialogs, monkeypatch, tmp_path, induct_used, points, kept
):
    entry = api.load_eis_file(EXAMPLE)
    path = tmp_path / "part.csv"
    np.savetxt(path, np.column_stack((entry.freq, entry.Z_prime, entry.Z_double_prime))[points], delimiter=",")
    choose(window.ui.induct_choice, induct_used)
    loaded(app, window, dialogs, str(path))
    assert window.data.freq.size == kept
    received = options_received(monkeypatch, "run_peak_analysis")
    window.ui.peak_num_entry.setText("10")
    window.peak_analysis_run_callback()
    message = f"N_peaks=10 exceeds the 9 peaks that {kept} frequencies support (three parameters per peak, at most 10)."
    assert dialogs["errors"] == [("Peak Fit Failed", message)]
    assert received == [] and window._worker is None and window.result is None


def test_the_tau_grid_extension_reaches_the_ridge_and_bht_runs(app, window, dialogs, monkeypatch, tmp_path):
    loaded(app, window, dialogs, subset_file(tmp_path))
    ui = window.ui
    assert ui.tau_extension_entry.text() == "0; 0.8"
    choose(ui.lambda_choice, "custom")
    ui.tau_extension_entry.setText("1; 0.5")
    simple, bht = options_received(monkeypatch, "run_simple"), options_received(monkeypatch, "run_bht_consistency")
    result = run(app, window, window.simple_run_callback)
    assert simple[0].tau_extension == (1.0, 0.5) and result.options.tau_extension == (1.0, 0.5)
    run(app, window, window.BHT_run_callback)
    assert bht[0].tau_extension == (1.0, 0.5) and bht[0].tau_grid is None
    for text in ("1", "-1; 0", "a; b", "10.5; 0", "0; 11", "1; 2; 3"):
        ui.tau_extension_entry.setText(text)
        with pytest.raises(OptionError, match="from 0 to 10"):
            window._read_tau_extension()
        window.simple_run_callback()
        assert "τ grid extension" in dialogs["errors"].pop()[1]
    assert len(simple) == 1
    ui.tau_extension_entry.setText("10; 10")
    run(app, window, window.simple_run_callback)
    assert simple[1].tau_extension == (10.0, 10.0)


def runs_started(monkeypatch, window):
    """Record the options of every run that the window starts, instead of starting it."""
    started = []
    monkeypatch.setattr(
        window, "_start", lambda _job, _run, _finish, _entry, options, **kwargs: started.append(options)
    )
    return started


@pytest.mark.parametrize(
    ("entry", "text"), [("sigma_n_entry", "1,5e-3"), ("sigma_n_entry", "1,5"), ("tau_extension_entry", "0,5")]
)
def test_a_decimal_comma_in_a_pair_field_opens_a_dialog_and_starts_no_run(
    app, window, dialogs, monkeypatch, entry, text
):
    """A comma is no pair separator: '1,5e-3' is not read as the pair (1, 0.005), nor '0,5' as (0, 5) decades."""
    loaded(app, window, dialogs)
    ui = window.ui
    ui.sigma_n_externally_justified.setChecked(True)
    ui.sigma_n_entry.setText("1.5e-3")
    getattr(ui, entry).setText(text)
    started = runs_started(monkeypatch, window)
    window.simple_run_callback()
    field = (
        "Known sigma_n takes one number, or two" if entry == "sigma_n_entry" else "τ grid extension takes two numbers"
    )
    message = f"{field} separated by a semicolon, written with a decimal point; got '{text}'."
    assert dialogs["errors"] == [("DRT Fit Failed", message)] and started == []


def test_a_pair_field_takes_two_numbers_separated_by_a_semicolon(app, window, dialogs, monkeypatch):
    loaded(app, window, dialogs)
    ui = window.ui
    started = runs_started(monkeypatch, window)
    ui.sigma_n_externally_justified.setChecked(True)
    for sigma_n, extension, expected in (
        ("0.05; 0.02", "0.5; 0.5", ((0.05, 0.02), (0.5, 0.5))),
        ("1.5e-3", "0;1", (0.0015, (0.0, 1.0))),
    ):
        ui.sigma_n_entry.setText(sigma_n)
        ui.tau_extension_entry.setText(extension)
        window.simple_run_callback()
        assert (started[-1].sigma_n, started[-1].tau_extension) == expected
    assert len(started) == 2 and not dialogs["errors"]


def test_shape_control_shows_the_value_typed_for_a_mode_again(app, window, dialogs):
    loaded(app, window, dialogs)
    ui = window.ui
    ui.shape_value_entry.setText("0.5")
    shown = []
    for _ in range(2):
        for mode in ("Shape Factor", "FWHM Coefficient"):
            choose(ui.shape_control_choice, mode)
            shown.append(ui.shape_value_entry.text())
    assert shown[1::2] == ["0.5", "0.5"] and shown[0] == shown[2]  # not '0.499999999999999' (15-digit text)
    # The Shape Factor shown in between is written with repr, so it converts back to exactly 0.5.
    tau, rbf_type = window._collocation_tau(), ui.discre_choice.currentData()
    epsilon = rbf_kernels.compute_epsilon(tau, float(shown[0]), rbf_type, "Shape Factor")
    assert rbf_kernels.shape_control_value_from_epsilon(tau, epsilon, rbf_type, "FWHM Coefficient") == 0.5


@pytest.mark.parametrize(("text", "extension"), [("0; 0", (0.0, 0.0)), ("1; 0.5", (1.0, 0.5))])
def test_the_tau_mode_reaches_every_run_and_the_envelope_scan(
    app, window, dialogs, monkeypatch, tmp_path, text, extension
):
    loaded(app, window, dialogs, subset_file(tmp_path))
    ui = window.ui
    choose(ui.lambda_choice, "custom")
    choose(ui.tau_mode_choice, "1/f")
    ui.tau_extension_entry.setText(text)
    epsilon = ui.effective_epsilon_entry.text()
    choose(ui.tau_mode_choice, "1/(2pi f)")
    ui.tau_extension_entry.setText(text)  # 0; 0, the extension of 1/f, becomes 0; 0.8 with the default grid
    assert ui.effective_epsilon_entry.text() == epsilon  # 1/(2pi f) shifts the grid; its log step stays
    # 1/(2pi f) is the default tau_mode and is not sent; neither extension is the default one.
    grid = {"tau_mode": None, "tau_extension": extension}
    assert {name: window._ridge_options().get(name) for name in grid} == grid

    result = run(app, window, window.simple_run_callback)
    assert result.options.tau_mode == "1/(2pi f)" and result.options.tau_extension == extension
    np.testing.assert_allclose(result.tau, collocation_tau(window.data.freq, extension, "1/(2pi f)"))
    if not any(extension):
        np.testing.assert_allclose(result.tau, 1.0 / (2.0 * np.pi * window.data.freq))

    sent = []
    monkeypatch.setattr(window, "_run", lambda _job, _run, options: sent.append(options))
    for callback in (window.bayesian_run_callback, window.peak_analysis_run_callback, window.BHT_run_callback):
        callback()
    assert [type(options) for options in sent] == [BayesianOptions, PeakOptions, BHTOptions]
    assert all((options.tau_mode, options.tau_extension) == ("1/(2pi f)", extension) for options in sent)
    scans = []
    monkeypatch.setattr(window, "_start", lambda _job, _function, _finish, _entry, **kwargs: scans.append(kwargs))
    window.envelope_suggest_callback()
    assert [{name: scan.get(name) for name in grid} for scan in scans] == [grid]
    assert not dialogs["errors"]

    loaded(app, window, dialogs)  # a method preference, which a new spectrum keeps
    assert ui.tau_mode_choice.currentData() == "1/(2pi f)"
    choose(ui.tau_mode_choice, "1/f")
    assert window._ridge_options()["tau_mode"] == "1/f"
    choose(ui.tau_mode_choice, "1/(2pi f)")
    assert "tau_mode" not in window._ridge_options()  # the default grid sends nothing


def test_a_hilbert_transform_run_keeps_its_own_default_grid_while_the_tau_grid_controls_are_at_start_up(
    app, window, dialogs, monkeypatch, tmp_path
):
    loaded(app, window, dialogs, subset_file(tmp_path))
    ui = window.ui
    sent = []
    monkeypatch.setattr(window, "_run", lambda _job, _run, options: sent.append(options))

    def grid_sent(callback):
        callback()
        options = sent.pop()
        return options.tau_mode, options.tau_extension, options.tau_grid

    # At start-up the controls show the default grid of the ridge runs; a Hilbert Transform run takes its own.
    assert (ui.tau_mode_choice.currentData(), ui.tau_extension_entry.text()) == ("1/(2pi f)", "0; 0.8")
    assert grid_sent(window.simple_run_callback) == ("1/(2pi f)", (0.0, 0.8), None)
    assert grid_sent(window.BHT_run_callback) == ("1/f", (0.0, 0.0), None)
    # An extension entered is the user's choice: the run takes the grid shown. One that reads the start-up
    # extension again (typed back, or restored by an import) is the start-up state again.
    ui.tau_extension_entry.setText("0; 1")
    assert grid_sent(window.BHT_run_callback) == ("1/(2pi f)", (0.0, 1.0), None)
    ui.tau_extension_entry.setText("")
    assert grid_sent(window.BHT_run_callback) == ("1/(2pi f)", (0.0, 0.0), None)
    ui.tau_extension_entry.setText("1; 0")
    loaded(app, window, dialogs)
    assert ui.tau_extension_entry.text() == "0; 0.8"
    assert grid_sent(window.BHT_run_callback) == ("1/f", (0.0, 0.0), None)
    # A τ grid chosen is the user's choice too, even when it is the start-up one again, and a new spectrum keeps it.
    choose(ui.tau_mode_choice, "1/f")
    assert grid_sent(window.BHT_run_callback) == ("1/f", (0.0, 0.0), None)
    choose(ui.tau_mode_choice, "1/(2pi f)")
    assert ui.tau_extension_entry.text() == "0; 0.8"
    assert grid_sent(window.BHT_run_callback) == ("1/(2pi f)", (0.0, 0.8), None)
    loaded(app, window, dialogs)
    assert grid_sent(window.BHT_run_callback) == ("1/(2pi f)", (0.0, 0.8), None)
    choose(ui.tau_mode_choice, "custom")
    mode, extension, tau_grid = grid_sent(window.BHT_run_callback)
    assert (mode, extension) == ("1/f", (0.0, 0.0))
    np.testing.assert_allclose(tau_grid, window._read_custom_tau_grid(), rtol=1e-15)
    assert not dialogs["errors"]


def test_the_details_of_a_hilbert_transform_run_name_its_grid(app, window, dialogs, tmp_path):
    loaded(app, window, dialogs, subset_file(tmp_path))
    ui = window.ui
    result = run(app, window, window.BHT_run_callback)
    np.testing.assert_array_equal(result.tau, 1.0 / window.data.freq)
    grid_line = (
        "τ grid: τ = 1/f (legacy), extension 0; 0 decades (fast; slow), the default grid of the Hilbert transform."
    )
    assert window._details.splitlines()[1] == grid_line
    ui.tau_extension_entry.setText("0.5; 0.8")
    run(app, window, window.BHT_run_callback)
    assert window._details.splitlines()[1] == "τ grid: τ = 1/(2πf), extension 0.5; 0.8 decades (fast; slow)."
    choose(ui.tau_mode_choice, "custom")
    result = run(app, window, window.BHT_run_callback)
    tau = result.options.tau_grid
    expected = f"τ grid: Custom range, {len(tau)} nodes from {min(tau):.3g} s to {max(tau):.3g} s."
    assert window._details.splitlines()[1] == expected
    assert not dialogs["errors"]


def test_each_tau_mode_comes_with_its_extension_and_the_legacy_grid_is_sent(app, window, dialogs, tmp_path):
    loaded(app, window, dialogs, subset_file(tmp_path))
    ui = window.ui

    def grid_sent():
        return {name: window._ridge_options().get(name) for name in ("tau_mode", "tau_extension")}

    # The default grid, 1/(2 pi f) continued 0.8 decades toward slow times, sends nothing.
    assert (ui.tau_mode_choice.currentData(), ui.tau_extension_entry.text()) == ("1/(2pi f)", "0; 0.8")
    assert grid_sent() == {"tau_mode": None, "tau_extension": None}
    # 1/f takes the extension of the legacy grid, and both options are sent.
    choose(ui.tau_mode_choice, "1/f")
    assert ui.tau_extension_entry.text() == "0; 0"
    assert grid_sent() == {"tau_mode": "1/f", "tau_extension": (0.0, 0.0)}
    choose(ui.lambda_choice, "custom")
    result = run(app, window, window.simple_run_callback)
    np.testing.assert_array_equal(result.tau, 1.0 / window.data.freq)
    # A new spectrum resets the extension to the one of the chosen grid.
    ui.tau_extension_entry.setText("1; 0")
    loaded(app, window, dialogs)
    assert (ui.tau_mode_choice.currentData(), ui.tau_extension_entry.text()) == ("1/f", "0; 0")
    choose(ui.tau_mode_choice, "1/(2pi f)")
    assert ui.tau_extension_entry.text() == "0; 0.8"
    # An extension of the user's own stays when the grid changes; an empty one is no extension.
    ui.tau_extension_entry.setText("1; 0.5")
    choose(ui.tau_mode_choice, "1/f")
    assert ui.tau_extension_entry.text() == "1; 0.5"
    choose(ui.tau_mode_choice, "1/(2pi f)")
    ui.tau_extension_entry.setText("")
    assert grid_sent() == {"tau_mode": None, "tau_extension": (0.0, 0.0)}
    assert not dialogs["errors"]


def test_custom_range_between_two_grids_leaves_each_its_extension(window):
    ui = window.ui
    # Custom range leaves the extension of the grid chosen before it, which still owns it: the next grid replaces it.
    for grid, extension in (("1/f", "0; 0"), ("1/(2pi f)", "0; 0.8")):
        choose(ui.tau_mode_choice, "custom")
        choose(ui.tau_mode_choice, grid)
        assert ui.tau_extension_entry.text() == extension, grid
    assert window._grid_options() == {}
    choose(ui.tau_mode_choice, "custom")
    choose(ui.tau_mode_choice, "1/f")
    assert window._grid_options() == {"tau_mode": "1/f", "tau_extension": (0.0, 0.0)}


DATA_1 = str(MEASURED / "data_1.csv")


def custom_fields(ui):
    return ui.tau_min_entry, ui.tau_max_entry, ui.tau_density_entry


def custom_texts(ui):
    return tuple(entry.text() for entry in custom_fields(ui))


def enter_custom_range(ui, *texts):
    for entry, text in zip(custom_fields(ui), texts):
        entry.setText(text)


def test_custom_range_fields_are_enabled_only_for_custom_range_and_disable_the_extension(window):
    ui = window.ui
    assert ui.tau_mode_choice.itemText(ui.tau_mode_choice.findData("custom")) == "Custom range"
    labels = (ui.tau_min_label, ui.tau_max_label, ui.tau_density_label)
    assert [label.text() for label in labels] == ["min / s", "max / s", "pts / decade"]
    extension = (ui.tau_extension_label, ui.tau_extension_entry)
    for grid in ("1/f", "1/(2pi f)", "custom", "1/f"):
        choose(ui.tau_mode_choice, grid)
        custom = grid == "custom"
        assert all(widget.isEnabled() == custom for widget in (*labels, *custom_fields(ui))), grid
        assert all(widget.isEnabled() != custom for widget in extension), grid
    assert custom_texts(ui) == ("1e-07", "1000", "10")  # the proposal without data


@pytest.mark.gui
@pytest.mark.skipif(GUI is None, reason="the GUI needs PyQt5")
def test_the_custom_range_grid_and_its_suggestion_follow_the_drttools_rules():
    np.testing.assert_array_equal(GUI.custom_tau_grid(("1e-4", "1e3", "10")), np.logspace(-4, 3, 71))
    assert GUI.custom_tau_grid((" 1 ", "100", "2.25")).size == 6  # round(2 * 2.25) + 1, the half rounded up
    assert GUI.custom_tau_grid(("1", "10", "1")).size == 2
    # [1/f_max, 1/f_min] rounded outward to whole decades, at the points per decade of the data.
    assert GUI.suggested_custom_tau(np.logspace(5, -1, 61)) == ("1e-05", "10", "10")
    assert GUI.suggested_custom_tau(np.logspace(np.log10(2e5), np.log10(0.03), 40)) == ("1e-06", "100", "6")
    assert GUI.suggested_custom_tau(np.array([1e3, 1e2])) == ("0.001", "0.01", "1")
    assert GUI.suggested_custom_tau() == GUI.DEFAULT_CUSTOM_TAU == ("1e-07", "1000", "10")


@pytest.mark.gui
@pytest.mark.skipif(GUI is None, reason="the GUI needs PyQt5")
@pytest.mark.parametrize(
    ("texts", "nodes"), [(("1e-6", "100", "1e12"), "8000000000001"), (("1e-6", "100", "1000"), "8001")]
)
def test_a_custom_range_of_more_than_2000_nodes_is_refused_before_it_is_built(texts, nodes):
    with pytest.raises(OptionError, match=f"would have {nodes} nodes; at most 2000 are allowed"):
        GUI.custom_tau_grid(texts)
    with pytest.raises(OptionError, match="at most 2000 are allowed"):
        GUI.custom_tau_grid(("1e-6", "100", "1e300"))  # more nodes than a float counts
    assert GUI.custom_tau_grid(("1e-7", "1e3", "199")).size == 1991
    assert GUI.custom_tau_grid(("1e-7", "1e3", "199.9")).size == 2000


@pytest.mark.gui
@pytest.mark.skipif(GUI is None, reason="the GUI needs PyQt5")
@pytest.mark.parametrize(
    ("freq", "suggestion"),
    [
        (100.0 + 0.01 * np.arange(5), ("0.001", "0.01", "1999")),  # 23030 points per decade in the data
        (100.0 + 0.001 * np.arange(5), ("0.001", "0.01", "1999")),
        (np.logspace(5.0, -2.0, 5000), ("1e-05", "100", "285")),  # 714 points per decade in the data, 7 decades
        (np.logspace(5.0, -1.0, 1999), ("1e-05", "10", "333")),  # the density of the data: 1999 nodes
    ],
)
def test_the_suggested_custom_range_never_exceeds_the_node_limit(freq, suggestion):
    assert GUI.suggested_custom_tau(freq) == suggestion
    assert GUI.custom_tau_grid(suggestion).size <= MAX_COLLOCATION_NODES


def test_a_grid_too_large_to_fit_shows_its_refusal_in_the_preview_and_starts_no_assembly(
    app, window, dialogs, monkeypatch, tmp_path
):
    armed, reached = [True], []

    def refuse(name, real):
        def assembler(*args, **kwargs):
            if armed[0]:
                reached.append(name)
                raise AssertionError(f"{name} was reached")
            return real(*args, **kwargs)

        return assembler

    for name in ("compute_epsilon", "assemble_A_re_im", "assemble_regularization_M"):
        monkeypatch.setattr(rbf_kernels, name, refuse(name, getattr(rbf_kernels, name)))
    freq = 100.0 + 0.001 * np.arange(5)
    Z = 1.0 + 1.0 / (1.0 + 1j * 2.0 * np.pi * freq * 1e-3)
    path = tmp_path / "narrow.csv"
    np.savetxt(path, np.column_stack((freq, Z.real, Z.imag)), delimiter=",")
    ui = loaded(app, window, dialogs, str(path)).ui
    preview = ui.effective_epsilon_entry.text()
    assert preview.startswith("The collocation grid would have 184,216 nodes") and "253 GiB" in preview
    assert ui.effective_epsilon_entry.toolTip() == preview
    run(app, window, window.simple_run_callback)
    assert window.result is None and dialogs["errors"][-1][1].startswith(preview)
    assert reached == []
    # The measured nodes alone: the preview shows epsilon again, and the run fits them.
    armed[0] = False
    ui.tau_extension_entry.setText("0; 0")
    app.processEvents()
    assert float(ui.effective_epsilon_entry.text()) > 0.0
    assert ui.effective_epsilon_entry.toolTip() == layout.EPSILON_TOOLTIP


def test_typing_a_custom_range_too_dense_lets_no_exception_out_and_a_run_restores_it(app, window, dialogs, monkeypatch):
    escaped = []
    monkeypatch.setattr(sys, "excepthook", lambda *args: escaped.append(args))
    loaded(app, window, dialogs, DATA_1)
    ui = window.ui
    choose(ui.tau_mode_choice, "custom")
    enter_custom_range(ui, "1e-6", "100", "10")
    ui.tau_min_entry.editingFinished.emit()
    epsilon = ui.effective_epsilon_entry.text()
    started = []
    monkeypatch.setattr(window, "_start", lambda *args, **kwargs: started.append(args))
    for text in ("1", "1e", "1e1", "1e12"):  # typed key by key into pts / decade
        ui.tau_density_entry.setText(text)
    app.processEvents()
    assert not escaped and ui.effective_epsilon_entry.text() == epsilon  # the last valid grid stays
    window.simple_run_callback()
    title, text = dialogs["errors"].pop()
    assert title == "DRT Fit Failed" and "at most 2000 are allowed" in text, (title, text)
    assert custom_texts(ui) == ("1e-6", "100", "10")
    assert not started and not escaped and not dialogs["errors"] and window.result is None


def test_custom_range_proposes_the_window_of_the_data_keeps_a_typed_range_and_resets_on_import(app, window, dialogs):
    ui = window.ui
    loaded(app, window, dialogs, DATA_1)  # 107 points from 999 Hz to 5 mHz: 1/f from 1.001e-3 s to 200 s
    choose(ui.tau_mode_choice, "custom")
    assert custom_texts(ui) == ("0.001", "1000", "20")
    enter_custom_range(ui, "1e-4", "1e3", "10")
    for grid in ("1/f", "custom"):  # kept while the spectrum stays
        choose(ui.tau_mode_choice, grid)
    choose(ui.induct_choice, 2)
    assert custom_texts(ui) == ("1e-4", "1e3", "10")
    choose(ui.induct_choice, 1)

    loaded(app, window, dialogs, str(MEASURED / "zarc_data.txt"))
    freq = window.data.freq
    fast, slow = np.floor(np.log10(1 / freq.max())), np.ceil(np.log10(1 / freq.min()))
    density = np.floor((freq.size - 1) / np.log10(freq.max() / freq.min()) + 0.5)
    assert ui.tau_mode_choice.currentData() == "custom"
    assert [float(text) for text in custom_texts(ui)] == [10.0**fast, 10.0**slow, density]
    assert custom_texts(ui) != ("0.001", "1000", "20")

    choose(ui.tau_mode_choice, "1/f")
    loaded(app, window, dialogs, DATA_1)
    enter_custom_range(ui, "1e-4", "1e3", "10")  # disabled, as it is not used
    loaded(app, window, dialogs, DATA_1)  # an import proposes the window of the data again
    choose(ui.tau_mode_choice, "custom")
    assert custom_texts(ui) == ("0.001", "1000", "20")
    assert not dialogs["errors"]


def test_the_custom_range_reaches_every_run_the_envelope_scan_and_the_epsilon_display(
    app, window, dialogs, monkeypatch, tmp_path
):
    loaded(app, window, dialogs, subset_file(tmp_path))
    ui = window.ui
    ui.tau_extension_entry.setText("1; 0.5")  # not used with Custom range, and not sent
    choose(ui.tau_mode_choice, "custom")
    enter_custom_range(ui, "1e-6", "10", "4")
    grid = np.logspace(-6, 1, 29)
    epsilon = rbf_kernels.compute_epsilon(grid, 0.5, "Gaussian", "FWHM Coefficient")
    assert float(ui.effective_epsilon_entry.text()) == pytest.approx(epsilon, rel=1e-14)
    assert {name: window._ridge_options().get(name) for name in ("tau_mode", "tau_extension")} == {
        "tau_mode": None,
        "tau_extension": None,
    }
    sent = {"tau_grid": tuple(grid)}

    result = run(app, window, window.simple_run_callback)
    np.testing.assert_allclose(result.tau, grid, rtol=1e-15)
    runs = []
    monkeypatch.setattr(window, "_run", lambda _job, _run, options: runs.append(options))
    for callback in (window.bayesian_run_callback, window.peak_analysis_run_callback, window.BHT_run_callback):
        callback()
    assert [type(options) for options in runs] == [BayesianOptions, PeakOptions, BHTOptions]
    for options in (result.options, *runs):
        assert (options.tau_mode, options.tau_extension) == ("1/f", (0.0, 0.0))
        np.testing.assert_allclose(options.tau_grid, sent["tau_grid"], rtol=1e-15)
    scans = []
    monkeypatch.setattr(window, "_start", lambda _job, _function, _finish, _entry, **kwargs: scans.append(kwargs))
    window.envelope_suggest_callback()
    assert [{name: scan.get(name) for name in ("tau_grid", "tau_mode", "tau_extension")} for scan in scans] == [
        {**sent, "tau_mode": None, "tau_extension": None}
    ]
    assert not dialogs["errors"]


@pytest.mark.parametrize(
    ("texts", "message"),
    [
        (("abc", "1e3", "10"), "min / s must be a number; got 'abc'"),
        (("1e-4", "1e-5", "10"), "max / s must exceed min / s"),
        (("1e-4", "1e-4", "10"), "max / s must exceed min / s"),
        (("-1e-4", "1e3", "10"), "min / s must be positive"),
        (("0", "1e3", "10"), "min / s must be positive"),
        (("1e-4", "1e3", "0.5"), "pts / decade must be at least 1"),
        (("1e-4", "inf", "10"), "max / s must be positive and finite"),
        (("1", "1.5", "1"), "gives a grid of one point"),
    ],
)
def test_an_invalid_custom_range_is_reported_starts_no_run_and_restores_the_previous_range(
    app, window, dialogs, monkeypatch, texts, message
):
    loaded(app, window, dialogs, DATA_1)
    ui = window.ui
    choose(ui.tau_mode_choice, "custom")
    enter_custom_range(ui, "1e-4", "1e3", "10")
    ui.tau_min_entry.editingFinished.emit()  # leaving a field keeps a valid range
    started = []
    monkeypatch.setattr(window, "_start", lambda *args, **kwargs: started.append(args))
    callbacks = {
        window.simple_run_callback: "DRT Fit Failed",
        window.bayesian_run_callback: "Bayesian Sampling Failed",
        window.BHT_run_callback: "BHT Fit Failed",
        window.peak_analysis_run_callback: "Peak Fit Failed",
        window.envelope_suggest_callback: "Envelope scan error",
    }
    for callback, expected in callbacks.items():
        enter_custom_range(ui, *texts)
        callback()
        title, text = dialogs["errors"].pop()
        assert title == expected and message in text, (title, text)
        assert custom_texts(ui) == ("1e-4", "1e3", "10")
    enter_custom_range(ui, *texts)
    ui.tau_max_entry.editingFinished.emit()  # leaving the field reports it at once
    title, text = dialogs["errors"].pop()
    assert title == "Invalid Relaxation-Time Grid" and message in text
    assert custom_texts(ui) == ("1e-4", "1e3", "10")
    assert not started and not dialogs["errors"] and window.result is None


@pytest.mark.filterwarnings("ignore::pyDRTtools.grid_diagnostics.CollocationGridWarning")  # the API run
def test_a_gui_run_on_a_custom_range_equals_the_api_run_with_tau_grid_and_exports_it_alike(
    app, window, dialogs, tmp_path
):
    loaded(app, window, dialogs, DATA_1)
    ui = window.ui
    choose(ui.tau_mode_choice, "custom")
    enter_custom_range(ui, "1e-4", "1e3", "10")
    result = run(app, window, window.simple_run_callback)
    reference = api.run_simple(
        DATA_1,
        cv_type="custom",
        reg_param=1e-3,
        induct_used=ui.induct_choice.currentData(),
        tau_grid=np.logspace(-4, 3, 71),
    )
    np.testing.assert_array_equal(result.gamma, reference.gamma)
    assert result.options == reference.options
    dialogs["save"] = [str(tmp_path / "drt.csv")]
    window.export_DRT()
    exported = json.loads((tmp_path / "drt.csv.metadata.json").read_text(encoding="utf-8"))["run_options"]
    expected = io.export_metadata(reference)["run_options"]
    assert exported["tau_grid"] == expected["tau_grid"] and len(exported["tau_grid"]) == 71
    assert {name: exported[name] for name in expected} == expected
    assert not dialogs["errors"]


def test_envelope_scan_sends_the_option_of_every_widget_it_uses(app, window, dialogs, monkeypatch, tmp_path):
    loaded(app, window, dialogs, subset_file(tmp_path))
    set_ridge_widgets_off_default(window.ui)
    choose(window.ui.credible_level_choice, 0.95)  # the window starts at 99%
    received, real = [], GUI.suggest_lambda_by_envelope

    def record_then_scan(entry, **kwargs):
        received.append((entry, {name: value for name, value in kwargs.items() if name != "progress_callback"}))
        return real(entry, **kwargs)

    monkeypatch.setattr(GUI, "suggest_lambda_by_envelope", record_then_scan)
    window.envelope_suggest_callback()
    wait(app, window)
    app.processEvents()
    [(entry, sent)] = received
    np.testing.assert_array_equal(entry.Z_exp, window.data.Z_exp)
    # The scan proposes lambda, so the selector and the lambda entry are not sent.
    scanned = {name: value for name, value in RIDGE_OFF_DEFAULT.items() if name not in ("cv_type", "reg_param")}
    assert sent == {**scanned, "credible_level": 0.95}
    assert not dialogs["errors"]


def test_invalid_entries_are_reported_and_nothing_runs(app, window, dialogs):
    loaded(app, window, dialogs)
    window.ui.lambda_choice.setCurrentIndex(window.ui.lambda_choice.findData("custom"))
    window.ui.reg_param_entry.setText("abc")
    window.simple_run_callback()
    window.ui.reg_param_entry.setText(r"1\2")
    window.simple_run_callback()
    assert dialogs["errors"].pop()[1].endswith(r"got '1\2'.")  # as typed, not its repr
    window.ui.reg_param_entry.setText("1e-3")
    window.ui.sigma_n_externally_justified.setChecked(True)
    window.bayesian_run_callback()
    window.ui.sigma_n_externally_justified.setChecked(False)
    assert window.ui.burn_in_entry.text() == ""  # blank: half of the samples
    window.ui.sample_no_entry.setText("10")  # the default burn-in of half would keep five draws
    window.bayesian_run_callback()
    assert "Samples per chain must be an integer of at least 11" in dialogs["errors"][-1][1]
    window.ui.sample_no_entry.setText("400")
    window.ui.bayesian_seed_entry.setText("1e999999999")  # an integer, but rejected before int() builds it
    window.bayesian_run_callback()
    assert "Bayesian seed" in dialogs["errors"][-1][1]
    window.ui.peak_num_entry.setText("0")
    window.peak_analysis_run_callback()
    assert len(dialogs["errors"]) == 5
    assert window._worker is None and window.result is None


@pytest.mark.parametrize(
    ("seed_text", "seed"), [("7", 7), ("9007199254740993", 2**53 + 1), ("9.007199254740993e15", 2**53 + 1)]
)
def test_bayesian_run_shows_the_band_and_its_details(app, window, dialogs, tmp_path, seed_text, seed):
    loaded(app, window, dialogs, subset_file(tmp_path))
    ui = window.ui
    choose(ui.lambda_choice, "custom")
    ui.sample_no_entry.setText("60")
    ui.burn_in_entry.setText("20")
    ui.bayesian_chains_entry.setText("2")
    ui.bayesian_seed_entry.setText(seed_text)
    ui.credible_level_choice.setCurrentText("99%")
    result = run(app, window, window.bayesian_run_callback)
    assert result.options.credible_level == 0.99 and result.diagnostics["seed"] == seed
    assert result.options.burn_in == 20 and result.diagnostics["draws_per_chain"] == 40
    lines = drawn(window)
    np.testing.assert_allclose(lines[1], result.mean)
    assert window._canvas.axes.collections  # the credible band

    # The status bar names the sampler, the chains and R-hat, also when the run warns (40 draws per chain do).
    rhat = result.diagnostics["rhat_max"]
    assert window.statusBar().currentMessage().startswith(f"Bayesian DRT run (exact HMC, 2 chains, R-hat {rhat:.3f})")

    window.show_details()
    _title, text, _info = dialogs["shown"][-1]
    assert result.message.splitlines()[0] in text
    # The sampling summary does not name the lambda rule: the lambda line and the peak sensitivity follow it.
    ridge = result.ridge
    sensitivity = grid_diagnostics.lambda_sensitivity_summary(ridge.lambda_sensitivity)
    assert "\nlambda = 0.001 (custom).\n" + sensitivity + "\n" in text
    assert ridge.lambda_summary() == f"lambda = 0.001 (custom). {sensitivity}"


def test_a_bayesian_run_on_a_sharp_spectrum_names_the_rejection_sampler(app, window, dialogs):
    """A sharp single RC: the default sampler takes the orthant rejection envelope there."""
    loaded(app, window, dialogs, str(ROOT / "tests" / "fixtures" / "A_RC_Ohm_Ohm.csv"))
    ui = window.ui
    choose(ui.discre_choice, "Gaussian")
    choose(ui.der_choice, "1st order")
    choose(ui.shape_control_choice, "FWHM Coefficient")
    ui.shape_value_entry.setText("0.5")
    choose(ui.lambda_choice, "custom")
    ui.reg_param_entry.setText("0.01")
    ui.sample_no_entry.setText("400")
    ui.burn_in_entry.setText("")
    ui.bayesian_chains_entry.setText("2")
    ui.bayesian_seed_entry.setText("1")
    result = run(app, window, window.bayesian_run_callback)
    d = result.diagnostics
    assert d["sampler"] == "rejection"
    message = window.statusBar().currentMessage()
    assert message.startswith(f"Bayesian DRT run (rejection sampling, 2 chains, R-hat {d['rhat_max']:.3f}) completed")
    assert GUI._sampling_note(result) in message and GUI._sampling_note(None) == ""
    one_chain = dataclasses.replace(result, diagnostics={**d, "n_chains": 1, "sampler": "hmc"})
    assert GUI._sampling_note(one_chain).startswith(" (exact HMC, 1 chain, R-hat ")


def test_cancelling_a_bayesian_run_keeps_the_data_and_reports_it(app, window, dialogs):
    loaded(app, window, dialogs)
    window.ui.sample_no_entry.setText("200000")
    window.bayesian_run_callback()
    assert window.ui.cancel_button.isVisible()
    assert not window.ui.simple_run_button.isEnabled()
    window.cancel_run()
    wait(app, window)
    assert window.result is None
    assert not dialogs["errors"]
    assert window.ui.simple_run_button.isEnabled() and not window.ui.cancel_button.isVisible()


def test_cancelling_a_parallel_bayesian_run_leaves_no_worker_process(app, window, dialogs, worker_processes):
    """T1. The window samples its chains in worker processes (parallel=True). Cancelled while they sample, the run
    leaves none behind: every worker has exited within 30 s of the end of the job."""
    loaded(app, window, dialogs)
    window.ui.sample_no_entry.setText("200000")  # minutes of sampling: the cancel comes while the chains run
    chains = int(window.ui.bayesian_chains_entry.text())
    before = set(multiprocessing.active_children())
    window.bayesian_run_callback()
    workers, deadline = set(), time.monotonic() + 120
    while len(workers) < min(chains, os.cpu_count()) and time.monotonic() < deadline:
        app.processEvents(QtCore.QEventLoop.AllEvents, 50)
        workers |= set(multiprocessing.active_children()) - before
        time.sleep(0.01)
    assert len(workers) == min(chains, os.cpu_count()) and os.getpid() not in {worker.pid for worker in workers}
    window.cancel_run()
    wait(app, window)
    assert window.result is None and not dialogs["errors"]
    for worker in workers:
        worker.join(timeout=30)
    assert not [worker.pid for worker in workers if worker.is_alive()]


def _simple_executor():
    """The function that ``api.run_simple`` calls with the copied entry, the options and the progress callback."""
    return api._METHODS[api.METHOD_SIMPLE][1]


def _patch_simple_executor(monkeypatch, executor):
    monkeypatch.setitem(api._METHODS, api.METHOD_SIMPLE, (api._METHODS[api.METHOD_SIMPLE][0], executor))


def test_a_cancel_after_the_last_progress_check_drops_the_result(app, window, dialogs, monkeypatch):
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "custom")
    real, finished, resume = _simple_executor(), threading.Event(), threading.Event()

    def finish_then_pause(*args, **kwargs):
        result = real(*args, **kwargs)
        finished.set()
        resume.wait(60)  # Cancel arrives here, after the last progress check of the run
        return result

    _patch_simple_executor(monkeypatch, finish_then_pause)
    window.simple_run_callback()
    assert finished.wait(60)
    window.cancel_run()
    resume.set()
    wait(app, window)
    assert window.result is None and window.ui.show_EIS.isChecked()
    assert window.statusBar().currentMessage() == "Simple DRT run cancelled." and not dialogs["errors"]


def test_cancel_is_disabled_once_the_result_has_arrived(app, window, dialogs, monkeypatch):
    # Until the worker retires a Cancel would stop nothing, and the result it shows would stay.
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "custom")
    states, finished = [], GUI.GUI._worker_finished

    def record_then_finish(self):
        states.append(self.ui.cancel_button.isEnabled())
        finished(self)

    monkeypatch.setattr(GUI.GUI, "_worker_finished", record_then_finish)
    result = run(app, window, window.simple_run_callback)
    assert states == [False] and result is not None
    # The example's noise makes small peaks that move with lambda: one run note of the peak stability, no warning.
    [note] = result.notes
    assert note.startswith("Lambda sensitivity: ")
    # The summary stays, with a pointer to the notes.
    assert window.statusBar().currentMessage() == f"Simple DRT run completed. {EXAMPLE_SUMMARY}; notes in Details."


def test_showing_a_result_leaves_the_actions_disabled_until_the_worker_has_retired(app, window, dialogs, monkeypatch):
    # The run and export buttons stay disabled while the thread of the run is still registered.
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "custom")
    states, finished = [], GUI.GUI._worker_finished

    def record_then_finish(self):
        states.append({name for name in GUI.DATA_DEPENDENT_WIDGETS if getattr(self.ui, name).isEnabled()})
        finished(self)

    monkeypatch.setattr(GUI.GUI, "_worker_finished", record_then_finish)
    assert run(app, window, window.simple_run_callback) is not None
    assert states == [set()]
    assert all(getattr(window.ui, name).isEnabled() for name in GUI.DATA_DEPENDENT_WIDGETS)


def test_closing_during_a_run_cancels_it_first(app, window, dialogs):
    loaded(app, window, dialogs)
    window.ui.sample_no_entry.setText("200000")
    window.bayesian_run_callback()
    closes = []
    window.closed.connect(lambda: closes.append(True))
    dialogs["answer"] = QMessageBox.Yes
    window.close()
    assert dialogs["shown"][-1][1] == "Bayesian DRT run is running. Cancel it and close the window?"
    assert window.isVisible() and closes == []
    wait(app, window)
    app.processEvents()
    assert not window.isVisible() and not dialogs["errors"] and closes == [True]


def test_closing_during_a_run_can_be_declined(app, window, dialogs):
    loaded(app, window, dialogs)
    window.ui.sample_no_entry.setText("200000")
    window.bayesian_run_callback()
    closes = []
    window.closed.connect(lambda: closes.append(True))
    dialogs["answer"] = QMessageBox.No
    window.close()
    app.processEvents()
    assert dialogs["shown"][-1][1] == "Bayesian DRT run is running. Cancel it and close the window?"
    assert window.isVisible() and window._worker is not None
    window.cancel_run()
    wait(app, window)
    app.processEvents()
    assert window.isVisible() and not dialogs["errors"] and closes == []


def test_bht_run_shows_scores_and_peak_run_shows_fits(app, window, dialogs):
    loaded(app, window, dialogs)
    result = run(app, window, window.BHT_run_callback)
    assert result.status == "ok"
    assert window.statusBar().currentMessage() == "Hilbert Transform run completed."
    assert window.ui.show_score.isChecked()
    assert len(window._canvas.axes.patches) == 12
    assert window.ui.lambda_used_entry.text() == "n/a (BHT)"
    assert window.ui.r_inf_label.text() == "R_inf (BHT) / Ohm"
    assert float(window.ui.r_inf_entry.text()) == pytest.approx(result.resistance, rel=1e-6)

    choose(window.ui.lambda_choice, "mGCV")
    window.ui.peak_num_entry.setText("2")
    choose(window.ui.peak_method_choice, "combine")
    choose(window.ui.peak_selection_policy_choice, "high_frequency_first")
    result = run(app, window, window.peak_analysis_run_callback)
    assert result.options.N_peaks == 2 and result.options.peak_method == "combine"
    np.testing.assert_allclose(drawn(window)[1], result.gamma_fit_tot)
    assert window.ui.r_inf_label.text() == "R_inf / Ohm"  # the ridge MAP again
    assert window.ui.lambda_used_entry.text().endswith("(mGCV)")
    # A text wider than the field must show its start (the lambda value), not its tail.
    assert window.ui.lambda_used_entry.cursorPosition() == window.ui.r_inf_entry.cursorPosition() == 0


def test_a_peak_run_lists_its_peaks_in_the_details_and_the_status_bar(app, window, dialogs):
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "custom")
    window.ui.reg_param_entry.setText("0.001")
    window.ui.peak_num_entry.setText("2")
    result = run(app, window, window.peak_analysis_run_callback)
    table = result.peak_table()
    assert [f"{tau:.3g}" for tau in table["tau_peak_s"]] == ["0.1", "1.62"]
    assert (
        window.statusBar()
        .currentMessage()
        .startswith("2 Gaussian peak(s) fitted to the DRT, at tau = 0.1, 1.62 s. Peak analysis completed")
    )

    window.show_details()
    text = dialogs["shown"][-1][1]
    assert "Peak 1: tau = 0.1 s, height = " in text and "Peak 2: tau = 1.62 s, height = " in text
    sigma = table["sigma_ln_tau"][0]
    assert f"width = {sigma / np.log(10):.3g} decades (sigma = {sigma:.3g} in ln tau)" in text
    # Each peak says where its seed came from; the fit error names the curve it is measured against.
    assert table["seed_origin"].tolist() == ["drt_maximum", "residual"]
    assert f"area = {table['peak_area_ohm'][0]:.4g} Ohm, seeded on a maximum of the DRT." in text
    assert f"area = {table['peak_area_ohm'][1]:.4g} Ohm, seeded on the residual." in text
    assert f"Relative L2 error of the peak fit against the ridge DRT: {result.relative_l2_error:.3g}." in text


@pytest.mark.filterwarnings("ignore:\\d peaks requested", "ignore:Peak fit relative L2 error")  # in the details
@pytest.mark.filterwarnings("ignore::pyDRTtools.grid_diagnostics.CollocationGridWarning")
@pytest.mark.parametrize(("method", "policy"), [("combine", "most_prominent"), ("separate", "high_frequency_first")])
def test_four_then_five_peaks_on_lib_data_with_the_inductance_fitted_give_four_then_five_components(
    app, window, dialogs, method, policy
):
    # A Simple run with the inductance fitted, then 4 and 5 Gaussians. At the start-up lambda the DRT of LIB_data has
    # three maxima: a frequency-ordered separate fit runs out of them and must seed the rest on the residual and say
    # so, not fail.
    loaded(app, window, dialogs, str(MEASURED / "LIB_data.txt"))
    ui = window.ui
    choose(ui.induct_choice, 1)
    ridge = run(app, window, window.simple_run_callback)
    choose(ui.peak_method_choice, method)
    choose(ui.peak_selection_policy_choice, policy)
    for n_peaks in (4, 5):
        ui.peak_num_entry.setText(str(n_peaks))
        result = run(app, window, window.peak_analysis_run_callback)
        assert result.options.induct_used == 1 and result.options.N_peaks == n_peaks
        assert result.component_curves.shape == (n_peaks, ridge.out_tau.size)
        np.testing.assert_array_equal(result.ridge.gamma, ridge.gamma)
        assert all(f"Peak {k}: tau = " in window._details for k in range(1, n_peaks + 1))
        on_maxima = result.component_seed_origins.count("drt_maximum")
        exhausted = f"{n_peaks} peaks requested: {on_maxima} seeded on DRT maxima, {n_peaks - on_maxima} on the"
        if policy == "high_frequency_first":
            assert on_maxima == 3 and any(text.startswith(exhausted) for text in result.warnings)
            assert f"Warning: {exhausted}" in window._details
        else:
            assert not any(text.startswith(exhausted) for text in result.warnings)
    assert not dialogs["errors"]


@pytest.mark.parametrize("reason", ["", "planned fallback"])
def test_a_lambda_at_the_end_of_the_search_interval_says_so_in_lambda_used(app, window, dialogs, monkeypatch, reason):
    # "1e-08 (mGCV)" would read as an interior optimum of mGCV; a clip to the search interval says it is one.
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "mGCV")
    real = _simple_executor()

    def clip_at_the_boundary(*args, **kwargs):
        result = real(*args, **kwargs)
        selection = dataclasses.replace(result.lambda_selection, at_boundary=True, fallback_reason=reason)
        return dataclasses.replace(result, lambda_selection=selection)

    _patch_simple_executor(monkeypatch, clip_at_the_boundary)
    result = run(app, window, window.simple_run_callback)
    used = window.ui.lambda_used_entry
    assert used.text() == f"{result.lambda_value:.4g} (mGCV, boundary)" and used.text().endswith(", boundary)")
    assert used.toolTip() == (reason or GUI.BOUNDARY_LAMBDA_TOOLTIP)

    _patch_simple_executor(monkeypatch, real)  # an interior optimum keeps the plain label
    choose(window.ui.lambda_choice, "custom")
    run(app, window, window.simple_run_callback)
    assert used.text().endswith("(custom)") and used.toolTip() == GUI.layout.LAMBDA_USED_TOOLTIP


def _lambda_rows_of_table(path):
    """The requested and the effective selector and the lambda that a DRT table states."""
    rows = {row[0]: row[1] for row in read_table(path) if row[0].startswith("lambda_selec")}
    return (
        rows["lambda_selection_requested_method"],
        rows["lambda_selection_effective_method"],
        float(rows["lambda_selected"]),
    )


@pytest.mark.filterwarnings("ignore::pyDRTtools.grid_diagnostics.CollocationGridWarning", "ignore::RuntimeWarning")
@pytest.mark.parametrize("name", ["example", "LIB_data"])
def test_each_selector_gives_one_lambda_in_the_window_the_drt_table_and_the_sidecar_whatever_lambda_was_typed(
    app, window, dialogs, tmp_path, name
):
    # With the inductance fitted, as a user would: type a lambda (or leave the start-up 0.001), pick a selector, run,
    # export the DRT. An automatic selector must not hand back the typed lambda, and the window, the table and the
    # sidecar must give the same lambda and name the same selector. On LIB_data, GCV ends on the lower end and falls
    # back to blocked-kf-1se, whose grid holds 0.001: a lambda equal to the start-up value that the window shows as
    # selected by blocked-kf-1se, and that typing another value does not change.
    loaded(app, window, dialogs, EXAMPLE if name == "example" else str(MEASURED / "LIB_data.txt"))
    ui = window.ui
    choose(ui.induct_choice, 1)
    selected = {}
    for typed in ("0.001", "1e-06"):
        for method in ("custom", "GCV", "LC"):
            choose(ui.lambda_choice, "custom")
            ui.reg_param_entry.setText(typed)
            choose(ui.lambda_choice, method)
            result = run(app, window, window.simple_run_callback)
            path = tmp_path / f"drt_{method}_{typed}.csv"
            metadata = _sidecar_of_export(app, window, dialogs, path)
            requested, effective, tabled = _lambda_rows_of_table(path)
            selection = metadata["diagnostics"]["lambda_selection"]
            assert requested == selection["requested_method"] == result.lambda_selection.requested_method == method
            assert effective == selection["effective_method"] == result.lambda_selection.effective_method
            assert effective in (method, "blocked-kf-1se")
            assert tabled == metadata["lambda"] == result.lambda_value
            assert ui.lambda_used_entry.text().startswith(f"{tabled:.4g} ({effective}")
            assert window._details.startswith(f"lambda = {tabled:.6g} ({effective}")
            assert all(text in window._details for text in result.warnings)  # LIB_data warns: the details list it
            if effective != method:  # the window says why, and the summary names the selector asked for
                assert ui.lambda_used_entry.toolTip() == result.lambda_selection.fallback_reason != ""
                assert f"by fallback from the requested {method}" in window._details.splitlines()[0]
            selected[method, typed] = (tabled, effective)
    assert not dialogs["errors"]
    assert selected["custom", "0.001"][0] == 0.001 and selected["custom", "1e-06"][0] == 1e-06
    for method in ("GCV", "LC"):
        assert selected[method, "0.001"] == selected[method, "1e-06"]
        assert selected[method, "1e-06"][0] != 1e-06
    if name == "example":
        assert {selected[method, "0.001"][1] for method in ("GCV", "LC")} == {"GCV", "LC"}
        assert 0.001 not in {selected[method, "0.001"][0] for method in ("GCV", "LC")}


def test_a_failed_bht_run_says_so_in_the_status_bar(app, window, dialogs, monkeypatch):
    loaded(app, window, dialogs)
    reason = "BHT HT estimation failed; real: RuntimeError: planned"
    monkeypatch.setattr(bht_run, "_fit_branches", lambda *args: (None, None, ["real: RuntimeError: planned"], reason))
    result = run(app, window, window.BHT_run_callback)
    assert result.status == "failed" and window.ui.show_EIS.isChecked()
    assert window.statusBar().currentMessage() == f"Hilbert Transform run failed: {reason}"


@pytest.mark.filterwarnings("ignore:BHT HT estimation failed")  # listed whatever the filters show
def test_a_hilbert_transform_run_whose_optimizer_always_fails_ends_and_leaves_the_window_usable(
    app, window, dialogs, monkeypatch
):
    # The button must not keep retrying an optimizer that cannot start: the run ends failed, the window says so and
    # takes the next run. SciPy raises this ValueError for a start vector that is not 1-D.
    def cannot_start(fun, x0, **kwargs):
        raise ValueError("'x0' must only have one dimension.")

    loaded(app, window, dialogs)
    optimizer = BHT.minimize
    monkeypatch.setattr(BHT, "minimize", cannot_start)
    window.BHT_run_callback()
    wait(app, window, timeout=60)
    reason = "BHT HT estimation failed; real: ValueError: 'x0' must only have one dimension."
    assert window.result.status == "failed" and window.result.message == reason
    assert window.statusBar().currentMessage() == f"Hilbert Transform run failed: {reason}"
    assert window._details.splitlines()[0] == reason and not dialogs["errors"]
    monkeypatch.setattr(BHT, "minimize", optimizer)  # the next run must work
    assert run(app, window, window.BHT_run_callback).status == "ok"


@pytest.mark.filterwarnings("ignore:ridge system is ill-conditioned")  # listed whatever the filters show
def test_run_warnings_are_listed_in_the_details(app, window, dialogs, monkeypatch):
    loaded(app, window, dialogs)
    real = _simple_executor()

    def warn_then_run(*args, **kwargs):
        run_warnings.warn("ridge system is ill-conditioned", RuntimeWarning)
        return real(*args, **kwargs)

    _patch_simple_executor(monkeypatch, warn_then_run)
    run(app, window, window.simple_run_callback)
    window.show_details()
    assert "ridge system is ill-conditioned" in dialogs["shown"][-1][1]
    # The summary stays, with a pointer to the details; the example's run also has its peak-stability note.
    assert window.statusBar().currentMessage() == (
        f"Simple DRT run completed. {EXAMPLE_SUMMARY}; warnings and notes in Details."
    )


@pytest.mark.filterwarnings("ignore:ridge system is ill-conditioned")  # listed whatever the filters show
def test_a_run_with_warnings_and_no_note_keeps_its_summary_in_the_status_bar(app, window, dialogs, monkeypatch):
    loaded(app, window, dialogs)
    real = _simple_executor()

    def warn_then_run_without_notes(*args, **kwargs):
        run_warnings.warn("ridge system is ill-conditioned", RuntimeWarning)
        return dataclasses.replace(real(*args, **kwargs), notes=())

    _patch_simple_executor(monkeypatch, warn_then_run_without_notes)
    result = run(app, window, window.simple_run_callback)
    status = window.statusBar().currentMessage()
    assert result.notes == () and status == f"Simple DRT run completed. {EXAMPLE_SUMMARY}; warnings in Details."


@pytest.mark.filterwarnings("ignore:planned BHT warning")  # listed whatever the filters show
def test_a_hilbert_transform_run_with_warnings_points_to_the_details(app, window, dialogs, monkeypatch):
    # A BHT run has no summary line of its own.
    loaded(app, window, dialogs)
    options_type, real = api._METHODS[api.METHOD_BHT_CONSISTENCY]

    def warn_then_run(*args, **kwargs):
        run_warnings.warn("planned BHT warning", RuntimeWarning)
        return real(*args, **kwargs)

    monkeypatch.setitem(api._METHODS, api.METHOD_BHT_CONSISTENCY, (options_type, warn_then_run))
    result = run(app, window, window.BHT_run_callback)
    assert result.status == "ok"
    assert window.statusBar().currentMessage() == "Hilbert Transform run completed; warnings in Details."


@pytest.mark.filterwarnings("ignore:raised on the GUI thread", "ignore:raised in the run")
def test_a_warning_of_the_gui_thread_during_a_run_is_not_listed_in_its_details(app, window, dialogs, monkeypatch):
    loaded(app, window, dialogs)
    real, started, warned = _simple_executor(), threading.Event(), threading.Event()

    def wait_then_run(*args, **kwargs):
        started.set()
        assert warned.wait(60)
        run_warnings.warn("raised in the run", RuntimeWarning)
        return real(*args, **kwargs)

    _patch_simple_executor(monkeypatch, wait_then_run)
    window.simple_run_callback()
    assert started.wait(60)
    warnings.warn("raised on the GUI thread", UserWarning)
    warned.set()
    wait(app, window)
    window.show_details()
    details = dialogs["shown"][-1][1]
    assert "raised in the run" in details and "raised on the GUI thread" not in details


def test_a_run_thread_has_the_stack_of_a_python_thread(app, window, dialogs, monkeypatch):
    """A QThread starts with the platform's default stack, 512 KiB on macOS, and an OpenBLAS solve overflows it.

    With NumPy 1.26 (OpenBLAS) a Simple run on such a stack ends the GUI with a bus error; a Python thread has
    16 MiB there.
    """
    loaded(app, window, dialogs)
    real, stacks = _simple_executor(), []

    def record_the_stack(*args, **kwargs):
        stacks.append(QtCore.QThread.currentThread().stackSize())
        return real(*args, **kwargs)

    _patch_simple_executor(monkeypatch, record_the_stack)
    run(app, window, window.simple_run_callback)
    assert window.result is not None and stacks == [16 * 1024 * 1024]


def test_a_numerical_warning_of_the_run_is_listed_once_in_the_details(app, window, dialogs):
    loaded(app, window, dialogs)
    ui = window.ui
    choose(ui.discre_choice, "Gaussian")
    choose(ui.lambda_choice, "custom")
    ui.reg_param_entry.setText("0.001")
    choose(ui.shape_control_choice, "Shape Factor")
    ui.shape_value_entry.setText("2.0")  # broad, but the data still tell its coefficients apart
    result = run(app, window, window.simple_run_callback)
    assert len(result.warnings) == 1 and "ill conditioned" in result.warnings[0]
    window.show_details()
    assert dialogs["shown"][-1][1].count(result.warnings[0]) == 1


def test_the_details_show_the_resistance_shares_outside_both_windows(app, window, dialogs):
    loaded(app, window, dialogs)
    result = run(app, window, window.simple_run_callback)
    window.show_details()
    (fast, slow), (ext_fast, ext_slow) = result.extrapolated_fraction, result.extension_fraction
    expected = (
        f"Polarization resistance outside 1/(2πf): fast {100 * fast:.1f} %, slow {100 * slow:.1f} %; "
        f"outside 1/f: fast {100 * ext_fast:.1f} %, slow {100 * ext_slow:.1f} %."
    )
    assert expected in dialogs["shown"][-1][1]


@pytest.mark.filterwarnings("ignore::pyDRTtools.grid_diagnostics.CollocationGridWarning", "ignore::RuntimeWarning")
def test_the_details_list_the_notes_of_the_run(app, window, dialogs):
    # A battery spectrum: on the default grid its slow mass is a note, not a warning.
    loaded(app, window, dialogs, str(ROOT / "tutorial" / "data" / "measured" / "LIB_data.txt"))
    result = run(app, window, window.simple_run_callback)
    # Beside it, the peaks that move with lambda (peak stability) are notes too.
    [note] = [text for text in result.notes if not text.startswith("Lambda sensitivity: ")]
    assert "Warburg" in note and not [text for text in result.warnings if "slower than" in text]
    window.show_details()
    assert all(f"Note: {text}" in dialogs["shown"][-1][1] for text in result.notes)


def test_a_bayesian_run_that_cannot_sample_reports_it_and_keeps_the_map(app, window, dialogs):
    loaded(app, window, dialogs, str(ROOT / "tutorial" / "data" / "1ZARC_exact.csv"))
    # A tiny lambda on noise-free data, as the blocked-kf-1se fallback selects there: the chains hardly move. The
    # mixing check stops a chain of which more than 50 of the first 100 trajectories reach the reflection cap. Here
    # a chain has 42 to 74 of them (240 seeds on Windows, mean 58), and in 5 of the 240 seeds neither chain has more
    # than 50: that run completes and the dialog never opens, so the seed is fixed. Seed 1 has 59 and 60, on Windows
    # and on Linux. That is a measurement on those two platforms, not a margin: the count of one seed differs by up
    # to 5 between them, and on a platform with other last bits seed 1 is a new draw.
    choose(window.ui.lambda_choice, "custom")
    window.ui.reg_param_entry.setText("1e-12")
    window.ui.bayesian_chains_entry.setText("2")
    window.ui.bayesian_seed_entry.setText("1")
    run(app, window, window.bayesian_run_callback)
    assert len(dialogs["errors"]) == 1 and "cv_type='custom'" in dialogs["errors"][0][1]
    assert isinstance(window.result, SimpleResult)
    np.testing.assert_allclose(drawn(window)[0], window.result.gamma)  # the MAP stays plotted


def test_discarding_every_point_at_import_keeps_the_previous_spectrum(app, window, dialogs, tmp_path):
    loaded(app, window, dialogs)
    choose(window.ui.induct_choice, 2)
    before = window.data.freq.copy()
    freq = np.logspace(3, 0, 10)
    path = tmp_path / "inductive_only.csv"
    np.savetxt(path, np.column_stack((freq, np.ones(10), freq * 1e-3)), delimiter=",")
    dialogs["open"] = [str(path)]
    window.import_file()
    assert len(dialogs["errors"]) == 1
    np.testing.assert_array_equal(window.data.freq, before)
    np.testing.assert_allclose(drawn(window)[0], -window.data.Z_double_prime)


def test_replacing_a_spectrum_resets_its_grid_and_noise_entries_and_a_failed_import_keeps_them(
    app, window, dialogs, tmp_path
):
    ui = window.ui
    ui.tau_extension_entry.setText("1; 0.5")  # entered before the first import: for the spectrum it loads
    ui.sigma_n_externally_justified.setChecked(True)
    ui.sigma_n_entry.setText("0.5")
    loaded(app, window, dialogs, str(MEASURED / "zarc_data.txt"))
    assert ui.tau_extension_entry.text() == "1; 0.5" and ui.sigma_n_entry.text() == "0.5"
    choose(ui.lambda_choice, "custom")
    result = run(app, window, window.simple_run_callback)
    assert result.options.tau_extension == (1.0, 0.5) and result.options.sigma_n == 0.5

    malformed = tmp_path / "malformed.csv"
    malformed.write_text("not, a, spectrum\n")
    before = window.data.freq.copy()
    dialogs["open"] = [str(malformed)]
    window.import_file()
    assert len(dialogs["errors"]) == 1 and window.result is result
    np.testing.assert_array_equal(window.data.freq, before)
    assert ui.tau_extension_entry.text() == "1; 0.5" and ui.sigma_n_entry.text() == "0.5"
    assert ui.sigma_n_externally_justified.isChecked() and ui.lambda_choice.currentText() == "custom"

    loaded(app, window, dialogs, str(MEASURED / "LIB_data.txt"))
    assert len(dialogs["errors"]) == 1 and window.result is None
    assert ui.tau_extension_entry.text() == "0; 0.8" and ui.sigma_n_entry.text() == ""
    assert not ui.sigma_n_externally_justified.isChecked() and not ui.sigma_n_entry.isEnabled()
    assert ui.lambda_choice.currentText() == "custom"  # chosen by hand, not applied from an envelope suggestion
    assert {"tau_mode", "tau_extension", "sigma_n"}.isdisjoint(window._ridge_options())


def test_replacing_a_spectrum_resets_a_lambda_applied_from_an_envelope_suggestion(app, window, dialogs):
    ui = window.ui
    loaded(app, window, dialogs)
    dialogs["answer"] = QMessageBox.Apply
    window.envelope_suggest_callback()
    wait(app, window)
    app.processEvents()
    assert ui.lambda_choice.currentText() == "custom" and window._applied_envelope
    choose(ui.shape_control_choice, "Shape Factor")  # converts the FWHM value on the grid of this spectrum
    choose(ui.shape_control_choice, "FWHM Coefficient")
    choose(ui.shape_control_choice, "Shape Factor")
    window._shape_values[GUI.FWHM] = "stale"
    assert float(ui.reg_param_entry.text()) != 1e-3
    loaded(app, window, dialogs, str(MEASURED / "LIB_data.txt"))
    # Back to the GUI default: a custom lambda of RidgeOptions.reg_param, not the suggestion for the old spectrum.
    assert ui.lambda_choice.currentText() == GUI.GUI_DEFAULT_CV_TYPE and ui.reg_param_entry.isEnabled()
    assert ui.reg_param_entry.text() == str(pyDRTtools.options.RidgeOptions().reg_param)
    assert not window._applied_envelope and window._shape_values[GUI.FWHM] == "0.5"

    window.envelope_suggest_callback()
    wait(app, window)
    app.processEvents()
    choose(ui.lambda_choice, "mGCV")
    choose(ui.lambda_choice, "custom")  # chosen by hand after the suggestion
    ui.reg_param_entry.setText("0.02")
    loaded(app, window, dialogs)
    assert ui.lambda_choice.currentText() == "custom" and ui.reg_param_entry.text() == "0.02"

    window.envelope_suggest_callback()  # applied, then a lambda typed over it is the user's own
    wait(app, window)
    app.processEvents()
    assert window._applied_envelope
    QtTest.QTest.keyClick(ui.reg_param_entry, QtCore.Qt.Key_End)
    QtTest.QTest.keyClicks(ui.reg_param_entry, "5")
    typed = ui.reg_param_entry.text()
    loaded(app, window, dialogs, str(MEASURED / "LIB_data.txt"))
    assert ui.lambda_choice.currentText() == "custom" and ui.reg_param_entry.text() == typed


def test_a_failed_discard_of_inductive_data_restores_the_inductance_choice(app, window, dialogs, tmp_path):
    freq = np.logspace(3, 0, 10)
    path = tmp_path / "inductive_only.csv"
    np.savetxt(path, np.column_stack((freq, np.ones(10), freq * 1e-3)), delimiter=",")
    choose(window.ui.induct_choice, 0)
    loaded(app, window, dialogs, str(path))
    choose(window.ui.induct_choice, 2)
    assert len(dialogs["errors"]) == 1
    # The combo shows the option the spectrum was built with, the one the next run sends.
    assert window.ui.induct_choice.currentData() == 0 and window._ridge_options()["induct_used"] == 0
    assert window.data.freq.size == freq.size


def test_an_invalid_lambda_in_the_disabled_entry_does_not_block_an_automatic_run(app, window, dialogs):
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "mGCV")
    assert not window.ui.reg_param_entry.isEnabled()
    window.ui.reg_param_entry.setText("abc")
    result = run(app, window, window.simple_run_callback)
    assert not dialogs["errors"] and result.lambda_selection.requested_method == "mGCV"


def test_an_invalid_shape_value_in_the_disabled_entry_does_not_block_a_pwl_run(app, window, dialogs):
    loaded(app, window, dialogs)
    window.ui.shape_value_entry.setText("abc")
    choose(window.ui.discre_choice, "PWL")  # PWL has no RBF shape, so the entry is disabled
    choose(window.ui.lambda_choice, "custom")
    assert not window.ui.shape_value_entry.isEnabled()
    simple = run(app, window, window.simple_run_callback)
    bht = run(app, window, window.BHT_run_callback)
    assert not dialogs["errors"]
    assert simple.options.rbf_type == bht.options.rbf_type == "PWL" and bht.status == "ok"


def test_the_envelope_scan_does_not_read_the_lambda_entry(app, window, dialogs):
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "custom")
    window.ui.reg_param_entry.setText("")  # the scan proposes a lambda; it never uses the entered one
    window.envelope_suggest_callback()
    wait(app, window)
    assert not dialogs["errors"]
    assert dialogs["shown"][-1][1].startswith("Proposed λ:")


def test_an_invalid_option_combination_keeps_the_previous_result(app, window, dialogs):
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "custom")
    previous = run(app, window, window.simple_run_callback)
    choose(window.ui.lambda_choice, "re-im")
    choose(window.ui.data_used_choice, "Re Data")  # re-im predicts each branch from the other
    window.simple_run_callback()
    assert window._worker is None  # rejected before a worker starts
    [(title, text)] = dialogs["errors"]
    assert title == "DRT Fit Failed" and "re-im selector requires" in text
    assert window.result is previous and window.ui.show_DRT.isChecked()


def test_expected_errors_are_logged_without_a_traceback(app, window, dialogs, tmp_path, caplog):
    bad = tmp_path / "bad.csv"
    bad.write_text("freq,Z',Z''\n1,2\n", encoding="utf-8")
    dialogs["open"] = [str(bad)]
    with caplog.at_level(logging.WARNING, logger="pyDRTtools.GUI"):
        window.import_file()
    assert len(dialogs["errors"]) == 1 and window.data is None
    assert [(r.levelno, r.exc_info) for r in caplog.records] == [(logging.WARNING, None)]


def test_unexpected_errors_keep_their_traceback(app, window, dialogs, monkeypatch, caplog):
    def broken(_view):
        raise RuntimeError("canvas broke")

    monkeypatch.setattr(window._canvas, "show_view", lambda *args: broken(args))
    with caplog.at_level(logging.WARNING, logger="pyDRTtools.GUI"):
        window.plotting_callback("EIS_data")
    assert len(dialogs["errors"]) == 1 and "canvas broke" in dialogs["errors"][0][1]
    [record] = caplog.records
    assert record.levelno == logging.ERROR and record.exc_info is not None


def test_failed_run_is_reported_as_the_api_reports_it_and_leaves_no_result(app, window, dialogs, monkeypatch, caplog):
    loaded(app, window, dialogs)

    def broken(*args, **kwargs):
        raise RuntimeError("solver broke")

    _patch_simple_executor(monkeypatch, broken)
    with caplog.at_level(logging.WARNING, logger="pyDRTtools.GUI"):
        window.simple_run_callback()
        wait(app, window)
    # The API turns the numerical failure into a SolverError; the log keeps the traceback of its cause.
    assert dialogs["errors"] == [("DRT Fit Failed", "solver broke")]
    [record] = caplog.records
    assert record.levelno == logging.WARNING and isinstance(record.exc_info[1].__cause__, RuntimeError)
    assert window.result is None and window.ui.show_EIS.isChecked()


def test_an_os_error_of_a_run_is_reported_with_its_path_as_typed(app, window, dialogs, monkeypatch):
    loaded(app, window, dialogs)

    def broken(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", r"C:\data\cell 1.csv")

    _patch_simple_executor(monkeypatch, broken)
    window.simple_run_callback()
    wait(app, window)
    assert dialogs["errors"] == [
        ("DRT Fit Failed", r"FileNotFoundError: No such file or directory: 'C:\data\cell 1.csv'.")
    ]


@pytest.mark.parametrize(
    ("method", "callback", "title"),
    [
        (api.METHOD_SIMPLE, "simple_run_callback", "DRT Fit Failed"),
        (api.METHOD_BAYESIAN, "bayesian_run_callback", "Bayesian Sampling Failed"),
        (api.METHOD_BHT_CONSISTENCY, "BHT_run_callback", "BHT Fit Failed"),
        (api.METHOD_PEAK_ANALYSIS, "peak_analysis_run_callback", "Peak Fit Failed"),
    ],
)
def test_a_failed_run_has_the_dialog_title_of_drttools(app, window, dialogs, monkeypatch, method, callback, title):
    loaded(app, window, dialogs)

    def broken(*args, **kwargs):
        raise RuntimeError("solver broke")

    monkeypatch.setitem(api._METHODS, method, (api._METHODS[method][0], broken))
    getattr(window, callback)()
    wait(app, window)
    assert dialogs["errors"] == [(title, "solver broke")]


def test_failed_import_and_export_have_the_dialog_titles_of_drttools(app, window, dialogs, tmp_path):
    dialogs["open"] = [str(tmp_path / "missing.csv")]
    window.import_file()
    assert [title for title, _ in dialogs["errors"]] == ["Import Error"]
    dialogs["errors"].clear()
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "custom")
    run(app, window, window.simple_run_callback)
    dialogs["save"] = [(tmp_path / "missing" / name).as_posix() for name in ("drt.csv", "eis.csv", "plot.png")]
    window.export_DRT()
    window.export_EIS()
    window.export_fig()
    assert [title for title, _ in dialogs["errors"]] == ["Export Error"] * 3


def test_every_view_draws_after_a_run(app, window, dialogs):
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "custom")
    run(app, window, window.simple_run_callback)
    for view, (button, _plot) in GUI.VIEWS.items():
        getattr(window.ui, button).click()
        app.processEvents()
        assert getattr(window.ui, button).isChecked()
        if view != "Score":
            assert any(np.isfinite(y).any() for y in drawn(window)), view


def test_exports_of_every_type(app, window, dialogs, tmp_path):
    loaded(app, window, dialogs)
    window.export_DRT()
    assert len(dialogs["warnings"]) == 1 and not list(tmp_path.iterdir())  # nothing to export before a run
    choose(window.ui.lambda_choice, "custom")
    run(app, window, window.peak_analysis_run_callback)

    dialogs["save"] = [str(tmp_path / "drt"), str(tmp_path / "eis.txt"), str(tmp_path / "figure")]
    window.export_DRT()
    window.export_EIS()
    window.export_fig()
    assert ["tau", "gamma", "gamma_fit_tot"] in read_table(tmp_path / "drt.csv")
    peaks = read_table(tmp_path / "drt_peaks.csv")
    assert peaks[0][0] == "peak_number" and peaks[2] == ["tau_s", "Gaussian_1"]
    assert "\t" in (tmp_path / "eis.txt").read_text(encoding="utf-8")
    assert (tmp_path / "figure.png").read_bytes()[:4] == b"\x89PNG"
    for name in ("drt.csv", "eis.txt", "figure.png"):
        metadata = json.loads((tmp_path / f"{name}.metadata.json").read_text(encoding="utf-8"))
        assert metadata["method"] == "peak_analysis" and metadata["run_options"]["imaginary"] == "Zpp"
    assert not dialogs["errors"]

    dialogs["save"] = [str(tmp_path / "drt.xlsx")]  # not a type of the dialog: the table is CSV and is named so
    window.export_DRT()
    assert (tmp_path / "drt.xlsx.csv").exists() and not (tmp_path / "drt.xlsx").exists()
    assert not dialogs["errors"]


def test_an_export_name_with_a_dot_gets_the_suffix_of_the_selected_filter(app, window, dialogs, tmp_path):
    # "LFP_0.5C" names no file type: its ".5C" is not taken for one, and the export appends the suffix of the filter.
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "custom")
    run(app, window, window.simple_run_callback)
    dialogs["save"] = [str(tmp_path / "LFP_0.5C")] * 2 + [str(tmp_path / "plot.v2"), str(tmp_path / "kept.CSV")]
    window.export_DRT()
    dialogs["filter"] = "TXT files (*.txt)"
    window.export_EIS()
    dialogs["filter"] = "PNG (*.png)"
    window.export_fig()
    dialogs["filter"] = "TXT files (*.txt)"
    window.export_DRT()  # a name that has one of the offered suffixes keeps it, whatever the filter
    assert not dialogs["errors"]
    assert ["L", "R", "tau", "gamma"] in read_table(tmp_path / "LFP_0.5C.csv")
    assert "\t".join(["freq", "mu_Z_re", "mu_Z_im"]) in (tmp_path / "LFP_0.5C.txt").read_text(encoding="utf-8")
    assert (tmp_path / "plot.v2.png").read_bytes()[:4] == b"\x89PNG"
    assert ["L", "R", "tau", "gamma"] in read_table(tmp_path / "kept.CSV")
    assert len(list(tmp_path.iterdir())) == 8  # each with its sidecar, and nothing else


@pytest.mark.filterwarnings("ignore:The 8 highest frequencies have Z''")  # data_1 without L: in the details
@pytest.mark.parametrize("method", ["simple", "bht"])
def test_cancelling_an_export_after_a_run_keeps_the_result_and_writes_no_file(
    app, window, dialogs, tmp_path, monkeypatch, method
):
    # Run, then Export DRT, Export EIS and Export figure, each cancelled: the file dialog returns an empty name.
    # Nothing may be written, in the working folder either, and the result must stay for the next export.
    working = tmp_path / "working"
    working.mkdir()
    monkeypatch.chdir(working)
    loaded(app, window, dialogs, str(MEASURED / "data_1.csv"))
    result = run(app, window, window.simple_run_callback if method == "simple" else window.BHT_run_callback)
    status = window.statusBar().currentMessage()
    dialogs["save"] = ["", "", ""]
    window.export_DRT()
    window.export_EIS()
    window.export_fig()
    app.processEvents()
    assert dialogs["save"] == [] and not dialogs["errors"] and not dialogs["warnings"]  # each asked once, no message
    assert window.result is result and window.statusBar().currentMessage() == status
    assert list(tmp_path.rglob("*")) == [working]
    dialogs["save"] = [str(tmp_path / "eis.csv")]
    window.export_EIS()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["eis.csv", "eis.csv.metadata.json", "working"]
    assert json.loads((tmp_path / "eis.csv.metadata.json").read_text(encoding="utf-8"))["method"] == result.method


@pytest.mark.filterwarnings("ignore:The 8 highest frequencies have Z''")  # data_1 without L: in the details
def test_an_export_before_a_run_or_to_a_place_that_cannot_be_written_says_so_and_the_window_goes_on(
    app, window, dialogs, tmp_path
):
    # Export EIS and Export DRT before any import, then after an import but before a run: a message, no file dialog.
    window.export_EIS()
    window.export_DRT()
    loaded(app, window, dialogs, str(MEASURED / "data_1.csv"))
    window.export_EIS()
    window.export_DRT()
    assert dialogs["warnings"] == [
        ("Export warning", f"{first} a calculation before exporting {kind} results.")
        for first in ("Import data first, then run", "Run")
        for kind in ("EIS", "DRT")
    ]
    assert not dialogs["errors"] and window.result is None and not list(tmp_path.iterdir())

    # After a run, destinations that cannot be written: a folder that does not exist, a name taken by a folder
    # and, on Windows, a name with a character that Windows refuses.
    result = run(app, window, window.simple_run_callback)
    taken = tmp_path / "taken.csv"
    taken.mkdir()
    places = [tmp_path / "missing" / "drt.csv", taken] + ([tmp_path / "a|b.csv"] if sys.platform == "win32" else [])
    for place in places:
        dialogs["save"] = [str(place), str(place)]
        window.export_DRT()
        window.export_EIS()
    assert [title for title, _ in dialogs["errors"]] == ["Export Error"] * 2 * len(places)
    assert all(str(place) in text for (_, text), place in zip(dialogs["errors"], np.repeat(places, 2)))
    assert list(tmp_path.rglob("*")) == [taken]

    # The window goes on: the result is kept, every data action is enabled, a new export and a new run work.
    assert window.result is result and window._worker is None
    assert all(getattr(window.ui, name).isEnabled() for name in GUI.DATA_DEPENDENT_WIDGETS)
    dialogs["errors"].clear()
    dialogs["save"] = [str(tmp_path / "drt.csv"), str(tmp_path / "eis.csv")]
    window.export_DRT()
    window.export_EIS()
    assert (tmp_path / "drt.csv").exists() and (tmp_path / "eis.csv").exists()
    assert run(app, window, window.simple_run_callback) is not result and not dialogs["errors"]


def test_exports_after_discarding_inductive_data_record_the_points_dropped_and_kept(app, window, dialogs, tmp_path):
    # The sidecar records the points that 'Discard Inductive Data' dropped and kept.
    freq = np.logspace(5, -1, 30)
    z = 10 + 1j * 2 * np.pi * freq * 1e-5 + 20 / (1 + 2j * np.pi * freq * 0.01)
    path = tmp_path / "inductive.csv"
    np.savetxt(path, np.column_stack((freq, z.real, z.imag)), delimiter=",")
    loaded(app, window, dialogs, str(path))
    choose(window.ui.lambda_choice, "custom")
    kept = int(np.count_nonzero(z.imag < 0))

    def exported_options(name, export):
        run(app, window, window.simple_run_callback)
        dialogs["filter"] = "PNG (*.png)" if name.endswith(".png") else "CSV files (*.csv)"
        dialogs["save"] = [str(tmp_path / name)]
        export()
        return json.loads((tmp_path / f"{name}.metadata.json").read_text(encoding="utf-8"))["run_options"]

    choose(window.ui.induct_choice, 2)
    exports = {"drt.csv": window.export_DRT, "eis.csv": window.export_EIS, "plot.png": window.export_fig}
    for name, export in exports.items():
        options = exported_options(name, export)
        assert options["induct_used"] == 2 and options["imaginary"] == "Zpp"
        assert (options["discarded_inductive_points"], options["points_kept"]) == (freq.size - kept, kept)
    choose(window.ui.induct_choice, 0)  # every point is fitted again
    options = exported_options("all_points.csv", window.export_DRT)
    assert options["induct_used"] == 0 and not {"discarded_inductive_points", "points_kept"} & set(options)
    assert not dialogs["errors"] and 0 < kept < freq.size


def test_envelope_suggestion_applies_a_custom_lambda_only_on_apply(app, window, dialogs):
    loaded(app, window, dialogs)
    choose(window.ui.lambda_choice, "mGCV")
    window.envelope_suggest_callback()
    wait(app, window)
    app.processEvents()
    assert len(dialogs["shown"]) == 1  # the review dialog
    assert window.ui.lambda_choice.currentText() == "mGCV"  # Close is not Apply
    proposed = suggest_lambda_by_envelope(
        window.data,
        credible_level=GUI.GUI_CREDIBLE_LEVEL,
        **{k: window._ridge_options()[k] for k in ("rbf_type", "induct_used")},
    ).lambda_

    dialogs["answer"] = QMessageBox.Apply
    window.envelope_suggest_callback()
    wait(app, window)
    app.processEvents()
    assert window.ui.lambda_choice.currentText() == "custom"
    assert float(window.ui.reg_param_entry.text()) == pytest.approx(proposed, rel=1e-7)
    assert window.ui.reg_param_entry.isEnabled()


def test_the_envelope_button_at_start_up_suggests_what_the_default_call_suggests(app, window, dialogs):
    # The button scans at the 99 % of the window, which is also the function's default.
    loaded(app, window, dialogs)
    dialogs["answer"] = QMessageBox.Apply
    window.envelope_suggest_callback()
    wait(app, window)
    app.processEvents()
    options = {k: window._ridge_options()[k] for k in ("rbf_type", "induct_used")}
    default = suggest_lambda_by_envelope(window.data, **options)
    assert default.lambda_ == suggest_lambda_by_envelope(window.data, credible_level=0.99, **options).lambda_
    assert float(window.ui.reg_param_entry.text()) == pytest.approx(default.lambda_, rel=1e-7)
    assert f"{default.lambda_:.3g}" == "0.0178"


@pytest.mark.filterwarnings("ignore:The scan warned")  # listed whatever the filters show
def test_envelope_review_lists_the_warnings_of_the_scan(app, window, dialogs, monkeypatch):
    loaded(app, window, dialogs)
    real = GUI.suggest_lambda_by_envelope

    def warn_then_scan(*args, **kwargs):
        run_warnings.warn("The scan warned of something.", UserWarning)
        return real(*args, **kwargs)

    monkeypatch.setattr(GUI, "suggest_lambda_by_envelope", warn_then_scan)
    window.envelope_suggest_callback()
    wait(app, window)
    app.processEvents()
    _title, text, notes = dialogs["shown"][-1]
    assert text.startswith("Proposed λ:")
    assert "Warning: The scan warned of something." in notes


@pytest.mark.parametrize("sigma_n, warned", [("0.001", True), ("0.05", False)])
def test_envelope_review_names_the_scan_end_and_a_wrong_supplied_noise(app, window, dialogs, sigma_n, warned):
    loaded(app, window, dialogs, str(ROOT / "tutorial" / "data" / "2ZARC2.csv"))
    choose(window.ui.credible_level_choice, 0.95)  # at 99% the scan for sigma_n = 0.001 stops at 2.6e-8, inside
    window.ui.sigma_n_externally_justified.setChecked(True)
    window.ui.sigma_n_entry.setText(sigma_n)
    window.envelope_suggest_callback()
    wait(app, window)
    app.processEvents()
    _title, text, notes = dialogs["shown"][-1]
    assert text.startswith("Proposed λ:")
    assert ("Every scanned λ down to the smallest one (1e-08) passed" in notes) is warned
    assert ("A run without σ_n has a residual scale (noise plus model misfit) of" in notes) is warned
    assert ("The supplied noise is probably too small, or the model does not fit the spectrum" in notes) is warned


def _sharp_rc_file(tmp_path):
    """An ideal RC (0.3 Ω + 1 Ω with tau = 0.1 s, 41 frequencies) with 0.001 Ω of noise (seed 449), in Ω."""
    freq = np.logspace(4, -2, 41)
    rng = np.random.default_rng(449)
    noise = 0.001 * (rng.normal(size=freq.size) + 1j * rng.normal(size=freq.size))
    z = 0.3 + 1 / (1 + 1j * 2 * np.pi * freq * 0.1) + noise
    path = tmp_path / "sharp_rc.csv"
    header = "freq (Hz),Zreal (Ohm),Zimag (Ohm)"
    np.savetxt(path, np.column_stack((freq, z.real, z.imag)), delimiter=",", header=header, comments="", fmt="%.17g")
    return str(path)


def test_the_envelope_review_calls_its_number_a_residual_scale_of_noise_plus_misfit(app, window, dialogs, tmp_path):
    """N1. On a sharp RC with 0.001 Ω of noise the number is 0.00638 Ω, as large as on the noise-free spectrum: it
    measures the misfit of the model as well as the noise. The dialog says so, and a ratio far above 1 may be either."""
    loaded(app, window, dialogs, _sharp_rc_file(tmp_path))
    window.envelope_suggest_callback()  # without a known σ_n the band uses the residual scale itself
    wait(app, window)
    app.processEvents()
    text = dialogs["shown"][-1][1]
    assert "Noise: residual scale of the ridge fit (noise plus model misfit)" in text

    window.ui.sigma_n_externally_justified.setChecked(True)
    window.ui.sigma_n_entry.setText("0.001")  # the noise injected
    window.envelope_suggest_callback()
    wait(app, window)
    app.processEvents()
    notes = dialogs["shown"][-1][2].split("\n\n")
    [scale] = [note for note in notes if note.startswith("A run without σ_n")]
    assert scale.startswith("A run without σ_n has a residual scale (noise plus model misfit) of 0.00638 Ohm, 6.4× ")
    assert "on a sharp spectrum a ratio far above 1 indicates model misfit" in scale
    assert "estimates the noise" not in dialogs["shown"][-1][2]


def test_about_dialog_names_the_version_authors_licence_and_links(window, dialogs):
    window._show_about()
    assert pyDRTtools.__version__ in dialogs["shown"][-1][1]
    credits = dialogs["shown"][-1][2]
    assert all(name in credits for name in AUTHORS)
    assert "MIT" in credits
    for url in (HOMEPAGE, ISSUES, CITATION):
        assert f'href="{url}"' in credits


def test_the_window_has_the_application_icon(window):
    assert not GUI.application_icon().isNull()
    assert not window.windowIcon().isNull()


def test_windows_app_entry_point_self_test_passes(app, tmp_path):
    # The entry point of the frozen Windows application, run from source: main window, Simple run, a Bayesian
    # run whose chains run in spawned processes, as they do in the frozen executable, BHT and peak analysis.
    log = tmp_path / "self-test.log"
    script = ROOT / "packaging" / "windows" / "pyDRTtools_app.py"
    # This checkout first: the script's own folder replaces the working directory on sys.path.
    path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONPATH": path}
    result = subprocess.run([sys.executable, str(script), "--self-test", str(log)], env=env, timeout=600)
    assert log.read_text(encoding="utf-8") == "ok\n"
    assert result.returncode == 0


def test_the_self_test_fails_when_the_chains_of_its_bayesian_run_do_not_run_in_parallel(app, tmp_path, monkeypatch):
    # A frozen build whose worker processes cannot start falls back to sequential chains with the same draws; the
    # self-test must report that, not pass (N12).
    error = refuse_worker_processes(monkeypatch)
    spec = importlib.util.spec_from_file_location("app_entry", ROOT / "packaging" / "windows" / "pyDRTtools_app.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    log = tmp_path / "self-test.log"
    assert entry.self_test(str(log)) == 1
    text = log.read_text(encoding="utf-8")
    assert "the chains did not run in parallel processes" in text and error in text


@pytest.mark.gui
@pytest.mark.skipif(GUI is None, reason="the GUI needs PyQt5")
def test_installer_shortcuts_carry_the_app_user_model_id_of_the_window():
    # Without the ID the window sets, Windows shows the running application beside its pinned shortcut.
    script = (ROOT / "packaging" / "windows" / "pyDRTtools.iss").read_text(encoding="utf-8")
    assert f'#define MyAppUserModelID "{GUI.WINDOWS_APP_USER_MODEL_ID}"' in script
    icons = script.split("[Icons]")[1].split("[Run]")[0].strip().splitlines()
    assert len(icons) == 2 and all('AppUserModelID: "{#MyAppUserModelID}"' in line for line in icons)


def test_about_details_are_as_wide_as_their_longest_line(app, window, monkeypatch):
    if sys.platform == "win32" and app.platformName() == "offscreen":
        # Qt 5.15.2, which the Windows wheels of PyQt5 bundle, asks the platform for the system menu of every
        # QMessageBox it shows; the offscreen platform has no native interface, and the process dies with an
        # access violation. Run with QT_QPA_PLATFORM=windows.
        pytest.skip("QMessageBox.show() crashes on the offscreen platform of Windows (Qt 5.15.2)")
    seen = {}

    def exec_(box):
        box.show()
        details = next(b for b in box.buttons() if box.buttonRole(b) == QMessageBox.ActionRole)
        details.click()
        app.processEvents()
        text = box.findChild(QtWidgets.QTextEdit)
        metrics = QtGui.QFontMetrics(text.font())
        seen["need"] = max(metrics.horizontalAdvance(line) for line in GUI.about_text().splitlines())
        seen["viewport"] = text.viewport().width()
        seen["scrolls"] = text.horizontalScrollBar().isVisible()
        box.close()
        return QMessageBox.Ok

    monkeypatch.setattr(QMessageBox, "exec_", exec_)
    window._show_about()
    assert seen["viewport"] >= seen["need"] and not seen["scrolls"]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only: the bold, narrow main text of a message box")
def test_run_details_on_macos_are_plain_text_across_a_wide_box(app, window, dialogs, monkeypatch, tmp_path):
    # macOS draws the main text of a message box bold, in a column about 290 points wide: the summary of a run was
    # all bold and wrapped every few words. The text itself is the same on every platform.
    loaded(app, window, dialogs, subset_file(tmp_path))
    run(app, window, window.simple_run_callback)
    seen = {}

    def exec_(box):
        box.show()
        app.processEvents()
        label = box.findChild(QtWidgets.QLabel, "qt_msgbox_label")
        seen.update(text=box.text(), bold=QtGui.QFontInfo(label.font()).bold(), width=label.width())
        box.close()
        return QMessageBox.Close

    monkeypatch.setattr(QMessageBox, "exec_", exec_)
    window.show_details()
    assert seen["text"] == window._details
    assert not seen["bold"] and seen["width"] >= 480


def test_uncaught_exceptions_are_reported_in_the_window(app, dialogs, monkeypatch):
    monkeypatch.setattr(sys, "excepthook", lambda *args: None)
    window = GUI.launch_gui()
    try:
        sys.excepthook(ValueError, ValueError("escaped a slot"), None)
        assert len(dialogs["errors"]) == 1 and "escaped a slot" in dialogs["errors"][0][1]
    finally:
        window.close()


def test_closing_the_launched_window_restores_the_excepthook(app, dialogs, monkeypatch):
    def hook(*args):
        pass

    monkeypatch.setattr(sys, "excepthook", hook)
    window = GUI.launch_gui()
    assert sys.excepthook is not hook
    window.close()
    assert sys.excepthook is hook


def test_importing_the_gui_leaves_the_pyplot_backend_and_its_figures_alone(app):
    code = (
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "figure = plt.figure()\n"
        "import pyDRTtools.GUI\n"
        "print(matplotlib.get_backend().lower(), plt.fignum_exists(figure.number))\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.split() == ["agg", "True"]


def test_launched_window_is_capped_to_the_screen(app, dialogs, monkeypatch):
    # The default 1320x900 is taller than a 1920x1080 display at 125 % (1536x816 above the taskbar).
    monkeypatch.setattr(sys, "excepthook", lambda *args: None)
    window = GUI.launch_gui()
    try:
        handle = window.windowHandle()
        margins = handle.frameMargins()
        frame = QtCore.QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        inside = handle.screen().availableGeometry().size() - frame
        assert window.size() == QtCore.QSize(1320, 900).boundedTo(inside).expandedTo(window.minimumSizeHint())
    finally:
        window.close()


def test_window_can_shrink_to_what_its_contents_need(app, window):
    window.resize(1, 1)
    app.processEvents()
    assert window.size() == window.minimumSizeHint()


def test_a_run_at_the_minimum_height_does_not_grow_the_window(app, window, dialogs):
    # Cancel takes the place of the run buttons; as a row of its own it would raise the window by 23 to 30 px.
    loaded(app, window, dialogs)
    window.resize(1, 1)
    app.processEvents()
    ui = window.ui
    height, box = window.height(), ui.run_box.height()
    ui.sample_no_entry.setText("200000")
    window.bayesian_run_callback()
    app.processEvents()
    assert (window.height(), ui.run_box.height()) == (height, box)
    assert ui.cancel_button.isVisible() and not ui.simple_run_button.isVisible()
    window.cancel_run()
    wait(app, window)
    assert all(button.isVisible() for button in (ui.simple_run_button, ui.bayesian_button, ui.HT_button))
    assert (window.height(), ui.run_box.height()) == (height, box)


LONG_PATH = "C:\\" + "\\".join(["Folder_without_any_space_0123456789"] * 5) + "\\spectrum.csv"
LONG_PATH_TEXT = f"No such file or directory: '{LONG_PATH}'."


def test_a_message_box_breaks_a_path_after_its_separators_and_copies_it_plain(app):
    # Qt wraps the plain text of a message box only at spaces; on Windows a long path would be cut.
    box = GUI._MessageBox(QMessageBox.Critical, "Import Error", LONG_PATH_TEXT, None)
    assert box.text() == LONG_PATH_TEXT.replace("\\", "\\\u200b")
    QtWidgets.QApplication.clipboard().clear()
    QtTest.QTest.keyClick(box, QtCore.Qt.Key_C, QtCore.Qt.ControlModifier)
    copied = QtWidgets.QApplication.clipboard().text()
    assert "\u200b" not in copied
    if sys.platform == "win32":  # the box is only used there, where Qt's Ctrl+C copies the text of a message box
        assert LONG_PATH_TEXT in copied
    box.deleteLater()


def test_error_and_warning_boxes_break_paths_on_windows_only(app, monkeypatch):
    shown, static = [], []
    monkeypatch.setattr(QMessageBox, "exec_", lambda box: shown.append((box.icon(), box.text())))
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, title, text: static.append(("critical", text)))
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, title, text: static.append(("warning", text)))
    GUI._MessageBox.critical(None, "Import Error", LONG_PATH_TEXT)
    GUI._MessageBox.warning(None, "Import warning", LONG_PATH_TEXT)
    if sys.platform == "win32":
        broken = LONG_PATH_TEXT.replace("\\", "\\\u200b")
        assert shown == [(QMessageBox.Critical, broken), (QMessageBox.Warning, broken)] and not static
    else:  # macOS and Linux wrap after '/' themselves: the static boxes, unchanged
        assert static == [("critical", LONG_PATH_TEXT), ("warning", LONG_PATH_TEXT)] and not shown


def test_plot_fills_the_canvas_after_a_resize_event_with_an_outdated_size(app, window):
    # On macOS the canvas receives, after the window is shown, a resize event with its size from before.
    canvas = window._canvas
    app.sendEvent(canvas, QtGui.QResizeEvent(QtCore.QSize(750, 650), canvas.size()))
    width, height = canvas.figure.bbox.size / canvas.device_pixel_ratio
    assert (round(width), round(height)) == (canvas.width(), canvas.height())


def test_known_sigma_field_has_a_row_of_its_own(window):
    # Beside its label the field would be narrower than its placeholder at window widths from 1030 to 1075.
    form = window.ui.settings_box.layout()
    for name in ("sigma_n_label", "sigma_n_controls"):
        assert form.getWidgetPosition(getattr(window.ui, name))[1] == QtWidgets.QFormLayout.SpanningRole


def test_the_unit_of_the_loaded_spectrum_reaches_the_axes_the_figure_metadata_and_the_envelope_review(
    app, window, dialogs, tmp_path
):
    """The audit's spectrum (Appendix C, F02 and F03) imported into one window in turn in Ohm cm², Ohm and mOhm cm²
    (the same numbers after the conversion): a unit left from the import before would show."""
    freq = np.logspace(4, -2, 41)
    rng = np.random.default_rng(449)
    noise = 0.001 * (rng.normal(size=freq.size) + 1j * rng.normal(size=freq.size))
    z = 0.3 + 1 / (1 + 1j * 2 * np.pi * freq * 0.1) + noise
    imports = [("Ohm cm2", 1.0, "Ω cm²"), ("Ohm", 1.0, "Ω"), ("mOhm cm2", 1e3, "Ω cm²")]
    estimates = []
    for number, (written, factor, unit) in enumerate(imports):
        path = tmp_path / f"spectrum_{number}.csv"
        header = f"freq (Hz),Zreal ({written}),Zimag ({written})"
        rows = np.column_stack((freq, factor * z.real, factor * z.imag))
        np.savetxt(path, rows, delimiter=",", header=header, comments="", fmt="%.17g")
        loaded(app, window, dialogs, str(path))
        ax = window._canvas.axes
        assert ax.get_xlabel().endswith(f"/ {unit}") and ax.get_ylabel().endswith(f"/ {unit}")

        # Before a run the figure shows data only ("none"), in the unit of the spectrum.
        dialogs["filter"] = "PNG (*.png)"
        dialogs["save"] = [str(tmp_path / f"raw_{number}.png")]
        window.export_fig()
        assert _figure_units(tmp_path / f"raw_{number}.png") == [("none", unit)] * 2
        choose(window.ui.lambda_choice, "custom")
        assert run(app, window, window.simple_run_callback).impedance_unit == unit
        dialogs["save"] = [str(tmp_path / f"fit_{number}.png")]
        window.export_fig()
        assert _figure_units(tmp_path / f"fit_{number}.png") == [("simple", unit)] * 2

        window.ui.sigma_n_externally_justified.setChecked(True)
        window.ui.sigma_n_entry.setText("0.00001")
        window.envelope_suggest_callback()
        wait(app, window)
        app.processEvents()
        [estimate] = [note for note in dialogs["shown"][-1][2].split("\n\n") if note.startswith("A run without σ_n")]
        named = unit.replace("Ω", "Ohm")  # as the Known σ_n field names it
        assert window.ui.sigma_n_label.text() == f"Known σ_n / {named}"
        assert estimate.startswith(
            f"A run without σ_n has a residual scale (noise plus model misfit) of 0.00638 {named}, 6.4e+02× the supplied"
        )
        estimates.append(estimate.replace(f" {named},", ","))
    assert len(set(estimates)) == 1  # the numbers are those of the same spectrum each time
    assert not dialogs["errors"]


def _figure_units(path):
    """The method and impedance_unit embedded in an exported PNG and those of its sidecar, read from disk."""
    from PIL import Image

    embedded = json.loads(Image.open(path).text["pyDRTtools.ExportMetadata"])
    sidecar = json.loads(path.with_name(path.name + ".metadata.json").read_text(encoding="utf-8"))
    return [(metadata["method"], metadata["impedance_unit"]) for metadata in (embedded, sidecar)]


def test_known_sigma_label_follows_the_unit_the_value_is_read_in(app, window, dialogs, tmp_path):
    """The runs read Known σ_n in the unit of the spectrum, after the conversion of the import, and the label
    names that unit, as the R_inf label does."""
    ui = window.ui
    assert ui.sigma_n_label.text() == "Known σ_n / Ohm"  # before an import
    example = api.load_eis_file(EXAMPLE)
    path = tmp_path / "asr.csv"
    rows = np.column_stack((example.freq, 1e3 * example.Z_prime, 1e3 * example.Z_double_prime))
    np.savetxt(
        path,
        rows,
        delimiter=",",
        header="freq (Hz),Z' (mOhm cm²),Z'' (mOhm cm²)",
        comments="",
        fmt="%.17g",
        encoding="utf-8",
    )
    loaded(app, window, dialogs, str(path))
    assert window.data.impedance_unit == "Ω cm²"
    assert ui.sigma_n_label.text() == "Known σ_n / Ohm cm²" and ui.r_inf_label.text() == "R_inf / Ohm cm²"
    for tip in (ui.sigma_n_label.toolTip(), ui.sigma_n_entry.toolTip(), ui.sigma_n_externally_justified.toolTip()):
        assert "in Ohm cm²" in tip
        assert "The file gives the impedance in mOhm cm²" in tip and "multiply a value in mOhm cm² by 0.001" in tip
    # The value is sent as typed, in Ohm cm²: the label changes, the number does not.
    ui.sigma_n_externally_justified.setChecked(True)
    ui.sigma_n_entry.setText("0.5")
    assert window._ridge_options()["sigma_n"] == 0.5

    loaded(app, window, dialogs)  # a file without units: Ohm, and no conversion to mention
    assert ui.sigma_n_label.text() == "Known σ_n / Ohm"
    assert "in Ohm," in ui.sigma_n_entry.toolTip() and "The file gives" not in ui.sigma_n_entry.toolTip()


def test_a_unit_on_one_column_is_shown_as_an_import_warning(app, window, dialogs, tmp_path):
    """The import converts both columns, as the API does, and shows the API's warning in the usual box."""
    example = api.load_eis_file(EXAMPLE)
    path = tmp_path / "milli.csv"
    rows = np.column_stack((example.freq, 1e3 * example.Z_prime, 1e3 * example.Z_double_prime))
    np.savetxt(path, rows, delimiter=",", header="freq,Zreal (mOhm),Zimag", comments="", fmt="%.17g")
    with pytest.warns(UserWarning, match="gives a unit of impedance on the real column only"):
        loaded(app, window, dialogs, str(path))

    assert window.data.impedance_unit_source == "mΩ"
    np.testing.assert_allclose(window.data.Z_double_prime, example.Z_double_prime, rtol=1e-15)
    [(title, text)] = dialogs["warnings"]
    assert title == "Import warning" and "'Zreal (mOhm)' (column 2) is in 'mOhm' and 'Zimag' (column 3)" in text
    assert "converts both to Ω" in text and not dialogs["errors"]


# --------------------------------------------------------------------------- plot views


@pytest.fixture(scope="module")
def results():
    """The spectrum (``"none"``) and the result of each run on it."""
    ridge = {"cv_type": "custom", "reg_param": 1e-3}
    data = example_subset()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "none": data,
            "simple": api.run_simple(data, **ridge),
            # Fits of one part: the other part's series element is unknown, and so is its fit.
            "im_data": api.run_simple(data, data_used="Im Data", **ridge),
            "re_data_with_inductance": api.run_simple(data, data_used="Re Data", induct_used=1, **ridge),
            "bayesian": api.run_bayesian(data, NMC_sample=60, burn_in=10, n_chains=2, seed=1, **ridge),
            "separate": api.run_peak_analysis(data, N_peaks=1, peak_method="separate", **ridge),
            "combine": api.run_peak_analysis(data, N_peaks=2, peak_method="combine", **ridge),
            "bht": api.run_bht_consistency(data),
        }


def _ax():
    return Figure().add_subplot()


def test_nyquist_draws_the_data_and_the_fit(results):
    ax = _ax()
    plotting.plot_nyquist(ax, results["none"])
    assert len(ax.lines) == 1
    np.testing.assert_allclose(ax.lines[0].get_ydata(), -results["none"].Z_double_prime)

    ax = _ax()
    simple = results["simple"]
    plotting.plot_nyquist(ax, simple)  # a bare result carries its data
    np.testing.assert_allclose(ax.lines[0].get_xdata(), simple.z_real_fit)
    np.testing.assert_allclose(ax.lines[1].get_xdata(), results["none"].Z_prime)
    assert ax.get_xlabel() and ax.get_ylabel()


@pytest.mark.parametrize("key", ["none", "simple", "bht"])
def test_nyquist_is_square_with_one_tick_step(results, key):
    ax = _ax()
    plotting.plot_nyquist(ax, results[key])
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    assert ax.get_aspect() == 1.0
    np.testing.assert_allclose(x1 - x0, y1 - y0, rtol=1e-12)
    x_ticks, y_ticks = (
        np.diff([t for t in axis.get_ticklocs() if lo <= t <= hi])
        for axis, (lo, hi) in ((ax.xaxis, (x0, x1)), (ax.yaxis, (y0, y1)))
    )
    np.testing.assert_allclose(np.concatenate([x_ticks, y_ticks]), x_ticks[0], rtol=1e-9)
    ax.figure.draw_without_rendering()  # the formatters pick their factor at draw time
    x_format, y_format = ax.xaxis.get_major_formatter(), ax.yaxis.get_major_formatter()
    # get_offset() is the factor text drawn beside each axis ("" when there is none)
    assert x_format.get_offset() == y_format.get_offset() and x_format.offset == y_format.offset == 0
    for line in ax.lines:  # every point stays inside the square
        x, y = line.get_xdata(), line.get_ydata()
        assert x.min() >= x0 and x.max() <= x1 and y.min() >= y0 and y.max() <= y1


@pytest.mark.parametrize(
    "part, transform",
    [("magnitude", np.abs), ("phase", lambda z: np.angle(z, deg=True)), ("real", np.real), ("imag", lambda z: -z.imag)],
)
def test_bode_parts(results, part, transform):
    ax = _ax()
    result = results["simple"]
    plotting.plot_bode(ax, result, part)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), transform(result.z_real_fit + 1j * result.z_imag_fit))
    np.testing.assert_allclose(ax.lines[-1].get_ydata(), transform(results["none"].Z_exp))
    assert ax.get_xscale() == "log" and not ax.get_title()


@pytest.mark.parametrize(
    ("key", "undetermined", "fitted", "reason"),
    [("im_data", "real", "imag", "An Im Data fit"), ("re_data_with_inductance", "imag", "real", "A Re Data fit")],
)
def test_a_fit_of_one_part_draws_it_and_says_why_the_other_is_missing(results, key, undetermined, fitted, reason):
    result = results[key]
    note = plotting.UNDETERMINED_PART_NOTES[undetermined]
    assert note.startswith(reason)
    fits = {"real": result.z_real_fit, "imag": -result.z_imag_fit}
    assert np.isnan(fits[undetermined]).all() and np.isfinite(fits[fitted]).all()

    ax = _ax()
    plotting.plot_bode(ax, result, fitted)  # the fitted part, as after a fit of both parts
    assert len(ax.lines) == 2 and not ax.get_title()
    np.testing.assert_allclose(ax.lines[0].get_ydata(), fits[fitted])
    ax = _ax()
    plotting.plot_residuals(ax, result, fitted)
    assert np.isfinite(ax.lines[0].get_ydata()).all() and not ax.texts

    # The Nyquist plot, the magnitude and the phase need both parts: the data alone, below the reason.
    bode = (partial(plotting.plot_bode, part=part) for part in ("magnitude", "phase", undetermined))
    for plot in (plotting.plot_nyquist, *bode):
        ax = _ax()
        plot(ax, result)
        assert ax.get_title() == note and len(ax.lines) == 1
        assert np.isfinite(ax.lines[0].get_ydata()).all()
    ax = _ax()
    plotting.plot_residuals(ax, result, undetermined)  # no residual: the reason instead of empty axes
    assert [text.get_text() for text in ax.texts] == [note] and not ax.lines


def test_bht_views_show_regression_hilbert_fit_and_band(results):
    result = results["bht"]
    ax = _ax()
    plotting.plot_bode(ax, result, "real")
    np.testing.assert_allclose(ax.lines[1].get_ydata(), result.mu_Z_H_re_agm)
    assert ax.get_legend() is not None
    assert len(ax.collections) == 1  # the 3-sigma band
    ax = _ax()
    plotting.plot_residuals(ax, result, "imag")
    np.testing.assert_allclose(ax.lines[0].get_ydata(), result.res_H_im)
    ax = _ax()
    plotting.plot_bht_scores(ax, result)
    heights = [patch.get_height() for patch in ax.patches]
    assert len(heights) == 12
    assert heights[3] == pytest.approx(100 * result.scores["s_mu_re"])
    ax = _ax()
    plotting.plot_drt(ax, result)
    assert not ax.lines and ax.texts  # an explanatory note instead of a curve


def test_a_bht_residual_outside_the_band_stays_in_view(results):
    result = results["bht"]
    residual = result.res_H_im.copy()
    residual[3] = 10 * np.max(3 * result.band_im_agm)  # an inconsistent point
    ax = _ax()
    plotting.plot_residuals(ax, dataclasses.replace(result, res_H_im=residual), "imag")
    assert ax.get_ylim()[1] == pytest.approx(1.1 * residual[3])


def test_residuals_and_drt_draw_nothing_without_a_result(results):
    for plot in (plotting.plot_residuals, plotting.plot_drt, plotting.plot_bht_scores):
        ax = _ax()
        plot(ax, results["none"])
        assert not ax.lines and not ax.patches and not ax.texts


def test_residuals_of_a_ridge_fit(results):
    ax = _ax()
    plotting.plot_residuals(ax, results["simple"], "real")
    residual = results["simple"].residual_real
    np.testing.assert_allclose(ax.lines[0].get_ydata(), residual)
    assert ax.get_ylim()[1] == pytest.approx(1.1 * np.abs(residual).max())


def test_drt_of_simple_and_bayesian_runs(results):
    ax = _ax()
    plotting.plot_drt(ax, results["simple"])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), results["simple"].gamma)
    assert ax.get_ylim() == pytest.approx((0, 1.1 * results["simple"].gamma.max()))

    ax = _ax()
    bayesian = results["bayesian"]
    plotting.plot_drt(ax, bayesian)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), bayesian.simple.gamma)
    np.testing.assert_allclose(ax.lines[1].get_ydata(), bayesian.mean)
    top = max(bayesian.upper_bound.max(), bayesian.mean.max(), bayesian.simple.gamma.max())
    assert ax.get_ylim()[1] == pytest.approx(1.1 * top)


def test_peaks_draw_each_separate_fit_or_the_combined_fit(results):
    ax = _ax()
    plotting.plot_drt(ax, results["separate"])
    assert len(ax.lines) == 2
    np.testing.assert_allclose(ax.lines[1].get_ydata(), results["separate"].component_curves[0])
    ax = _ax()
    plotting.plot_peaks(ax, results["combine"])
    assert len(ax.lines) == 2
    np.testing.assert_allclose(ax.lines[1].get_ydata(), results["combine"].gamma_fit_tot)


@pytest.mark.parametrize(
    ("window_markers", "divisors"),
    [(None, ()), ("1/f", (1.0,)), ("1/(2pi f)", (2 * np.pi,)), ("both", (1.0, 2 * np.pi))],
)
def test_window_markers_mark_both_ends_of_each_window(results, window_markers, divisors):
    f_max, f_min = results["none"].freq.max(), results["none"].freq.min()
    expected = [tau for divisor in divisors for tau in (1 / (divisor * f_max), 1 / (divisor * f_min))]
    for plot, key in (
        (plotting.plot_drt, "simple"),
        (plotting.plot_drt, "bayesian"),
        (plotting.plot_peaks, "separate"),
    ):
        plain, ax = _ax(), _ax()
        plot(plain, results[key])
        plot(ax, results[key], window_markers=window_markers)
        markers = ax.lines[len(plain.lines) :]  # drawn after the curves
        np.testing.assert_allclose([line.get_xdata()[0] for line in markers], expected)
        assert all(line.get_linewidth() == 1 for line in markers)
        # Each window has its own line style and one legend entry.
        assert len({line.get_linestyle() for line in markers}) == len(divisors)
        legend = ax.get_legend()
        labels = [text.get_text() for text in legend.get_texts()] if legend else []
        assert sum(label.startswith("$[1/") for label in labels) == len(divisors)
        (lower, upper), (plain_lower, plain_upper) = ax.get_xlim(), plain.get_xlim()
        assert all(lower < tau < upper for tau in expected)
        assert lower <= plain_lower and upper >= plain_upper
        if window_markers is None:  # the default leaves the figure as it was
            assert (lower, upper) == (plain_lower, plain_upper) and len(ax.lines) == len(plain.lines)
            assert (legend is None) == (plain.get_legend() is None)
        if 2 * np.pi in divisors:  # x widens past 1/(2 pi f_max) only where out_tau stops short of it
            assert (lower < plain_lower) == (1 / (2 * np.pi * f_max) < plain_lower)


def test_window_markers_widen_x_past_an_output_grid_that_stops_short_of_them():
    # Ten points per decade: the default Gaussian keeps the half-decade output grid, which ends 0.3 decades short
    # of 1/(2 pi f_max). On every third point (the results fixture) its broader basis reaches past the marker.
    # On the legacy grid: the default grid starts at 1/(2 pi f_max) itself.
    data = api.load_eis_file(EXAMPLE)
    result = api.run_simple(data, cv_type="custom", reg_param=1e-3, **LEGACY_GRID)
    marker = 1 / (2 * np.pi * data.freq.max())
    assert marker < result.out_tau.min()
    plain, ax = _ax(), _ax()
    plotting.plot_drt(plain, result)
    plotting.plot_drt(ax, result, window_markers="1/(2pi f)")
    assert ax.get_xlim()[0] < marker < plain.get_xlim()[0]


def test_window_markers_reject_an_unknown_window(results):
    with pytest.raises(ValueError, match="window_markers"):
        plotting.plot_drt(_ax(), results["simple"], window_markers="2pi f")


def _fast_edge_file(tmp_path):
    """A ZARC at tau = 0.3 ms measured from 1 kHz down: its DRT peaks at the fast end of tau = 1/f."""
    freq = np.logspace(3.0, -2.0, 51)
    Z = 5.0 + 40.0 / (1 + (1j * 2 * np.pi * freq * 3e-4) ** 0.9)
    path = tmp_path / "fast_edge.csv"
    rows = "\n".join(f"{float(f)!r},{float(z.real)!r},{float(z.imag)!r}" for f, z in zip(freq, Z))
    path.write_text("freq,Z',Z''\n" + rows + "\n", encoding="utf-8")
    return str(path)  # as the file dialog returns it


@pytest.mark.filterwarnings("ignore::pyDRTtools.grid_diagnostics.CollocationGridWarning")
def test_an_edge_peak_offers_to_extend_the_grid_and_run_again(app, window, dialogs, tmp_path):
    """The grid is never extended by itself, but one click fills the proposed extension."""
    loaded(app, window, dialogs, _fast_edge_file(tmp_path))
    ui = window.ui
    # The legacy grid, set explicitly: its fast end is extended to reach 1/(2 pi f_max), 0.8 decades.
    choose(ui.tau_mode_choice, "1/f")
    ui.tau_extension_entry.setText("0; 0")
    assert not ui.extend_grid_button.isVisible()
    first = run(app, window, window.simple_run_callback)
    assert first.edge_peak and first.suggested_tau_extension == (0.8, 0.0)
    assert ui.extend_grid_button.isVisible() and "0.8; 0 decades" in ui.extend_grid_button.toolTip()
    assert ui.tau_extension_entry.text() == "0; 0"  # nothing changed until the click
    ui.extend_grid_button.click()
    wait(app, window)
    assert ui.tau_extension_entry.text() == "0.8; 0"
    assert window.result.method == "simple" and window.result.options.tau_extension == (0.8, 0.0)
    assert window.result.tau.size > first.tau.size


@pytest.mark.filterwarnings("ignore::pyDRTtools.grid_diagnostics.CollocationGridWarning")
def test_no_extension_is_offered_for_a_fast_end_at_the_band_limit(app, window, dialogs, tmp_path):
    # The same ZARC on the default grid, which starts at 1/(2 pi f_max): flagged, but a longer grid would only trade
    # the process against R_inf, so there is nothing to extend.
    loaded(app, window, dialogs, _fast_edge_file(tmp_path))
    result = run(app, window, window.simple_run_callback)
    assert (result.options.tau_mode, result.options.tau_extension) == ("1/(2pi f)", (0.0, 0.8))
    assert result.edge_peak and result.suggested_tau_extension is None
    assert not window.ui.extend_grid_button.isVisible()
    window.show_details()
    details = dialogs["shown"][-1][1]
    assert "at the fast limit of the measured band, 1/(2 pi f_max) = 0.000159 s: " in details
    assert "The grid already reaches 1/(2 pi f_max), the fastest time the data constrain" in details


@pytest.mark.filterwarnings("ignore::pyDRTtools.grid_diagnostics.CollocationGridWarning")
def test_no_extension_is_offered_without_an_edge_peak_or_for_bht(app, window, dialogs, tmp_path):
    loaded(app, window, dialogs)
    result = run(app, window, window.simple_run_callback)
    assert result.suggested_tau_extension is None and not window.ui.extend_grid_button.isVisible()
    loaded(app, window, dialogs, _fast_edge_file(tmp_path))
    run(app, window, window.BHT_run_callback)
    assert not window.ui.extend_grid_button.isVisible()


def _boundary20_file(tmp_path, case_id):
    """A Boundary20 spectrum as a CSV file with a signed Z'' column, as the file dialog returns it."""
    entry = boundary20_spectrum(case_id)
    columns = (entry.freq, entry.Z_prime, entry.Z_double_prime)
    rows = "".join(f"{float(f)!r},{float(re)!r},{float(im)!r}\n" for f, re, im in zip(*columns))
    path = tmp_path / f"{case_id}.csv"
    path.write_text("freq,Z',Z''\n" + rows, encoding="utf-8")
    return str(path)


@pytest.mark.filterwarnings("ignore::pyDRTtools.grid_diagnostics.CollocationGridWarning")
def test_a_grid_comparison_warning_is_in_the_details_and_offers_to_extend_the_grid(app, window, dialogs, tmp_path):
    # C10 at the GUI defaults, on the legacy grid set explicitly: no edge peak, but the comparison warns.
    loaded(app, window, dialogs, _boundary20_file(tmp_path, "C10"))
    ui = window.ui
    choose(ui.tau_mode_choice, "1/f")
    ui.tau_extension_entry.setText("0; 0")
    result = run(app, window, window.simple_run_callback)
    comparison = result.grid_sensitivity
    assert not result.edge_peak and comparison.level == "warning" and result.suggested_tau_extension == (0.8, 0.0)
    window.show_details()
    details = dialogs["shown"][-1][1].splitlines()
    moved = 100 * comparison.moved_fraction[0]
    assert (
        f"Grid comparison (warning): {moved:.1f} % of the polarization resistance "
        f"({comparison.moved_resistance[0]:.3g} Ohm) moves faster than 1e-05 s; the fastest peak moves from "
        f"{comparison.fast_peak_tau:.3g} s to {comparison.refit_peak_tau:.3g} s "
        f"({comparison.peak_shift_decades:.2f} decades)."
    ) in details
    # The first-node peak vanishes at 10 lambda: the line below the summary says so.
    [tau] = result.lambda_sensitivity["unstable_peaks"]
    assert details[1].startswith("Peak sensitivity: ") and details[1].endswith(f": {tau:.3g} s ({tau:.3g} s, absent).")
    # No end is flagged, and the lambda asked for is the one used.
    assert details[0].startswith("lambda = 0.001 (custom). ") and not [line for line in details if "fallback" in line]
    assert not [line for line in details if line.startswith("Grid ends:")]
    button = ui.extend_grid_button
    assert button.isVisible() and button.toolTip().startswith("A refit on a longer τ grid moves resistance past")
    assert "0.8; 0 decades" in button.toolTip()


@pytest.mark.filterwarnings("ignore::pyDRTtools.grid_diagnostics.CollocationGridWarning")
def test_the_extension_offer_of_a_fast_end_that_has_not_decayed_names_no_peak_alone(app, window, dialogs, tmp_path):
    # C17 at the GUI defaults on the legacy grid: no peak near either end, but the DRT has not decayed at the fast end.
    loaded(app, window, dialogs, _boundary20_file(tmp_path, "C17"))
    ui = window.ui
    choose(ui.tau_mode_choice, "1/f")
    ui.tau_extension_entry.setText("0; 0")
    result = run(app, window, window.simple_run_callback)
    fwhm = grid_diagnostics.basis_fwhm_log_tau(result.options.rbf_type, result.epsilon, result.tau)
    assert grid_diagnostics.edge_peaks(result.out_tau, result.gamma, result.tau, fwhm) == ((), ())
    assert result.edge_peak and result.edge_level[0] >= grid_diagnostics.EDGE_LEVEL_MIN_FRACTION
    tooltip = ui.extend_grid_button.toolTip()
    assert ui.extend_grid_button.isVisible() and "0.8; 0 decades" in tooltip
    assert tooltip.startswith("The DRT peaks near an end of the τ grid or has not decayed at its fast end. ")


@pytest.mark.filterwarnings("ignore::pyDRTtools.grid_diagnostics.CollocationGridWarning")
def test_the_details_name_a_flagged_end_level_and_a_lambda_that_a_fallback_replaced(app):
    ridge = dict(STUDY_OPTIONS, cv_type="custom", reg_param=1e-3, **LEGACY_GRID)
    result = api.run_simple(boundary20_spectrum("C06"), **ridge)
    fast, slow = result.edge_level
    lines = GUI._grid_lines(result)
    assert lines[0] == (
        f"Grid ends: the DRT at the fastest collocation time is {100 * fast:.1f} % of its largest coefficient, "
        f"at the slowest {100 * slow:.1f} %."
    )
    assert lines[1].startswith("Grid comparison (warning): ") and len(lines) == 2
    assert GUI._summary(result).startswith("lambda = 0.001 (custom). Series terms: ")
    # The record of a fallback, as mGCV on the boundary of its interval leaves it: the summary line says so.
    selection = dataclasses.replace(
        result.lambda_selection, requested_method="mGCV", requested_lambda=1e-9, effective_method="blocked-kf-1se"
    )
    replaced = dataclasses.replace(result, lambda_selection=selection)
    assert GUI._summary(replaced).startswith(
        "lambda = 0.001 (blocked-kf-1se, by fallback from the requested mGCV, which selected 1e-09). Series terms: "
    )
    assert GUI._selection_lines(replaced) == [grid_diagnostics.lambda_sensitivity_summary(result.lambda_sensitivity)]


def _inductive_zarc_file(tmp_path):
    """A ZARC with 20 uH in series, 26 of its 65 points inductive, as a CSV file."""
    freq = np.logspace(6.0, -2.0, 65)
    z = 0.8 + 3.0 / (1.0 + (2j * np.pi * freq * 0.02) ** 0.8) + 2j * np.pi * freq * 20e-6
    path = tmp_path / "zarc_20uH.csv"
    np.savetxt(path, np.column_stack((freq, z.real, z.imag)), delimiter=",", header="freq,Zreal,Zimag", comments="")
    return str(path)


def _sidecar_of_export(app, window, dialogs, path):
    dialogs["save"] = [str(path)]
    # A BHT result has no DRT: its scores and series terms go with the EIS export.
    (window.export_EIS if window.result.method == "bht_consistency" else window.export_DRT)()
    app.processEvents()
    return json.loads((path.parent / f"{path.name}.metadata.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("lambda_method", ["custom", "mGCV"])
def test_the_summary_and_details_show_the_series_terms_of_each_inductance_choice(
    app, window, dialogs, tmp_path, lambda_method
):
    # The GUI starts without inductance: on a spectrum with an inductive tail its summary must say so, with the
    # fitted L, R_inf, lambda and the relative residual, and each value as the exported sidecar records it.
    loaded(app, window, dialogs, _inductive_zarc_file(tmp_path))
    ui = window.ui
    assert ui.induct_choice.currentData() == GUI.GUI_DEFAULT_INDUCT_USED == 0
    choose(ui.lambda_choice, lambda_method)
    series = {}
    for induct_used in (0, 1, 2):
        choose(ui.induct_choice, induct_used)
        result = run(app, window, window.simple_run_callback)
        status, details = window.statusBar().currentMessage(), window._details
        metadata = _sidecar_of_export(app, window, dialogs, tmp_path / f"drt_{lambda_method}_{induct_used}.csv")
        diagnostics = metadata["diagnostics"]
        assert metadata["run_options"]["induct_used"] == induct_used
        assert diagnostics["inductance_mode"] == ("excluded", "fitted", "discarded")[induct_used]
        assert diagnostics["discarded_inductive_points"] == (0, 0, 26)[induct_used]
        mode = {
            0: "L not fitted (Fitting w/o Inductance)",
            1: f"L = {metadata['inductance']:.7g} H (Fitting with Inductance)",
            2: "L not fitted, 26 inductive points discarded (Discard Inductive Data)",
        }[induct_used]
        line = (
            f"Series terms: {mode}, R_inf = {metadata['resistance']:.7g} Ohm. "
            f"Relative residual {100 * diagnostics['relative_residual']:.3g} %."
        )
        assert f"lambda = {metadata['lambda']:.6g} ({lambda_method}" in details.splitlines()[0]
        assert line in details.splitlines()[0] and line.rstrip(".") in status
        assert ui.lambda_used_entry.text().startswith(f"{metadata['lambda']:.4g} ")
        assert ui.r_inf_entry.text() == f"{metadata['resistance']:.7g}"
        tail = [text for text in result.warnings if "inductive tail" in text]
        assert len(tail) == (induct_used == 0) and all(f"Warning: {text}" in details for text in tail)
        series[induct_used] = (metadata["inductance"], diagnostics["relative_residual"])
    assert series[0][0] == series[2][0] == 0.0 and series[1][0] == pytest.approx(20e-6, rel=1e-4)
    assert series[0][1] > 0.99 > 0.01 > series[1][1]
    window.show_details()
    assert dialogs["shown"][-1][1] == window._details


def test_the_details_show_the_bound_warning_of_a_tail_that_breaks_the_ordering_rule(app, window, dialogs, tmp_path):
    # Regression (2.5.4, U1): the reference example, on which the run rule of 2.5.3 is silent, warns in the GUI's
    # default "Fitting w/o Inductance"; the run still ends "ok".
    freq = np.logspace(6.0, -2.0, 65)
    freq[1] = 0.9999 * freq[0]
    z = 0.8 + 3.0 / (1.0 + (2j * np.pi * freq * 0.02) ** 0.8) + 2j * np.pi * freq * 20e-6
    z_imag = z.imag.copy()
    z_imag[1] *= 1.0002
    path = tmp_path / "perturbed_20uH.csv"
    np.savetxt(path, np.column_stack((freq, z.real, z_imag)), delimiter=",", header="freq,Zreal,Zimag", comments="")
    loaded(app, window, dialogs, str(path))
    ui = window.ui
    assert ui.induct_choice.currentData() == GUI.GUI_DEFAULT_INDUCT_USED == 0
    choose(ui.lambda_choice, "custom")
    result = run(app, window, window.simple_run_callback)
    assert result.status == "ok"
    [message] = [text for text in result.warnings if "inductive tail" in text]
    assert "lower bound on its relative residual" in message
    assert f"Warning: {message}" in window._details


def test_the_details_of_a_hilbert_transform_run_show_its_fitted_series_terms(app, window, dialogs, tmp_path):
    loaded(app, window, dialogs, _inductive_zarc_file(tmp_path))
    ui = window.ui
    for induct_used, dropped in ((0, ""), (2, "; 26 inductive points discarded")):
        choose(ui.induct_choice, induct_used)
        result = run(app, window, window.BHT_run_callback)
        metadata = _sidecar_of_export(app, window, dialogs, tmp_path / f"bht_{induct_used}.csv")
        diagnostics = metadata["diagnostics"]
        assert diagnostics["inductance_mode"] == "fitted" and result.warnings == ()
        line = (
            f"Series terms of the BHT fit: L_0 = {diagnostics['inductance']:.7g} H (always fitted{dropped}), "
            f"R_inf = {diagnostics['resistance']:.7g} Ohm."
        )
        assert window._details.splitlines()[0] == f"BHT/KK consistency scores completed. {line}"
        assert ui.r_inf_entry.text() == f"{diagnostics['resistance']:.7g}"
    assert not dialogs["errors"]
