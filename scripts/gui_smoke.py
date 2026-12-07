#!/usr/bin/env python3
"""Drive this source tree's pyDRTtools GUI offscreen through every run and export.

Opens the main window, imports the bundled example spectrum, runs Simple,
Bayesian (small sample count), BHT and Peak analysis through the window's own
callbacks and worker threads, checks that every axis of every enabled plot view
holds finite data, redraws the DRT with each choice of window markers, exports DRT/EIS/figure files for each run and checks that
they parse. File dialogs are answered with temp paths and message boxes are
answered without blocking. Exits non-zero on any exception, including ones
caught by the GUI's Qt slot error handler or the worker failure path.

With ``--installed`` the installed package is driven instead of this source tree.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

# Intel MKL repeats its last bits from process to process only in a reproducibility mode, read when NumPy loads it.
os.environ.setdefault("MKL_CBWR", "AUTO")

import numpy as np

SOURCE_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = SOURCE_ROOT / "pyDRTtools" / "example_data" / "1ZARC.csv"
# Noise-free spectrum on which GCV ends on the lower lambda bound and falls back to blocked-kf-1se.
EXACT = SOURCE_ROOT / "tutorial" / "data" / "1ZARC_exact.csv"
RUN_TIMEOUT_S = 900

# Views the GUI leaves blank for a given state (enabled button, nothing to draw).
BLANK_VIEWS = {
    "import": {"Re_residual", "Im_residual", "DRT_data", "Score"},
    "simple": {"Score"},
    "bayesian": {"Score"},
    "peak": {"Score"},
    "bht": set(),
}

errors: list[str] = []


def _artist_values(ax):
    """Yield the numeric data arrays drawn on a Matplotlib axis."""
    for line in ax.get_lines():
        yield np.asarray(line.get_ydata(), dtype=float)
    for coll in ax.collections:
        offsets = np.asarray(coll.get_offsets(), dtype=float)
        if offsets.size:
            yield offsets.ravel()
        for path in coll.get_paths():
            yield np.asarray(path.vertices, dtype=float).ravel()
    for patch in ax.patches:
        yield np.asarray([patch.get_height()] if hasattr(patch, "get_height") else [], dtype=float)
    for image in ax.images:
        yield np.asarray(image.get_array(), dtype=float).ravel()


def check_axes(figure, label, blank_ok):
    """Check every axis holds finite data; return False for an allowed blank view."""
    if not figure.axes:
        errors.append(f"{label}: figure has no axes")
    axes_values = [[v for v in _artist_values(ax) if v.size] for ax in figure.axes]
    if blank_ok and not any(axes_values):
        return False
    for i, (ax, values) in enumerate(zip(figure.axes, axes_values)):
        if not values and ax.texts:
            continue  # an explicit "not available" message
        if not values or not any(np.isfinite(v).any() for v in values):
            errors.append(f"{label}: axis {i} ({ax.get_title() or ax.get_ylabel()!r}) has no finite data")
    return True


def check_export(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        errors.append(f"export missing or empty: {path.name}")
        return
    suffix = path.suffix.lower()
    if suffix in (".csv", ".txt"):
        csv.field_size_limit(2**31 - 1)  # metadata rows embed JSON; the limit is a C long, 32 bits on Windows
        with path.open(newline="", encoding="utf-8") as handle:
            rows = [row for row in csv.reader(handle) if row]
        numbers = 0
        for row in rows:
            for cell in row:
                try:
                    float(cell)
                    numbers += 1
                except ValueError:
                    pass
        if not rows or numbers == 0:
            errors.append(f"export {path.name}: no numeric content")
    elif suffix == ".json":
        json.loads(path.read_text(encoding="utf-8"))
    elif suffix == ".png":
        from PyQt5 import QtGui

        if QtGui.QImage(str(path)).isNull():
            errors.append(f"export {path.name}: PNG does not load")


def main() -> int:
    installed = "--installed" in sys.argv
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if sys.platform == "win32" and os.environ["QT_QPA_PLATFORM"] == "offscreen":
        # Qt's offscreen platform finds no fonts on Windows unless it is pointed at them.
        os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    if not installed:
        sys.path.insert(0, str(SOURCE_ROOT))
    with tempfile.TemporaryDirectory(prefix="pydrttools-gui-smoke-") as tmp:
        tmp = Path(tmp)
        os.environ.setdefault("MPLCONFIGDIR", str(tmp / "mpl"))

        import matplotlib
        from PyQt5 import QtCore, QtWidgets

        import pyDRTtools
        from pyDRTtools import GUI as gui_module
        from pyDRTtools import results
        from pyDRTtools.options import DEFAULT_TAU_EXTENSION
        from pyDRTtools.spectrum import collocation_tau

        imported_package = Path(pyDRTtools.__file__).resolve().parent
        if (imported_package == SOURCE_ROOT / "pyDRTtools") == installed:
            raise RuntimeError(f"GUI smoke imported {imported_package} (installed package requested: {installed})")

        def excepthook(exc_type, exc, tb):
            text = "".join(traceback.format_exception(exc_type, exc, tb))
            print(text, file=sys.stderr, flush=True)
            errors.append("uncaught: " + text)

        sys.excepthook = excepthook

        # Non-blocking dialogs: file dialogs return the next queued path,
        # message boxes are recorded; critical ones count as failures.
        next_path: list[str] = []
        open_path = [str(EXAMPLE)]
        QtWidgets.QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (open_path[0], ""))
        QtWidgets.QFileDialog.getSaveFileName = staticmethod(
            lambda *a, **k: (next_path.pop(0) if next_path else "", "")
        )
        box = QtWidgets.QMessageBox
        box.critical = staticmethod(
            lambda _p, title, text, *a, **k: errors.append(f"critical box {title}: {text}") or box.Ok
        )
        box.warning = staticmethod(
            lambda _p, title, text, *a, **k: print(f"  warning box {title}: {text[:200]}") or box.Ok
        )
        # The window's error and warning boxes (on Windows they let a path break after its separators).
        gui_module._MessageBox.critical, gui_module._MessageBox.warning = box.critical, box.warning
        box.information = staticmethod(lambda *a, **k: box.Ok)
        box.question = staticmethod(lambda *a, **k: box.No)

        def fake_exec(self, *a, **k):
            if self.icon() == box.Critical:
                errors.append(f"critical message box: {self.text()}")
            return box.Close

        box.exec = box.exec_ = fake_exec

        app = QtWidgets.QApplication.instance()
        if app is None:
            gui_module.configure_qt_high_dpi_attributes()
            app = QtWidgets.QApplication([])

        window = gui_module.GUI()
        original_show_error = window._show_error

        def recording(title, message):
            errors.append(f"GUI error {title}: {message}")
            return original_show_error(title, message)

        window._show_error = recording
        window.resize(1320, 900)
        window.show()
        app.processEvents(QtCore.QEventLoop.AllEvents, 100)
        if not window.isVisible():
            raise RuntimeError("main window did not become visible on the offscreen Qt platform")

        # Start-up settings and words of MATLAB DRTtools; the title names the version of the package.
        ui = window.ui
        if window.windowTitle() != f"pyDRTtools {pyDRTtools.__version__}":
            errors.append(f"window title {window.windowTitle()!r} does not name version {pyDRTtools.__version__}")
        started = (ui.induct_choice.currentText(), ui.credible_level_choice.currentText())
        if started != ("Fitting w/o Inductance", "99%"):
            errors.append(f"the window starts at inductance and credible level {started}")
        fitted = [ui.data_used_choice.itemText(i) for i in range(ui.data_used_choice.count())]
        if fitted != ["Combined Re-Im Data", "Re Data", "Im Data"]:
            errors.append(f"Fitted Data lists {fitted}")
        print(f"start-up: {window.windowTitle()!r}, {started[0]}, credible level {started[1]}")

        def wait_for_workers(label):
            deadline = time.monotonic() + RUN_TIMEOUT_S
            app.processEvents(QtCore.QEventLoop.AllEvents, 50)
            while window._worker is not None:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"{label} did not finish within {RUN_TIMEOUT_S} s")
                app.processEvents(QtCore.QEventLoop.AllEvents, 50)
                time.sleep(0.02)
            for _ in range(5):
                app.processEvents(QtCore.QEventLoop.AllEvents, 50)

        def check_views(label):
            checked = 0
            for view, (button, _plot) in gui_module.VIEWS.items():
                widget = getattr(window.ui, button)
                if not widget.isEnabled():
                    continue
                window.plotting_callback(view)
                app.processEvents(QtCore.QEventLoop.AllEvents, 50)
                if check_axes(window._canvas.figure, f"{label}/{view}", view in BLANK_VIEWS[label]):
                    checked += 1
            return checked

        def check_window_markers(label):
            """Redraw the shown DRT with each window-marker choice; each window adds two lines and a legend entry."""
            choice, windows_of = window.ui.window_markers_choice, {"off": 0, "1/f": 1, "1/(2pi f)": 1, "both": 2}
            if choice.currentData() != gui_module.GUI_DEFAULT_WINDOW_MARKERS:
                errors.append(f"{label}: window markers start at {choice.currentData()!r}, not the GUI default")
            # The DRT is drawn with the default markers: two lines per window above the curves.
            plain = len(window._canvas.axes.get_lines()) - 2 * windows_of.get(choice.currentData(), 0)
            for data, windows in (("1/f", 1), ("1/(2pi f)", 1), ("both", 2), ("off", 0)):
                choice.setCurrentIndex(choice.findData(data))  # redraws the DRT view
                app.processEvents(QtCore.QEventLoop.AllEvents, 50)
                ax = window._canvas.axes
                check_axes(window._canvas.figure, f"{label}/DRT_data/markers {data}", False)
                legend = ax.get_legend()
                entries = [text.get_text() for text in legend.get_texts()] if legend else []
                markers = [entry for entry in entries if entry.startswith("$[1/")]
                if len(ax.get_lines()) != plain + 2 * windows or len(markers) != windows:
                    errors.append(
                        f"{label}: window markers {data!r} drew {len(ax.get_lines()) - plain} lines, {markers}"
                    )
            choice.setCurrentIndex(choice.findData(gui_module.GUI_DEFAULT_WINDOW_MARKERS))  # as the next run expects
            app.processEvents(QtCore.QEventLoop.AllEvents, 50)

        def export_all(label):
            written = []
            for kind, method in (("DRT", window.export_DRT), ("EIS", window.export_EIS), ("fig", window.export_fig)):
                before = set(tmp.glob("export_*"))
                target = tmp / f"export_{label}_{kind}.{'png' if kind == 'fig' else 'csv'}"
                next_path.append(str(target))
                method()
                app.processEvents(QtCore.QEventLoop.AllEvents, 50)
                new = sorted(set(tmp.glob("export_*")) - before)
                if not target.exists():
                    errors.append(f"{label}: {kind} export did not write {target.name}")
                for path in new:
                    check_export(path)
                written += new
            return written

        window.import_file()
        app.processEvents(QtCore.QEventLoop.AllEvents, 100)
        if window.data is None:
            raise RuntimeError("example file did not import")
        print(f"imported {EXAMPLE.name}: {check_views('import')} views checked")

        window.plotting_callback("EIS_data")

        window.ui.sample_no_entry.setText("520")
        window.ui.bayesian_chains_entry.setText("2")
        window.ui.bayesian_seed_entry.setText("12345")
        window.ui.peak_num_entry.setText("1")
        for label, callback, expected_method in (
            ("simple", window.simple_run_callback, results.METHOD_SIMPLE),
            ("bayesian", window.bayesian_run_callback, results.METHOD_BAYESIAN),
            ("bht", window.BHT_run_callback, results.METHOD_BHT_CONSISTENCY),
            ("peak", window.peak_analysis_run_callback, results.METHOD_PEAK_ANALYSIS),
        ):
            start = time.perf_counter()
            n_errors = len(errors)
            callback()
            wait_for_workers(label)
            method = getattr(window.result, "method", None)
            if method != expected_method:
                errors.append(f"{label}: the window holds a {method!r} result, not {expected_method!r}")
            views = check_views(label)
            window.plotting_callback("Score" if label == "bht" else "DRT_data")
            if label != "bht":
                check_window_markers(label)
            files = export_all(label)
            status = "ok" if len(errors) == n_errors else "FAILED"
            print(
                f"{label}: method={method} views={views} exports={len(files)} "
                f"({time.perf_counter() - start:.1f} s) {status}",
                flush=True,
            )
            for error in errors[n_errors:]:
                print("  " + error[:2000], flush=True)

        tau_mode = window.ui.tau_mode_choice
        tau_mode.setCurrentIndex(tau_mode.findData("1/(2pi f)"))
        window.simple_run_callback()
        wait_for_workers("tau mode")
        # The extension field keeps the default 0; 0.8 of this tau grid: the nodes 1/(2 pi f) and their slow steps.
        grid = collocation_tau(window.data.freq, DEFAULT_TAU_EXTENSION, "1/(2pi f)")
        if window.result is None or not np.allclose(window.result.tau, grid):
            errors.append(f"{EXAMPLE.name} with tau = 1/(2pi f): the DRT is not on the 1/(2pi f) grid")
        else:
            print(f"tau mode 1/(2pi f): simple run on the 1/(2pi f) grid ({grid.size} nodes)")
        # Custom range: log-spaced from min to max at round(decades * pts) + 1 nodes, sent as tau_grid with tau_mode 1/f.
        tau_mode.setCurrentIndex(tau_mode.findData("custom"))
        ui = window.ui
        for entry, text in zip((ui.tau_min_entry, ui.tau_max_entry, ui.tau_density_entry), ("1e-6", "100", "10")):
            entry.setText(text)
        n_errors = len(errors)
        window.simple_run_callback()
        wait_for_workers("custom range")
        grid = np.logspace(-6, 2, 81)
        result = window.result
        if result is None or not np.allclose(result.tau, grid, rtol=1e-14) or result.options.tau_mode != "1/f":
            errors.append(f"{EXAMPLE.name} with Custom range 1e-6 to 100 s at 10 pts / decade: not on that grid")
        written = export_all("custom")
        sidecar = tmp / "export_custom_DRT.csv.metadata.json"
        recorded = json.loads(sidecar.read_text(encoding="utf-8"))["run_options"].get("tau_grid") if written else None
        if recorded is None or not np.allclose(recorded, grid, rtol=1e-14):
            errors.append("Custom range: the DRT export does not record the tau_grid of the run")
        if len(errors) == n_errors:
            print(f"custom range: simple run on {grid.size} nodes from 1e-6 s to 100 s, exports={len(written)}")
        tau_mode.setCurrentIndex(tau_mode.findData("1/f"))

        open_path[0] = str(EXACT)
        window.import_file()
        window.ui.lambda_choice.setCurrentIndex(window.ui.lambda_choice.findData("GCV"))
        window.simple_run_callback()
        wait_for_workers("boundary")
        # Noise-free data: GCV keeps its lower-end selection and warns; nothing falls back to blocked-kf-1se.
        # The lambda used field marks the clip to the search interval.
        selection = window.result.lambda_selection
        shown = window.ui.lambda_used_entry.text()
        if (selection.requested_method, selection.effective_method) != ("GCV", "GCV") or "(GCV, boundary)" not in shown:
            errors.append(f"{EXACT.name} with GCV: GCV selection not shown (field {shown!r}, {selection.summary()})")
        if not selection.at_boundary or selection.fallback_reason:
            errors.append(
                f"{EXACT.name} with GCV: expected a lower-end selection without fallback ({selection.summary()})"
            )
        if "on the lower end of the search interval" not in (window._details or ""):
            errors.append(f"{EXACT.name} with GCV: boundary warning missing from the run details")
        print(f"boundary: {shown}")

        bad = tmp / "bad.csv"
        bad.write_text("freq,Z',Z''\n1,2\n", encoding="utf-8")
        open_path[0], n_errors = str(bad), len(errors)
        window.import_file()
        app.processEvents(QtCore.QEventLoop.AllEvents, 100)
        new_errors, errors[n_errors:] = errors[n_errors:], []
        dialogs = [error for error in new_errors if error.startswith("critical box")]
        errors.extend(error for error in new_errors if not error.startswith(("critical box", "GUI error")))
        if len(dialogs) != 1 or window.result is None:
            errors.append(f"bad file import: expected one error dialog and the previous result kept; got {dialogs}")
        else:
            print("bad file import: error dialog shown, previous result kept")

        window.close()
        app.processEvents(QtCore.QEventLoop.AllEvents, 100)
        if window.isVisible():
            errors.append("main window remained visible after close")

        if errors:
            print("GUI smoke FAILED:", file=sys.stderr)
            for error in errors:
                print("  " + error, file=sys.stderr)
            return 1
        print(
            "GUI smoke passed: "
            f"pyDRTtools {pyDRTtools.__version__}, PyQt {QtCore.PYQT_VERSION_STR}, "
            f"Qt {QtCore.QT_VERSION_STR}, Matplotlib {matplotlib.__version__}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
