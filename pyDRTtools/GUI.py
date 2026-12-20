"""PyQt5 main window of pyDRTtools: run options, runs in a worker thread, plots and exports."""

import ctypes
import logging
import math
import os
import re
import sys
import threading
from decimal import Decimal, InvalidOperation
from functools import partial, wraps
from importlib import resources

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QFileDialog, QMessageBox

from . import api, grid_diagnostics, io, layout, options, plotting, rbf_kernels
from ._version import __version__
from .about import AUTHORS, CITATION, HOMEPAGE, ISSUES, about_text
from .bayesian import RHAT_MAX, _show_diagnostic, importing_script_in_worker
from .exceptions import CancelledByCallback, EISInputError, OptionError, PyDRTtoolsError, SolverError
from .gui_style import GUI_STYLESHEET, apply_light_palette, configure_gui_typography, polish_widget_typography
from .lambda_selection import suggest_lambda_by_envelope
from .options import (
    COMBINED,
    IM_DATA,
    MAX_COLLOCATION_NODES,
    MAX_TAU_EXTENSION_DECADES,
    MIN_RETAINED_DRAWS,
    RE_DATA,
    BayesianOptions,
    BHTOptions,
    PeakOptions,
    RidgeOptions,
)
from .pretreatment import discard_high_freq_inductive
from .results import (
    METHOD_BAYESIAN,
    METHOD_BHT_CONSISTENCY,
    METHOD_PEAK_ANALYSIS,
    METHOD_SIMPLE,
    SEED_ON_DRT_MAXIMUM,
    SEED_ON_RESIDUAL,
)
from .run_warnings import record_warnings
from .spectrum import (
    IMAGINARY_CONVENTIONS,
    EIS_object,
    collocation_tau,
    imaginary_sign_warning,
    require_collocation_size,
)

# isort: split
# After PyQt5, whose binding matplotlib's Qt backend then uses. The canvas needs only this module:
# matplotlib.use would also switch pyplot's backend for the whole process and close its open figures.
import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

# Plot view -> (view-selector button, plotting function).
VIEWS = {
    "EIS_data": ("show_EIS", plotting.plot_nyquist),
    "Magnitude": ("show_mag", partial(plotting.plot_bode, part="magnitude")),
    "Phase": ("show_phase", partial(plotting.plot_bode, part="phase")),
    "Re_data": ("show_re", partial(plotting.plot_bode, part="real")),
    "Im_data": ("show_im", partial(plotting.plot_bode, part="imag")),
    "Re_residual": ("show_re_res", partial(plotting.plot_residuals, part="real")),
    "Im_residual": ("show_im_res", partial(plotting.plot_residuals, part="imag")),
    "DRT_data": ("show_DRT", plotting.plot_drt),
    "Score": ("show_score", plotting.plot_bht_scores),
}
# Method of a ridge-based result -> (job name, callback) that the Extend τ grid button runs again.
RERUN_JOBS = {
    METHOD_SIMPLE: ("Simple DRT run", "simple_run_callback"),
    METHOD_BAYESIAN: ("Bayesian DRT run", "bayesian_run_callback"),
    METHOD_PEAK_ANALYSIS: ("Peak analysis", "peak_analysis_run_callback"),
}
# Widgets that only make sense once EIS data has been imported.
DATA_DEPENDENT_WIDGETS = (
    *(button for button, _plot in VIEWS.values()),
    "simple_run_button",
    "envelope_suggest_button",
    "bayesian_button",
    "HT_button",
    "peak_decon_button",
    "export_DRT_button",
    "export_EIS_button",
    "export_fig_button",
)
# Auto sends imaginary=None: the convention comes from the header of the file, as in MATLAB DRTtools.
IMAGINARY_LABELS = {None: "Auto (from header)", "Zpp": "Z'' (signed)", "-Zpp": "-Z'' (positive Nyquist convention)"}
# The GUI starts at 99%, the level of BayesianOptions and the fixed level of MATLAB DRTtools.
CREDIBLE_LEVEL_LABELS, GUI_CREDIBLE_LEVEL = {0.95: "95%", 0.99: "99%"}, 0.99
# The GUI starts at a custom lambda (RidgeOptions.reg_param, as in MATLAB DRTtools), not at the
# mGCV of RidgeOptions: an automatic selector can stop at the end of its search interval on some spectra.
GUI_DEFAULT_CV_TYPE = "custom"
INDUCTANCE_LABELS = {0: "Fitting w/o Inductance", 1: "Fitting with Inductance", 2: "Discard Inductive Data"}
# The GUI starts without inductance, not at the induct_used=1 of RidgeOptions: MATLAB DRTtools starts there too.
# Lambda and inductance start as in DRTtools, the collocation grid does not (the default 1/(2pi f), extended 0.8 decade
# toward slow times); with the τ grid "τ = 1/f (legacy)" and the extension 0; 0 the two windows give the same DRT.
GUI_DEFAULT_INDUCT_USED = 0
# The error dialog of a run, titled as in MATLAB DRTtools; the status bar keeps the name of the run.
FAILED_RUN_TITLES = {
    "Simple DRT run": "DRT Fit Failed",
    "Bayesian DRT run": "Bayesian Sampling Failed",
    "Hilbert Transform run": "BHT Fit Failed",
    "Peak analysis": "Peak Fit Failed",
}
# The basis and derivative lists show the words of MATLAB DRTtools and send the option values.
RBF_LABELS = {
    **{rbf_type: rbf_type for rbf_type in options.RBF_TYPES},
    "Inverse Quadratic": "Inverse quadratic",
    "PWL": "Piecewise linear",
}
DERIVATIVE_LABELS = {"0th order": "0th-order", "1st order": "1st-order", "2nd order": "2nd-order"}
# Fitted Data lists the real part before the imaginary one, as MATLAB DRTtools does.
DATA_USED_ORDER = (COMBINED, RE_DATA, IM_DATA)
# "Custom range" is a choice of the GUI, not a tau_mode: its runs send only the tau_grid of the min / s, max / s and
# pts / decade fields, which replaces the default tau_mode and tau_extension.
CUSTOM_TAU_GRID = "custom"
TAU_MODE_LABELS = {"1/f": "τ = 1/f (legacy)", "1/(2pi f)": "τ = 1/(2πf)", CUSTOM_TAU_GRID: "Custom range"}
# The extension that goes with each tau_mode: 0.8 decade toward slow times for the default grid 1/(2pi f), none for
# the legacy grid 1/f. Choosing the other tau_mode replaces an extension that still holds the one of the previous.
TAU_MODE_EXTENSIONS = {
    options.DEFAULT_TAU_MODE: options.DEFAULT_TAU_EXTENSION,
    options.LEGACY_GRID["tau_mode"]: options.LEGACY_GRID["tau_extension"],
}
# The Custom range proposed without data: min / s, max / s, pts / decade.
DEFAULT_CUSTOM_TAU = ("1e-07", "1000", "10")
# DRT window markers: combo data -> label; "off" stands for window_markers=None, the default of the plot functions.
WINDOW_MARKER_LABELS = {"off": "Off", "1/f": "1/f", "1/(2pi f)": "1/(2πf)", "both": "Both"}
# The GUI marks the window the data constrain from the start, so a DRT or a peak fit continued past it shows where.
GUI_DEFAULT_WINDOW_MARKERS = "1/(2pi f)"
PEAK_METHOD_LABELS = {"separate": "Separate peaks", "combine": "Combined fit"}
PEAK_SELECTION_POLICY_LABELS = {
    "most_prominent": "Most prominent",
    "high_frequency_first": "High freq. first",
    "low_frequency_first": "Low freq. first",
}
FWHM, DIRECT = options.SHAPE_CONTROL_OPTIONS
SHAPE_VALUE_LABELS = {FWHM: "FWHM coefficient", DIRECT: "Shape factor ε"}
SHAPE_VALUE_TOOLTIPS = {
    FWHM: (
        "Grid-scaled mode: ε = c × w½ / |mean(Δ ln τ)|, where c is this coefficient and w½ is the selected "
        "kernel's FWHM at ε = 1. The same numeric text in Shape Factor mode does not define the same basis."
    ),
    DIRECT: (
        "Direct mode: this value is ε in φ(εx). It is not an FWHM coefficient; identical numeric text in the "
        "two modes does not define identical bases."
    ),
}
SHAPE_MODE_TOOLTIP = (
    "Choose whether the entered value is grid-scaled through the kernel FWHM relation or is direct epsilon. "
    "Switching with data loaded converts the value to preserve effective ε."
)
PWL_SHAPE_TOOLTIP = (
    "Piecewise linear discretization does not use an RBF epsilon, so shape-control mode and value are disabled."
)
CUSTOM_LAMBDA_TOOLTIP = "Regularization parameter λ used when Parameter Selection Method is 'custom'."
BHT_LAMBDA_TOOLTIP = "BHT/KK scoring uses no regularization parameter."
BOUNDARY_LAMBDA_TOOLTIP = (
    "The selector stopped at an end of its lambda search interval: this lambda is a boundary clip, not an "
    "interior optimum. Try another Parameter Selection Method or a custom lambda."
)
BHT_R_INF_TOOLTIP = "Series resistance of the BHT fit, not of the ridge DRT."
AUTOMATIC_LAMBDA_TOOLTIP = (
    "Disabled: the selected Parameter Selection Method chooses lambda from the data, so this value is ignored. "
    "The lambda used is shown in 'λ used' after the run. Choose 'custom' to fix lambda."
)


def configure_qt_high_dpi_attributes():
    """Set the Qt high-DPI attributes; they only apply before the QApplication exists."""
    if QtWidgets.QApplication.instance() is not None:
        return False
    # Qt 5 rounds the Windows display scale to a whole number (150 % becomes 200 %), so the
    # interface could end up smaller at a higher scale; pass the selected scale through unrounded.
    QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling)
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps)
    return True


# Windows groups taskbar buttons by this ID; without it a GUI started from python.exe shows the Python icon there.
WINDOWS_APP_USER_MODEL_ID = "Ciuccislab.pyDRTtools"


def application_icon():
    """Return the pyDRTtools icon, or a null icon when the package data is missing.

    The PNG is read as bytes, so the icon also loads from a zipped or frozen package.
    """
    try:
        data = resources.files("pyDRTtools").joinpath("assets", "pyDRTtools.png").read_bytes()
    except OSError:
        return QtGui.QIcon()
    pixmap = QtGui.QPixmap()
    pixmap.loadFromData(data)
    return QtGui.QIcon(pixmap)


def about_html():
    """Rich text of Help > About: what pyDRTtools is, its authors, licence, links and how to cite it."""
    return (
        "<p>Distribution of relaxation times (DRT) from electrochemical impedance spectroscopy: ridge and Bayesian "
        "DRT, BHT/Kramers-Kronig consistency scores and peak analysis.</p>"
        f"<p><b>Authors:</b> {', '.join(AUTHORS)}</p>"
        "<p><b>Licence:</b> MIT</p>"
        f'<p><a href="{HOMEPAGE}">{HOMEPAGE.removeprefix("https://")}</a> · '
        f'<a href="{ISSUES}">Report a problem</a></p>'
        "<p>If you use pyDRTtools, please cite the software and the papers describing the methods you used "
        f'(<a href="{CITATION}">CITATION.cff</a>).</p>'
        "<p>Show Details lists the versions to include in a bug report.</p>"
    )


# Errors caused by the input; they are logged without a traceback.
EXPECTED_ERRORS = (PyDRTtoolsError, ValueError)

# The stack of the run thread: a QThread gets the platform's default (512 KiB on macOS), which an OpenBLAS solve
# overflows with a bus error; Python's own threads get 16 MiB there.
WORKER_STACK_BYTES = 16 * 1024 * 1024


def _error_text(exc):
    """Text of an exception for a dialog; an OSError with its path as typed instead of ``[Errno 2] ... 'C:\\\\...'``."""
    if isinstance(exc, OSError) and not isinstance(exc, PyDRTtoolsError):
        return io.os_error_text(exc)
    return str(exc) or type(exc).__name__


def _files_and_folder(paths):
    """``a, b and c in <folder>`` for files in one folder, else the full paths; the status bar cuts at the end."""
    folders = {os.path.dirname(path) for path in paths}
    if len(folders) != 1:
        return ", ".join(paths)
    names = [os.path.basename(path) for path in paths]
    listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    return f"{listed} in {folders.pop()}"


def _fit_details(box, screen_width, margin=50):
    """Give the details of ``box`` the width of their longest line, at most the screen less ``margin`` each side.

    A message box is as wide as its text, so the version lines of Help > About would wrap in a narrow box that scrolls.
    """
    text = box.findChild(QtWidgets.QTextEdit)
    metrics = QtGui.QFontMetrics(text.font())
    longest = max(metrics.horizontalAdvance(line) for line in box.detailedText().splitlines())
    sides = 2 * (text.frameWidth() + math.ceil(text.document().documentMargin())) + 1  # 1: the cursor
    box_sides = sum(m.left() + m.right() for m in (box.contentsMargins(), box.layout().contentsMargins()))
    width = longest + sides + text.verticalScrollBar().sizeHint().width()
    text.setMinimumWidth(min(width, screen_width - 2 * margin - box_sides))


class _MessageBox(QMessageBox):
    """Message box whose text can break after each path separator; Ctrl+C copies the text without the breaks.

    Qt wraps the plain text of a message box only at spaces, and Windows paths have none at their separators, so
    a long path would be cut at the width of the box. macOS and Linux break a path after each ``/`` themselves; there
    :meth:`critical` and :meth:`warning` show the usual boxes.
    """

    BREAK = "​"  # zero-width space

    def __init__(self, icon, title, text, parent):
        breaks = text.replace("\\", "\\" + self.BREAK).replace("/", "/" + self.BREAK)
        super().__init__(icon, title, breaks, QMessageBox.Ok, parent)

    def keyPressEvent(self, event):
        super().keyPressEvent(event)
        if event.matches(QtGui.QKeySequence.Copy):
            clipboard = QtWidgets.QApplication.clipboard()
            clipboard.setText(clipboard.text().replace(self.BREAK, ""))

    @classmethod
    def critical(cls, parent, title, text):
        if sys.platform != "win32":
            return QMessageBox.critical(parent, title, text)
        return cls(QMessageBox.Critical, title, text, parent).exec_()

    @classmethod
    def warning(cls, parent, title, text):
        if sys.platform != "win32":
            return QMessageBox.warning(parent, title, text)
        return cls(QMessageBox.Warning, title, text, parent).exec_()


def _reports_errors(title):
    """Report an exception escaping a Qt slot in an error dialog instead of losing it on stderr."""

    def decorate(slot):
        @wraps(slot)
        def guarded(self, *args):
            try:
                return slot(self, *args)
            except Exception as exc:
                if isinstance(exc, EXPECTED_ERRORS):  # bad input, explained by the dialog
                    logger.warning("%s: %s", title, exc)
                else:
                    logger.exception("Error in GUI action %s", slot.__name__)
                self._show_error(title, _error_text(exc))
                return None

        return guarded

    return decorate


def _populate(choice, values, selected, labels=None):
    """Fill a combo box with canonical option values (as item data) and select ``selected``."""
    with QtCore.QSignalBlocker(choice):
        choice.clear()
        for value in values:
            choice.addItem(str(labels[value] if labels else value), value)
        choice.setCurrentIndex(choice.findData(selected))


def custom_tau_grid(texts):
    """Collocation grid of the Custom range fields ``(min / s, max / s, pts / decade)`` as typed.

    The grid runs log-spaced from min to max with ``round(decades * pts) + 1`` points, halves rounded up, as the
    Custom range of MATLAB DRTtools. Raises OptionError for a field that is not a positive number, for
    min >= max, for fewer than one point per decade and for a grid of fewer than two or more than
    :data:`MAX_COLLOCATION_NODES` points; the count is checked before the grid is built.
    """
    values = []
    for label, text in zip(("min / s", "max / s", "pts / decade"), texts):
        text = text.strip()
        try:
            value = float(text)
        except ValueError:
            raise OptionError(f"Custom τ range: {label} must be a number; got '{text}'.") from None
        if not np.isfinite(value) or value <= 0:
            raise OptionError(f"Custom τ range: {label} must be positive and finite; got '{text}'.")
        values.append(value)
    tau_min, tau_max, density = values
    if tau_min >= tau_max:
        raise OptionError(f"Custom τ range: max / s must exceed min / s; got min {tau_min:g} s, max {tau_max:g} s.")
    if density < 1:
        raise OptionError(f"Custom τ range: pts / decade must be at least 1; got {density:g}.")
    low, high = math.log10(tau_min), math.log10(tau_max)
    rounded = (high - low) * density + 0.5  # may be inf: the count is checked before floor and logspace
    if rounded >= MAX_COLLOCATION_NODES:
        nodes = f"{math.floor(rounded) + 1:d}" if rounded < 1e15 else f"{rounded:.3g}"
        raise OptionError(
            f"Custom τ range would have {nodes} nodes; at most {MAX_COLLOCATION_NODES} are allowed. "
            "Narrow the range or lower pts / decade."
        )
    count = math.floor(rounded) + 1
    if count < 2:
        raise OptionError(
            f"Custom τ range: {tau_min:g} s to {tau_max:g} s at {density:g} pts / decade gives a grid of one point; "
            "widen the range or raise pts / decade."
        )
    return np.logspace(low, high, count)


def suggested_custom_tau(freq=None):
    """Custom range proposed for the frequencies ``freq`` (Hz), as the texts of the min / s, max / s and
    pts / decade fields: the window ``[1/max(f), 1/min(f)]`` rounded outward to whole decades, at the points per
    decade of the data (at least 1, and at most as many as keep the range within :data:`MAX_COLLOCATION_NODES`
    nodes, which closely spaced frequencies would exceed); without data :data:`DEFAULT_CUSTOM_TAU`."""
    if freq is None:
        return DEFAULT_CUSTOM_TAU
    f_max, f_min = float(np.max(freq)), float(np.min(freq))
    fast = 10.0 ** math.floor(math.log10(1.0 / f_max) + 1e-9)
    slow = 10.0 ** math.ceil(math.log10(1.0 / f_min) - 1e-9)
    density = max(1, math.floor((np.size(freq) - 1) / math.log10(f_max / f_min) + 0.5)) if f_max > f_min else 1
    # round(decades * density) + 1 nodes (custom_tau_grid); the range spans at least one whole decade.
    density = min(density, (MAX_COLLOCATION_NODES - 1) // max(1, round(math.log10(slow / fast))))
    return tuple(f"{value:.4g}" for value in (fast, slow, density))


def _summary(result):
    """One status-bar line describing a result: lambda, the series terms and the relative residual of the fit."""
    if result.method == METHOD_BHT_CONSISTENCY:  # a BHT result without a message: its scores are complete
        return f"BHT/KK consistency scores completed. {_series_sentence(result)}"
    return f"{result.ridge.lambda_selection.describe()} {_series_sentence(result)}"


def _series_sentence(result):
    """How the fit of ``result`` treats L, the fitted L and R_inf and, for a ridge fit, its relative residual."""
    terms, unit = io.series_terms(result), _unit_text(result)
    inductance = f"{terms['inductance']:.7g} {unit.replace('Ohm', 'H')}"
    discarded = f"{terms['discarded_inductive_points']} inductive points discarded"
    if result.method == METHOD_BHT_CONSISTENCY:  # L_0 is fitted whatever the Inductance choice is
        dropped = f"; {discarded}" if result.options.induct_used == 2 else ""
        r_inf = f"{terms['resistance']:.7g} {unit}"
        return f"Series terms of the BHT fit: L_0 = {inductance} (always fitted{dropped}), R_inf = {r_inf}."
    options = result.ridge.options
    label = INDUCTANCE_LABELS[options.induct_used]
    if terms["inductance_mode"] == "fitted":
        # The real part does not determine L, nor the imaginary part R_inf.
        fitted = "n/a (Re Data)" if options.data_used == RE_DATA else inductance
        series = f"L = {fitted} ({label})"
    elif terms["inductance_mode"] == "discarded":
        series = f"L not fitted, {discarded} ({label})"
    else:
        series = f"L not fitted ({label})"
    r_inf = "n/a (Im Data)" if options.data_used == IM_DATA else f"{terms['resistance']:.7g} {unit}"
    return f"Series terms: {series}, R_inf = {r_inf}. Relative residual {100 * terms['relative_residual']:.3g} %."


def _sampling_note(result):
    """The sampler, chains and R-hat of a Bayesian result for the status bar, as " (exact HMC, 4 chains, R-hat
    1.007)"; empty for other results."""
    if getattr(result, "method", None) != METHOD_BAYESIAN:
        return ""
    d = result.diagnostics
    sampler = "rejection sampling" if d.get("sampler") == "rejection" else "exact HMC"
    chains = f"{d['n_chains']} chain{'s' if d['n_chains'] != 1 else ''}"
    return f" ({sampler}, {chains}, R-hat {_show_diagnostic(d['rhat_max'], RHAT_MAX, 3)})"


def _window_fractions_line(simple):
    """The polarization resistance shares outside the windows 1/(2πf) and 1/f, in the run details."""
    parts = [
        f"outside {window}: fast {100 * fast:.1f} %, slow {100 * slow:.1f} %"
        for window, (fast, slow) in (("1/(2πf)", simple.extrapolated_fraction), ("1/f", simple.extension_fraction))
    ]
    return f"Polarization resistance {'; '.join(parts)}."


def _bht_grid_line(bht_options):
    """The collocation grid of a Hilbert Transform run in the run details."""
    if bht_options.tau_grid is not None:
        tau = bht_options.tau_grid
        return f"τ grid: Custom range, {len(tau)} nodes from {min(tau):.3g} s to {max(tau):.3g} s."
    fast, slow = bht_options.tau_extension
    line = f"τ grid: {TAU_MODE_LABELS[bht_options.tau_mode]}, extension {fast:g}; {slow:g} decades (fast; slow)"
    if (bht_options.tau_mode, bht_options.tau_extension) == (BHTOptions.tau_mode, BHTOptions.tau_extension):
        line += ", the default grid of the Hilbert transform"
    return line + "."


def _grid_lines(simple):
    """The grid state of the ridge result ``simple`` in the run details, one line each: the end levels when an end
    is flagged and the grid comparison when it noted or warned."""
    unit = _unit_text(simple)
    lines = []
    if simple.edge_peak:
        fast, slow = simple.edge_level
        lines.append(
            f"Grid ends: the DRT at the fastest collocation time is {100 * fast:.1f} % of its largest coefficient, "
            f"at the slowest {100 * slow:.1f} %."
        )
    comparison = simple.grid_sensitivity
    if comparison is not None and comparison.level is not None:
        line = (
            f"Grid comparison ({comparison.level}): {100 * comparison.moved_fraction[0]:.1f} % of the polarization "
            f"resistance ({comparison.moved_resistance[0]:.3g} {unit}) moves faster than {comparison.grid_ends[0]:.3g} s"
        )
        if comparison.refit_peak_tau is not None:
            line += (
                f"; the fastest peak moves from {comparison.fast_peak_tau:.3g} s to {comparison.refit_peak_tau:.3g} s "
                f"({comparison.peak_shift_decades:.2f} decades)"
            )
        lines.append(line + ".")
    return lines


def _selection_lines(result):
    """The lambda selection of a ridge-based result in the run details, below its summary: the rule that
    selected lambda (already the start of the summary line, except for a Bayesian run) and the peaks at lambda/10,
    lambda and 10 lambda."""
    simple = result.ridge
    lines = [simple.lambda_selection.describe()] if result.method == METHOD_BAYESIAN else []
    return lines + [grid_diagnostics.lambda_sensitivity_summary(simple.lambda_sensitivity)]


def _peak_sentence(result):
    """The status-bar sentence of a peak analysis: how many Gaussians were fitted and their centres."""
    taus = result.peak_table()["tau_peak_s"]
    return f"{taus.size} Gaussian peak(s) fitted to the DRT, at tau = {', '.join(f'{tau:.3g}' for tau in taus)} s."


def _unit_text(result_or_data):
    """The impedance unit of a result or spectrum in the words of the window: "Ohm", or "Ohm cm²"."""
    return getattr(result_or_data, "impedance_unit", "Ω").replace("Ω", "Ohm")


# How the details name the seed_origin of a peak.
_SEED_ORIGIN_TEXT = {SEED_ON_DRT_MAXIMUM: "seeded on a maximum of the DRT", SEED_ON_RESIDUAL: "seeded on the residual"}


def _peak_lines(result):
    """The fitted peaks of a peak analysis, one line each with the origin of its seed, and the relative L2 error of
    the fit against the ridge DRT, in the run details."""
    table = result.peak_table()
    rows = zip(table["peak_number"], table["tau_peak_s"], table["peak_height_ohm"], table["sigma_ln_tau"])
    unit = _unit_text(result)
    lines = [
        f"Peak {number}: tau = {tau:.3g} s, height = {height:.4g} {unit}, width = {sigma / math.log(10):.3g} decades "
        f"(sigma = {sigma:.3g} in ln tau), area = {area:.4g} {unit}, {_SEED_ORIGIN_TEXT[origin]}."
        for (number, tau, height, sigma), area, origin in zip(
            rows, table["peak_area_ohm"], table["seed_origin"], strict=True
        )
    ]
    return [*lines, f"Relative L2 error of the peak fit against the ridge DRT: {result.relative_l2_error:.3g}."]


class Worker(QtCore.QThread):
    """Thread that calls ``function(*args, progress_callback=..., **kwargs)``.

    The thread object lives in the window's thread, and the window deletes it. A
    separate worker object moved to the run thread would be destroyed there, where
    Qt asks for the interpreter lock while it holds a connection lock: a window
    that held the first and waited for the second at that moment would freeze.

    Progress events are forwarded through ``progressed``; once ``cancel_requested``
    is set the progress callback returns ``False``, so the run raises
    :class:`~pyDRTtools.exceptions.CancelledByCallback` at its next progress
    boundary. The warnings that pyDRTtools raises in the run are recorded and
    sent with the result, because a window started without a terminal would
    never show them; the recording leaves other threads and the filters alone.
    """

    succeeded = QtCore.pyqtSignal(object, object)
    failed = QtCore.pyqtSignal(object)
    progressed = QtCore.pyqtSignal(object)

    def __init__(self, parent, function, *args, **kwargs):
        super().__init__(parent)
        self.setStackSize(WORKER_STACK_BYTES)
        self.function, self.args, self.kwargs = function, args, kwargs
        self.cancel_requested = threading.Event()

    def _progress(self, event):
        if self.cancel_requested.is_set():
            return False
        self.progressed.emit(event)
        return None

    def run(self):
        """Call the function and emit ``succeeded(result, warning texts)`` or ``failed(exception)``."""
        try:
            with record_warnings() as recorded:
                result = self.function(*self.args, progress_callback=self._progress, **self.kwargs)
        except Exception as exc:
            self.failed.emit(exc)
        else:
            self.succeeded.emit(result, tuple(recorded))


class Figure_Canvas(FigureCanvasQTAgg):
    """Embedded Matplotlib figure drawing one :data:`VIEWS` entry of an EIS_object or a run result.

    The window's plot style holds only while the canvas builds, draws and saves its figure: the rcParams of
    the process, which a script or a host program may have set for its own figures, stay as they are.
    """

    def __init__(self):
        self._style = plotting.plot_style(12, gui=True)
        with matplotlib.rc_context(self._style):
            super().__init__(Figure(figsize=(7.5, 6.5), dpi=100, layout="constrained"))

    def draw(self):
        with matplotlib.rc_context(self._style):
            super().draw()

    def print_figure(self, *args, **kwargs):
        # Figure.savefig, of the export and of the toolbar, saves through here.
        with matplotlib.rc_context(self._style):
            super().print_figure(*args, **kwargs)

    def resizeEvent(self, event):
        # On macOS a resize event with the size from before the window was shown arrives after the real one:
        # size the figure to the widget as it is.
        if event.size() != self.size():
            event = QtGui.QResizeEvent(self.size(), event.oldSize())
        super().resizeEvent(event)

    def show_view(self, view, entry, **options):
        """Redraw the figure with ``view`` of ``entry``, or an import hint when there is no data.

        ``options`` go to the plotting function of the view, e.g. ``window_markers`` to the DRT view.
        """
        with matplotlib.rc_context(self._style):
            self.figure.clear()
            self.axes = self.figure.add_subplot(111)
            if entry is None:
                self.axes.text(0.5, 0.5, "Import EIS data to begin", ha="center", color="#9aa1a9", fontsize=14)
                self.axes.axis("off")
            else:
                VIEWS[view][1](self.axes, entry, **options)
        self.draw_idle()


class GUI(QtWidgets.QMainWindow):
    """pyDRTtools main window. Every run works on a copy of the loaded spectrum in a worker thread."""

    closed = QtCore.pyqtSignal()  # the window closed; not sent for a close that was declined or waits for a run

    def __init__(self):
        super().__init__()
        self.ui = layout.Ui_MainWindow()
        # The window's own font: the application may belong to a host program (launch_gui styles one it created).
        configure_gui_typography(self)
        self.ui.setupUi(self)
        polish_widget_typography(self)
        self.setStyleSheet(GUI_STYLESHEET)
        self.setWindowIcon(application_icon())

        self.data = None  # spectrum shown
        self.result = None  # latest run result on self.data
        self._raw = None  # imported spectrum before the inductance choice
        self._induct_used = None  # inductance option the shown spectrum was built with
        # Imaginary convention applied to the imported file and where it came from, recorded in the exports.
        self._imaginary = self._imaginary_source = None
        # File of the shown spectrum and the Imaginary Column entry it was imported with, for imaginary_callback.
        self._path = self._imaginary_choice = None
        self._worker = self._job = self._on_result = None
        self._busy_states = []
        self._close_pending = False
        self._suggestion = None
        self._envelope_noise = (None, None)  # sigma_n and data_used of the envelope scan
        self._applied_envelope = False  # the custom lambda shown was applied from an envelope suggestion
        self._custom_tau = None  # last valid Custom range of this spectrum (field texts); None until it is chosen
        self._tau_mode = None  # the last τ grid of a tau_mode chosen (not Custom range): it owns the extension entered
        self._tau_mode_chosen = False  # the τ grid choice was changed since start-up (see _bht_grid_options)
        self._details = None

        self._progress_bar = QtWidgets.QProgressBar(maximumWidth=160, visible=False)
        self.statusBar().addPermanentWidget(self._progress_bar)
        tip = "Open the summary and warnings of the last run."
        self._details_button = QtWidgets.QToolButton(text="&Details…", toolTip=tip, visible=False)
        self._details_button.clicked.connect(lambda: self.show_details())
        self.statusBar().addPermanentWidget(self._details_button)
        self.menuBar().addMenu("&Help").addAction("About pyDRTtools", self._show_about)

        self._canvas = Figure_Canvas()
        self._scene = QtWidgets.QGraphicsScene(self)
        self._scene.addWidget(self._canvas)
        self.ui.plot_panel.setScene(self._scene)
        self.ui.plot_panel.viewport().installEventFilter(self)
        toolbar = NavigationToolbar2QT(self._canvas, self.ui.toolbar_container)
        toolbar.setIconSize(QtCore.QSize(18, 18))
        self.ui.toolbar_container.layout().addWidget(toolbar)
        # Tool buttons and the toolbar's coordinate label take the application's font, which may be a host program's.
        for widget in (self._details_button, *toolbar.findChildren(QtWidgets.QWidget)):
            widget.setFont(self.font())
        # The toolbar keeps the palette of the desktop, for which Matplotlib chose the colour of its icons.
        apply_light_palette(self, keep=toolbar)

        self._initialize_controls()
        ui = self.ui
        ui.import_button.clicked.connect(lambda: self.import_file())
        ui.imaginary_choice.currentIndexChanged.connect(lambda: self.imaginary_callback())
        ui.induct_choice.currentIndexChanged.connect(lambda: self.inductance_callback())
        ui.discre_choice.currentIndexChanged.connect(lambda: self._refresh_shape_controls())
        ui.lambda_choice.currentTextChanged.connect(lambda: self._on_lambda_choice_changed())
        ui.reg_param_entry.textEdited.connect(lambda: self._forget_applied_envelope())
        ui.shape_control_choice.currentTextChanged.connect(lambda mode: self._on_shape_mode_changed(mode))
        ui.shape_value_entry.textChanged.connect(lambda text: self._on_shape_value_changed(text))
        ui.tau_mode_choice.currentIndexChanged.connect(lambda: self._on_tau_mode_changed())
        ui.tau_extension_entry.textChanged.connect(lambda: self._refresh_shape_controls())
        for entry in self._custom_tau_entries():
            entry.textChanged.connect(lambda: self._refresh_shape_controls())
            entry.editingFinished.connect(lambda: self._commit_custom_tau())
        ui.sigma_n_externally_justified.toggled.connect(ui.sigma_n_entry.setEnabled)
        for view, (button, _plot) in VIEWS.items():
            getattr(ui, button).clicked.connect(lambda _checked=False, view=view: self.plotting_callback(view))
        ui.window_markers_choice.currentIndexChanged.connect(lambda: self._redraw_drt())
        ui.envelope_suggest_button.clicked.connect(lambda: self.envelope_suggest_callback())
        ui.cancel_button.clicked.connect(lambda: self.cancel_run())
        ui.simple_run_button.clicked.connect(lambda: self.simple_run_callback())
        ui.extend_grid_button.clicked.connect(lambda: self.extend_grid_callback())
        ui.bayesian_button.clicked.connect(lambda: self.bayesian_run_callback())
        ui.HT_button.clicked.connect(lambda: self.BHT_run_callback())
        ui.peak_decon_button.clicked.connect(lambda: self.peak_analysis_run_callback())
        ui.export_DRT_button.clicked.connect(lambda: self.export_DRT())
        ui.export_EIS_button.clicked.connect(lambda: self.export_EIS())
        ui.export_fig_button.clicked.connect(lambda: self.export_fig())
        self._show_custom_tau()
        self._refresh_tau_grid_controls()
        self._refresh_shape_controls()
        self._refresh_lambda_input()
        self._update_action_availability()
        self.plotting_callback("EIS_data")

    # ----------------------------------------------------------------- controls

    def _initialize_controls(self):
        ridge, bayesian, peak, ui = RidgeOptions(), BayesianOptions(), PeakOptions(), self.ui
        _populate(ui.imaginary_choice, (None, *IMAGINARY_CONVENTIONS), None, IMAGINARY_LABELS)
        _populate(ui.discre_choice, options.RBF_TYPES, ridge.rbf_type, RBF_LABELS)
        _populate(ui.data_used_choice, DATA_USED_ORDER, ridge.data_used)
        _populate(ui.der_choice, options.DERIVATIVE_OPTIONS, ridge.der_used, DERIVATIVE_LABELS)
        _populate(ui.lambda_choice, options.CV_TYPE_OPTIONS, GUI_DEFAULT_CV_TYPE)
        _populate(ui.induct_choice, options.INDUCT_USED_OPTIONS, GUI_DEFAULT_INDUCT_USED, INDUCTANCE_LABELS)
        _populate(ui.shape_control_choice, options.SHAPE_CONTROL_OPTIONS, ridge.shape_control)
        grids = (*options.TAU_MODE_OPTIONS, CUSTOM_TAU_GRID)
        _populate(ui.tau_mode_choice, grids, ridge.tau_mode, TAU_MODE_LABELS)
        self._tau_mode = ridge.tau_mode
        _populate(ui.peak_method_choice, options.PEAK_METHOD_OPTIONS, peak.peak_method, PEAK_METHOD_LABELS)
        _populate(
            ui.peak_selection_policy_choice,
            options.PEAK_SELECTION_POLICY_OPTIONS,
            peak.selection_policy,
            PEAK_SELECTION_POLICY_LABELS,
        )
        _populate(ui.credible_level_choice, tuple(CREDIBLE_LEVEL_LABELS), GUI_CREDIBLE_LEVEL, CREDIBLE_LEVEL_LABELS)
        _populate(
            ui.window_markers_choice, tuple(WINDOW_MARKER_LABELS), GUI_DEFAULT_WINDOW_MARKERS, WINDOW_MARKER_LABELS
        )
        ui.reg_param_entry.setText(str(ridge.reg_param))
        self._show_tau_extension(ridge.tau_extension)
        self._shape_mode, self._shape_values = ridge.shape_control, {FWHM: str(ridge.coeff), DIRECT: "1.0"}
        ui.shape_value_entry.setText(self._shape_values[self._shape_mode])
        ui.sample_no_entry.setText(str(bayesian.NMC_sample))
        ui.burn_in_entry.clear()  # blank: BayesianOptions discards half of the samples per chain
        ui.bayesian_chains_entry.setText(str(bayesian.n_chains))
        ui.peak_num_entry.setText(str(peak.N_peaks))
        ui.sigma_n_entry.setEnabled(False)

    def _refresh_lambda_input(self):
        """Enable the lambda entry only for 'custom', the one selector that uses it."""
        custom = self.ui.lambda_choice.currentText() == "custom"
        for widget in (self.ui.reg_param_entry, self.ui.reg_param_label):
            widget.setEnabled(custom)
            widget.setToolTip(CUSTOM_LAMBDA_TOOLTIP if custom else AUTOMATIC_LAMBDA_TOOLTIP)

    def _on_lambda_choice_changed(self):
        self._forget_applied_envelope()
        self._refresh_lambda_input()

    def _forget_applied_envelope(self):
        """A selector or a lambda that the user enters is theirs, whatever an envelope suggestion applied before."""
        self._applied_envelope = False

    def _effective_epsilon(self, mode=None, text=None):
        """Effective ε of the entered shape value, or None when it cannot be computed."""
        mode = mode or self.ui.shape_control_choice.currentText()
        rbf_type = self.ui.discre_choice.currentData()
        try:
            value = float(self.ui.shape_value_entry.text() if text is None else text)
        except ValueError:
            return None
        if rbf_type == "PWL" or not np.isfinite(value) or value <= 0 or (mode == FWHM and self.data is None):
            return None
        try:
            return float(rbf_kernels.compute_epsilon(self._collocation_tau(), value, rbf_type, mode))
        except ValueError:
            return None

    def _collocation_tau(self):
        """Collocation grid of the next ridge run: the selected ``1/f`` or ``1/(2pi f)`` nodes with the entered
        extension (none while it is invalid), or the Custom range (the last valid one while the fields are not).
        A grid that the run would refuse raises its EISInputError (:func:`require_collocation_size`) unbuilt."""
        if self.data is None:
            return np.empty(0)
        if self._custom_tau_selected():
            try:
                return custom_tau_grid(self._custom_tau_texts())
            except OptionError:
                return custom_tau_grid(self._custom_tau or self._suggested_custom_tau())
        try:
            extension = self._read_tau_extension()
        except OptionError:
            extension = (0.0, 0.0)
        tau_mode = self.ui.tau_mode_choice.currentData() or RidgeOptions.tau_mode
        require_collocation_size(self.data.freq, extension, tau_mode)
        return collocation_tau(self.data.freq, extension, tau_mode)

    def _grid_refusal(self):
        """The message with which a run would refuse the collocation grid of the next ridge run, else ``""``."""
        try:
            self._collocation_tau()
        except EISInputError as exc:
            return str(exc)
        return ""

    def _refresh_shape_controls(self):
        """Mirror the RBF type in the shape widgets, the allowed derivatives and the effective-ε display."""
        ui = self.ui
        is_pwl = ui.discre_choice.currentData() == "PWL"
        mode = ui.shape_control_choice.currentText()
        tooltip = PWL_SHAPE_TOOLTIP if is_pwl else SHAPE_VALUE_TOOLTIPS[mode]
        ui.shape_value_label.setText(SHAPE_VALUE_LABELS[mode])
        for widget in (ui.shape_value_label, ui.shape_value_entry):
            widget.setToolTip(tooltip)
            widget.setEnabled(not is_pwl)
        for widget in (ui.shape_control_label, ui.shape_control_choice):
            widget.setToolTip(PWL_SHAPE_TOOLTIP if is_pwl else SHAPE_MODE_TOOLTIP)
        ui.shape_control_choice.setEnabled(not is_pwl)
        epsilon = self._effective_epsilon()
        # A grid too large to fit shows the message of the run that would refuse it, in the field and its tooltip.
        refusal = "" if is_pwl or epsilon is not None else self._grid_refusal()
        if is_pwl:
            text = "Not used (piecewise linear)"
        elif epsilon is not None:
            text = f"{epsilon:.15g}"
        elif refusal:
            text = refusal
        elif mode == FWHM and self.data is None:
            text = "Import data first"
        else:
            text = "Enter a value > 0"
        ui.effective_epsilon_entry.setText(text)
        ui.effective_epsilon_entry.setToolTip(refusal or layout.EPSILON_TOOLTIP)
        ui.effective_epsilon_entry.setCursorPosition(0)
        # Second-derivative penalties are undefined for some kernels.
        problem = rbf_kernels.penalty_problem(ui.discre_choice.currentData(), "2nd order")
        second = ui.der_choice.findData("2nd order")
        ui.der_choice.model().item(second).setEnabled(not problem)
        if problem and ui.der_choice.currentIndex() == second:
            ui.der_choice.setCurrentIndex(ui.der_choice.findData("1st order"))
        ui.der_choice.setToolTip(problem)

    def _on_shape_value_changed(self, text):
        self._shape_values[self._shape_mode] = text
        self._refresh_shape_controls()

    def _converted_shape_value(self, text, mode, target):
        """Value in mode ``target`` of the shape value ``text`` of mode ``mode``, or None when there is none."""
        epsilon = self._effective_epsilon(mode, text)
        if epsilon is None or self.data is None:
            return None
        try:
            return float(
                rbf_kernels.shape_control_value_from_epsilon(
                    self._collocation_tau(), epsilon, self.ui.discre_choice.currentData(), target
                )
            )
        except ValueError:
            return None

    def _on_shape_mode_changed(self, mode):
        """Switch modes; with data loaded, convert the value so that the effective ε is unchanged.

        The text last shown in ``mode`` comes back as it was typed when it still converts to the value shown in
        the mode left; otherwise the converted value is written with repr, which reproduces the double.
        """
        previous = self._shape_mode
        shown = self._shape_values[previous]
        value = self._converted_shape_value(shown, previous, mode)
        if value is not None and self._converted_shape_value(self._shape_values[mode], mode, previous) != float(shown):
            self._shape_values[mode] = repr(value)
        self._shape_mode = mode
        self.ui.shape_value_entry.setText(self._shape_values[mode])
        self._refresh_shape_controls()

    def _custom_tau_entries(self):
        return self.ui.tau_min_entry, self.ui.tau_max_entry, self.ui.tau_density_entry

    def _custom_tau_texts(self):
        return tuple(entry.text() for entry in self._custom_tau_entries())

    def _custom_tau_selected(self):
        return self.ui.tau_mode_choice.currentData() == CUSTOM_TAU_GRID

    def _suggested_custom_tau(self):
        return suggested_custom_tau(None if self.data is None else self.data.freq)

    def _show_custom_tau(self):
        """Show the last valid Custom range of the spectrum, or the suggestion for it while there is none."""
        for entry, text in zip(self._custom_tau_entries(), self._custom_tau or self._suggested_custom_tau()):
            with QtCore.QSignalBlocker(entry):
                entry.setText(text)

    def _refresh_tau_grid_controls(self):
        """Enable the Custom range fields only for Custom range, and the extension field only without it.

        Custom range takes the suggestion for the spectrum when it is chosen first; a range typed later stays
        until another spectrum is imported.
        """
        ui, custom = self.ui, self._custom_tau_selected()
        if custom and self._custom_tau is None:
            self._custom_tau = self._suggested_custom_tau()
            self._show_custom_tau()
        for name in ("tau_min", "tau_max", "tau_density"):
            getattr(ui, f"{name}_label").setEnabled(custom)
            getattr(ui, f"{name}_entry").setEnabled(custom)
        ui.tau_extension_label.setEnabled(not custom)
        ui.tau_extension_entry.setEnabled(not custom)

    def _on_tau_mode_changed(self):
        # Custom range disables the extension and leaves it as it is: the grid it came from still owns it.
        previous, chosen = self._tau_mode, self.ui.tau_mode_choice.currentData()
        if chosen in TAU_MODE_EXTENSIONS:
            self._tau_mode = chosen
        self._tau_mode_chosen = True
        try:
            entered = tuple(self._read_tau_extension())
        except OptionError:
            entered = None
        # The extension of the default grid does not follow to 1/f, nor none to 1/(2pi f): each grid keeps its own.
        if previous in TAU_MODE_EXTENSIONS and entered == TAU_MODE_EXTENSIONS[previous]:
            self._show_tau_extension(TAU_MODE_EXTENSIONS.get(self._tau_mode, entered))
        self._refresh_tau_grid_controls()
        self._refresh_shape_controls()

    def _show_tau_extension(self, extension):
        self.ui.tau_extension_entry.setText("; ".join(f"{decades:g}" for decades in extension))

    def _reset_custom_tau(self):
        """Propose the Custom range of a newly imported spectrum: a range typed for the previous one is dropped."""
        self._custom_tau = None
        self._show_custom_tau()
        self._refresh_tau_grid_controls()
        self._refresh_shape_controls()

    def _read_custom_tau_grid(self):
        """Grid of the Custom range fields, which become the range kept for the spectrum; invalid fields are
        restored to the last valid range and raise OptionError."""
        try:
            grid = custom_tau_grid(self._custom_tau_texts())
        except OptionError:
            self._show_custom_tau()
            self._refresh_shape_controls()
            raise
        self._custom_tau = tuple(text.strip() for text in self._custom_tau_texts())
        return grid

    @_reports_errors("Invalid Relaxation-Time Grid")
    def _commit_custom_tau(self):
        """Keep a Custom range when its field is left; an invalid one is reported and the previous one restored."""
        if self._custom_tau_selected() and self._worker is None:
            self._read_custom_tau_grid()

    def _update_action_availability(self):
        if self._worker is not None:  # a run is busy: _set_busy restores the states when its worker has retired
            return
        for name in DATA_DEPENDENT_WIDGETS:
            getattr(self.ui, name).setEnabled(self.data is not None)

    # ------------------------------------------------------------ reading input

    @staticmethod
    def _read_float(widget, label):
        text = widget.text().strip()
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{label} must be a number; got '{text}'.") from None
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{label} must be positive and finite; got '{text}'.")
        return value

    @staticmethod
    def _read_int(widget, label, minimum, rule=""):
        text = widget.text().strip()
        try:
            value = Decimal(text)
        except InvalidOperation:
            pass
        else:
            # Seeds can exceed float's exact integer range; retain every entered digit. math.isfinite caps the
            # magnitude at float's range, so an entry such as 1e999999999 cannot build an enormous int.
            if value.is_finite() and math.isfinite(value) and value == value.to_integral_value() and value >= minimum:
                return int(value)
        raise ValueError(f"{label} must be an integer of at least {minimum}{rule}; got '{text}'.")

    @staticmethod
    def _read_numbers(text, label, takes):
        """The numbers of a pair field, separated by a semicolon, or None when a part is not a number.

        A comma is refused rather than read as a separator: in a number field it is most often a decimal comma,
        and '1,5e-3' would become the pair (1, 0.005).
        """
        if "," in text:
            raise OptionError(f"{label} takes {takes}, written with a decimal point; got '{text}'.")
        try:
            return tuple(float(part) for part in text.split(";"))
        except ValueError:
            return None

    def _read_sigma_n(self):
        """Known noise level (scalar or Re/Im pair) when marked as externally justified, else None."""
        if not self.ui.sigma_n_externally_justified.isChecked():
            return None
        values = self._read_numbers(
            self.ui.sigma_n_entry.text().strip(), "Known sigma_n", "one number, or two separated by a semicolon"
        )
        if values is None or len(values) not in (1, 2) or not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError(
                "Known sigma_n must be one positive number or a sigma_re; sigma_im pair; "
                "clear 'Externally justified' to estimate the noise from the residuals."
            )
        return values[0] if len(values) == 1 else values

    def _read_tau_extension(self):
        """``(fast, slow)`` decades of collocation-grid extension; an empty entry is no extension."""
        text = self.ui.tau_extension_entry.text().strip()
        if not text:
            return (0.0, 0.0)
        values = self._read_numbers(text, "τ grid extension", "two numbers separated by a semicolon")
        if (
            values is None
            or len(values) != 2
            or not all(np.isfinite(v) and 0 <= v <= MAX_TAU_EXTENSION_DECADES for v in values)
        ):
            raise OptionError(
                f"τ grid extension must be two numbers of decades from 0 to {MAX_TAU_EXTENSION_DECADES:g}, fast; slow; "
                f"got '{text}'."
            )
        return values

    def _credible_level(self):
        return self.ui.credible_level_choice.currentData()

    def _basis_options(self):
        """Basis and penalty options of every run; PWL disables the shape value and ignores it, so it is not read."""
        ui = self.ui
        basis = {
            "rbf_type": ui.discre_choice.currentData(),
            "der_used": ui.der_choice.currentData(),
            "shape_control": ui.shape_control_choice.currentText(),
        }
        if basis["rbf_type"] != "PWL":
            basis["coeff"] = self._read_float(ui.shape_value_entry, ui.shape_value_label.text())
        return basis

    def _grid_options(self, defaults=RidgeOptions):
        """Collocation-grid options of a run whose options class is ``defaults``; what equals its default is not
        sent, as the options default to it.

        Custom range sends only its ``tau_grid``, which replaces the default ``tau_mode`` and ``tau_extension``.
        """
        if self._custom_tau_selected():
            return {"tau_grid": tuple(self._read_custom_tau_grid().tolist())}
        grid = {}
        tau_mode, tau_extension = self.ui.tau_mode_choice.currentData(), tuple(self._read_tau_extension())
        if tau_mode != defaults.tau_mode:
            grid["tau_mode"] = tau_mode
        if tau_extension != defaults.tau_extension:
            grid["tau_extension"] = tau_extension
        return grid

    def _bht_grid_options(self):
        """Collocation-grid options of a Hilbert Transform run: none, which is the BHT default grid ``1/f``, while
        the τ grid controls are in their start-up state; else the grid they show, as for the other runs.

        The start-up state: the τ grid has not been changed since the window opened, and the extension reads the
        start-up one (the default of the ridge runs, which an import also restores).
        """
        if not self._tau_mode_chosen and tuple(self._read_tau_extension()) == RidgeOptions.tau_extension:
            return {}
        return self._grid_options(BHTOptions)

    def _ridge_options(self):
        ui = self.ui
        run_options = {
            **self._basis_options(),
            "data_used": ui.data_used_choice.currentData(),
            "induct_used": ui.induct_choice.currentData(),
            "cv_type": ui.lambda_choice.currentText(),
        }
        if run_options["cv_type"] == "custom":  # the other selectors disable the entry and ignore it
            run_options["reg_param"] = self._read_float(ui.reg_param_entry, "Regularization (λ)")
        sigma_n = self._read_sigma_n()
        if sigma_n is not None:
            run_options["sigma_n"] = sigma_n
        return {**run_options, **self._grid_options()}

    # ------------------------------------------------------------- data and runs

    @_reports_errors("Import Error")
    def import_file(self):
        """Ask for a CSV, TXT or ZPlot .z spectrum, load it and show its Nyquist plot."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Please choose a file", "", "EIS data (*.csv *.txt *.z);;All Files (*)"
        )
        if not path:
            return
        self._load_file(QtCore.QDir.toNativeSeparators(path))  # Qt returns forward slashes on Windows too

    @_reports_errors("Import Error")
    def imaginary_callback(self):
        """Import the loaded file again with the selected Imaginary Column; if that fails, show again the choice
        the shown spectrum was imported with. Without a file the choice is read by the next import."""
        if self._path is None:
            return
        try:
            self._load_file(self._path)
        except Exception:
            choice = self.ui.imaginary_choice
            with QtCore.QSignalBlocker(choice):
                choice.setCurrentIndex(choice.findData(self._imaginary_choice))
            raise

    def _load_file(self, path):
        """Load the spectrum at ``path`` with the selected Imaginary Column and show its Nyquist plot; raise
        without changing the shown spectrum or result if it cannot be imported."""
        imaginary = self.ui.imaginary_choice.currentData()
        with record_warnings() as recorded:
            try:
                raw = EIS_object.from_file(path, imaginary=imaginary)
            except EISInputError as exc:
                if "negative_header" not in exc.details:
                    raise
                raise EISInputError(  # the same contradiction, in the words of the window
                    f"The header of '{path}' names the imaginary column {exc.details['negative_header']!r}: it stores "
                    f"-Z'', but Imaginary Column is set to {IMAGINARY_LABELS[imaginary]}. Choose "
                    f"{IMAGINARY_LABELS[None]} or {IMAGINARY_LABELS['-Zpp']} and import the file again."
                ) from None
        replacing = self._raw is not None
        self._use_spectrum(raw)
        self._reset_custom_tau()  # also on the first import: the range proposed without data fits no spectrum
        if replacing:  # entries made before the first import are for the spectrum it loads
            self._reset_spectrum_state()
        self._imaginary, self._imaginary_source = raw.imaginary, raw.imaginary_source
        self._path, self._imaginary_choice = path, imaginary
        status = f"Imported file: {_files_and_folder([path])}"
        if raw.imaginary_source == "header":
            status += f"; Imaginary Column from the header: {IMAGINARY_LABELS[raw.imaginary]}"
        converted = raw.impedance_unit_source not in ("", raw.impedance_unit)
        if converted:
            status += f"; impedance converted from {raw.impedance_unit_source} to {raw.impedance_unit}"
        self.statusBar().showMessage(status, 5000 if raw.imaginary_source == "header" or converted else 3000)
        sign = imaginary_sign_warning(raw.Z_double_prime)
        # The spectrum's own sign warning is replaced by one that names the GUI control.
        messages = [text for text in recorded if not (sign and text.startswith(sign))]
        if sign:
            messages.append(f"{sign} Check the 'Imaginary Column' and import the file again.")
        if messages:
            self._show_warning("Import warning", "\n".join(messages))

    def _reset_spectrum_state(self):
        """Drop the grid, noise and envelope lambda entered for the spectrum that an import has just replaced."""
        ui = self.ui
        self._show_tau_extension(TAU_MODE_EXTENSIONS.get(self._tau_mode, RidgeOptions().tau_extension))
        ui.sigma_n_externally_justified.setChecked(False)
        ui.sigma_n_entry.clear()
        if (
            self._applied_envelope and ui.lambda_choice.currentText() == "custom"
        ):  # a custom lambda entered by hand stays
            ui.lambda_choice.setCurrentIndex(ui.lambda_choice.findData(GUI_DEFAULT_CV_TYPE))
            ui.reg_param_entry.setText(str(RidgeOptions().reg_param))
        self._applied_envelope = False
        if self._shape_mode == DIRECT:  # the stored FWHM value may be a conversion on the grid of the old spectrum
            self._shape_values[FWHM] = str(RidgeOptions().coeff)
        self._refresh_shape_controls()

    @_reports_errors("Inductance error")
    def inductance_callback(self):
        """Rebuild the spectrum from the imported data for the selected inductance option."""
        if self._raw is None:
            return
        try:
            self._use_spectrum(self._raw)
        except Exception:
            # Show again the option the shown spectrum was built with, which is the one the next run sends.
            choice = self.ui.induct_choice
            with QtCore.QSignalBlocker(choice):
                choice.setCurrentIndex(choice.findData(self._induct_used))
            raise

    def _use_spectrum(self, raw):
        """Show ``raw``, without its inductive high-frequency points when requested; raise without changing
        anything if too few remain."""
        induct = self.ui.induct_choice.currentData()
        data = discard_high_freq_inductive(raw) if induct == 2 else raw
        if data is raw:
            data = raw.copy_input()
        self._raw, self.data, self._induct_used, self.result = raw, data, induct, None
        self._show_result()
        self.plotting_callback("EIS_data")

    def _show_sigma_n_unit(self):
        """Label the Known σ_n field with the unit the runs read its value in: that of the spectrum, after the
        conversion of the import (Ohm cm² for a file in mOhm cm²), which the value does not undergo."""
        data, ui = self.data, self.ui
        unit = _unit_text(data)
        source = getattr(data, "impedance_unit_source", "")
        converted = source not in ("", getattr(data, "impedance_unit", "Ω"))
        factor = io.impedance_unit_scale(io._impedance_unit(source))[0] if converted else 1.0
        label_tip, tip = layout.sigma_n_tooltips(unit, source.replace("Ω", "Ohm") if converted else "", factor)
        ui.sigma_n_label.setText(layout.SIGMA_N_LABEL.format(unit=unit))
        ui.sigma_n_label.setToolTip(label_tip)
        ui.sigma_n_entry.setToolTip(tip)
        ui.sigma_n_externally_justified.setToolTip(tip)

    def _show_result(self, caught=()):
        """Show the lambda and R_inf of the latest result and offer its details, with the warning texts ``caught``."""
        result = self.result
        simple = None if result is None else (result.ridge or result)  # a BHT result holds its own basis
        used = reason = r_inf = ""
        bht = result is not None and result.method == METHOD_BHT_CONSISTENCY
        if bht:
            used, reason, r_inf = "n/a (BHT)", BHT_LAMBDA_TOOLTIP, f"{result.resistance:.7g}"
        elif result is not None:
            selection = simple.lambda_selection
            used, reason = f"{simple.lambda_value:.4g} ({selection.effective_method})", selection.fallback_reason
            if selection.at_boundary:  # a clip to the search interval, not an interior optimum of the selector
                used = f"{simple.lambda_value:.4g} ({selection.effective_method}, boundary)"
                reason = reason or BOUNDARY_LAMBDA_TOOLTIP
            # The imaginary part does not determine R_inf: an Im Data fit has none (NaN).
            r_inf = "n/a (Im Data)" if simple.options.data_used == IM_DATA else f"{simple.resistance:.7g}"
        # setText leaves the cursor at the end, so a text wider than the field would show only its tail
        # ("1584893 (blocked-kf-1se)" for lambda = 0.0001584893); show the start instead.
        self.ui.lambda_used_entry.setText(used)
        self.ui.lambda_used_entry.setCursorPosition(0)
        self.ui.lambda_used_entry.setToolTip(reason or layout.LAMBDA_USED_TOOLTIP)
        self.ui.r_inf_entry.setText(r_inf)
        self.ui.r_inf_entry.setCursorPosition(0)
        self.ui.r_inf_entry.setToolTip(BHT_R_INF_TOOLTIP if bht else layout.R_INF_TOOLTIP)
        unit = _unit_text(result if result is not None else self.data)
        self.ui.r_inf_label.setText(f"R_inf (BHT) / {unit}" if bht else f"R_inf / {unit}")
        self._show_sigma_n_unit()
        self._details = None
        if result is not None:
            lines = [result.message or _summary(result)]
            if result.message and result.status == "ok":  # a Bayesian summary, without the series terms
                lines.append(_series_sentence(result))
            if not bht:
                lines += _selection_lines(result)
            # A warning that the summary or the lambda line already quotes, such as a fallback reason, is not repeated.
            summary = "\n".join(lines)
            if result.method == METHOD_PEAK_ANALYSIS:
                lines += _peak_lines(result)
            if bht:
                lines.append(_bht_grid_line(result.options))
            else:
                lines.append(_window_fractions_line(simple))
                lines += _grid_lines(simple)
                lines += [f"Note: {text}" for text in simple.notes]
            lines += [f"Warning: {text}" for text in result.warnings if text not in summary]
            extra = [text for text in caught if text and text not in result.message]
            lines += [f"Warning: {text}" for text in dict.fromkeys(extra) if text not in result.warnings]
            self._details = "\n".join(lines)
        self._details_button.setVisible(self._details is not None)
        self._show_extension_offer(simple if not bht else None)
        self._refresh_shape_controls()
        self._update_action_availability()

    def _show_extension_offer(self, simple):
        """Show the Extend τ grid button when the ridge result ``simple`` proposes a ``tau_extension``: for an edge
        peak or a fast end that has not decayed (``edge_peak``), or for a fast end that the grid comparison grades
        ``"warning"``. A grid that reaches ``1/(2 pi f_max)`` proposes none for its fast end, so the button offers
        only a slow extension there."""
        suggested = None if simple is None else simple.suggested_tau_extension
        button = self.ui.extend_grid_button
        button.setVisible(suggested is not None and self.result is not None)
        if suggested is not None and self.result is not None:
            job = RERUN_JOBS[self.result.method][0]
            # A grid comparison that warns proposes an extension without an edge peak; edge_peak is set by a DRT that
            # has not decayed at the fast end too, without a peak there.
            reason = (
                "The DRT peaks near an end of the τ grid or has not decayed at its fast end."
                if simple.edge_peak
                else "A refit on a longer τ grid moves resistance past its fast end."
            )
            button.setToolTip(
                f"{reason} Set τ grid extension to {suggested[0]:g}; "
                f"{suggested[1]:g} decades (fast; slow) and run the {job} again."
            )

    def extend_grid_callback(self):
        """Fill the τ grid extension that the latest run proposes and run the same method again."""
        simple = None if self.result is None else self.result.ridge
        suggested = None if simple is None else simple.suggested_tau_extension
        if suggested is None or self._worker is not None:
            return
        self._show_tau_extension(suggested)
        getattr(self, RERUN_JOBS[self.result.method][1])()

    def _run(self, job, run, options):
        """Call ``run(spectrum, options)`` of :mod:`pyDRTtools.api`; the window shows the bare data until it finishes.

        The callbacks build ``options`` first, so invalid options raise before the shown result is cleared.
        """
        if self.data is None or self._worker is not None:
            return
        self.data, self.result = self.data.copy_input(), None
        self._show_result()
        self.plotting_callback("EIS_data")
        # With Discard Inductive Data the run drops the points the window hides from the imported spectrum itself,
        # as an API run does, so that its result records how many it dropped.
        spectrum = self._raw.copy_input() if self._induct_used == 2 else self.data
        self._start(job, run, self._finish_run, spectrum, options)  # the run works on its own copy

    def _finish_run(self, result, caught):
        self.result = result
        self._show_result(caught)
        if result.method != METHOD_BHT_CONSISTENCY:
            self.plotting_callback("DRT_data")
            return _summary(result)
        self.plotting_callback("Score" if result.status == "ok" else "EIS_data")
        return ""  # the status bar says whether the scores were computed

    @_reports_errors(FAILED_RUN_TITLES["Simple DRT run"])
    def simple_run_callback(self):
        """Run the ridge (simple) DRT with the current options."""
        self._run("Simple DRT run", api.run_simple, RidgeOptions.build(**self._ridge_options()))

    @_reports_errors(FAILED_RUN_TITLES["Bayesian DRT run"])
    def bayesian_run_callback(self):
        """Run the Bayesian DRT with its credible band."""
        ui = self.ui
        seed = ui.bayesian_seed_entry.text().strip()
        # A blank burn-in discards half of the samples (BayesianOptions resolves None to NMC_sample // 2).
        burn_in = self._read_int(ui.burn_in_entry, "Burn-in per chain", 0) if ui.burn_in_entry.text().strip() else None
        if burn_in is None:
            minimum = 2 * MIN_RETAINED_DRAWS - 1  # NMC_sample - NMC_sample // 2 >= MIN_RETAINED_DRAWS
            rule = f" (with the default burn-in of half, {MIN_RETAINED_DRAWS} draws must remain)"
        else:
            minimum, rule = burn_in + MIN_RETAINED_DRAWS, f" (the burn-in plus {MIN_RETAINED_DRAWS} retained draws)"
        bayesian = {
            "NMC_sample": self._read_int(ui.sample_no_entry, "Samples per chain", minimum, rule),
            "burn_in": burn_in,
            "credible_level": self._credible_level(),
            "n_chains": self._read_int(ui.bayesian_chains_entry, "Independent chains", 1),
            # A blank seed draws fresh entropy; the seed used is reported in the run summary.
            "seed": self._read_int(ui.bayesian_seed_entry, "Bayesian seed", 0) if seed else None,
            # One process per chain: the same band in a fraction of the time. A run whose processes
            # cannot start samples the chains one after the other and says so.
            "parallel": True,
        }
        self._run("Bayesian DRT run", api.run_bayesian, BayesianOptions.build(**self._ridge_options(), **bayesian))

    @_reports_errors(FAILED_RUN_TITLES["Hilbert Transform run"])
    def BHT_run_callback(self):
        """Run the BHT Kramers-Kronig consistency scoring."""
        bht_options = {
            **self._basis_options(),
            "induct_used": self.ui.induct_choice.currentData(),
            **self._bht_grid_options(),
        }
        self._run("Hilbert Transform run", api.run_bht_consistency, BHTOptions.build(**bht_options))

    @_reports_errors(FAILED_RUN_TITLES["Peak analysis"])
    def peak_analysis_run_callback(self):
        """Fit Gaussian peaks to the ridge DRT."""
        ui = self.ui
        peak_options = PeakOptions.build(
            **self._ridge_options(),
            peak_method=ui.peak_method_choice.currentData(),
            N_peaks=self._read_int(ui.peak_num_entry, "Peak Count", 1),
            selection_policy=ui.peak_selection_policy_choice.currentData(),
        )
        if self.data is not None:  # the shown spectrum, without the points that induct_used=2 discards
            options.check_peak_count(peak_options.N_peaks, self.data.freq.size)
        self._run("Peak analysis", api.run_peak_analysis, peak_options)

    @_reports_errors("Envelope scan error")
    def envelope_suggest_callback(self):
        """Scan lambdas for an envelope-based proposal; the method and lambda change only on Apply.

        The scan proposes lambda, so the selector and the lambda entry are not read.
        """
        if self.data is None or self._worker is not None:
            return
        ui = self.ui
        sigma_n, data_used = self._read_sigma_n(), ui.data_used_choice.currentData()
        basis, grid = self._basis_options(), self._grid_options()  # read before the scan starts, as they may raise
        self._envelope_noise = (sigma_n, data_used)
        self._start(
            "Envelope scan",
            suggest_lambda_by_envelope,
            self._finish_envelope_scan,
            self.data.copy_input(),
            credible_level=self._credible_level(),
            sigma_n=sigma_n,
            data_used=data_used,
            induct_used=ui.induct_choice.currentData(),
            **basis,
            **grid,
        )

    def _finish_envelope_scan(self, suggestion, caught):
        # A modal dialog runs a nested event loop, so it opens once the worker has retired.
        self._suggestion = suggestion, caught
        return ""

    def _present_envelope_review(self):
        (suggestion, caught), self._suggestion = self._suggestion, None
        warned = [f"Warning: {text}" for text in caught]  # a scan has no Details: its warnings go in the review
        message = QMessageBox(self, icon=QMessageBox.Information, textFormat=QtCore.Qt.PlainText)
        if suggestion.lambda_ is None:
            finite = suggestion.ratios[np.isfinite(suggestion.ratios)]
            narrowest = f"{finite.min():.6g}" if finite.size else "unavailable"
            message.setWindowTitle("No envelope suggestion")
            message.setText(
                f"No scanned λ kept the envelope/DRT area ratio at or below {suggestion.threshold:g} "
                f"(narrowest ratio: {narrowest}). Method and λ are unchanged."
            )
            message.setInformativeText("\n\n".join(warned))
            message.setStandardButtons(QMessageBox.Close)
            message.exec_()
            return
        noise = (
            "supplied σ_n"
            if suggestion.noise_source == "supplied"
            else "residual scale of the ridge fit (noise plus model misfit), a plug-in that can overstate near-zero "
            "noise and over-smooth the DRT"
        )
        ratio = float(suggestion.ratios[suggestion.grid == suggestion.lambda_][0])
        message.setWindowTitle("Envelope suggestion (heuristic)")
        message.setText(
            f"Proposed λ: {suggestion.lambda_:.8g}\n"
            f"Envelope/DRT area ratio: {ratio:.6g} (threshold {suggestion.threshold:g})\n"
            f"Credible level: {100.0 * suggestion.credible_level:g}%\n"
            f"Noise: {noise}"
        )
        notes = []
        if suggestion.at_grid_minimum:
            notes.append(
                f"Every scanned λ down to the smallest one ({suggestion.grid[0]:g}) passed, so this is the end "
                "of the scan, not a threshold crossing. Fix λ yourself or scan lower."
            )
        if suggestion.sigma_mismatch:
            sigma_n, data_used = self._envelope_noise
            supplied = sigma_n if isinstance(sigma_n, tuple) else (sigma_n,)
            if len(supplied) > len(suggestion.sigma_ratio):  # a pair with one data branch
                supplied = (supplied[0 if data_used == RE_DATA else 1],)
            worst = int(np.argmax(np.abs(np.log(suggestion.sigma_ratio))))
            ratio = suggestion.sigma_ratio[worst]
            # In the unit of the Known σ_n field: that of the spectrum after the conversion of the import.
            estimate = f"{ratio * supplied[worst]:.3g} {_unit_text(self.data)}"
            # The residual scale holds the misfit of the model as well as the noise: a ratio above 1 may be either.
            verdict = (
                "The supplied noise is probably too small, or the model does not fit the spectrum: on a sharp "
                "spectrum a ratio far above 1 indicates model misfit."
                if ratio > 1
                else "The supplied noise is probably too large."
            )
            notes.append(
                f"A run without σ_n has a residual scale (noise plus model misfit) of {estimate}, {ratio:.2g}× "
                f"the supplied σ_n. {verdict}"
            )
        notes += warned
        notes.append(
            "The envelope is the analytic band of the unconstrained Gaussian posterior, not a sampled "
            "credible band. Apply this λ as a custom value?"
        )
        message.setInformativeText("\n\n".join(notes))
        message.setStandardButtons(QMessageBox.Apply | QMessageBox.Cancel)
        message.setDefaultButton(QMessageBox.Cancel)
        if message.exec_() != QMessageBox.Apply:
            self.statusBar().showMessage("Suggestion cancelled; method and λ unchanged.")
            return
        self.ui.lambda_choice.setCurrentIndex(self.ui.lambda_choice.findData("custom"))
        self.ui.reg_param_entry.setText(format(suggestion.lambda_, ".17g"))
        self._applied_envelope = True  # after the selector change, which forgets an earlier one
        self.statusBar().showMessage(f"Custom λ = {suggestion.lambda_:.6g} applied from the envelope suggestion.")

    # ------------------------------------------------------------------ worker

    def _start(self, job, function, on_result, *args, **kwargs):
        self._job, self._on_result = job, on_result
        self._worker = Worker(self, function, *args, **kwargs)
        self._worker.succeeded.connect(self._worker_succeeded)
        self._worker.failed.connect(self._worker_failed)
        self._worker.progressed.connect(self._worker_progress)
        self._worker.finished.connect(self._worker_finished)
        self._set_busy(True)
        self.statusBar().showMessage(f"{job} is running...")
        self._worker.start()

    def cancel_run(self):
        """Cancel the running job at its next progress boundary."""
        if self._worker is not None:
            self._worker.cancel_requested.set()
            self.ui.cancel_button.setEnabled(False)
            self.statusBar().showMessage("Cancelling the running job at its next progress boundary…")

    @QtCore.pyqtSlot(object)
    def _worker_progress(self, event):
        if event.message:
            self.statusBar().showMessage(event.message)
        if event.total:
            self._progress_bar.setRange(0, int(event.total))
            self._progress_bar.setValue(int(event.current))

    @QtCore.pyqtSlot(object, object)
    @_reports_errors("Result error")
    def _worker_succeeded(self, result, caught):
        self.ui.cancel_button.setEnabled(False)  # the job is over: a Cancel until the worker retires would stop nothing
        if self._worker.cancel_requested.is_set():  # Cancel came after the last progress check: drop the result
            self.statusBar().showMessage(f"{self._job} cancelled.", 5000)
            return
        summary = self._on_result(result, caught)
        run_result = result if self._on_result == self._finish_run else None  # not an envelope suggestion
        # A peak analysis names its peaks first, whatever follows.
        peaks = f"{_peak_sentence(run_result)} " if getattr(run_result, "method", None) == METHOD_PEAK_ANALYSIS else ""
        # A Bayesian run names its sampler, chains and R-hat in every case, warnings or not.
        job = f"{self._job}{_sampling_note(run_result)}"
        warned = run_result is not None and bool(run_result.warnings or caught)
        noted = run_result is not None and bool(getattr(run_result.ridge, "notes", ()))
        if getattr(run_result, "status", "ok") == "failed":  # a BHT run whose optimizer failed: a result, no error
            self.statusBar().showMessage(f"{self._job} failed: {run_result.message}")
        elif warned or noted:
            # The warnings and notes of a run are listed in its details (most runs have a note, the peak stability):
            # the summary stays, with a pointer there, until the next message.
            listed = " and ".join(name for name, present in (("warnings", warned), ("notes", noted)) if present)
            completed = f"{peaks}{job} completed. {summary.rstrip('.')}" if summary else f"{peaks}{job} completed"
            self.statusBar().showMessage(f"{completed.strip()}; {listed} in Details.")
        else:
            self.statusBar().showMessage(f"{peaks}{job} completed. {summary}".strip(), 5000)

    @QtCore.pyqtSlot(object)
    @_reports_errors("Result error")
    def _worker_failed(self, exc):
        self.ui.cancel_button.setEnabled(False)
        if isinstance(exc, CancelledByCallback):
            self.statusBar().showMessage(f"{self._job} cancelled.", 5000)
            return
        # A Bayesian run that failed after its ridge MAP still shows that MAP.
        simple = getattr(exc, "details", {}).get("simple_result")
        if simple is not None and self._job == "Bayesian DRT run":
            self.result = simple
            self._show_result()
            self.plotting_callback("DRT_data")
        if isinstance(exc, EXPECTED_ERRORS):
            # A numerical failure that the API turned into a SolverError keeps the traceback of its cause.
            translated = isinstance(exc, SolverError) and exc.__cause__ is not None
            logger.warning("%s: %s", self._job, exc, exc_info=exc if translated else None)
        else:
            logger.error("%s failed", self._job, exc_info=exc)
        if not self._close_pending:
            # Package errors explain themselves; anything else keeps its type for the bug report.
            text = str(exc) if isinstance(exc, PyDRTtoolsError) else f"{type(exc).__name__}: {_error_text(exc)}"
            self._show_error(FAILED_RUN_TITLES.get(self._job, f"{self._job} error"), text)

    @QtCore.pyqtSlot()
    def _worker_finished(self):
        self._worker.wait()
        self._worker.deleteLater()
        self._worker = None
        self._set_busy(False)
        if self._close_pending:
            QtCore.QTimer.singleShot(0, self.close)
        elif self._suggestion is not None:
            QtCore.QTimer.singleShot(0, self._present_envelope_review)

    def _set_busy(self, busy):
        """Disable every input (except Cancel) while a worker runs, then restore the previous states."""
        cancel = self.ui.cancel_button
        if busy:
            types = (QtWidgets.QPushButton, QtWidgets.QLineEdit, QtWidgets.QComboBox, QtWidgets.QCheckBox)
            widgets = [widget for widget in self.ui.centralwidget.findChildren(types) if widget is not cancel]
            self._busy_states = [(widget, widget.isEnabled()) for widget in widgets]
            for widget in widgets:
                widget.setEnabled(False)
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            self._progress_bar.setRange(0, 0)
        else:
            for widget, enabled in self._busy_states:
                widget.setEnabled(enabled)
            self._busy_states = []
            QtWidgets.QApplication.restoreOverrideCursor()
        self._progress_bar.setVisible(busy)
        for name in ("simple_run_button", "bayesian_button", "HT_button"):
            getattr(self.ui, name).setVisible(not busy)
        if busy:
            self.ui.extend_grid_button.setVisible(False)
        cancel.setVisible(busy)
        cancel.setEnabled(busy)

    # ------------------------------------------------------------ plots, export

    @_reports_errors("Plot error")
    def plotting_callback(self, view):
        """Show ``view`` (a :data:`VIEWS` key) of the current spectrum."""
        shown = self.data if self.result is None else self.result  # a result holds its data and the fit
        if view == "DRT_data":
            self._canvas.show_view(view, shown, window_markers=self._window_markers())
        else:
            self._canvas.show_view(view, shown)
        getattr(self.ui, VIEWS[view][0]).setChecked(True)

    def _window_markers(self):
        """The ``window_markers`` of the DRT view chosen in the view bar."""
        choice = self.ui.window_markers_choice.currentData()
        return None if choice == "off" else choice

    def _redraw_drt(self):
        """Redraw the DRT view with the chosen window markers, if it is the view shown."""
        if self.ui.show_DRT.isChecked():
            self.plotting_callback("DRT_data")

    def eventFilter(self, watched, event):
        # Keep the canvas filling the plot panel, whose viewport is resized after the window.
        if watched is self.ui.plot_panel.viewport() and event.type() == QtCore.QEvent.Resize:
            width, height = max(event.size().width() - 4, 200), max(event.size().height() - 4, 200)
            self._canvas.resize(width, height)
            self._scene.setSceneRect(0, 0, width, height)
        return super().eventFilter(watched, event)

    def _save_path(self, title, filters):
        """Ask where to save; a name without a suffix of ``filters`` gets the suffix of the selected filter."""
        path, selected = QFileDialog.getSaveFileName(self, title, "", filters)
        suffixes = re.findall(r"\*(\.\w+)", filters)
        # Not os.path.splitext: "LFP_0.5C" names no file type, although it has a dot.
        if path and not path.lower().endswith(tuple(suffixes)):
            path += next((suffix for suffix in suffixes if f"*{suffix}" in selected), suffixes[0])
        return QtCore.QDir.toNativeSeparators(path)

    def _export_options(self):
        """Options outside the result that the sidecars record.

        The imaginary convention applied to the imported file and its source and, for 'Discard Inductive Data',
        the points dropped and kept, as an API run with induct_used=2 drops and keeps them.
        """
        extra = {"imaginary": self._imaginary, "imaginary_source": self._imaginary_source}
        if self._induct_used == 2:
            kept = int(self.data.freq.size)
            extra.update(discarded_inductive_points=int(self._raw.freq.size) - kept, points_kept=kept)
        return extra

    def _export_table(self, kind, write):
        result = self.result
        if result is None:
            first = "Import data first, then run" if self.data is None else "Run"
            self._show_warning("Export warning", f"{first} a calculation before exporting {kind} results.")
            return
        filters = "CSV files (*.csv);;TXT files (*.txt)"
        path = self._save_path(f"Please choose where to save the {kind} result", filters)
        if path:
            written = write(result, path, self._export_options())
            self.statusBar().showMessage(f"{kind} data saved: {_files_and_folder(written)}", 5000)

    @_reports_errors("Export Error")
    def export_DRT(self):
        """Save the DRT of the latest run as CSV or TXT."""
        self._export_table("DRT", io.export_drt)

    @_reports_errors("Export Error")
    def export_EIS(self):
        """Save the impedance fit of the latest run as CSV or TXT."""
        self._export_table("EIS", io.export_eis)

    @_reports_errors("Export Error")
    def export_fig(self):
        """Save the current plot as PNG."""
        if self.data is None:
            return
        path = self._save_path("Save file", "PNG (*.png)")
        if path:
            # Before a run, the metadata of the figure records the unit of the spectrum it shows.
            unit = self.data.impedance_unit
            written = io.export_figure(
                self._canvas.figure, path, self.result, self._export_options(), impedance_unit=unit
            )
            self.statusBar().showMessage(f"Figure saved: {_files_and_folder(written)}", 3000)

    # --------------------------------------------------------------- messages

    def show_details(self):
        """Show the summary and warnings of the last run in a dialog."""
        if self._details is None:
            return
        message = QMessageBox(QMessageBox.Information, "Run details", self._details, QMessageBox.Close, self)
        message.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse | QtCore.Qt.TextSelectableByKeyboard)
        if sys.platform == "darwin":
            # macOS draws the main text of a message box bold in a narrow column; the summary is long.
            message.setStyleSheet("QLabel#qt_msgbox_label { font-weight: normal; min-width: 520px; }")
        message.exec_()

    def _show_about(self):
        message = QMessageBox(QMessageBox.Information, "About pyDRTtools", f"pyDRTtools {__version__}", parent=self)
        if not self.windowIcon().isNull():
            message.setIconPixmap(self.windowIcon().pixmap(64, 64))
        message.setInformativeText(about_html())
        message.setTextInteractionFlags(QtCore.Qt.TextBrowserInteraction)  # opens the links in the browser
        message.setDetailedText(about_text())
        _fit_details(message, self.screen().availableGeometry().width())
        message.exec_()

    def _show_error(self, title, message):
        self.statusBar().showMessage(message, 5000)
        _MessageBox.critical(self, title, message)

    def _show_warning(self, title, message):
        self.statusBar().showMessage(message, 5000)
        _MessageBox.warning(self, title, message)

    def closeEvent(self, event):
        if self._worker is not None and not self._close_pending:
            text = f"{self._job} is running. Cancel it and close the window?"
            question = QMessageBox(
                QMessageBox.Question, "Run in progress", text, QMessageBox.Yes | QMessageBox.No, self
            )
            question.setDefaultButton(QMessageBox.No)
            if question.exec_() != QMessageBox.Yes:
                event.ignore()
                return
        if self._worker is not None:  # close once the cancelled worker has finished
            self._close_pending = True
            self._worker.cancel_requested.set()
            self.statusBar().showMessage("finishing current run...")
            event.ignore()
            return
        super().closeEvent(event)
        self.closed.emit()


def launch_gui():
    """Open the pyDRTtools main window.

    Starts a QApplication event loop unless one is already running. While the
    window is open, exceptions that escape Qt are reported in it; closing it
    restores the previous ``sys.excepthook``.

    Returns
    -------
    GUI
        The main window.
    """
    if importing_script_in_worker():
        # A worker of the parallel chains imports the script that opened the window: it must not open another.
        raise RuntimeError('launch_gui() must be called under `if __name__ == "__main__":`.')
    configure_qt_high_dpi_attributes()
    app = QtWidgets.QApplication.instance()
    owns_app = app is None
    if owns_app:
        if sys.platform == "win32":
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(WINDOWS_APP_USER_MODEL_ID)
        app = QtWidgets.QApplication([])
        # Not the display name: Qt would append it to every window title on Windows and Linux.
        app.setApplicationName("pyDRTtools")
        app.setOrganizationName("Ciuccislab")
        app.setWindowIcon(application_icon())
        configure_gui_typography(app)  # also for the dialogs and menus, which do not inherit the window's font
    window = GUI()
    previous = getattr(sys.excepthook, "previous", sys.excepthook)

    def report(exc_type, exc, traceback):
        logger.error("Unhandled exception", exc_info=(exc_type, exc, traceback))
        window._show_error("Unexpected error", _error_text(exc))
        previous(exc_type, exc, traceback)

    def restore():
        if sys.excepthook is report:  # a later window or the program may have installed its own hook since
            sys.excepthook = previous

    report.previous = previous
    sys.excepthook = report
    window.closed.connect(restore)
    # The default size is taller than a 1920x1080 display at 125 %: open no larger than the screen.
    window.winId()  # creates the native window, which knows its frame and its screen
    margins, available = window.windowHandle().frameMargins(), window.windowHandle().screen().availableGeometry()
    frame = QtCore.QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
    if not (available.size() - frame - window.size()).isValid():
        window.resize(window.size().boundedTo(available.size() - frame))
        window.move(available.topLeft())
    window.show()
    if owns_app:
        try:
            app.exec()
        finally:
            restore()  # also when the event loop ends without closing the window
    return window


if __name__ == "__main__":
    launch_gui()
