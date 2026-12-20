"""
PyQt5 layout of the pyDRTtools main window: widgets, texts and tooltips. The
callbacks, and the items of the option combo boxes, live in GUI.py.

The window is built with Qt layout managers, so it resizes cleanly on any
screen.
"""

from PyQt5 import QtCore, QtWidgets

from ._version import __version__
from .lambda_selection import DEFAULT_ENVELOPE_THRESHOLD
from .options import MAX_COLLOCATION_NODES, MIN_RETAINED_DRAWS, BayesianOptions

LEFT_PANEL_MIN_WIDTH = 300
LEFT_PANEL_MAX_WIDTH = 400

BHT_TOOLTIP = (
    "BHT/KK consistency/quality scoring reports continuous similarity measures; higher is more similar, "
    "and no universal hard pass threshold is implemented. It is not a DRT recovery method."
)
TAU_MODE_TOOLTIP = (
    "Collocation timescales of the DRT basis functions: τ = 1/(2πf) (default), the characteristic relaxation-time "
    "window where a Debye element with time τ has its -Z'' apex at f, τ = 1/f (legacy grid, the default of "
    "MATLAB DRTtools), or "
    "Custom range, log-spaced from min to max at the given points per decade. A peak cannot be located outside "
    "the first and last node. Simple DRT, Bayesian DRT and Peak Fit runs and the envelope scan use it. Hilbert "
    "Transform runs use τ = 1/f with extension 0; 0, which scores Kramers-Kronig consistency more sharply, until τ "
    "grid is changed or another extension entered; then they use that grid too."
)
TAU_EXTENSION_TOOLTIP = (
    "Decades by which the collocation grid selected in τ grid (τ = 1/f or τ = 1/(2πf)) continues past its fast and "
    "slow ends, each at most 10, written fast; slow. 0; 0 keeps the grid of the measured frequencies. τ = 1/(2πf) "
    "comes with 0; 0.8, which reaches as far toward slow times as τ = 1/f, and τ = 1/f with 0; 0. Simple DRT, "
    "Bayesian DRT and Peak Fit runs and the envelope scan use it; Custom range sets the ends itself. Hilbert "
    "Transform runs keep τ = 1/f with 0; 0 until τ grid is changed or another extension entered."
)
# Fields of the Custom range: object name prefix, label, tooltip.
CUSTOM_TAU_FIELDS = (
    ("tau_min", "min / s", "Smallest basis relaxation time of the Custom range, in seconds."),
    ("tau_max", "max / s", "Largest basis relaxation time of the Custom range, in seconds."),
    (
        "tau_density",
        "pts / decade",
        "Basis nodes per decade of relaxation time, at least 1: the grid has round(decades × pts) + 1 nodes, "
        f"at most {MAX_COLLOCATION_NODES}. "
        "Importing a spectrum proposes [1/f_max, 1/f_min] rounded outward to whole decades at the density of the data.",
    ),
)
# The texts of the Known σ_n label, field and check box; {unit} is the unit of the imported spectrum ("Ohm" before an
# import), in which the runs read the value. GUI._show_sigma_n_unit fills them in.
SIGMA_N_LABEL = "Known σ_n / {unit}"
SIGMA_N_LABEL_TOOLTIP = (
    "Used by the envelope scan, Simple DRT, Bayesian DRT and Peak Fit runs; never inferred from a suggestion. "
    "Read in {unit}, the unit of the imported spectrum and of R_inf."
)
SIGMA_N_TOOLTIP = (
    "Optional known observation-noise standard deviation in {unit}, the unit of the imported spectrum: enter one "
    "positive scalar or sigma_re; sigma_im, written with a decimal point. Check 'Externally justified' only when the "
    "values come from an instrument calibration/specification, replicate-measurement variability, or an "
    "independently validated noise study using compatible units and preprocessing. Leaving "
    "this unchecked estimates the noise from the ridge residuals."
)
# Added to the tooltips when the import converted the impedance of the file ({source}) to {unit} by {factor}.
SIGMA_N_CONVERTED_NOTE = (
    " The file gives the impedance in {source}, which the import converted to {unit}; σ_n is read in {unit} too and "
    "is not converted: multiply a value in {source} by {factor:g} before entering it."
)


def sigma_n_tooltips(unit: str = "Ohm", source: str = "", factor: float = 1.0) -> tuple[str, str]:
    """The tooltips of the Known σ_n label and of its field and check box, for a spectrum in ``unit``; ``source``
    is the unit of the file when the import converted it from there, multiplying by ``factor``."""
    note = SIGMA_N_CONVERTED_NOTE.format(unit=unit, source=source, factor=factor) if source else ""
    return SIGMA_N_LABEL_TOOLTIP.format(unit=unit) + note, SIGMA_N_TOOLTIP.format(unit=unit) + note


ENVELOPE_TOOLTIP = (
    "Scans lambdas and suggests the smallest one whose analytic Bayesian-envelope area stays "
    f"below {DEFAULT_ENVELOPE_THRESHOLD:g}x the DRT area. Uses the Known σ_n input when externally "
    "justified; otherwise uses plug-in noise from the ridge residuals, which can merge peaks in near-noiseless spectra. "
    "Only Apply in the review dialog sets a custom lambda. The envelope is an analytic "
    "Gaussian surrogate, not a sampled credible band; confirm with a Bayesian DRT run."
)
INDUCTANCE_TOOLTIP = (
    "A spectrum with Z'' > 0 at high frequency (cable or winding inductance) needs Fitting with Inductance or "
    "Discard Inductive Data: without L the DRT, which is nonnegative, cannot fit it, and the run warns. The GUI "
    "starts without inductance, as MATLAB DRTtools does; the API default is induct_used=1, with inductance."
)
LAMBDA_USED_TOOLTIP = "Regularization parameter of the latest run and the method that selected it."
R_INF_TOOLTIP = "Series resistance of the ridge MAP."
SAMPLES_TOOLTIP = (
    f"Draws stored per chain, burn-in included: {BayesianOptions.NMC_sample} samples with the default burn-in "
    f"keep {BayesianOptions.NMC_sample - BayesianOptions.NMC_sample // 2} draws per chain. "
    f"Must exceed the burn-in by at least {MIN_RETAINED_DRAWS}."
)
BURN_IN_TOOLTIP = (
    "Leading draws of every chain discarded before the band and the diagnostics are computed; the HMC "
    "trajectory time adapts during them. Leave blank to discard half of the samples per chain."
)
SEED_TOOLTIP = (
    "Non-negative root seed; the same seed repeats the run. Leave blank for a fresh seed, "
    "which is reported in the Bayesian summary."
)
PEAK_METHOD_TOOLTIP = (
    "Separate fits one Gaussian after the other, each to the positive residual left by the previous ones. "
    "Combine then refines all N components jointly; components are ordered by increasing tau."
)
PEAK_SELECTION_TOOLTIP = (
    "Seeds of the separate objective. Most prominent: the first peak starts on the tallest maximum of the DRT, "
    "each further one at the largest positive residual left by the peaks before it. High or low freq. first: "
    "one peak on each maximum of the DRT, from the highest (smallest tau) or lowest (largest tau) frequency on; "
    "peaks beyond the number of maxima start at the largest positive residual. "
    "The joint combine objective is never restricted by this policy."
)
EPSILON_TOOLTIP = (
    "Shape factor ε used by the RBF kernels. In FWHM mode it is computed from the imported frequency grid, "
    "so it needs data."
)
EXPORT_DRT_TOOLTIP = (
    "Exports the DRT of Simple DRT, Bayesian DRT and Peak Fit runs (with the fitted peaks). "
    "Hilbert Transform writes its status, scores and diagnostic branch coefficients."
)
EXPORT_EIS_TOOLTIP = "For Hilbert Transform, exports the BHT / KK consistency scores and EIS diagnostics."
WINDOW_MARKERS_TOOLTIP = (
    "Mark the ends of the relaxation-time windows on the DRT and peak plots: [1/f_max, 1/f_min], the measured "
    "grid (dashed), and [1/(2πf_max), 1/(2πf_min)], the times the data constrain (dotted, shown by default)."
)
# View-selector buttons: object name, text, tooltip.
VIEW_BUTTONS = (
    ("show_EIS", "EIS Data", ""),
    ("show_mag", "Magnitude", ""),
    ("show_phase", "Phase", ""),
    ("show_re", "Re Part", ""),
    ("show_im", "Im Part", ""),
    ("show_re_res", "Residual-Re", ""),
    ("show_im_res", "Residual-Im", ""),
    (
        "show_DRT",
        "DRT",
        "Show the DRT of a Simple DRT, Bayesian DRT or Peak Fit run. Hilbert Transform does not estimate a DRT.",
    ),
    (
        "show_score",
        "EIS Scores",
        "Show BHT/KK EIS consistency/quality scores. Higher similarity scores are continuous quality measures; "
        "no universal hard pass threshold is implemented. Hilbert Transform does not estimate a DRT.",
    ),
)


class Ui_MainWindow:
    """Widgets of the main window; each one is the attribute named after its Qt object name."""

    def setupUi(self, MainWindow):
        """Create the widgets of ``MainWindow``."""
        MainWindow.setObjectName("MainWindow")
        MainWindow.setWindowTitle(f"pyDRTtools {__version__}")
        # No fixed minimum: the layouts need about 1005 x 540, which still fits a 1920x1080 display at 175 %.
        MainWindow.resize(1320, 900)
        self.centralwidget = self._make(QtWidgets.QWidget, MainWindow, "centralwidget")
        central_layout = self._box_layout(QtWidgets.QHBoxLayout, self.centralwidget, spacing=8, margins=(8, 8, 8, 8))
        central_layout.addWidget(self._left_panel())
        central_layout.addWidget(self._right_panel(), 1)
        MainWindow.setCentralWidget(self.centralwidget)
        MainWindow.setMenuBar(self._make(QtWidgets.QMenuBar, MainWindow, "menubar"))
        MainWindow.setStatusBar(self._make(QtWidgets.QStatusBar, MainWindow, "statusbar"))

    # ------------------------------------------------------------------ panels

    def _left_panel(self):
        """Scrollable option boxes above the Run, Peak Analysis and Export boxes, which always stay visible."""
        panel = self._make(QtWidgets.QWidget, self.centralwidget, "left_panel")
        panel.setMinimumWidth(LEFT_PANEL_MIN_WIDTH)
        panel.setMaximumWidth(LEFT_PANEL_MAX_WIDTH)
        panel_layout = self._box_layout(QtWidgets.QVBoxLayout, panel, spacing=8)
        # Ask for the full width: at the width of its contents the Settings fields do not fit beside their labels.
        panel_layout.addSpacerItem(QtWidgets.QSpacerItem(LEFT_PANEL_MAX_WIDTH, 0))
        scroll = self._make(QtWidgets.QScrollArea, panel, "left_scroll", widgetResizable=True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        options = self._make(QtWidgets.QWidget, None, "options_column")
        column = self._box_layout(QtWidgets.QVBoxLayout, options, spacing=10, margins=(2, 2, 6, 2))
        self._settings_box(column)
        self._rbf_box(column)
        self._bayesian_box(column)
        column.addStretch(1)
        scroll.setWidget(options)
        panel_layout.addWidget(scroll, 1)
        actions = self._box_layout(QtWidgets.QVBoxLayout, None, spacing=8, margins=(2, 0, 6, 0))
        panel_layout.addLayout(actions)
        self._run_box(actions)
        self._peak_box(actions)
        self._export_box(actions)
        return panel

    def _settings_box(self, column):
        box, form = self._form_box(column, "settings_box", "Settings")
        button, line, combo, row = QtWidgets.QPushButton, QtWidgets.QLineEdit, self._combo, self._row
        row(form, "import_label", "Data File", self._make(button, box, "import_button", text="Import", accent=True))
        # On two rows: beside its label this field would move and change width with the display scale, and at
        # 175 % it would cut its longest item.
        form.addRow(self._label(box, "imaginary_label", "Imaginary Column"))
        form.addRow(combo(box, "imaginary_choice"))
        row(form, "discre_label", "Discretization", combo(box, "discre_choice"), wrap=True)
        row(form, "data_used_label", "Fitted Data", combo(box, "data_used_choice"))
        row(form, "induct_label", "Inductance", combo(box, "induct_choice"), tip=INDUCTANCE_TOOLTIP)
        row(form, "der_label", "Derivative Order", combo(box, "der_choice"), wrap=True)
        row(form, "lambda_choice_label", "Parameter Selection Method", combo(box, "lambda_choice"), wrap=True)
        row(form, "reg_param_label", "Regularization (λ)", self._make(line, box, "reg_param_entry"))
        row(form, "tau_mode_label", "τ grid", combo(box, "tau_mode_choice"), wrap=True, tip=TAU_MODE_TOOLTIP)
        for name, text, tip in CUSTOM_TAU_FIELDS:
            row(form, f"{name}_label", text, self._make(line, box, f"{name}_entry"), tip=tip)
        extension = self._make(line, box, "tau_extension_entry", placeholderText="fast; slow")
        row(form, "tau_extension_label", "τ grid extension / decades", extension, wrap=True, tip=TAU_EXTENSION_TOOLTIP)

        sigma = self._make(QtWidgets.QWidget, box, "sigma_n_controls")
        sigma_layout = self._box_layout(QtWidgets.QVBoxLayout, sigma, spacing=2)
        label_tip, tip = sigma_n_tooltips()
        placeholder = "scalar or sigma_re; sigma_im"
        sigma_layout.addWidget(self._make(line, sigma, "sigma_n_entry", placeholderText=placeholder, toolTip=tip))
        justified = self._make(QtWidgets.QCheckBox, sigma, "sigma_n_externally_justified", toolTip=tip)
        justified.setText("Externally justified")
        sigma_layout.addWidget(justified)
        # On two rows as well: beside its label the field is narrower than its placeholder, and at some scales
        # than the check box, in a window between 1030 and 1075 wide.
        form.addRow(self._label(box, "sigma_n_label", SIGMA_N_LABEL.format(unit="Ohm")))
        form.addRow(sigma)
        self.sigma_n_label.setToolTip(label_tip)

        envelope_text = "Suggest λ from envelope (exploratory)"
        form.addRow(self._make(button, box, "envelope_suggest_button", text=envelope_text, toolTip=ENVELOPE_TOOLTIP))

    def _rbf_box(self, column):
        box, form = self._form_box(column, "rbf_box", "RBF Options")
        self._row(form, "shape_control_label", "Shape Control", self._combo(box, "shape_control_choice"))
        # GUI.py sets the texts of the shape value and of the effective epsilon from the shape mode.
        self._row(form, "shape_value_label", "", self._make(QtWidgets.QLineEdit, box, "shape_value_entry"))
        epsilon = self._make(QtWidgets.QLineEdit, box, "effective_epsilon_entry", readOnly=True)
        self._row(form, "effective_epsilon_label", "Effective epsilon ε", epsilon, tip=EPSILON_TOOLTIP)

    def _bayesian_box(self, column):
        box, form = self._form_box(column, "bayesian_box", "Bayesian Sampling")
        chains_tip = "Independent Markov chains; R-hat and ESS are computed across them."
        for label, text, name, tip in (
            ("sample_no_label", "Samples per chain", "sample_no_entry", SAMPLES_TOOLTIP),
            ("burn_in_label", "Burn-in per chain", "burn_in_entry", BURN_IN_TOOLTIP),
            ("bayesian_chains_label", "Independent chains", "bayesian_chains_entry", chains_tip),
            ("bayesian_seed_label", "Bayesian seed", "bayesian_seed_entry", SEED_TOOLTIP),
        ):
            self._row(form, label, text, self._make(QtWidgets.QLineEdit, box, name), tip=tip)
        self.bayesian_seed_entry.setPlaceholderText("Random if blank")
        self.burn_in_entry.setPlaceholderText("Half of the samples if blank")
        credible = self._combo(box, "credible_level_choice", width=4)
        self._row(form, "credible_level_label", "Credible Level", credible)

    def _run_box(self, column):
        box, form = self._form_box(column, "run_box", "Run")
        simple_tip = "Ridge-regularized DRT with the settings above."
        bayesian_tip = "Ridge DRT plus a sampled credible band; see Bayesian Sampling."
        runs = (("simple_run_button", "Simple DRT", simple_tip), ("bayesian_button", "Bayesian DRT", bayesian_tip))
        row = self._button_row(form, runs, accent=True)
        # The three labels are wider than the narrowest panel: Hilbert Transform takes a row of its own.
        ht_row = self._button_row(form, (("HT_button", "Hilbert Transform", BHT_TOOLTIP),), accent=True)
        # Shown only after a run whose DRT peaks at an end of the tau grid or has not decayed at its fast end
        # (GUI._show_result): it fills the extension the warning proposes and runs the same method again. The grid
        # never changes by itself.
        extend = self._make(QtWidgets.QPushButton, box, "extend_grid_button", text="Extend τ grid")
        ht_row.addWidget(extend)
        extend.setVisible(False)
        # During a run Cancel takes the place of the run buttons on their first row (GUI._set_busy): as a row of its
        # own it would make the box taller and raise a window at its minimum height. The hidden Hilbert Transform keeps
        # its row, so that the box keeps its height.
        policy = self.HT_button.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.HT_button.setSizePolicy(policy)
        cancel_tip = "Stop the running job at its next progress boundary; its result is discarded."
        row.addWidget(self._make(QtWidgets.QPushButton, box, "cancel_button", text="Cancel run", toolTip=cancel_tip))
        self.cancel_button.setVisible(False)
        used = self._make(QtWidgets.QLineEdit, box, "lambda_used_entry", readOnly=True)
        self._row(form, "lambda_used_label", "λ used", used, tip=LAMBDA_USED_TOOLTIP)
        r_inf = self._make(QtWidgets.QLineEdit, box, "r_inf_entry", readOnly=True, toolTip=R_INF_TOOLTIP)
        self._row(form, "r_inf_label", "R_inf / Ohm", r_inf)

    def _peak_box(self, column):
        box, form = self._form_box(column, "peak_box", "Peak Analysis")
        method = self._combo(box, "peak_method_choice", width=10)
        self._row(form, "peak_method_label", "Fitting objective", method, tip=PEAK_METHOD_TOOLTIP)
        policy = self._combo(box, "peak_selection_policy_choice", width=10)
        self._row(form, "peak_selection_policy_label", "Peak selection", policy, tip=PEAK_SELECTION_TOOLTIP)
        peaks = QtWidgets.QHBoxLayout()
        peaks.addWidget(self._make(QtWidgets.QLineEdit, box, "peak_num_entry"))
        peaks.addWidget(self._make(QtWidgets.QPushButton, box, "peak_decon_button", text="Peak Fit", accent=True))
        form.addRow(self._label(box, "peak_num_label", "Peak Count"), peaks)

    def _export_box(self, column):
        _box, form = self._form_box(column, "export_box", "Export")
        self._button_row(
            form,
            (
                ("export_DRT_button", "DRT", EXPORT_DRT_TOOLTIP),
                ("export_EIS_button", "EIS fit", EXPORT_EIS_TOOLTIP),
                ("export_fig_button", "Figure", "Save the current plot as PNG."),
            ),
        )

    def _right_panel(self):
        """View-selector bar, plot panel and the container of the navigation toolbar."""
        panel = self._make(QtWidgets.QFrame, self.centralwidget, "right_panel")
        panel.setFrameShape(QtWidgets.QFrame.NoFrame)
        column = self._box_layout(QtWidgets.QVBoxLayout, panel, spacing=4)

        bar = self._make(QtWidgets.QFrame, panel, "show_layout")
        bar.setFrameShape(QtWidgets.QFrame.NoFrame)
        bar_layout = self._box_layout(QtWidgets.QHBoxLayout, bar, spacing=2)
        for name, text, tip in VIEW_BUTTONS:
            view = self._make(QtWidgets.QPushButton, bar, name, text=text, toolTip=tip, checkable=True, viewTab=True)
            view.setAutoExclusive(True)
            view.setCursor(QtCore.Qt.PointingHandCursor)
            bar_layout.addWidget(view)
        self.show_EIS.setChecked(True)
        bar_layout.addStretch(1)
        markers_label = self._make(QtWidgets.QLabel, bar, "window_markers_label", text="τ windows")
        markers = self._combo(bar, "window_markers_choice", width=6)
        for widget in (markers_label, markers):
            widget.setToolTip(WINDOW_MARKERS_TOOLTIP)
            bar_layout.addWidget(widget)
        column.addWidget(bar)

        plot = self._make(QtWidgets.QGraphicsView, panel, "plot_panel")
        plot.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        plot.setMinimumSize(400, 360)
        plot.setAlignment(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignVCenter)
        column.addWidget(plot, 1)

        toolbar = self._make(QtWidgets.QWidget, panel, "toolbar_container")
        self._box_layout(QtWidgets.QHBoxLayout, toolbar, spacing=0)
        column.addWidget(toolbar)
        return panel

    # ----------------------------------------------------------------- helpers

    def _make(self, cls, parent, name, **properties):
        """Create ``cls`` as ``self.<name>`` with Qt (or stylesheet) properties, e.g. ``text`` or ``toolTip``."""
        widget = cls(parent)
        widget.setObjectName(name)
        setattr(self, name, widget)
        for key, value in properties.items():
            widget.setProperty(key, value)
        return widget

    @staticmethod
    def _box_layout(cls, parent, spacing, margins=(0, 0, 0, 0)):
        """A ``cls`` box layout of ``parent`` with the given spacing and contents margins."""
        box = cls(parent)
        box.setContentsMargins(*margins)
        box.setSpacing(spacing)
        return box

    @staticmethod
    def _bold(widget):
        font = widget.font()
        font.setBold(True)
        widget.setFont(font)

    def _label(self, parent, name, text, wrap=False):
        label = self._make(QtWidgets.QLabel, parent, name, text=text)
        self._bold(label)
        if wrap:  # long labels wrap instead of being clipped at high display scales
            label.setWordWrap(True)
            label.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        return label

    def _row(self, form, name, text, field, wrap=False, tip=""):
        """Add ``field`` behind a bold label; a ``tip`` is shown on both."""
        label = self._label(form.parentWidget(), name, text, wrap)
        if tip:
            label.setToolTip(tip)
            field.setToolTip(tip)
        form.addRow(label, field)

    def _button_row(self, form, buttons, accent=False):
        """Add a form row of push buttons given as ``(name, text, tooltip)``; returns its layout."""
        row = QtWidgets.QHBoxLayout()
        for name, text, tip in buttons:
            row.addWidget(
                self._make(QtWidgets.QPushButton, form.parentWidget(), name, text=text, toolTip=tip, accent=accent)
            )
        form.addRow(row)
        return row

    def _combo(self, parent, name, width=18):
        combo = self._make(QtWidgets.QComboBox, parent, name)
        combo.setMinimumContentsLength(width)
        combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        return combo

    def _form_box(self, column, name, title):
        """Group box with a two-column form layout, appended to the ``column`` layout."""
        box = self._make(QtWidgets.QGroupBox, column.parentWidget(), name, title=title)
        form = QtWidgets.QFormLayout(box)
        form.setContentsMargins(10, 10, 10, 10)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)
        form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        column.addWidget(box)
        return box, form
