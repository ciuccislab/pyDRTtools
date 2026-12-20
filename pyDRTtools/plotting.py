"""Matplotlib views of EIS data and run results, shared by the GUI and scripts.

Every ``plot_*`` function draws on a given Axes and accepts either an
:class:`~pyDRTtools.spectrum.EIS_object` (the data alone) or a result of
:mod:`pyDRTtools.results` (the data with the fit); a view that needs a result
it is not given draws nothing. :func:`plot_style` returns the rcParams of the
pyDRTtools look, for ``matplotlib.rc_context``; :func:`apply_plot_style` sets
them for the whole process. The module never imports Qt.
"""

from functools import lru_cache

import matplotlib
import numpy as np

from .io import BHT_NO_DRT_NOTE
from .results import METHOD_BAYESIAN, METHOD_BHT_CONSISTENCY, METHOD_PEAK_ANALYSIS, METHOD_SIMPLE

# Arial on macOS and Windows, its metric twin Liberation Sans on Linux; DejaVu Sans ships with Matplotlib.
PLOT_FONT_STACK = ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans")
PEAK_FIT_COLORS = tuple("red green cyan yellow orange blue grey brown coral darkblue darkgreen gold".split())
# Axis labels as "quantity / unit": quantity symbols italic, units upright.
FREQ_LABEL = "$f$ / Hz"
TAU_LABEL = r"$\tau$ / s"
# The DRT per unit of ln tau, as MATLAB DRTtools labels it; its g_tau = gamma / tau (ohm per second) is another quantity.
GAMMA_LABEL = r"$\gamma(\ln\tau)$ / Ω"
Z_REAL_LABEL = r"$Z^{\prime}$ / Ω"
Z_IMAG_LABEL = r"$-Z^{\prime\prime}$ / Ω"
BODE_PARTS = {
    "magnitude": (np.abs, r"$|Z|$ / Ω"),
    "phase": (lambda z: np.angle(z, deg=True), "Phase / °"),
    "real": (lambda z: z.real, Z_REAL_LABEL),
    "imag": (lambda z: -z.imag, Z_IMAG_LABEL),
}
# A fit of one part leaves the series element of the other part unknown, and with it the fit of that part (NaN).
UNDETERMINED_PART_NOTES = {
    "real": "An Im Data fit does not determine R_inf:\nit has no fitted Z'.",
    "imag": "A Re Data fit with inductance does not determine L:\nit has no fitted Z''.",
}
# The window_markers of the DRT views: None (no markers), one window, or both.
WINDOW_MARKER_OPTIONS = (None, "1/f", "1/(2pi f)", "both")
# Window -> (divisor of 1/f, legend label, line style) of its end markers.
WINDOW_MARKER_STYLES = {
    "1/f": (1.0, r"$[1/f_\mathrm{max},\, 1/f_\mathrm{min}]$", "--"),
    "1/(2pi f)": (2 * np.pi, r"$[1/(2\pi f_\mathrm{max}),\, 1/(2\pi f_\mathrm{min})]$", ":"),
}
WINDOW_MARKER_PAD_DECADES = 0.1  # room between a marker outside the curves and the edge of the axes


@lru_cache(maxsize=1)
def plot_font():
    """Return the first family of :data:`PLOT_FONT_STACK` installed on this computer."""
    from matplotlib import font_manager

    for family in PLOT_FONT_STACK:
        try:
            font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
        except ValueError:
            continue
        return family
    return "DejaVu Sans"


def plot_style(base_size=12, *, gui=False):
    """The rcParams of the shared sans-serif typography (and, for ``gui=True``, the light embedded look).

    Use it as ``with matplotlib.rc_context(plot_style(...)):`` to style some figures and leave the
    settings of the process alone, as the window does.
    """
    font = plot_font()
    style = {
        "font.family": "sans-serif",
        "font.sans-serif": [font, *PLOT_FONT_STACK],
        "font.size": base_size,
        "axes.labelsize": base_size + 2,
        "axes.titlesize": base_size + 2,
        "xtick.labelsize": base_size,
        "ytick.labelsize": base_size,
        "legend.fontsize": max(base_size - 1, 8),
        # Symbols, Greek letters, primes and minus signs in the text font, so every label is one typeface.
        "mathtext.fontset": "custom",
        "mathtext.rm": font,
        "mathtext.sf": font,
        "mathtext.it": f"{font}:italic",
        "mathtext.bf": f"{font}:bold",
        "mathtext.default": "it",
        "axes.formatter.use_mathtext": True,
    }
    if gui:
        style.update(
            {
                "axes.grid": True,
                "grid.color": "#d0d4da",
                "grid.linewidth": 0.6,
                "grid.alpha": 0.6,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.edgecolor": "#3a3f47",
                "axes.axisbelow": True,
                "xtick.color": "#3a3f47",
                "ytick.color": "#3a3f47",
                "axes.labelcolor": "#1f242b",
                "text.color": "#1f242b",
                "legend.frameon": False,
            }
        )
    return style


def apply_plot_style(base_size=12, *, gui=False):
    """Set :func:`plot_style` in rcParams, for every figure the process draws from now on."""
    matplotlib.rcParams.update(plot_style(base_size, gui=gui))


def _in_unit(label, data):
    """``label`` ("... / Ω") in the impedance unit of ``data`` (an EIS_object or a result)."""
    unit = getattr(data, "impedance_unit", "Ω")
    return label[: -len("Ω")] + unit if unit != "Ω" and label.endswith("/ Ω") else label


def _unpack(data):
    """Return ``(result, freq, Z_exp)`` of an EIS_object (``result`` is None) or a run result."""
    if hasattr(data, "Z_exp"):
        return None, np.asarray(data.freq), np.asarray(data.Z_exp)
    base = data.ridge or data  # a BHT result holds its own data
    return data, np.asarray(base.frequency), np.asarray(base.b_re) + 1j * np.asarray(base.b_im)


def _method(result):
    """Method of a result, ``None`` for no result or a failed BHT run."""
    if result is None or (result.method == METHOD_BHT_CONSISTENCY and result.status != "ok"):
        return None
    return result.method


def _complex(real, imag):
    """``real + 1j * imag`` where a NaN part leaves the other part as it is (``1j * nan`` is ``nan + nan j``)."""
    z = np.empty(np.shape(real), dtype=complex)
    z.real, z.imag = real, imag
    return z


def _fits(result):
    """``(label, color, fitted Z)`` curves of a result; a part that a ridge fit does not determine is NaN."""
    method = _method(result)
    if method is None:
        return []
    if method == METHOD_BHT_CONSISTENCY:
        return [
            (r"$Z_\mu$ (regressed)", "k", _complex(result.z_real_fit, result.z_imag_fit)),
            (r"$Z_\mathrm{H}$ (Hilbert transform)", "b", _complex(result.mu_Z_H_re_agm, result.mu_Z_H_im_agm)),
        ]
    simple = result.ridge
    return [(None, "k", _complex(simple.z_real_fit, simple.z_imag_fit))]


def _undetermined_note(result, parts=("real", "imag")):
    """Why the ridge fit of ``result`` lacks one of ``parts`` (the first such part), or ``""`` when it has them all."""
    if _method(result) in (None, METHOD_BHT_CONSISTENCY):
        return ""
    fitted = {"real": result.ridge.z_real_fit, "imag": result.ridge.z_imag_fit}
    return next((UNDETERMINED_PART_NOTES[part] for part in parts if np.all(np.isnan(fitted[part]))), "")


def _note(ax, text):
    """Say above the axes why the view lacks its fitted curve; the data stay in view below it."""
    ax.set_title(text, fontsize="small", color="0.35")  # small: it fits above the narrowest plot panel


def _legend(ax, **kwargs):
    # A white box without a border: the grid lines stop at the labels instead of running through them.
    if any(not line.get_label().startswith("_") for line in ax.get_lines()):
        ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, **kwargs)


def plot_nyquist(ax, data):
    """Draw the Nyquist plot of the data and, after a run, the fitted impedance.

    A fit of one part (Im Data, or Re Data with a series inductance) has no
    curve here; a note above the axes says why.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    data : EIS_object or result
        Spectrum, optionally with a result, or a run result.
    """
    result, _freq, z = _unpack(data)
    note = _undetermined_note(result)
    fits = [] if note else _fits(result)
    for label, color, fit in fits:
        ax.plot(fit.real, -fit.imag, color, label=label, linewidth=3 if label else 2)
    ax.plot(z.real, -z.imag, "or")
    _legend(ax, loc="upper left")
    ax.set_xlabel(_in_unit(Z_REAL_LABEL, data))
    ax.set_ylabel(_in_unit(Z_IMAG_LABEL, data))
    if note:
        _note(ax, note)
    _square_nyquist_axes(ax, np.concatenate([z, *(fit for _, _, fit in fits)]))


def _square_nyquist_axes(ax, z):
    """Square box with one ohm scale, one tick step and one power-of-ten label factor on both axes."""
    from matplotlib.ticker import MaxNLocator, MultipleLocator

    points = np.column_stack([z.real, -z.imag])
    points = points[np.all(np.isfinite(points), axis=1)]
    span = float(np.max(np.ptp(points, axis=0))) if points.size else 0.0
    if not span > 0.0:
        ax.ticklabel_format(axis="both", style="sci", scilimits=(0, 0))
        ax.axis("equal")
        return
    # Both axes get the longer data range plus 5 % on each side, starting just below their own data.
    side, lower = 1.1 * span, points.min(axis=0) - 0.05 * span
    ax.set_xlim(lower[0], lower[0] + side)
    ax.set_ylim(lower[1], lower[1] + side)
    ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(0.0, side)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(float(ticks[1] - ticks[0])))
    # Plain numbers from 0.01 to 9999; beyond that one factor 10^power for both axes, so equal steps
    # also read as equal numbers.
    power = int(np.floor(np.log10(np.max(np.abs([*ax.get_xlim(), *ax.get_ylim()])))))
    if -2 <= power <= 3:
        ax.ticklabel_format(axis="both", style="plain", useOffset=False)
    else:
        ax.ticklabel_format(axis="both", style="sci", scilimits=(power, power), useOffset=False)
    ax.set_aspect("equal", adjustable="box")


def plot_bode(ax, data, part="magnitude"):
    """Draw one impedance component against frequency.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    data : EIS_object or result
        Spectrum, optionally with a result, or a run result.
    part : {"magnitude", "phase", "real", "imag"}
        Component: ``|Z|``, phase in degrees, ``Z'`` or ``-Z''``; another value raises ValueError. For a BHT
        result the real and imaginary views add the 3-sigma Hilbert band.
        A fit of one part draws the part it determined; a view that needs
        the other part shows the data with a note above the axes.
    """
    if part not in BODE_PARTS:
        raise ValueError(f"part must be one of {tuple(BODE_PARTS)}, not {part!r}")
    value, ylabel = BODE_PARTS[part]
    result, freq, z = _unpack(data)
    if _method(result) == METHOD_BHT_CONSISTENCY and part in ("real", "imag"):
        centre = value(_complex(result.mu_Z_H_re_agm, result.mu_Z_H_im_agm))
        band = 3 * (result.band_re_agm if part == "real" else result.band_im_agm)
        ax.fill_between(freq, centre - band, centre + band, facecolor="lightgrey")
    # The magnitude and the phase need both parts of the fit.
    note = _undetermined_note(result, (part,) if part in ("real", "imag") else ("real", "imag"))
    for label, color, fit in [] if note else _fits(result):
        ax.semilogx(freq, value(fit), color, label=label, linewidth=3)
    ax.semilogx(freq, value(z), "or")
    _legend(ax, loc="upper left")
    ax.set_xlim([freq.min(), freq.max()])
    ax.set_xlabel(FREQ_LABEL)
    ax.set_ylabel(_in_unit(ylabel, data))
    if note:
        _note(ax, note)


def plot_residuals(ax, data, part="real"):
    """Draw the fit residuals of the real or imaginary part; nothing without a usable result.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    data : EIS_object or result
        Spectrum with a result, or a run result.
    part : {"real", "imag"}
        Residual component; another value raises ValueError. For BHT these are the Hilbert residuals with their 3-sigma band.
        A part that a fit of the other part does not determine has no residual: a note says why.
    """
    if part not in ("real", "imag"):
        raise ValueError(f"part must be one of ('real', 'imag'), not {part!r}")
    result, freq, _z = _unpack(data)
    method = _method(result)
    if method is None:
        return
    note = _undetermined_note(result, (part,))
    if note:
        ax.text(0.5, 0.5, note, ha="center", va="center", wrap=True, transform=ax.transAxes)
        ax.axis("off")
        return
    real = part == "real"
    if method == METHOD_BHT_CONSISTENCY:
        band = 3 * (result.band_re_agm if real else result.band_im_agm)
        ax.fill_between(freq, -band, band, facecolor="lightgrey")
        residual = result.res_H_re if real else result.res_H_im
        ylabel = (
            r"$(R_\infty + Z^{\prime}_\mathrm{H} - Z^{\prime}_\mathrm{exp})$ / Ω"
            if real
            else r"$(\omega L_0 + Z^{\prime\prime}_\mathrm{H} - Z^{\prime\prime}_\mathrm{exp})$ / Ω"
        )
        # The band sets the scale, but a residual outside it, an inconsistent point, stays in view.
        y_max = np.max(np.concatenate((band, np.abs(residual))))
    else:
        simple = result.ridge
        residual = simple.residual_real if real else simple.residual_imag
        ylabel = (
            r"$(Z^{\prime}_\mathrm{DRT} - Z^{\prime}_\mathrm{exp})$ / Ω"
            if real
            else r"$(Z^{\prime\prime}_\mathrm{DRT} - Z^{\prime\prime}_\mathrm{exp})$ / Ω"
        )
        y_max = np.max(np.abs(residual))
    ax.semilogx(freq, residual, "or")
    ax.set_xlabel(FREQ_LABEL)
    ax.set_ylabel(_in_unit(ylabel, data))
    ax.set_xlim([freq.min(), freq.max()])
    if np.isfinite(y_max) and y_max > 0:
        ax.set_ylim([-1.1 * y_max, 1.1 * y_max])
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))


def _check_window_markers(window_markers):
    if window_markers not in WINDOW_MARKER_OPTIONS:
        raise ValueError(f"window_markers must be one of {WINDOW_MARKER_OPTIONS}, not {window_markers!r}")


def _draw_window_markers(ax, freq, window_markers):
    """Mark both ends of the chosen windows with thin vertical lines and widen x to show every marker.

    ``window_markers`` is one of :data:`WINDOW_MARKER_OPTIONS`; ``None`` draws nothing.
    """
    if window_markers is None:
        return
    windows = WINDOW_MARKER_STYLES if window_markers == "both" else [window_markers]
    ends = []
    for window in windows:
        divisor, label, style = WINDOW_MARKER_STYLES[window]
        window_ends = 1 / (divisor * np.array([np.max(freq), np.min(freq)]))
        for i, tau in enumerate(window_ends):
            ax.axvline(tau, color="0.35", linestyle=style, linewidth=1, label=label if i == 0 else "_nolegend_")
        ends.extend(window_ends)
    # A marker past the curves (1/(2 pi f_max) lies 0.8 decades below the legacy grid 1/f) widens the range.
    pad = 10**WINDOW_MARKER_PAD_DECADES
    lower, upper = ax.get_xlim()
    ax.set_xlim([min(lower, min(ends) / pad), max(upper, max(ends) * pad)])
    _legend(ax)


def plot_peaks(ax, data, window_markers=None):
    """Draw the DRT of a peak analysis with each fitted peak (or the combined fit); nothing for any other input.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    data : EIS_object or result
        Peak-analysis result; the data alone or another result draws nothing, as in :func:`plot_drt`.
    window_markers : {None, "1/f", "1/(2pi f)", "both"}, optional
        Mark the ends of the window ``[1/f_max, 1/f_min]``, of
        ``[1/(2 pi f_max), 1/(2 pi f_min)]`` or of both with vertical lines,
        listed in the legend; the x range widens to show them. ``None`` draws
        no markers.
    """
    _check_window_markers(window_markers)
    result = _unpack(data)[0]
    if _method(result) != METHOD_PEAK_ANALYSIS:
        return
    tau, gamma = result.simple.out_tau, result.simple.gamma
    ax.semilogx(tau, gamma, color="black", linewidth=3)
    if result.options.peak_method == "separate":
        fits = tuple(result.component_curves)
        for i, fit in enumerate(fits):
            ax.semilogx(tau, fit, color=PEAK_FIT_COLORS[i % len(PEAK_FIT_COLORS)], linewidth=3)
    else:
        fits = (result.gamma_fit_tot,)
        ax.semilogx(tau, result.gamma_fit_tot, color="green", linewidth=3)
    # The fitted peaks can rise above the DRT they fit: the limits take every drawn curve.
    _label_drt(ax, tau, gamma, *fits, unit=result.impedance_unit)
    _draw_window_markers(ax, result.simple.frequency, window_markers)


def _label_drt(ax, tau, *curves, unit="Ω"):
    """Label the DRT axes; y spans 0 to 1.1 times the largest finite value of ``curves``, or 0 to 1.1."""
    values = np.concatenate([np.asarray(c, dtype=float).ravel() for c in curves])
    values = values[np.isfinite(values)]
    y_max = float(values.max()) if values.size and values.max() > 0 else 1.0
    ax.set_xlabel(TAU_LABEL)
    ax.set_ylabel(GAMMA_LABEL[: -len("Ω")] + unit)
    ax.set_ylim([0, 1.1 * y_max])
    ax.set_xlim([np.min(tau), np.max(tau)])


def plot_drt(ax, data, window_markers=None):
    """Draw the DRT of a Simple, Bayesian or peak-analysis run.

    A Bayesian run adds the credible band and the posterior mean; a BHT run,
    which estimates no DRT, draws an explanatory note; no result draws nothing.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    data : EIS_object or result
        Spectrum with a result, or a run result.
    window_markers : {None, "1/f", "1/(2pi f)", "both"}, optional
        Mark the ends of the window ``[1/f_max, 1/f_min]``, of
        ``[1/(2 pi f_max), 1/(2 pi f_min)]`` or of both with vertical lines,
        listed in the legend; the x range widens to show them. ``None`` draws
        no markers. A view without a DRT draws none either.
    """
    _check_window_markers(window_markers)
    result = _unpack(data)[0]
    method = _method(result)
    if method == METHOD_BHT_CONSISTENCY:
        ax.set_title("BHT does not estimate a DRT")
        note = BHT_NO_DRT_NOTE.replace("; ", ";\n").replace(". ", ".\n")
        ax.text(0.5, 0.5, note, ha="center", va="center", wrap=True, transform=ax.transAxes)
        ax.axis("off")
    elif method == METHOD_PEAK_ANALYSIS:
        plot_peaks(ax, result, window_markers)
    elif method == METHOD_BAYESIAN:
        tau, gamma = result.out_tau, result.simple.gamma
        ax.fill_between(tau, result.lower_bound, result.upper_bound, facecolor="lightgrey")
        ax.semilogx(tau, gamma, color="black", label="MAP", linewidth=3)
        ax.semilogx(tau, result.mean, color="blue", label="mean", linewidth=3)
        ax.semilogx(tau, result.lower_bound, color="black", linewidth=1)
        ax.semilogx(tau, result.upper_bound, color="black", linewidth=1)
        _legend(ax)
        # Equal-tail bounds can exclude the mean; keep every curve inside the limits.
        _label_drt(ax, tau, result.upper_bound, result.mean, gamma, unit=result.impedance_unit)
        _draw_window_markers(ax, result.ridge.frequency, window_markers)
    elif method == METHOD_SIMPLE:
        ax.semilogx(result.out_tau, result.gamma, "k", linewidth=3)
        _label_drt(ax, result.out_tau, result.gamma, unit=result.impedance_unit)
        _draw_window_markers(ax, result.frequency, window_markers)


def plot_bht_scores(ax, data):
    """Draw the BHT consistency scores of both branches as percentage bars; nothing unless BHT succeeded.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    data : EIS_object or BHTConsistencyResult
        BHT result.
    """
    result = _unpack(data)[0]
    if _method(result) != METHOD_BHT_CONSISTENCY:
        return
    scores = result.scores

    def branch(suffix):
        return 100 * np.array(
            [*scores[f"s_res_{suffix}"][:3], *(scores[f"s_{k}_{suffix}"] for k in ("mu", "HD", "JSD"))]
        )

    x, width = np.arange(6), 0.35
    for offset, suffix, label, color in (
        (-width / 2, "re", "Real part", "#FB090B"),
        (width / 2, "im", "Imaginary part", "black"),
    ):
        values = branch(suffix)
        ax.bar(x + offset, values, width, label=label, color=color)
        # A shape score of a part without a relaxation signal is NaN: mark the missing bar.
        for position in x[np.isnan(values)]:
            ax.text(position + offset, 2, "n/a", ha="center", va="bottom", rotation=90, fontsize="small")
    ax.plot([-0.5, 5.5], [100, 100], "--k", linewidth=1.2, label="_nolegend_")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    ax.set_xlim([-0.5, 5.5])
    ax.set_ylim([0, 125])
    ax.set_xticks(x)
    ax.set_xticklabels(
        (r"$s_{1\sigma}$", r"$s_{2\sigma}$", r"$s_{3\sigma}$", r"$s_{\mu}$", r"$s_{\rm HD}$", r"$s_{\rm JSD}$")
    )
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Consistency metric")
    ax.set_ylabel("Score / %")
