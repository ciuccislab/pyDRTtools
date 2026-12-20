"""Diagnostics of the collocation grid of a ridge DRT.

A DRT peak at an end of the collocation grid, or a DRT that has not decayed at its fast end, may belong to a
process that the grid cuts off; extending the grid past the measured window (``tau_extension``) is the remedy, on
the fast side up to ``1/(2 pi f_max)``, the fastest time the data constrain. A grid that reaches it has no fast
remedy left: a longer grid trades resistance there against ``R_inf``, and the warnings report what moved without
naming a cause. A process too weak for either sign shows in the grid comparison, a refit on the grid continued past
both ends.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks

from . import rbf_kernels, ridge_core
from .exceptions import SolverError
from .options import (
    DEFAULT_TAU_EXTENSION,
    DEFAULT_TAU_MODE,
    LEGACY_GRID,
    MAX_COLLOCATION_NODES,
    MAX_TAU_EXTENSION_DECADES,
    data_parts,
)
from .results import GridSensitivity
from .spectrum import collocation_node_count


class CollocationGridWarning(Warning):
    """Warning of a grid diagnostic: the collocation grid may be too short for the DRT it holds.

    It derives from ``Warning`` itself, not ``RuntimeWarning``: filter it by this class or by its message.
    """


# A local maximum of gamma within this many basis FWHM (in ln tau) of the first or last collocation time is an
# edge peak.
EDGE_PEAK_FWHM_MULTIPLE = 2.0
# On a sparse grid two FWHM can span most of the grid; the reach is capped at this fraction of its span in ln tau.
EDGE_PEAK_MAX_SPAN_FRACTION = 0.25
# Local maxima whose prominence is below this fraction of the largest gamma are ripples, not peaks.
EDGE_PEAK_MIN_PROMINENCE = 0.05
# A DRT coefficient at the fastest collocation time of at least this fraction of the largest one has not decayed
# there: the fast end is flagged as an edge peak is, peak or not.
EDGE_LEVEL_MIN_FRACTION = 0.05
# The grid tau = 1/f stops log10(2 pi) = 0.798 decades short of 1/(2 pi f_max), the fastest time the data constrain.
# A flagged fast end below this extension is extended to it, log10(2 pi) rounded up to one decimal: the whole steps
# that collocation_tau adds then cover the gap with a margin of 0.002 decades, at any point density.
ANGULAR_GAP_DECADES = math.ceil(10.0 * math.log10(2.0 * math.pi)) / 10.0
# A grid whose fastest collocation time lies at most this many decades slower than 1/(2 pi f_max) reaches that band
# limit: the margin by which ANGULAR_GAP_DECADES exceeds log10(2 pi), 0.0018 decades, which also covers the roundoff
# of a grid built at the limit; far below one grid step.
BAND_LIMIT_TOLERANCE_DECADES = ANGULAR_GAP_DECADES - math.log10(2.0 * math.pi)
# Above this fraction of the polarization resistance outside the measured window, the series elements
# (fast side) or the low-frequency resistance (slow side) are weakly determined, at the same order.
EXTRAPOLATED_FRACTION_THRESHOLD = 0.05
# The ridge solution is re-solved at lambda divided and multiplied by this factor (lambda_sensitivity).
LAMBDA_SENSITIVITY_FACTOR = 10.0
# Above this fraction of the polarization resistance, the spread of R_inf over the three lambdas warns.
LAMBDA_SENSITIVITY_R_INF_FRACTION = 0.05
# Maxima of the three lambda-sensitivity fits count from this prominence, as a fraction of the largest gamma of each
# fit, an end value included.
LAMBDA_SENSITIVITY_PEAK_MIN_PROMINENCE = 0.005
# A peak of the selected-lambda fit whose nearest peak at lambda / 10 or at 10 lambda lies farther than this many
# decades is unstable: the regularization moves it.
LAMBDA_SENSITIVITY_PEAK_SHIFT_DECADES = 0.1
# A peak farther than this many decades is no match: the peak is absent at that lambda, and unstable.
LAMBDA_SENSITIVITY_PEAK_MATCH_DECADES = 0.5
# The grid comparison continues the grid of a run by this many decades on each side (at most up to
# MAX_TAU_EXTENSION_DECADES) and solves it again at the same lambda and basis width.
GRID_CHECK_DECADES = 1.0
# Maxima of the grid comparison count from this prominence, as a fraction of the largest gamma, an end value included.
# Low on purpose: the first-node peak of a weak cut-off process reaches only 0.005 (C10 under mGCV); the moved
# fraction, not the prominence, keeps ripples from warning.
GRID_CHECK_PEAK_MIN_PROMINENCE = 0.002
# A refit that moves at least this share of its polarization resistance past the fast end warns.
GRID_CHECK_WARN_FRACTION = 0.05
# From this share the fast end is noted, and warns when its fastest peak moved too.
GRID_CHECK_NOTE_FRACTION = 0.005
# At the band limit the note calls the fastest peak unresolved only when that peak stands for at least this share of
# the polarization resistance (GridSensitivity.fast_peak_share). Measured on the default grid: the weak targets of
# Boundary20 C10 and C12 to C14 at lambda = 1e-3 hold 0.98 to 1.01 %; the first-node ripples of the bundled spectra
# at the API defaults at most 0.44 % (1ZARC.csv 0.07 %); C14 at 1e-5 and under mGCV, its target split in two
# maxima, 0.50 %. The threshold leaves a factor of about 1.4 to either side.
BAND_LIMIT_PEAK_MIN_SHARE = 0.007
# A fastest peak that moved by more than this many decades in the refit makes a noted fast end warn.
GRID_CHECK_PEAK_SHIFT_DECADES = 0.1
# The refit keeps the basis width: its epsilon equals the run's to this relative tolerance (the roundoff of a mean log
# spacing), or there is no comparison.
GRID_CHECK_EPSILON_RTOL = 1e-9
# A DRT whose largest |gamma| lies below this fraction of the largest |Z| of the data is zero to working precision:
# the rounding noise of a purely resistive spectrum is 1e-15 of it. The grid and peak diagnostics skip such a DRT.
# The weakest DRT of the test suite, Boundary20 C11, has a largest gamma of 1.09 times its largest |Z|.
ZERO_DRT_FRACTION = 1e-9
# The sentence a lambda fallback adds when the fast end of the final fit is flagged on a grid short of the band limit.
# The unit of a resistance in the notes and warnings of Ω data, and of data without a unit; resistance_unit spells
# that of area-specific data.
RESISTANCE_UNIT = "Ohm"
FALLBACK_GRID_MESSAGE = (
    "The lambda selection fell back, or refused its fallback, and the fast end of the collocation grid is flagged: a "
    "collocation grid that stops short of a fast process also sends GCV, mGCV, rGCV and kf to the lower end of the "
    "lambda interval, so select lambda again after the grid is extended."
)


def is_default_or_legacy_grid(options) -> bool:
    """Whether ``options`` collocate on the default grid (``tau_mode="1/(2pi f)"``, ``tau_extension=(0, 0.8)``)
    or on the legacy grid (``"1/f"``, ``(0, 0)``): both reach about 0.8 decade past ``1/(2 pi f_min)``."""
    if options.tau_grid is not None:
        return False
    grid = (options.tau_mode, tuple(float(decades) for decades in options.tau_extension))
    return grid in ((DEFAULT_TAU_MODE, DEFAULT_TAU_EXTENSION), (LEGACY_GRID["tau_mode"], LEGACY_GRID["tau_extension"]))


def resistance_unit(impedance_unit) -> str:
    """The unit of a resistance in the notes and warnings of data in ``impedance_unit``
    (:attr:`~pyDRTtools.spectrum.EIS_object.impedance_unit`), in the words of the GUI: "Ohm" for Ω data and data
    without a unit or with a unit that is not a non-empty string, "Ohm cm²" for Ω cm²."""
    if not isinstance(impedance_unit, str) or not impedance_unit:
        return RESISTANCE_UNIT
    return impedance_unit.replace("Ω", RESISTANCE_UNIT)


def is_zero_drt(gamma, z) -> bool:
    """Whether the DRT ``gamma`` is zero to working precision: its largest magnitude lies below
    :data:`ZERO_DRT_FRACTION` of the largest ``|z|`` of the data. False for a DRT that is not finite."""
    largest = float(np.max(np.abs(np.asarray(gamma, dtype=float)), initial=0.0))
    return bool(largest < ZERO_DRT_FRACTION * float(np.max(np.abs(np.asarray(z)), initial=0.0)))


def zero_drt_note(gamma, z, unit=RESISTANCE_UNIT) -> str:
    """The run note of a DRT that :func:`is_zero_drt`: the grid and peak diagnostics are skipped. ``unit`` is the
    unit of ``gamma`` and ``z`` (:func:`resistance_unit`)."""
    largest = float(np.max(np.abs(np.asarray(gamma, dtype=float)), initial=0.0))
    return (
        f"The DRT is zero to working precision: its largest value, {largest:.3g} {unit}, is below {ZERO_DRT_FRACTION:g} "
        f"of the largest |Z| of the data ({float(np.max(np.abs(np.asarray(z)))):.4g} {unit}), so R_inf and L describe "
        "the spectrum. The grid and peak diagnostics (edge peaks, end level, extrapolated fractions, the grade of the "
        "grid comparison, peak stability, R_inf spread) are skipped."
    )


def basis_fwhm_log_tau(rbf_type, epsilon, tau) -> float:
    """Full width at half maximum of one basis function in ``ln tau``.

    An RBF has the FWHM of :func:`~pyDRTtools.rbf_kernels.rbf_eval` at ``epsilon``; a PWL hat function is one
    grid step wide at half height, taken as the mean step of ``ln tau``.
    """
    if rbf_type == "PWL":
        return float(np.mean(np.abs(np.diff(np.log(np.asarray(tau, dtype=float))))))
    return float(rbf_kernels._rbf_fwhm_coefficient(rbf_type) / epsilon)


def edge_peak_reach(tau, fwhm) -> tuple[float, bool]:
    """Distance in ``ln tau`` from a grid end within which a peak is an edge peak, and whether the cap set it.

    The reach is :data:`EDGE_PEAK_FWHM_MULTIPLE` times ``fwhm``, at most :data:`EDGE_PEAK_MAX_SPAN_FRACTION`
    of the span of ``ln tau``.
    """
    log_tau = np.log(np.asarray(tau, dtype=float))
    by_fwhm = EDGE_PEAK_FWHM_MULTIPLE * fwhm
    cap = EDGE_PEAK_MAX_SPAN_FRACTION * float(log_tau.max() - log_tau.min())
    return min(by_fwhm, cap), cap < by_fwhm


def _log_maxima(out_tau, gamma, min_prominence) -> np.ndarray:
    """``ln`` of the times of the local maxima of ``gamma`` on ``out_tau`` with a prominence of at least
    ``min_prominence`` times the largest ``gamma``, an end value higher than its neighbour included.

    Empty for a DRT that is not finite or has no positive value.
    """
    gamma = np.asarray(gamma, dtype=float)
    if gamma.size == 0 or not np.all(np.isfinite(gamma)) or not gamma.max() > 0.0:
        return np.zeros(0)
    # Pads below every value make an end value higher than its neighbour a local maximum.
    pad = gamma.min() - gamma.max()
    positions, _ = find_peaks(np.concatenate(([pad], gamma, [pad])), prominence=min_prominence * gamma.max())
    return np.log(np.asarray(out_tau, dtype=float))[positions - 1]


def edge_peaks(out_tau, gamma, tau, fwhm) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the relaxation times of the peaks of ``gamma`` near the fast and the slow end of ``tau``.

    A peak is a local maximum of ``gamma`` on ``out_tau``, an end value higher than its neighbour included,
    with a prominence of at least :data:`EDGE_PEAK_MIN_PROMINENCE` times the largest ``gamma``. It is near an
    end when it lies within :func:`edge_peak_reach` (in ``ln tau``) of the smallest or largest collocation
    time, or beyond it. A peak counts at the nearer end only. A DRT that is not finite or has no positive value
    has no peaks.
    """
    log_peaks = _log_maxima(out_tau, gamma, EDGE_PEAK_MIN_PROMINENCE)
    log_tau = np.log(np.asarray(tau, dtype=float))
    low, high = log_tau.min(), log_tau.max()
    reach, _ = edge_peak_reach(tau, fwhm)
    nearer_fast = log_peaks - low <= high - log_peaks
    fast = tuple(float(np.exp(p)) for p, near in zip(log_peaks, nearer_fast) if near and p <= low + reach)
    slow = tuple(float(np.exp(p)) for p, near in zip(log_peaks, nearer_fast) if not near and p >= high - reach)
    return fast, slow


def edge_level(x, tau) -> tuple[float, float]:
    """End shares ``(fast, slow)``: the DRT coefficient of the fastest and of the slowest collocation time over the
    largest DRT coefficient.

    ``x`` holds the DRT coefficients of the collocation times ``tau``, without the series R/L entries; for PWL
    they are the DRT values at the nodes. ``(0, 0)`` when no coefficient is positive, NaN when one is not finite.
    """
    x = np.asarray(x, dtype=float)
    tau = np.asarray(tau, dtype=float)
    if x.size == 0:
        return 0.0, 0.0
    if not np.all(np.isfinite(x)):
        return float("nan"), float("nan")
    largest = float(x.max())
    if not largest > 0.0:
        return 0.0, 0.0
    return float(x[np.argmin(tau)]) / largest, float(x[np.argmax(tau)]) / largest


def band_limit_tau(freq) -> float:
    """``1/(2 pi f_max)``, the fastest relaxation time the data constrain: the fast limit of the measured band."""
    return float(1.0 / (2.0 * np.pi * np.max(np.asarray(freq, dtype=float))))


def reaches_band_limit(tau, freq) -> bool:
    """Whether the collocation grid ``tau`` reaches the fast limit of the band of ``freq``: its fastest time is at
    or below ``1/(2 pi f_max)``, within :data:`BAND_LIMIT_TOLERANCE_DECADES`.

    True for the default grid, for ``tau_mode="1/(2pi f)"`` and for the grid ``1/f`` extended by
    :data:`ANGULAR_GAP_DECADES` or more; false for the legacy grid. A custom ``tau_grid`` is judged the same way.
    """
    tau = np.asarray(tau, dtype=float)
    if tau.size == 0 or np.size(freq) == 0:
        return False
    return bool(np.log10(tau.min() / band_limit_tau(freq)) <= BAND_LIMIT_TOLERANCE_DECADES)


def _reaches_angular_gap(fast, tau_extension, tau_mode) -> bool:
    """Whether a flagged ``fast`` end of the grid ``tau = 1/f`` is extended to :data:`ANGULAR_GAP_DECADES` rather
    than by one decade: its fast extension is still below that."""
    return bool(fast) and tau_mode == "1/f" and float(tau_extension[0]) < ANGULAR_GAP_DECADES


def suggested_tau_extension(
    fast, slow, tau_extension, custom_grid=False, tau_mode="1/f", band_limit=False
) -> tuple[float, float] | None:
    """The ``tau_extension`` that moves each flagged grid end (an edge peak, or the fast level of
    :func:`edge_level`) one decade out (at most ``MAX_TAU_EXTENSION_DECADES``), or ``None`` when that changes
    nothing: without a flagged end, on a ``custom_grid`` or at that limit.

    On the grid of ``tau_mode="1/f"`` a flagged fast end extended by less than :data:`ANGULAR_GAP_DECADES` gets that
    extension instead, which reaches ``1/(2 pi f_max)``: past it, basis functions trade against ``R_inf``. On a grid
    that reaches it already (``band_limit``, :func:`reaches_band_limit`) a flagged fast end adds nothing.
    """
    if band_limit:
        fast = False
    if not (fast or slow) or custom_grid:
        return None
    suggested = tuple(
        float(min(decades + bool(flagged), MAX_TAU_EXTENSION_DECADES))
        for decades, flagged in zip(tau_extension, (fast, slow))
    )
    if _reaches_angular_gap(fast, tau_extension, tau_mode):
        suggested = (ANGULAR_GAP_DECADES, suggested[1])
    return None if suggested == tuple(float(decades) for decades in tau_extension) else suggested


def band_limit_sentence(resistance=None, peak=True, unit=RESISTANCE_UNIT) -> str:
    """The closing sentences of a flagged fast end on a grid that reaches ``1/(2 pi f_max)``, which the opening of
    the warning (:func:`edge_peak_message`) names with its value.

    They report what was measured and name no cause: ``R_inf`` of the run and of the refit of the grid comparison,
    then that the data fix neither ``R_inf`` nor the position of the fastest peak (``peak``) or the fast end of a
    DRT that has not decayed there (``peak=False``), then the possible causes (a broad relaxation tail, truncation of
    the measured band at ``f_max`` with resistance moved into ``R_inf``, or a fast process at or beyond the limit that
    the data do not resolve) and that measuring to higher frequencies tells them apart.

    ``resistance`` is ``(run, refit)``: ``R_inf`` of the run and of the refit of the grid comparison (``None``
    when it did not run, or when the warning quotes the comparison, which gives both); a value that is ``None`` or
    not finite is left out. ``unit`` is their unit (:func:`resistance_unit`).
    """
    quoted = [
        f"{value:.4g} {unit} {where}"
        for value, where in zip(resistance or (), ("in this run", "in the refit of the grid comparison"))
        if value is not None and np.isfinite(value)
    ]
    measured = f"R_inf is {' and '.join(quoted)}. " if quoted else ""
    fast_end = "the position of the fastest peak" if peak else "the fast end of the DRT"
    return (
        f"{measured}The grid already reaches 1/(2 pi f_max), the fastest time the data constrain, so the data fix "
        f"neither R_inf nor {fast_end}. Possible causes are a broad relaxation tail, truncation of the measured band "
        "at f_max with resistance moved into R_inf, or a fast process at or beyond 1/(2 pi f_max) that the data do not "
        "resolve; measuring to higher frequencies tells them apart."
    )


def _remedy(
    fast,
    slow,
    tau_extension,
    custom_grid=False,
    tau_mode="1/f",
    band_limit=None,
    resistance=None,
    peak=True,
    unit=RESISTANCE_UNIT,
) -> str:
    """The closing sentence of a grid warning: the ``tau_extension`` of :func:`suggested_tau_extension`, or for a
    fast end on a grid that reaches ``band_limit`` the :func:`band_limit_sentence` (of a ``peak`` there or not),
    then the remedy of the slow end. ``unit`` is that of ``resistance``."""
    if fast and band_limit is not None:
        text = band_limit_sentence(resistance, peak, unit)
        if not slow:
            return text
        suggested = suggested_tau_extension(False, slow, tau_extension, custom_grid, tau_mode)
        if custom_grid:
            slow_remedy = "Widen tau_grid on the slower side."
        elif suggested is None:
            slow_remedy = (
                f"tau_extension is already at its {MAX_TAU_EXTENSION_DECADES:g}-decade limit on the slower side."
            )
        else:
            slow_remedy = f"Extend the grid on the slower side with tau_extension=({suggested[0]:g}, {suggested[1]:g})."
        return f"{text} {slow_remedy}"
    suggested = suggested_tau_extension(fast, slow, tau_extension, custom_grid, tau_mode)
    side = " and ".join(name for name, flagged in (("faster", fast), ("slower", slow)) if flagged)
    if custom_grid:
        return f"Widen tau_grid on the {side} side."
    if suggested is None:
        return f"tau_extension is already at its {MAX_TAU_EXTENSION_DECADES:g}-decade limit there."
    remedy = f"Extend it with tau_extension=({suggested[0]:g}, {suggested[1]:g})"
    if _reaches_angular_gap(fast, tau_extension, tau_mode):
        return f"{remedy}: the grid then reaches 1/(2 pi f_max), the fastest time the data constrain."
    return f"{remedy}."


def edge_peak_message(
    fast,
    slow,
    tau,
    tau_extension,
    fwhm,
    custom_grid=False,
    fast_level=None,
    comparison=None,
    tau_mode="1/f",
    band_limit=None,
    resistance=None,
    unit=RESISTANCE_UNIT,
) -> str:
    """The warning of :func:`edge_peaks` peaks, with the ``tau_extension`` of :func:`suggested_tau_extension`.

    ``fast_level``, the fast end share of :func:`edge_level`, flags the fast end without a peak there: the
    warning then says that the DRT has not decayed at the fastest collocation time. On a ``custom_grid``
    (``tau_grid``) the remedy is to widen that grid instead. ``comparison``, the sentence of
    :func:`grid_sensitivity_sentence`, goes before the remedy, so that one warning covers the fast end.
    ``tau_mode`` is the node rule of the grid. ``band_limit``, ``1/(2 pi f_max)`` when the grid reaches it
    (:func:`reaches_band_limit`), gives a flagged fast end its own opening, a DRT that peaks, or has not decayed, at
    the fast limit of the measured band, and replaces its remedy by :func:`band_limit_sentence`, which quotes
    ``resistance``, ``R_inf`` of the run and of the comparison's refit, unless ``comparison`` quotes both already,
    in ``unit`` (:func:`resistance_unit`).
    """
    tau = np.asarray(tau, dtype=float)
    _, capped = edge_peak_reach(tau, fwhm)
    if capped:
        within = f"within {EDGE_PEAK_MAX_SPAN_FRACTION:g} of the grid span in ln tau"
    else:
        within = f"within {EDGE_PEAK_FWHM_MULTIPLE:g} basis FWHM"
    parts = {}
    for peaks, end, kind in ((fast, tau.min(), "fastest"), (slow, tau.max(), "slowest")):
        if peaks:
            at = ", ".join(f"{value:.3g}" for value in peaks)
            parts[kind] = f"tau = {at} s, {within} of the {kind} collocation time ({end:.3g} s)"
    level = None
    if fast_level is not None:
        level = f"{100 * fast_level:.1f} % of the largest (at least {100 * EDGE_LEVEL_MIN_FRACTION:g} %)"
    flagged_fast = bool(fast) or fast_level is not None
    evidence = f" {comparison}" if comparison else ""
    # The comparison's sentence gives R_inf of the run and of the refit already.
    resistance = None if comparison else resistance
    remedy = _remedy(
        flagged_fast,
        slow,
        tau_extension,
        custom_grid,
        tau_mode,
        band_limit,
        resistance,
        peak="fastest" in parts,
        unit=unit,
    )
    if flagged_fast and band_limit is not None:
        # Nothing is cut off on the fast side: the DRT is high at the limit of what the data constrain.
        limit = f"the fast limit of the measured band, 1/(2 pi f_max) = {band_limit:.3g} s"
        if "fastest" in parts:
            opening = f"The DRT peaks at {limit}: at {parts['fastest']}."
        else:
            opening = (
                f"The DRT has not decayed at {limit}: at the fastest collocation time ({tau.min():.3g} s) its "
                f"coefficient is {level}."
            )
        if slow:
            opening += f" It also peaks at {parts['slowest']}: the collocation grid may cut off a slower process."
        return f"{opening}{evidence} {remedy}"
    statements = [f"peaks at {' and at '.join(parts.values())}"] if parts else []
    if level is not None:
        statements.append(
            f"has not decayed at the fastest collocation time ({tau.min():.3g} s), where its coefficient is {level}"
        )
    side = " and ".join(name for name, flagged in (("faster", flagged_fast), ("slower", slow)) if flagged)
    return f"The DRT {', and '.join(statements)}: the collocation grid may cut off a {side} process.{evidence} {remedy}"


def _resistance_weights(rbf_type, tau) -> np.ndarray:
    """Polarization resistance of each basis function per unit coefficient, up to a common factor.

    Every RBF has the same integral over ``ln tau``; a PWL hat function has the mean of its two adjacent steps,
    half a step at an end.
    """
    if rbf_type != "PWL":
        return np.ones(np.size(tau))
    steps = np.abs(np.diff(np.log(np.asarray(tau, dtype=float))))
    return 0.5 * (np.concatenate(([0.0], steps)) + np.concatenate((steps, [0.0])))


def _fraction_outside(x, tau, rbf_type, fastest, slowest) -> tuple[float, float]:
    """Fractions ``(fast, slow)`` of the polarization resistance of basis functions centred outside ``[fastest, slowest]``.

    NaN when the polarization resistance is not positive and finite.
    """
    x = np.asarray(x, dtype=float)
    tau = np.asarray(tau, dtype=float)
    resistance = _resistance_weights(rbf_type, tau) * x
    total = float(np.sum(resistance))
    if not (np.isfinite(total) and total > 0.0):
        return float("nan"), float("nan")
    fast = float(np.sum(resistance[tau < fastest])) / total
    slow = float(np.sum(resistance[tau > slowest])) / total
    return fast, slow


def extrapolated_fraction(x, tau, freq, rbf_type) -> tuple[float, float]:
    """Fractions ``(fast, slow)`` of the polarization resistance outside the measured window.

    ``fast`` is the share of the basis functions centred faster than ``1/(2 pi f_max)``, ``slow`` of those
    centred slower than ``1/(2 pi f_min)``. NaN when the polarization resistance is not positive and finite.
    """
    freq = np.asarray(freq, dtype=float)
    return _fraction_outside(x, tau, rbf_type, 1.0 / (2.0 * np.pi * freq.max()), 1.0 / (2.0 * np.pi * freq.min()))


def extension_fraction(x, tau, freq, rbf_type) -> tuple[float, float]:
    """Fractions ``(fast, slow)`` of the polarization resistance outside the measured grid ``tau = 1/f``.

    As :func:`extrapolated_fraction`, with the window ``[1/f_max, 1/f_min]``: on the grid ``1/f`` the share that
    ``tau_extension`` added, ``(0, 0)`` on the legacy grid. On the default grid ``1/(2 pi f)`` the fast entry is the
    share between ``1/(2 pi f_max)`` and ``1/f_max``.
    """
    freq = np.asarray(freq, dtype=float)
    return _fraction_outside(x, tau, rbf_type, 1.0 / freq.max(), 1.0 / freq.min())


def polarization_resistance(out_tau, gamma) -> float:
    """Integral of ``gamma`` over ``ln out_tau`` (trapezoidal), the polarization resistance of the DRT."""
    return abs(float(trapezoid(np.asarray(gamma, dtype=float), np.log(np.asarray(out_tau, dtype=float)))))


def lambda_sensitivity(prepared, solved, sigma_n, peaks=True) -> dict[str, tuple]:
    """``R_inf``, ``L`` and the peaks of the ridge solution ``solved`` and of ``prepared`` re-solved at ``lambda / 10``
    and ``10 lambda``, with the stability of the peaks of ``solved``.

    Returns ``{"lambda": (...), "R_inf": (...), "L": (...), "peaks": (...)}``, each ordered ``lambda / 10``,
    ``lambda``, ``10 lambda``, followed by the entries of :func:`peak_stability`. ``"peaks"`` holds the times of
    the local maxima of each ``gamma`` with a prominence of at least :data:`LAMBDA_SENSITIVITY_PEAK_MIN_PROMINENCE`
    times its largest value, an end value included; ``peaks=False`` leaves them empty, for a DRT that
    :func:`is_zero_drt`, whose maxima are rounding noise. The system is not re-assembled; only the ridge QP is
    solved again.
    """
    lambda_value = solved.lambda_value
    low, high = (
        ridge_core.solve_prepared_ridge(prepared, value, sigma_n)
        for value in (lambda_value / LAMBDA_SENSITIVITY_FACTOR, lambda_value * LAMBDA_SENSITIVITY_FACTOR)
    )
    solved = (low, solved, high)
    lambdas = tuple(float(s.lambda_value) for s in solved)
    peaks = tuple(
        tuple(float(t) for t in np.exp(_log_maxima(s.out_tau, s.gamma, LAMBDA_SENSITIVITY_PEAK_MIN_PROMINENCE)))
        if peaks
        else ()
        for s in solved
    )
    return {
        "lambda": lambdas,
        "R_inf": tuple(float(s.resistance) for s in solved),
        "L": tuple(float(s.inductance) for s in solved),
        "peaks": peaks,
        **peak_stability(peaks),
    }


def peak_stability(peaks) -> dict[str, tuple]:
    """The stability over lambda of the peaks of the selected-lambda fit.

    ``peaks`` holds the peak times at ``lambda / 10``, ``lambda`` and ``10 lambda``. Each peak at ``lambda`` is
    matched with the nearest peak (in ``log tau``) at the other two lambdas, if one lies within
    :data:`LAMBDA_SENSITIVITY_PEAK_MATCH_DECADES`. Returns, one entry per peak at ``lambda``:

    - ``"peak_neighbours"``: ``(tau at lambda / 10, tau, tau at 10 lambda)``, ``None`` where there is no match;
    - ``"peak_shift_decades"``: the distances of the two matches in decades, ``None`` where there is none;
    - ``"unstable_peaks"``: the times at ``lambda`` of the peaks with a match missing or farther than
      :data:`LAMBDA_SENSITIVITY_PEAK_SHIFT_DECADES`.

    A peak only at ``lambda / 10`` is not judged: less smoothing always shows more of them.
    """
    low, selected, high = (np.asarray(p, dtype=float) for p in peaks)
    neighbours, shifts, unstable = [], [], []
    for tau in selected:
        matches, distances = [], []
        for other in (low, high):
            distance = np.abs(np.log10(other / tau)) if other.size else np.zeros(0)
            nearest = int(np.argmin(distance)) if distance.size else None
            if nearest is not None and distance[nearest] <= LAMBDA_SENSITIVITY_PEAK_MATCH_DECADES:
                matches.append(float(other[nearest]))
                distances.append(float(distance[nearest]))
            else:
                matches.append(None)
                distances.append(None)
        neighbours.append((matches[0], float(tau), matches[1]))
        shifts.append(tuple(distances))
        if any(d is None or d > LAMBDA_SENSITIVITY_PEAK_SHIFT_DECADES for d in distances):
            unstable.append(float(tau))
    return {
        "peak_neighbours": tuple(neighbours),
        "peak_shift_decades": tuple(shifts),
        "unstable_peaks": tuple(unstable),
    }


def unstable_peak_notes(sensitivity) -> list[str]:
    """The note of the ``"unstable_peaks"`` of a :func:`lambda_sensitivity`, one for the run: how many of the peaks
    at the selected lambda are unstable, each with its time and its largest shift in decades or the lambda at which
    it vanishes. Empty when every peak is stable."""
    lambdas = sensitivity["lambda"]
    unstable = []
    for (_, tau, _), shifts in zip(sensitivity["peak_neighbours"], sensitivity["peak_shift_decades"]):
        if tau not in sensitivity["unstable_peaks"]:
            continue
        change = []
        moved = [shift for shift in shifts if shift is not None and shift > LAMBDA_SENSITIVITY_PEAK_SHIFT_DECADES]
        if moved:
            change.append(f"moves {max(moved):.2f} decades")
        if None in shifts:
            at = " and at ".join(where for where, shift in zip(("lambda / 10", "10 lambda"), shifts) if shift is None)
            change.append(f"vanishes at {at}")
        unstable.append(f"{tau:.3g} s ({', '.join(change)})")
    if not unstable:
        return []
    one = len(unstable) == 1
    return [
        f"Lambda sensitivity: {len(unstable)} of the {len(sensitivity['peak_neighbours'])} DRT peaks at lambda = "
        f"{lambdas[1]:.3g} {'moves' if one else 'move'} by more than {LAMBDA_SENSITIVITY_PEAK_SHIFT_DECADES:g} "
        f"decades or {'vanishes' if one else 'vanish'} (no peak within {LAMBDA_SENSITIVITY_PEAK_MATCH_DECADES:g} "
        f"decades) at lambda = {lambdas[0]:.3g} or {lambdas[2]:.3g}: {'; '.join(unstable)}. "
        f"{'Its position is' if one else 'Their positions are'} set by the regularization as much as by the data."
    ]


def lambda_sensitivity_summary(sensitivity) -> str:
    """One sentence on the peaks of a :func:`lambda_sensitivity`, as the run summaries give it.

    It counts the DRT peaks at ``lambda / 10``, ``lambda`` and ``10 lambda`` (so peaks that appear at less
    smoothing show in the counts) and names each of ``"unstable_peaks"`` with its match at the other two lambdas,
    ``absent`` where it vanishes. ``sensitivity`` is ``None`` when the re-solves failed, which a run note explains.
    """
    if sensitivity is None:
        return "Peak sensitivity: not computed, as the run notes say."
    low, selected, high = sensitivity["lambda"]
    counts = [len(peaks) for peaks in sensitivity["peaks"]]
    text = (
        f"Peak sensitivity: {counts[0]}, {counts[1]} and {counts[2]} DRT peaks at lambda/10 = {low:.3g}, "
        f"lambda = {selected:.3g} and 10 lambda = {high:.3g}"
    )
    if not counts[1]:
        return f"{text}."
    unstable = [
        f"{tau:.3g} s ({', '.join('absent' if match is None else f'{match:.3g} s' for match in (below, above))})"
        for below, tau, above in sensitivity["peak_neighbours"]
        if tau in sensitivity["unstable_peaks"]
    ]
    if not unstable:
        return (
            f"{text}; each peak at lambda lies within {LAMBDA_SENSITIVITY_PEAK_SHIFT_DECADES:g} decades of one at "
            "lambda/10 and at 10 lambda."
        )
    verbs = ("moves", "vanishes") if len(unstable) == 1 else ("move", "vanish")
    return (
        f"{text}; {len(unstable)} of the {counts[1]} at lambda {verbs[0]} by more than "
        f"{LAMBDA_SENSITIVITY_PEAK_SHIFT_DECADES:g} decades or {verbs[1]} (at lambda/10, 10 lambda): "
        f"{'; '.join(unstable)}."
    )


def lambda_sensitivity_message(sensitivity, polarization, unit=RESISTANCE_UNIT) -> str | None:
    """The warning when ``R_inf`` spreads over more than the threshold share of ``polarization``, else ``None``;
    ``unit`` is the unit of both (:func:`resistance_unit`).

    A NaN ``R_inf`` (an ``Im Data`` fit) or polarization resistance raises none.
    """
    r_inf = np.asarray(sensitivity["R_inf"], dtype=float)
    spread = float(np.max(r_inf) - np.min(r_inf))
    if not spread > LAMBDA_SENSITIVITY_R_INF_FRACTION * polarization:
        return None
    lambdas = ", ".join(f"{value:.3g}" for value in sensitivity["lambda"])
    values = ", ".join(f"{value:.3g}" for value in r_inf)
    return (
        f"R_inf = {values} {unit} at lambda = {lambdas}: its spread, {spread:.3g} {unit}, is "
        f"{100 * spread / polarization:.1f} % of the polarization resistance ({polarization:.3g} {unit}), above "
        f"{100 * LAMBDA_SENSITIVITY_R_INF_FRACTION:g} %. On this collocation grid the regularization, not the data, "
        "sets the split between R_inf and the fast end of the DRT."
    )


def extrapolated_fraction_messages(fraction, freq, *, slow_side=True) -> list[str]:
    """The warnings of the sides whose :func:`extrapolated_fraction` exceeds the threshold.

    ``slow_side=False`` leaves out the slow side, which a run on the default or the legacy grid reports with
    :func:`slow_mass_note` instead.
    """
    freq = np.asarray(freq, dtype=float)
    fast, slow = fraction
    messages = []
    if fast > EXTRAPOLATED_FRACTION_THRESHOLD:
        messages.append(
            f"{100 * fast:.1f} % of the polarization resistance is carried by basis functions centred faster than "
            f"1/(2 pi f_max) = {1 / (2 * np.pi * freq.max()):.3g} s: R_inf and L are weakly determined there, "
            "because fast mass a at time tau trades against a resistance a and an inductance a*tau "
            "(a/(1 + i omega tau) is about a - i omega a tau)."
        )
    if slow_side and slow > EXTRAPOLATED_FRACTION_THRESHOLD:
        messages.append(
            f"{100 * slow:.1f} % of the polarization resistance is carried by basis functions centred slower than "
            f"1/(2 pi f_min) = {1 / (2 * np.pi * freq.min()):.3g} s: the low-frequency resistance is weakly "
            "determined there, because slow mass a at time tau acts in the window as a series capacitance tau/a "
            "(a/(1 + i omega tau) is about a/(i omega tau))."
        )
    return messages


def slow_mass_note(extrapolated, extension, freq) -> str | None:
    """The note of a run on the default or the legacy grid whose slow :func:`extrapolated_fraction` exceeds the
    threshold, else ``None``.

    Both grids already reach 0.8 decades past ``1/(2 pi f_min)``, so this mass points to the spectrum, typically a
    diffusion or blocking element or a relaxation slower than the band, not to a grid too short. Both slow fractions
    are quoted: ``extrapolated`` and ``extension`` are the pairs of :func:`extrapolated_fraction` and
    :func:`extension_fraction`.
    """
    freq = np.asarray(freq, dtype=float)
    slow, slow_extension = extrapolated[1], extension[1]
    if not slow > EXTRAPOLATED_FRACTION_THRESHOLD:
        return None
    return (
        f"{100 * slow:.1f} % of the polarization resistance is carried by basis functions centred slower than "
        f"1/(2 pi f_min) = {1 / (2 * np.pi * freq.min()):.3g} s, and {100 * slow_extension:.1f} % slower than "
        f"1/f_min = {1 / freq.min():.3g} s. The impedance has not reached its low-frequency limit at f_min, as with a "
        "diffusion or blocking element (such as a Warburg element or a CPE) or a relaxation slower than the band; "
        "this is a property of the data, not of the collocation grid. The DRT there stands in for what lies below "
        "f_min, and the low-frequency resistance is not determined by the data."
    )


def grid_check_extension(tau_extension) -> tuple[float, float]:
    """The ``tau_extension`` of the grid comparison: that of the run plus :data:`GRID_CHECK_DECADES` on each side,
    at most ``MAX_TAU_EXTENSION_DECADES``."""
    return tuple(float(min(decades + GRID_CHECK_DECADES, MAX_TAU_EXTENSION_DECADES)) for decades in tau_extension)


def _weighted_rss(fit, data_used, weights) -> float:
    """Residual sum of squares of the fitted parts of ``fit``, each weighted by its branch weight."""
    parts = data_parts(data_used, fit.residual_real, fit.residual_imag)
    return float(sum(w * np.dot(r, r) for w, r in zip(data_parts(data_used, *weights), parts)))


def _fast_peak_shift(run, refit, tau, fwhm) -> tuple[float | None, float | None, float | None]:
    """``(fast_peak_tau, refit_peak_tau, peak_shift_decades)`` of :class:`~pyDRTtools.results.GridSensitivity`."""
    log_tau = np.log(np.asarray(tau, dtype=float))
    low, high = log_tau.min(), log_tau.max()
    reach, _ = edge_peak_reach(tau, fwhm)
    peaks = _log_maxima(run.out_tau, run.gamma, GRID_CHECK_PEAK_MIN_PROMINENCE)
    # As in edge_peaks: within the reach of the fast end or beyond it, and nearer to it than to the slow end.
    near = peaks[(peaks <= low + reach) & (peaks - low <= high - peaks)]
    if near.size == 0:
        return None, None, None
    fastest = float(near.min())
    moved = _log_maxima(refit.out_tau, refit.gamma, GRID_CHECK_PEAK_MIN_PROMINENCE)
    if moved.size == 0:
        return float(np.exp(fastest)), None, None
    nearest = float(moved[np.argmin(np.abs(moved - fastest))])
    return float(np.exp(fastest)), float(np.exp(nearest)), abs(nearest - fastest) / math.log(10.0)


def _fast_peak_share(out_tau, gamma, peak_tau) -> float | None:
    """Share of the polarization resistance of ``gamma`` from the fast end of ``out_tau`` to the first valley slower
    than its maximum at ``peak_tau``: the resistance that maximum stands for. ``None`` for a DRT without resistance."""
    tau = np.asarray(out_tau, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    order = np.argsort(tau)
    tau, gamma = tau[order], gamma[order]
    end = int(np.argmin(np.abs(np.log(tau) - math.log(peak_tau))))
    while end + 1 < gamma.size and gamma[end + 1] <= gamma[end]:
        end += 1
    total = polarization_resistance(tau, gamma)
    if not total > 0.0:
        return None
    return abs(float(trapezoid(gamma[: end + 1], np.log(tau[: end + 1])))) / total


def grid_sensitivity_level(moved_fast, peak_shift) -> str | None:
    """The grade of the fast end of a grid comparison: ``"warning"``, ``"note"`` or ``None``.

    ``moved_fast`` is the fast ``moved_fraction``, ``peak_shift`` the shift of the fastest peak in decades
    (``None`` without one).
    """
    if not moved_fast >= GRID_CHECK_NOTE_FRACTION:
        return None
    shifted = peak_shift is not None and peak_shift > GRID_CHECK_PEAK_SHIFT_DECADES
    return "warning" if moved_fast >= GRID_CHECK_WARN_FRACTION or shifted else "note"


def compare_fits(
    run,
    refit,
    *,
    tau,
    refit_tau,
    rbf_type,
    data_used,
    weights,
    fwhm,
    tau_extension,
    lambda_value,
    epsilon,
    band_limit=False,
) -> GridSensitivity:
    """The :class:`~pyDRTtools.results.GridSensitivity` of ``refit`` against ``run``.

    ``run`` and ``refit`` are ridge solutions or Simple results (``x``, ``out_tau``, ``gamma``, ``resistance``,
    ``inductance`` and the residuals) on the collocation grids ``tau`` and ``refit_tau``; ``weights`` are the
    branch weights ``(w_re, w_im)`` of both, ``fwhm`` the basis FWHM in ``ln tau`` of the run and
    ``tau_extension`` that of the refit. On a grid that reaches ``1/(2 pi f_max)`` (``band_limit``,
    :func:`reaches_band_limit`) the fast end grades at most ``"note"``: what moves there moves beyond the
    measured band, traded against ``R_inf``.
    """
    tau = np.asarray(tau, dtype=float)
    refit_tau = np.asarray(refit_tau, dtype=float)
    fastest, slowest = float(tau.min()), float(tau.max())
    moved = _fraction_outside(refit.x, refit_tau, rbf_type, fastest, slowest)
    polarization = polarization_resistance(refit.out_tau, refit.gamma)
    rss_run, rss_refit = (_weighted_rss(fit, data_used, weights) for fit in (run, refit))
    if rss_run > 0.0:
        rss_ratio = rss_refit / rss_run
    else:
        rss_ratio = 1.0 if rss_refit == 0.0 else float("inf")
    peak, refit_peak, shift = _fast_peak_shift(run, refit, tau, fwhm)
    level = grid_sensitivity_level(moved[0], shift)
    if band_limit and level == "warning":
        level = "note"
    return GridSensitivity(
        decades=(float(np.log10(fastest / refit_tau.min())), float(np.log10(refit_tau.max() / slowest))),
        tau_extension=tuple(float(decades) for decades in tau_extension),
        grid_ends=(fastest, slowest),
        lambda_value=float(lambda_value),
        epsilon=float(epsilon),
        moved_fraction=moved,
        moved_resistance=tuple(float(fraction * polarization) for fraction in moved),
        resistance=(float(run.resistance), float(refit.resistance)),
        inductance=(float(run.inductance), float(refit.inductance)),
        rss_ratio=float(rss_ratio),
        fast_peak_tau=peak,
        refit_peak_tau=refit_peak,
        peak_shift_decades=shift,
        level=level,
        fast_peak_share=None if peak is None else _fast_peak_share(run.out_tau, run.gamma, peak),
    )


def grid_sensitivity(entry, options, prepared, solved) -> tuple[GridSensitivity | None, str | None]:
    """The grid comparison of a Simple run: its ridge system on the grid continued past both ends, solved again.

    The grid of ``options`` is continued by :data:`GRID_CHECK_DECADES` on each side (:func:`grid_check_extension`),
    and the system that ``prepared`` holds for ``entry`` is assembled on it and solved at the lambda and with the
    noise model of ``solved``. On a grid that reaches ``1/(2 pi f_max)`` its fast end grades at most ``"note"``
    (:func:`compare_fits`). Returns ``(comparison, reason)``: the comparison, or ``None`` when it does not apply
    (a custom ``tau_grid``) or cannot be made, and then ``reason`` says why: both ends at the extension limit, a
    continued grid of more than :data:`~pyDRTtools.options.MAX_COLLOCATION_NODES` nodes (counted before anything is
    built), a shape control that gives the refit another epsilon, or a failed refit.
    """
    if options.tau_grid is not None:
        return None, None
    extension = grid_check_extension(options.tau_extension)
    if extension == tuple(float(decades) for decades in options.tau_extension):
        return None, (
            f"No grid comparison: tau_extension is at its {MAX_TAU_EXTENSION_DECADES:g}-decade limit on both sides."
        )
    nodes = collocation_node_count(entry.freq, extension, options.tau_mode)
    if nodes > MAX_COLLOCATION_NODES:
        spacing = abs(np.log10(entry.freq[-1] / entry.freq[0])) / (entry.freq.size - 1)
        count = f"{nodes:,} nodes" if math.isfinite(nodes) else "more nodes than a float can count"
        return None, (
            f"No grid comparison: continued to tau_extension={extension!r}, the grid would have {count} at the mean "
            f"spacing of the measured grid, {spacing:.3g} decades, above the limit of {MAX_COLLOCATION_NODES} "
            f"(MAX_COLLOCATION_NODES); the run itself used {prepared.tau.size} nodes."
        )
    refit_prepared = ridge_core.prepare_ridge_system(entry, dataclasses.replace(options, tau_extension=extension))
    if not math.isclose(refit_prepared.epsilon, prepared.epsilon, rel_tol=GRID_CHECK_EPSILON_RTOL):
        return None, (
            f"No grid comparison: on the continued grid the {options.shape_control} {options.coeff:g} gives epsilon "
            f"{refit_prepared.epsilon:.6g}, not the {prepared.epsilon:.6g} of the run, so the refit would change the "
            "basis width as well as the grid."
        )
    try:
        refit = ridge_core.solve_prepared_ridge(refit_prepared, solved.lambda_value, options.sigma_n)
    except (SolverError, np.linalg.LinAlgError) as exc:
        return None, f"No grid comparison: the refit on the continued grid failed ({exc})."
    comparison = compare_fits(
        solved,
        refit,
        tau=prepared.tau,
        refit_tau=refit_prepared.tau,
        rbf_type=prepared.rbf_type,
        data_used=prepared.data_used,
        weights=(solved.noise.w_re, solved.noise.w_im),
        fwhm=basis_fwhm_log_tau(prepared.rbf_type, prepared.epsilon, prepared.tau),
        tau_extension=extension,
        lambda_value=solved.lambda_value,
        epsilon=prepared.epsilon,
        band_limit=reaches_band_limit(prepared.tau, entry.freq),
    )
    return comparison, None


def grid_sensitivity_sentence(sensitivity, unit=RESISTANCE_UNIT) -> str:
    """The numbers of the fast end of a grid comparison: what moved past the fastest collocation time, where the
    fastest peak was and where the refit puts it, and ``R_inf`` before and after, resistances in ``unit``
    (:func:`resistance_unit`)."""
    s = sensitivity
    decades = f"{s.decades[0]:.2g} decade{'' if f'{s.decades[0]:.2g}' == '1' else 's'}"
    text = (
        f"A refit at the same lambda and basis width on the grid continued by {decades} past its fast end moves "
        f"{s.moved_resistance[0]:.3g} {unit} ({100 * s.moved_fraction[0]:.1f} % of the polarization resistance) to "
        f"basis functions centred faster than {s.grid_ends[0]:.3g} s"
    )
    if s.refit_peak_tau is not None:
        text += (
            f"; the fastest peak moves from {s.fast_peak_tau:.3g} s to {s.refit_peak_tau:.3g} s "
            f"({s.peak_shift_decades:.2f} decades)"
        )
    if np.isfinite(s.resistance[0]):
        text += f"; R_inf changes from {s.resistance[0]:.4g} to {s.resistance[1]:.4g} {unit}"
    return text + "."


def band_limit_peak_sentence(peak_tau, fixed_lambda=True) -> str:
    """The sentence of a fastest peak at ``peak_tau`` that lies within :func:`edge_peak_reach` of the fastest
    collocation time of a grid that reaches ``1/(2 pi f_max)``: the data do not resolve its position. A run at a
    ``fixed_lambda`` (``cv_type="custom"``) is pointed to an automatic selection too."""
    remedy = "a smaller lambda or an automatic lambda selection" if fixed_lambda else "a smaller lambda"
    return (
        f"The fastest peak of the DRT, at {peak_tau:.3g} s, lies at this limit, so its position is set by the "
        f"regularization and the end of the grid as much as by the data: {remedy} may resolve it."
    )


def grid_sensitivity_message(
    sensitivity, tau_extension, tau_mode="1/f", band_limit=None, fixed_lambda=True, unit=RESISTANCE_UNIT
) -> str:
    """The warning (``level="warning"``) or the note (``"note"``) of a grid comparison of a run with
    ``tau_extension`` on the grid of ``tau_mode``; the warning ends with the remedy of :func:`edge_peak_message`.

    ``band_limit``, ``1/(2 pi f_max)`` when the grid reaches it (:func:`reaches_band_limit`), makes it the note of
    that grid: what moved, moved beyond the measured band. When the comparison found a fastest peak within the
    edge-peak reach of the fast end (``fast_peak_tau``) that stands for at least :data:`BAND_LIMIT_PEAK_MIN_SHARE`
    of the polarization resistance (``fast_peak_share``), the note adds :func:`band_limit_peak_sentence`, which
    suggests an automatic lambda selection to a run at a ``fixed_lambda``. ``unit`` is the unit of its resistances
    (:func:`resistance_unit`).
    """
    sentence = grid_sensitivity_sentence(sensitivity, unit)
    if band_limit is not None:
        message = (
            f"Grid comparison: {sentence} The grid already reaches 1/(2 pi f_max) = {band_limit:.3g} s, the fastest "
            "time the data constrain: this is resistance that a longer grid moves beyond the measured band, traded "
            "against R_inf, not a sign of a grid that is too short, and it does not warn."
        )
        share = sensitivity.fast_peak_share
        if sensitivity.fast_peak_tau is not None and share is not None and share >= BAND_LIMIT_PEAK_MIN_SHARE:
            message += f" {band_limit_peak_sentence(sensitivity.fast_peak_tau, fixed_lambda)}"
        return message
    if sensitivity.level == "warning":
        remedy = _remedy(True, False, tau_extension, tau_mode=tau_mode)
        return f"Grid comparison: {sentence} The collocation grid may cut off a faster process. {remedy}"
    return (
        f"Grid comparison: {sentence} Below {100 * GRID_CHECK_WARN_FRACTION:g} %, with no peak moved by more than "
        f"{GRID_CHECK_PEAK_SHIFT_DECADES:g} decades, this does not warn."
    )
