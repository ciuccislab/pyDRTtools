"""Headless public API: load and pretreat EIS data, run one method, run and export batches.

Every run works on a copy of its input and returns the frozen result of
:mod:`pyDRTtools.results`. Options are given as an options object, as keyword
overrides, or both; :mod:`pyDRTtools.options` documents every field. The GUI
runs through these functions too, so a run fails with the same error in both.
"""

from __future__ import annotations

import dataclasses
import math
import os
from collections.abc import Iterable

from . import grid_diagnostics
from .batch import export_batch
from .bayesian import execute_bayesian_run
from .bht_run import execute_bht_run
from .exceptions import (
    CancelledByCallback,
    EISInputError,
    ExportError,
    OptionError,
    ProgressCallbackError,
    PyDRTtoolsError,
    SolverError,
)
from .io import os_error_text
from .linalg_utils import NUMERICAL_ERRORS
from .options import MAX_TAU_EXTENSION_DECADES, BayesianOptions, BHTOptions, PeakOptions, RidgeOptions
from .peak_run import execute_peak_analysis
from .pretreatment import (
    InductanceEstimate,
    PretreatmentResult,
    correct_inductive_tail,
    discard_high_freq_inductive,
    estimate_high_frequency_inductance,
    prepare_eis_arrays,
)
from .progress import check_callback
from .results import (
    METHOD_BAYESIAN,
    METHOD_BHT_CONSISTENCY,
    METHOD_PEAK_ANALYSIS,
    METHOD_SIMPLE,
    BatchItemResult,
    BatchResult,
    BayesianResult,
    BHTConsistencyResult,
    GridComparison,
    GridSensitivity,
    PeakAnalysisResult,
    SimpleResult,
    normalize_method,
)
from .run_warnings import record_warnings
from .simple_run import execute_simple_run
from .spectrum import EIS_object, check_imaginary, require_collocation_size

PathLike = str | os.PathLike
EISInput = EIS_object | PathLike


def load_eis_file(filename: PathLike, *, imaginary: str | None = None) -> EIS_object:
    """Load a CSV, TXT or ZPlot .z EIS file.

    Parameters
    ----------
    filename : path-like
        CSV (comma or semicolon separated, named or positional columns),
        whitespace-delimited TXT file with frequency, Z' and Z'' columns, or
        .z file: written by Scribner's ZPlot, read by the names of its column
        header (``Freq(Hz)``, ``Z'(a)``, ``Z''(b)``), else read as a TXT file
        that without a header has exactly these three columns.
    imaginary : {"Zpp", "-Zpp"}, optional
        ``"-Zpp"`` when the imaginary column stores -Z''. Omitted, the
        convention comes from the header: a column named with a leading
        sign marker (``-Z''``, ``-Zim``, ``minus_Z_imag``, ``negative_Z_double_prime``)
        is read as -Z''; any other column is kept as signed Z'' and a mostly
        positive column warns. Column names may end in a unit (``Z' (Ohm)``,
        ``freq_Hz``, ``Z'' / Ohm``); the frequency must be in Hz, and the
        real and the imaginary column, when both carry a unit, one unit of
        impedance; a unit on one column only is taken for both, with a
        UserWarning when it is prefixed or area-specific. A prefixed
        unit (``mOhm``, ``kOhm``) is converted to Ω and an area-specific one
        (``mOhm cm2``) to Ω cm², and ``impedance_unit`` and
        ``impedance_unit_source`` record the unit of the values and that of
        the file; see "Input files" in the user guide.

    Returns
    -------
    EIS_object
        The validated spectrum; its ``imaginary`` and ``imaginary_source``
        record the convention applied and whether it came from the
        ``"argument"``, the ``"header"`` or the ``"default"``.

    Raises
    ------
    EISInputError
        If the path or the file contents are invalid, or ``imaginary="Zpp"``
        is given for a column that the header marks as -Z''. A table that
        pyDRTtools exported is refused with a message that names it and,
        for an EIS fit export, says how to make a spectrum of its columns.
    OptionError
        If ``imaginary`` is not one of its three values.
    """
    try:
        return EIS_object.from_file(filename, imaginary=imaginary)
    except (EISInputError, OptionError):
        raise
    except (TypeError, ValueError) as exc:
        raise EISInputError(str(exc)) from exc
    except OSError as exc:
        raise EISInputError(f"Could not read '{os.fspath(filename)}': {os_error_text(exc, path=False)}") from exc


def run_simple(
    data: EISInput,
    options: RidgeOptions | None = None,
    *,
    imaginary: str | None = None,
    progress_callback=None,
    **overrides,
) -> SimpleResult:
    """Recover the DRT by ridge regression.

    The collocation grid is ``tau = 1/(2 pi f)`` continued 0.8 decade toward slow times (``tau_mode="1/(2pi f)"``,
    ``tau_extension=(0, 0.8)``); ``tau_mode="1/f", tau_extension=(0, 0)`` gives the legacy grid, the default of
    MATLAB DRTtools. ``tau_extension=(fast, slow)`` continues the grid of ``tau_mode`` by that many decades past its
    fast and slow ends, and ``tau_grid`` replaces it by a custom grid of timescales;
    :func:`run_bayesian`, :func:`run_peak_analysis`, :func:`run_bht_consistency`, :func:`run_batch` and
    :func:`build_options` take them too. The Hilbert transform (:func:`run_bht_consistency`) keeps the legacy
    grid as its default.

    Parameters
    ----------
    data : EIS_object or path-like
        Spectrum, or a file loaded with :func:`load_eis_file`. An
        ``EIS_object`` is copied and never modified.
    options : RidgeOptions, optional
        Run options; the defaults when omitted.
    imaginary : {"Zpp", "-Zpp"}, optional
        Convention of the imaginary column; only for a path ``data``.
        Omitted, it comes from the file header (see :func:`load_eis_file`).
    progress_callback : callable, optional
        Receives :class:`~pyDRTtools.progress.ProgressEvent` objects;
        returning ``False`` cancels the run.
    **overrides
        :class:`~pyDRTtools.options.RidgeOptions` fields replacing those of ``options``.

    Returns
    -------
    SimpleResult
        The ridge DRT.

    Raises
    ------
    EISInputError
        If ``data`` is not a valid spectrum.
    OptionError
        If an option is invalid, or ``imaginary`` is given with an ``EIS_object``.
    SolverError
        If the numerical recovery fails.
    CancelledByCallback, ProgressCallbackError
        If ``progress_callback`` returns ``False`` or raises.
    """
    return _run(METHOD_SIMPLE, data, options, overrides, imaginary, progress_callback)


def compare_grids(
    data: EISInput,
    options: RidgeOptions | None = None,
    *,
    tau_extension=(1.0, 1.0),
    imaginary: str | None = None,
    progress_callback=None,
    **overrides,
) -> GridComparison:
    """Run the options as given, then at the same lambda on the grid continued past both ends, and compare.

    The second run has ``cv_type="custom"`` at the lambda of the first and a ``tau_extension`` that continues the
    grid of the first by ``tau_extension`` decades (at most ``MAX_TAU_EXTENSION_DECADES`` in all); the grid
    comparison of every Simple run (``SimpleResult.grid_sensitivity``) is the default ``(1, 1)``. As there, the fast
    end of a first grid that reaches ``1/(2 pi f_max)`` grades at most ``"note"``. The basis width must not change:
    the FWHM Coefficient keeps it on a continued grid. The second run skips its own grid comparison
    (``grid_check=False``): its ``grid_sensitivity`` is ``None``, and it has no grid comparison note or warning.

    Parameters
    ----------
    data, options, imaginary, **overrides
        As in :func:`run_simple`. The ``tau_extension`` of the first run is given in ``options``: the keyword
        ``tau_extension`` is the amount added.
    tau_extension : tuple of float, default=(1.0, 1.0)
        ``(fast, slow)`` decades added to the grid of the first run.
    progress_callback : callable, optional
        As in :func:`run_simple`; it receives the events of the first run, from ``simple_start`` to
        ``simple_complete``, then those of the second, whose counters start again at 1. Returning ``False`` cancels
        either run with ``CancelledByCallback``.

    Returns
    -------
    GridComparison
        ``base`` and ``extended``, the two :class:`~pyDRTtools.results.SimpleResult`, and ``sensitivity``, the
        :class:`~pyDRTtools.results.GridSensitivity` between them.

    Raises
    ------
    EISInputError
        As in :func:`run_simple`; also, before either run, when the continued grid would have more than
        ``MAX_COLLOCATION_NODES`` nodes (:func:`~pyDRTtools.spectrum.require_collocation_size`).
    SolverError, CancelledByCallback, ProgressCallbackError
        As in :func:`run_simple`.
    OptionError
        As in :func:`run_simple`; also for a custom ``tau_grid``, an invalid ``tau_extension`` or one that adds
        nothing (as at the extension limit), or a second run whose epsilon differs from the first.
    """
    options = build_options(METHOD_SIMPLE, options, **overrides)
    if options.tau_grid is not None:
        raise OptionError("compare_grids continues the grid of tau_mode; it does not apply to a custom tau_grid.")
    added = RidgeOptions.build(tau_extension=tau_extension).tau_extension
    extension = tuple(min(a + b, MAX_TAU_EXTENSION_DECADES) for a, b in zip(options.tau_extension, added))
    if extension == options.tau_extension:
        raise OptionError(
            f"tau_extension={tau_extension!r} adds nothing to the tau_extension {options.tau_extension!r} of the "
            f"options (each side at most {MAX_TAU_EXTENSION_DECADES:g} decades); give the first run's in options."
        )
    check_imaginary(imaginary)
    entry = _entry(data, imaginary)
    # Both grids are counted before the first run, so that a refused continued grid costs no fit.
    try:
        kept = discard_high_freq_inductive(entry) if options.induct_used == 2 else entry
        for amount in (options.tau_extension, extension):
            require_collocation_size(kept.freq, amount, options.tau_mode)
    except PyDRTtoolsError as exc:
        exc.details.setdefault("method", METHOD_SIMPLE)
        raise
    base = run_simple(entry, options, progress_callback=progress_callback)
    # The comparison below is the one this run would make of itself: it skips its own.
    extended = run_simple(
        entry,
        options,
        progress_callback=progress_callback,
        grid_check=False,
        cv_type="custom",
        reg_param=base.lambda_value,
        tau_extension=extension,
    )
    if not math.isclose(extended.epsilon, base.epsilon, rel_tol=grid_diagnostics.GRID_CHECK_EPSILON_RTOL):
        raise OptionError(
            f"On the continued grid epsilon is {extended.epsilon:.6g}, not the {base.epsilon:.6g} of the first run: "
            f"the {options.shape_control} would change the basis width as well as the grid."
        )
    sensitivity = grid_diagnostics.compare_fits(
        base,
        extended,
        tau=base.tau,
        refit_tau=extended.tau,
        rbf_type=options.rbf_type,
        data_used=options.data_used,
        weights=(base.noise_diagnostics["w_re"], base.noise_diagnostics["w_im"]),
        fwhm=grid_diagnostics.basis_fwhm_log_tau(options.rbf_type, base.epsilon, base.tau),
        tau_extension=extension,
        lambda_value=base.lambda_value,
        epsilon=base.epsilon,
        band_limit=grid_diagnostics.reaches_band_limit(base.tau, base.frequency),
    )
    return GridComparison(base=base, extended=extended, sensitivity=sensitivity)


def run_bayesian(
    data: EISInput,
    options: BayesianOptions | None = None,
    *,
    imaginary: str | None = None,
    progress_callback=None,
    **overrides,
) -> BayesianResult:
    """Recover the DRT and its credible band by sampling the truncated ridge posterior.

    Parameters
    ----------
    data, imaginary, progress_callback
        As in :func:`run_simple`.
    options : BayesianOptions, optional
        Run options; the defaults when omitted.
    **overrides
        :class:`~pyDRTtools.options.BayesianOptions` fields replacing those of ``options``.

    Returns
    -------
    BayesianResult
        Credible band, ridge MAP, diagnostics and convergence warnings; the
        band is returned even when the chains did not converge.

    Raises
    ------
    EISInputError, OptionError, SolverError, CancelledByCallback, ProgressCallbackError
        As in :func:`run_simple`.
    """
    return _run(METHOD_BAYESIAN, data, options, overrides, imaginary, progress_callback)


def run_bht_consistency(
    data: EISInput,
    options: BHTOptions | None = None,
    *,
    imaginary: str | None = None,
    progress_callback=None,
    **overrides,
) -> BHTConsistencyResult:
    """Score Kramers-Kronig consistency with the Bayesian Hilbert transform.

    The collocation grid is the legacy grid ``tau = 1/f``, not the default of :func:`run_simple`, unless
    ``tau_mode``, ``tau_extension`` or ``tau_grid`` sets another: on the nodes ``1/(2 pi f)`` the scores tell a
    Kramers-Kronig consistent spectrum from an inconsistent one much less well (see
    :class:`~pyDRTtools.options.BHTOptions`).

    Parameters
    ----------
    data, imaginary, progress_callback
        As in :func:`run_simple`.
    options : BHTOptions, optional
        Run options; the defaults when omitted.
    **overrides
        :class:`~pyDRTtools.options.BHTOptions` fields replacing those of ``options``.

    Returns
    -------
    BHTConsistencyResult
        Scores with ``status="ok"``, or ``status="failed"`` and the reason in
        ``message`` when the optimizer fails.

    Raises
    ------
    EISInputError, OptionError, SolverError, CancelledByCallback, ProgressCallbackError
        As in :func:`run_simple`.
    """
    return _run(METHOD_BHT_CONSISTENCY, data, options, overrides, imaginary, progress_callback)


def run_peak_analysis(
    data: EISInput,
    options: PeakOptions | None = None,
    *,
    imaginary: str | None = None,
    progress_callback=None,
    **overrides,
) -> PeakAnalysisResult:
    """Fit Gaussian peaks to the DRT of one ridge run.

    Parameters
    ----------
    data, imaginary, progress_callback
        As in :func:`run_simple`.
    options : PeakOptions, optional
        Run options; the defaults when omitted.
    **overrides
        :class:`~pyDRTtools.options.PeakOptions` fields replacing those of ``options``.

    Returns
    -------
    PeakAnalysisResult
        The fitted components, their sum, and the ridge result they were fitted to in ``simple``.

    Raises
    ------
    EISInputError, CancelledByCallback, ProgressCallbackError
        As in :func:`run_simple`.
    OptionError
        As in :func:`run_simple`, and before the ridge run if ``N_peaks`` exceeds ``min(10, floor(N / 3))``
        for the ``N`` fitted frequencies.
    SolverError
        If no positive residual is left for one of the ``N_peaks`` components or the DRT has no positive peak,
        the least-squares refinement fails, or the fit exceeds the ``*_max_relative_l2_error`` of its method.
    """
    return _run(METHOD_PEAK_ANALYSIS, data, options, overrides, imaginary, progress_callback)


_METHODS = {
    METHOD_SIMPLE: (RidgeOptions, execute_simple_run),
    METHOD_BAYESIAN: (BayesianOptions, execute_bayesian_run),
    METHOD_BHT_CONSISTENCY: (BHTOptions, execute_bht_run),
    METHOD_PEAK_ANALYSIS: (PeakOptions, execute_peak_analysis),
}
# run_batch does not run a peak analysis; export_batch writes the peak table of a peak item as export_drt does.
_BATCH_METHODS = (METHOD_SIMPLE, METHOD_BAYESIAN, METHOD_BHT_CONSISTENCY)


def build_options(method: str, options=None, /, **overrides):
    """Return the validated options of a run method from an options object, keyword overrides, or both.

    Parameters
    ----------
    method : {"simple", "bayesian", "bht_consistency", "peak_analysis"}
        Run method; ``"bht"`` and ``"peak"`` are accepted too.
    options : RidgeOptions, BayesianOptions, BHTOptions or PeakOptions, optional
        Options of ``method``, exactly of its class; the defaults when omitted.
    **overrides
        Option fields replacing those of ``options``. A ``BayesianOptions`` stores its burn-in as a number, so
        with ``NMC_sample`` overridden and ``burn_in`` not, a stored ``burn_in`` of half the draws (the default)
        becomes half of the new ``NMC_sample``; any other stored value is kept.

    Returns
    -------
    RidgeOptions, BayesianOptions, BHTOptions or PeakOptions
        ``options`` itself when there are no overrides.

    Raises
    ------
    OptionError
        If ``method``, the type of ``options`` or an option value is invalid.
    """
    method = normalize_method(method)
    if method not in _METHODS:
        raise OptionError("method must be one of 'simple', 'bayesian', 'bht_consistency', or 'peak_analysis'.")
    options_type = _METHODS[method][0]
    if options is not None and type(options) is not options_type:
        raise OptionError(f"options must be a {options_type.__name__}; got {type(options).__name__}.")
    if options is not None and not overrides:
        return options
    fields = {} if options is None else options.as_kwargs()
    if (
        "NMC_sample" in overrides
        and "burn_in" not in overrides
        and "burn_in" in fields
        and fields["burn_in"] == fields["NMC_sample"] // 2
    ):
        del fields["burn_in"]  # the stored half of the draws is the default: take the half of the new NMC_sample
    built = options_type.build(**{**fields, **overrides})
    if "reg_param" in overrides and getattr(built, "cv_type", "custom") != "custom":
        raise OptionError("reg_param requires cv_type='custom'; the other selectors choose lambda themselves.")
    return built


def _entry(data, imaginary) -> EIS_object:
    if isinstance(data, EIS_object):
        if imaginary is not None:
            raise OptionError(
                f"imaginary={imaginary!r} applies only to a file path; an EIS_object already holds signed Z''. "
                "Set the convention when the object is built: EIS_object(..., imaginary=...) or load_eis_file(...)."
            )
        return data.copy_input()
    if isinstance(data, (str, os.PathLike)):
        return load_eis_file(data, imaginary=imaginary)
    raise EISInputError("data must be an EIS_object or a path to a .csv, .txt or .z EIS file.")


def _with_unit(result, impedance_unit):
    """``result`` (and the ridge result inside it) labelled with the impedance unit of its spectrum."""
    if impedance_unit == result.impedance_unit:
        return result
    changes = {"impedance_unit": impedance_unit}
    if getattr(result, "simple", None) is not None:
        changes["simple"] = dataclasses.replace(result.simple, impedance_unit=impedance_unit)
    return dataclasses.replace(result, **changes)


def _run(method, data, options, overrides, imaginary, progress_callback):
    """Run ``method`` on a copy of ``data``; the one place where solver failures become typed errors."""
    options = build_options(method, options, **overrides)
    check_imaginary(imaginary)
    entry = _entry(data, imaginary)
    try:
        progress_callback = check_callback(progress_callback)
        entry.refresh_input()
        return _with_unit(_METHODS[method][1](entry, options, progress_callback), entry.impedance_unit)
    except PyDRTtoolsError as exc:
        exc.details.setdefault("method", method)
        raise
    except NUMERICAL_ERRORS as exc:
        raise SolverError(str(exc), details={**getattr(exc, "details", {}), "method": method}) from exc


def run_batch(
    inputs: EISInput | Iterable[EISInput],
    *,
    method: str = "simple",
    options=None,
    imaginary: str | None = None,
    stop_on_error: bool = False,
    progress_callback=None,
    **overrides,
) -> BatchResult:
    """Run one method over several EIS inputs.

    Parameters
    ----------
    inputs : EIS input or iterable of EIS inputs
        ``EIS_object`` instances or file paths.
    method : {"simple", "bayesian", "bht_consistency"}, default="simple"
        Method to run; ``"bht"`` is accepted for ``"bht_consistency"``. A
        peak analysis is run per spectrum with :func:`run_peak_analysis`.
    options : RidgeOptions, BayesianOptions or BHTOptions, optional
        Options of ``method``, shared by every item. A Bayesian ``seed`` is
        shared too; without one each item records its own.
    imaginary : {"Zpp", "-Zpp"}, optional
        Convention of the imaginary column of path inputs; omitted, each
        file's header decides (see :func:`load_eis_file`). Every item
        records the convention applied to it.
    stop_on_error : bool, default=False
        Re-raise the first input or solver error instead of recording it; a
        failed BHT result is recorded and ends the batch.
    progress_callback : callable, optional
        Receives every item's progress events; returning ``False`` cancels.
    **overrides
        Option fields replacing those of ``options``. Without grid fields a
        BHT batch collocates on the default grid of :class:`BHTOptions`, the
        legacy grid ``tau = 1/f``, and the other methods on theirs.

    Returns
    -------
    BatchResult
        One :class:`~pyDRTtools.results.BatchItemResult` per input, in order,
        and the options they were run with.

    Raises
    ------
    OptionError
        If ``method`` or an option is invalid; checked before any item runs.
    EISInputError, SolverError, Warning
        With ``stop_on_error=True``, the first item failure; a warning that the
        caller's filters turn into an error ends its item as for a single run.
    CancelledByCallback, ProgressCallbackError
        If the progress callback cancels or fails; the batch stops.

    Notes
    -----
    Whatever stops a batch after its first item started (one of the errors
    above, ``KeyboardInterrupt`` or an unexpected exception) carries the items
    finished so far as ``exc.partial_result``, a :class:`~pyDRTtools.results.BatchResult`
    that :func:`export_batch` writes like a complete one.
    """
    method = normalize_method(method)
    if method not in _BATCH_METHODS:
        hint = " Run a peak analysis with run_peak_analysis." if method == METHOD_PEAK_ANALYSIS else ""
        raise OptionError(f"run_batch method must be one of 'simple', 'bayesian', or 'bht_consistency'.{hint}")
    options = build_options(method, options, **overrides)
    check_imaginary(imaginary)
    check_callback(progress_callback)
    if type(stop_on_error) is not bool:
        raise OptionError(f"stop_on_error must be a boolean; got {stop_on_error!r}.")
    if isinstance(inputs, (str, os.PathLike, EIS_object)):
        inputs = (inputs,)
    try:
        inputs = tuple(inputs)
    except TypeError as exc:
        raise EISInputError("inputs must be an EIS input or an iterable of EIS inputs.") from exc
    if imaginary is not None and any(isinstance(item, EIS_object) for item in inputs):
        _entry(next(item for item in inputs if isinstance(item, EIS_object)), imaginary)
    items = []
    try:
        for item in inputs:
            label = os.fspath(item) if isinstance(item, (str, os.PathLike)) else type(item).__name__
            result = failure = entry = None
            # The warnings are shown as for a single run, and the item records them whatever the filters show.
            with record_warnings() as recorded:
                try:
                    entry = _entry(item, imaginary)  # read here to record the convention applied to it
                    result = _run(method, entry, options, {}, None, progress_callback)
                except (EISInputError, SolverError, Warning) as exc:
                    # A Warning here is one the caller's filters turned into an error: the item stops at it.
                    failure = exc
            if failure is not None and stop_on_error:
                raise failure
            failed = failure is not None or result.status != "ok"
            items.append(
                BatchItemResult(
                    input=label,
                    method=method,
                    status="failed" if failed else "succeeded",
                    result=result,
                    error=str(failure) if failure is not None else (result.message if failed else None),
                    exception_type=None if failure is None else type(failure).__name__,
                    warnings=tuple(dict.fromkeys([*recorded, *getattr(result, "warnings", ())])),
                    imaginary=getattr(entry, "imaginary", None),
                    imaginary_source=getattr(entry, "imaginary_source", None),
                    impedance_unit=getattr(entry, "impedance_unit", None),
                )
            )
            if failed and stop_on_error:  # a failed BHT result; a failure was raised above
                break
    except BaseException as exc:
        # Ctrl-C, a cancellation or an unexpected error at one item must not cost the items already finished.
        exc.partial_result = BatchResult(tuple(items), options)
        raise
    return BatchResult(tuple(items), options)


__all__ = [
    "load_eis_file",
    "run_simple",
    "compare_grids",
    "run_bayesian",
    "run_bht_consistency",
    "run_peak_analysis",
    "run_batch",
    "export_batch",
    "build_options",
    "EIS_object",
    "prepare_eis_arrays",
    "estimate_high_frequency_inductance",
    "correct_inductive_tail",
    "PretreatmentResult",
    "InductanceEstimate",
    "RidgeOptions",
    "BayesianOptions",
    "BHTOptions",
    "PeakOptions",
    "SimpleResult",
    "BayesianResult",
    "BHTConsistencyResult",
    "PeakAnalysisResult",
    "GridSensitivity",
    "GridComparison",
    "BatchItemResult",
    "BatchResult",
    "PyDRTtoolsError",
    "EISInputError",
    "OptionError",
    "SolverError",
    "ExportError",
    "CancelledByCallback",
    "ProgressCallbackError",
]
