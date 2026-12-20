"""Internal orchestration for the ridge-regression Simple Run."""

from __future__ import annotations

import dataclasses
import logging

import numpy as np

from . import grid_diagnostics, lambda_selection, ridge_core
from .exceptions import SolverError
from .options import RE_DATA
from .pretreatment import discard_high_freq_inductive, unmodelled_inductive_tail_message
from .progress import report_progress
from .results import SimpleResult
from .run_warnings import collect_run_warnings, warn_in_run

logger = logging.getLogger(__name__)


def execute_simple_run(entry, options, progress_callback=None, *, posterior=False):
    """Prepare, select lambda and solve one Simple run; ``entry`` is read, never modified.

    Parameters
    ----------
    entry : EIS_object
        Validated spectrum.
    options : RidgeOptions
        Validated options.
    progress_callback : callable, optional
        Progress hook; returning ``False`` cancels the run.
    posterior : bool, optional
        The caller samples the Gaussian posterior of the result (a Bayesian run): a basis that leaves directions
        unconstrained to working precision raises instead of warning.

    Returns
    -------
    SimpleResult
        The ridge DRT. With ``induct_used=2`` its ``frequency`` holds the points
        kept by :func:`pyDRTtools.pretreatment.discard_high_freq_inductive`.
    """
    # The unit of the resistances that the notes and warnings quote, read before the entry may be replaced.
    unit = grid_diagnostics.resistance_unit(entry.impedance_unit)
    measured = entry.freq.size
    if options.induct_used == 2:
        entry = discard_high_freq_inductive(entry)
    # The run's own warnings stay with the result; they are shown where they are raised.
    with collect_run_warnings() as run_warnings:
        # The nonnegative DRT gives Z'' <= 0: without L, a fit of the imaginary part cannot follow an inductive tail.
        if options.induct_used == 0 and options.data_used != RE_DATA:
            message = unmodelled_inductive_tail_message(entry, unit)
            if message is not None:
                warn_in_run(message, UserWarning)
        report_progress(progress_callback, "simple_start", "Starting Simple run.")
        report_progress(progress_callback, "simple_prepare_start", "Preparing the ridge system.")
        prepared = ridge_core.prepare_ridge_system(entry, options)
        ridge_core.require_proper_posterior(prepared, options, point_estimate=not posterior)
        report_progress(progress_callback, "simple_prepare_complete", "Ridge system prepared.")

        report_progress(progress_callback, "simple_lambda_start", "Selecting the regularization parameter.")
        selection = lambda_selection.select_lambda_for(prepared, entry.freq, options, progress_callback, entry=entry)
        report_progress(progress_callback, "simple_lambda_complete", "Regularization parameter selected.")
        logger.info("The value of the regularization parameter is %s", selection.lambda_)

        report_progress(progress_callback, "simple_solve_start", "Solving the ridge system.")
        solved = ridge_core.solve_prepared_ridge(prepared, selection.lambda_, options.sigma_n)
        report_progress(progress_callback, "simple_solve_complete", "Ridge system solved.")

        notes = []
        if selection.note:
            logger.info("%s", selection.note)
            notes.append(selection.note)
        # A DRT of rounding noise has no peaks, ends or mass to diagnose: one note replaces the grid and peak
        # diagnostics. The fit is kept as it is.
        zero_drt = grid_diagnostics.is_zero_drt(solved.gamma, entry.Z_exp)
        if zero_drt:
            note = grid_diagnostics.zero_drt_note(solved.gamma, entry.Z_exp, unit)
            logger.info("%s", note)
            notes.append(note)
        fwhm = grid_diagnostics.basis_fwhm_log_tau(prepared.rbf_type, prepared.epsilon, prepared.tau)
        if zero_drt:
            fast_peaks, slow_peaks = (), ()
        else:
            fast_peaks, slow_peaks = grid_diagnostics.edge_peaks(solved.out_tau, solved.gamma, prepared.tau, fwhm)
        edge_level = grid_diagnostics.edge_level(solved.x, prepared.tau)
        # A DRT still high at the fastest collocation time flags that end as a peak does; the slow end is only reported.
        fast_level = not zero_drt and edge_level[0] >= grid_diagnostics.EDGE_LEVEL_MIN_FRACTION
        fast_edge = bool(fast_peaks) or fast_level
        # A grid that reaches 1/(2 pi f_max) has no fast remedy left: past it, basis functions trade against R_inf.
        at_band_limit = grid_diagnostics.reaches_band_limit(prepared.tau, entry.freq)
        band_limit = grid_diagnostics.band_limit_tau(entry.freq) if at_band_limit else None
        grid_sensitivity = None
        if options.grid_check:
            grid_sensitivity, reason = grid_diagnostics.grid_sensitivity(entry, options, prepared, solved)
            if reason is not None:
                logger.info("%s", reason)
                notes.append(reason)
            if zero_drt and grid_sensitivity is not None:
                grid_sensitivity = dataclasses.replace(grid_sensitivity, level=None)
        level = None if grid_sensitivity is None else grid_sensitivity.level
        # A graded comparison of a fast end that the edge warning flags already adds its numbers to that warning; at the
        # band limit any comparison does, since what moved there is all that the warning can report.
        quoted = fast_edge and (level is not None or (at_band_limit and grid_sensitivity is not None))
        comparison = grid_diagnostics.grid_sensitivity_sentence(grid_sensitivity, unit) if quoted else None
        refit_resistance = None if grid_sensitivity is None else grid_sensitivity.resistance[1]
        if fast_edge or slow_peaks:
            message = grid_diagnostics.edge_peak_message(
                fast_peaks,
                slow_peaks,
                prepared.tau,
                options.tau_extension,
                fwhm,
                custom_grid=options.tau_grid is not None,
                fast_level=edge_level[0] if fast_level and not fast_peaks else None,
                comparison=comparison,
                tau_mode=options.tau_mode,
                band_limit=band_limit,
                resistance=(solved.resistance, refit_resistance),
                unit=unit,
            )
            warn_in_run(message, grid_diagnostics.CollocationGridWarning)
        if level and not fast_edge:
            message = grid_diagnostics.grid_sensitivity_message(
                grid_sensitivity,
                options.tau_extension,
                options.tau_mode,
                band_limit,
                fixed_lambda=selection.effective_method == "custom",
                unit=unit,
            )
            if level == "warning":
                warn_in_run(message, grid_diagnostics.CollocationGridWarning)
            else:
                logger.info("%s", message)
                notes.append(message)
        # The comparison flags the fast end only when it warns (never at the band limit); a note leaves it unflagged.
        fast_flagged = fast_edge or level == "warning"
        # Selecting lambda again on a longer grid helps only where the grid can still grow toward the data, and only
        # after a fallback that was used or refused; one that was not applicable leaves no other lambda to select.
        fell_back = selection.fallback in (lambda_selection.FALLBACK_USED, lambda_selection.FALLBACK_REFUSED)
        if fast_flagged and not at_band_limit and fell_back:
            warn_in_run(grid_diagnostics.FALLBACK_GRID_MESSAGE, grid_diagnostics.CollocationGridWarning)
        # The default and the legacy grid both reach 0.8 decade past 1/(2 pi f_min); an unextended 1/(2 pi f) grid
        # stops at it.
        default_grid = grid_diagnostics.is_default_or_legacy_grid(options)
        # The grids of tau_mode as they come, and the default grid, whose extension goes toward slow times only.
        unextended = options.tau_grid is None and (not any(options.tau_extension) or default_grid)
        fraction = grid_diagnostics.extrapolated_fraction(solved.x, prepared.tau, entry.freq, prepared.rbf_type)
        messages = grid_diagnostics.extrapolated_fraction_messages(fraction, entry.freq, slow_side=not default_grid)
        for message in () if zero_drt else messages:
            warn_in_run(message, grid_diagnostics.CollocationGridWarning)
        extension = grid_diagnostics.extension_fraction(solved.x, prepared.tau, entry.freq, prepared.rbf_type)
        # On the default and the legacy grid, slow mass describes the spectrum, not the grid: a note, not a warning.
        note = (
            None if zero_drt or not default_grid else grid_diagnostics.slow_mass_note(fraction, extension, entry.freq)
        )
        if note is not None:
            logger.info("%s", note)
            notes.append(note)
        # Two more solves of the prepared system, at lambda / 10 and 10 lambda, for every run.
        try:
            sensitivity = grid_diagnostics.lambda_sensitivity(prepared, solved, options.sigma_n, peaks=not zero_drt)
        except (SolverError, np.linalg.LinAlgError) as exc:
            sensitivity = None
            reason = f"No lambda sensitivity: a solve at lambda / 10 or 10 lambda failed ({exc})."
            logger.info("%s", reason)
            notes.append(reason)
        if sensitivity is not None:
            for note in grid_diagnostics.unstable_peak_notes(sensitivity):
                logger.info("%s", note)
                notes.append(note)
        # The R_inf spread warns only on a custom grid, a grid extended other than by the default, or beside a flagged
        # end.
        if sensitivity is not None and not zero_drt and (not unextended or fast_edge or slow_peaks):
            polarization = grid_diagnostics.polarization_resistance(solved.out_tau, solved.gamma)
            message = grid_diagnostics.lambda_sensitivity_message(sensitivity, polarization, unit)
            if message is not None:
                warn_in_run(message, grid_diagnostics.CollocationGridWarning)
    result = SimpleResult(
        options=options,
        frequency=entry.freq,
        tau=prepared.tau,
        out_tau=solved.out_tau,
        gamma=solved.gamma,
        z_real_fit=solved.z_real_fit,
        z_imag_fit=solved.z_imag_fit,
        residual_real=solved.residual_real,
        residual_imag=solved.residual_imag,
        resistance=float(solved.resistance),
        inductance=float(solved.inductance),
        lambda_value=float(solved.lambda_value),
        lambda_selection=selection,
        x=solved.x,
        x_map=solved.x_map,
        mu=solved.mu,
        mu_numerator=solved.mu_numerator,
        Sigma_inv=solved.Sigma_inv,
        epsilon=prepared.epsilon,
        N_RL=prepared.N_RL,
        A_re=prepared.A_re,
        A_im=prepared.A_im,
        M=prepared.M,
        b_re=prepared.b_re,
        b_im=prepared.b_im,
        noise_diagnostics=solved.noise.diagnostics(prepared.data_used),
        edge_peak=bool(fast_edge or slow_peaks),
        edge_level=edge_level,
        suggested_tau_extension=grid_diagnostics.suggested_tau_extension(
            fast_flagged,
            slow_peaks,
            options.tau_extension,
            custom_grid=options.tau_grid is not None,
            tau_mode=options.tau_mode,
            band_limit=at_band_limit,
        ),
        extrapolated_fraction=fraction,
        extension_fraction=extension,
        lambda_sensitivity=sensitivity,
        grid_sensitivity=grid_sensitivity,
        discarded_inductive_points=measured - entry.freq.size,
        warnings=tuple(run_warnings),
        notes=tuple(notes),
    )
    report_progress(progress_callback, "simple_complete", "Simple run computation complete.")
    return result
