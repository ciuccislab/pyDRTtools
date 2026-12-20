"""Peak analysis run: ridge DRT, sequential seeding, then Gaussian least-squares fits.

Each Gaussian is seeded on the largest positive residual left by the previous ones; a separate fit with a
frequency-ordered policy seeds them instead on the maxima of the DRT in tau order, and on the residual only when
those are used up.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools

import numpy as np
from scipy.optimize import least_squares

from . import peak_analysis as peaks
from . import simple_run
from .exceptions import SolverError
from .options import check_peak_count
from .pretreatment import discard_high_freq_inductive
from .progress import report_progress
from .results import SEED_ON_DRT_MAXIMUM, SEED_ON_RESIDUAL, PeakAnalysisResult
from .run_warnings import collect_run_warnings, warn_in_run

_MATERIALLY_POOR_RELATIVE_L2_WARNING = 0.25
# The least-squares fits work on the DRT divided by its maximum, so that their tolerances and the amplitude bounds
# and floor below are numbers relative to 1 and the peaks do not depend on the impedance unit.
_INITIAL_AMPLITUDE_FLOOR = 1e-12
# A residual below this fraction of the DRT maximum is rounding of the fit, not a further process.
_RESIDUAL_ROUNDING_FRACTION = 1e-12
_HALF_WIDTH_PER_SIGMA = np.sqrt(2.0 * np.log(2.0))


def _gaussian_residual_jacobian(parameters, log_tau):
    """Analytic Jacobian of the Gaussian peak residual on the row ``log_tau``."""
    # An analytic Jacobian keeps the last accepted TRF step free of finite-difference rounding.
    parameters = np.asarray(parameters, dtype=float)
    sigma_f, centers, inverse_widths = (parameters.reshape(-1, 3)[:, k, None] for k in range(3))
    offsets = log_tau - centers
    exponentials = np.exp(-0.5 * inverse_widths**2 * offsets**2)
    peak_values = sigma_f**2 * exponentials

    jacobian = np.empty((log_tau.size, parameters.size), dtype=float)
    jacobian[:, 0::3] = (2.0 * sigma_f * exponentials).T
    jacobian[:, 1::3] = (peak_values * inverse_widths**2 * offsets).T
    jacobian[:, 2::3] = (-peak_values * inverse_widths * offsets**2).T
    return jacobian


def _bounded_least_squares(target, log_tau, x0, bounds, tick):
    """Bounded least-squares fit of the Gaussians started at ``x0`` to ``target``; ``tick`` counts its points.

    If the exact trust-region step raises ``LinAlgError``, the fit is run again from ``x0`` with LSMR steps.
    """
    lower, upper = (np.asarray([bound[side] for bound in bounds], dtype=float) for side in (0, 1))
    last = [None]

    def residual(params):
        # The solver re-evaluates at the same point; count distinct points only.
        if not np.array_equal(params, last[0]):
            last[0] = np.array(params, dtype=float)
            tick()
        return peaks.gaussian_sum(np.asarray(params, dtype=float).reshape(-1, 3), log_tau) - target

    start = np.clip(np.asarray(x0, dtype=float), lower, upper)
    settings = {
        "jac": functools.partial(_gaussian_residual_jacobian, log_tau=log_tau),
        "bounds": (lower, upper),
        "method": "trf",
        "x_scale": "jac",
    }
    try:
        result = least_squares(residual, start, **settings)
    except np.linalg.LinAlgError:
        # The exact trust-region step takes an SVD, which some LAPACK builds (Apple Accelerate) fail to converge
        # on a well-conditioned Jacobian; the iterative LSMR step needs none. The restart counts its points anew.
        last[0] = None
        result = least_squares(residual, start, tr_solver="lsmr", **settings)
    if not result.success:
        raise SolverError(f"Peak least-squares fit failed: {result.message}")
    return result


def _seed(residual, tau_vec, thresholds, selection_policy, first, floor, drt_maxima=()):
    """Seed of the next Gaussian and its half width at half maximum.

    The seed is a candidate whose ``basin_bounds`` bound the centre of the fit; it is ``None`` if no positive
    residual is left. Its height and half-maximum window are those of ``residual``.

    Under a frequency-ordered policy the seed is the next of ``drt_maxima`` at which the residual is still
    positive; ``drt_maxima`` iterates over the maxima of the DRT in the order of the policy and is advanced past
    the ones used or skipped. Otherwise, and once they are used up, the first seed is the tallest maximum of the
    DRT that passes ``thresholds`` and a later one the tallest positive maximum of the residual, which is the
    better start for a least-squares fit. Without a maximum (a shoulder, a boundary) the seed is the largest
    positive residual.
    """
    log_tau = np.log(tau_vec)
    chosen = None
    if selection_policy != "most_prominent":
        chosen = next((maximum for maximum in drt_maxima if residual[maximum.index] > floor), None)
    if chosen is None:
        maxima = peaks.detect_peak_candidates(
            residual, tau_vec, **(thresholds if first else {"height_threshold": floor})
        )
        if maxima:
            chosen = max(maxima, key=lambda c: (c.height, -c.index))
    if chosen is not None:
        index, prominence = chosen.index, chosen.prominence
    else:
        index, prominence = int(np.argmax(residual)), 0.0
    if not residual[index] > floor:
        return None, None
    left, right = peaks.half_maximum_window(residual, log_tau, index)
    grid = np.arange(log_tau.size, dtype=float)
    left_index, right_index = np.interp([left, right], log_tau, grid)
    # The centre may move over the half-maximum window, and at least to the neighbouring grid points.
    center_bounds = (
        float(min(left, log_tau[max(index - 1, 0)])),
        float(max(right, log_tau[min(index + 1, log_tau.size - 1)])),
    )
    # The narrower side of the window: the other one may carry an unresolved neighbour.
    sides = [side for side in (log_tau[index] - left, right - log_tau[index]) if side > 0.0]
    half_width = min(sides, default=float(np.min(np.diff(log_tau))))
    candidate = peaks.PeakCandidate(
        index=index,
        log_tau_center=float(log_tau[index]),
        height=float(residual[index]),
        prominence=float(prominence),
        width=float(right_index - left_index),
        basin_bounds=center_bounds,
        width_log_tau=float(right - left),
    )
    return candidate, half_width


def _initial_parameters(seed, half_width, bounds, gamma_max):
    """Feasible start ``(sqrt(height / gamma_max), centre, inverse width)`` of one Gaussian at ``seed``."""
    start = (
        np.sqrt(max(seed.height / gamma_max, _INITIAL_AMPLITUDE_FLOOR)),
        seed.log_tau_center,
        _HALF_WIDTH_PER_SIGMA / half_width,
    )
    return np.array([np.clip(value, *bound) for value, bound in zip(start, bounds)], dtype=float)


def _fit(gamma, tau_vec, thresholds, options, progress_callback):
    """Sequential fit of one Gaussian per seed; combine mode then refines all of them jointly.

    ``tau_vec`` is increasing. The seeds follow :func:`_seed`: a separate fit with a frequency-ordered policy
    takes one per maximum of the DRT, fastest or slowest first, and warns when some are seeded on the residual
    because the maxima are used up; every other fit seeds on the residual. A fit without a maximum of the DRT
    that passes ``thresholds`` warns that all its seeds are on the residual.

    The least-squares problems fit ``gamma / max(gamma)``; their amplitudes are scaled back at the end.

    A seed on one of the candidates of the DRT not taken by an earlier seed has the origin ``"drt_maximum"``, any
    other ``"residual"``. Under a frequency-ordered policy these are the seeds the warning counts.

    Returns the candidates of the DRT, the seeds, the physical parameters in increasing-centre order, the seed
    origin of each component in that order and the optimizer diagnostics.
    """

    def counter(phase, message):
        count = itertools.count(1)
        return lambda: report_progress(progress_callback, phase, message, next(count), None)

    N_peaks = options.N_peaks
    log_tau = np.log(tau_vec)
    log_tau_row = log_tau[None, :]
    log_tau_range = (float(log_tau[0]), float(log_tau[-1]))
    gamma_max = float(np.max(gamma))
    # Bound of sqrt(amplitude) relative to the DRT maximum.
    amplitude_upper = 1.3
    floor = _RESIDUAL_ROUNDING_FRACTION * gamma_max
    selection_policy = options.selection_policy
    if options.peak_method == "combine" and selection_policy != "most_prominent":
        # combine is a joint fit over the whole domain; the seeds only start it.
        warn_in_run(f"selection_policy={selection_policy!r} applies only to peak_method='separate'.", UserWarning)
        selection_policy = "most_prominent"

    report_progress(progress_callback, "peak_sequential_optimizer_start", "Starting sequential peak fits.")
    tick = counter("peak_sequential_optimizer_iteration", "Fitting peaks one by one.")
    candidates = peaks.detect_peak_candidates(gamma, tau_vec, **thresholds)
    # A frequency-ordered policy takes its seeds from the maxima of the DRT, fastest or slowest first.
    drt_maxima = iter(
        sorted(
            candidates,
            key=lambda c: (
                c.log_tau_center if selection_policy == "high_frequency_first" else -c.log_tau_center,
                c.index,
            ),
        )
    )
    seeds, origins, sequential_results = [], [], []
    # The candidates that no seed has taken yet: a seed on one, whichever policy chose it, is a maximum that the DRT
    # itself shows (each counts once); any other seed only the residual of the earlier components shows.
    untaken = {candidate.index for candidate in candidates}
    parameters = np.empty((0, 3), dtype=float)
    for k in range(N_peaks):
        residual = gamma - gamma_max * peaks.gaussian_sum(parameters, log_tau_row)
        seed, half_width = _seed(residual, tau_vec, thresholds, selection_policy, k == 0, floor, drt_maxima)
        if seed is None:
            raise ValueError(
                f"Requested {N_peaks} peaks, but no positive residual is left after {k}: the DRT is fitted by "
                f"Gaussians at tau = {np.exp(parameters[:, 1]).tolist()}."
            )
        bounds = peaks.parameter_bounds(1, *log_tau_range, amplitude_upper, [seed.basin_bounds], tau_vec)
        result = _bounded_least_squares(
            np.maximum(residual, 0.0) / gamma_max,
            log_tau_row,
            _initial_parameters(seed, half_width, bounds, gamma_max),
            bounds,
            tick,
        )
        seeds.append(seed)
        origins.append(SEED_ON_DRT_MAXIMUM if seed.index in untaken else SEED_ON_RESIDUAL)
        untaken.discard(seed.index)
        sequential_results.append(result)
        parameters = np.vstack([parameters, result.x])
    on_drt_maxima = origins.count(SEED_ON_DRT_MAXIMUM)
    if not candidates:
        warn_in_run(
            f"No maximum of the DRT passed the peak thresholds: all {N_peaks} components were seeded on the residual."
        )
    elif selection_policy != "most_prominent" and on_drt_maxima < N_peaks:
        warn_in_run(
            f"{N_peaks} peaks requested: {on_drt_maxima} seeded on DRT maxima, "
            f"{N_peaks - on_drt_maxima} on the largest positive residual."
        )
    report_progress(progress_callback, "peak_sequential_optimizer_complete", "Sequential peak fits completed.")
    diagnostics = {
        "sequential_status": [int(result.status) for result in sequential_results],
        "sequential_evaluations": int(sum(result.nfev for result in sequential_results)),
        "joint_status": None,
        "joint_message": None,
        "joint_evaluations": None,
    }

    if options.peak_method == "combine":
        report_progress(progress_callback, "peak_joint_optimizer_start", "Starting joint peak refinement.")
        joint = _bounded_least_squares(
            gamma / gamma_max,
            log_tau_row,
            parameters.ravel(),
            peaks.parameter_bounds(N_peaks, *log_tau_range, amplitude_upper, tau_vec=tau_vec),
            counter("peak_joint_optimizer_iteration", "Refining peaks jointly."),
        )
        report_progress(progress_callback, "peak_joint_optimizer_complete", "Joint peak refinement completed.")
        parameters = joint.x.reshape(N_peaks, 3)
        diagnostics.update(
            joint_status=int(joint.status), joint_message=str(joint.message), joint_evaluations=int(joint.nfev)
        )
    parameters = parameters.copy()
    parameters[:, 0] *= np.sqrt(gamma_max)
    order = np.argsort(parameters[:, 1], kind="stable")
    seeds = tuple(sorted(seeds, key=lambda c: (c.log_tau_center, c.index)))
    return candidates, seeds, parameters[order], tuple(origins[i] for i in order), diagnostics


def execute_peak_analysis(entry, options, progress_callback=None):
    """Recover the DRT with a Simple run, then fit Gaussian peaks to it; ``entry`` is read, never modified.

    Parameters
    ----------
    entry : EIS_object
        Validated spectrum.
    options : PeakOptions
        Validated options.
    progress_callback : callable, optional
        Progress hook; returning ``False`` cancels the run.

    Returns
    -------
    PeakAnalysisResult
        The fitted peaks and the ridge DRT they were fitted to.
    """
    peak_method, N_peaks = options.peak_method, options.N_peaks
    # The count is limited by the frequencies that the ridge run fits, so the inductive discard comes first; the
    # ridge run discards the same points again and records how many.
    fitted = discard_high_freq_inductive(entry) if options.induct_used == 2 else entry
    check_peak_count(N_peaks, fitted.freq.size)
    report_progress(progress_callback, "peak_start", "Starting peak analysis.")
    report_progress(progress_callback, "peak_ridge_start", "Recovering the DRT.")
    simple = simple_run.execute_simple_run(entry, options, progress_callback)
    report_progress(progress_callback, "peak_ridge_complete", "DRT recovered.")
    out_tau_vec = np.asarray(simple.out_tau, dtype=float)
    gamma = np.asarray(simple.gamma, dtype=float)
    gamma_max = float(np.max(gamma))
    if not np.isfinite(gamma_max) or gamma_max <= 0:
        raise ValueError("peak_analysis requires a finite positive DRT peak height.")
    # The fit runs on increasing ln(tau); candidate indices are mapped back to the grid of the run.
    ascending = np.argsort(out_tau_vec, kind="stable")
    thresholds = {
        "height_threshold": options.height_threshold_factor * max(float(np.mean(gamma)), 0.0),
        "prominence": options.peak_prominence,
        "distance": options.peak_distance,
        "width": options.peak_width,
    }

    with collect_run_warnings() as peak_warnings:
        candidates, selected_candidates, components, seed_origins, optimizer_diagnostics = _fit(
            gamma[ascending], out_tau_vec[ascending], thresholds, options, progress_callback
        )
        candidates, selected_candidates = (
            tuple(dataclasses.replace(c, index=int(ascending[c.index])) for c in group)
            for group in (candidates, selected_candidates)
        )
        theta_fit_tot = components.ravel()
        log_tau = np.log(out_tau_vec)[None, :]
        gamma_fit_tot = peaks.gaussian_sum(components, log_tau)
        relative_l2_error = float(np.linalg.norm(gamma_fit_tot - gamma) / np.linalg.norm(gamma))
        limit = getattr(options, f"{peak_method}_max_relative_l2_error")
        if limit is not None and relative_l2_error > limit:
            raise SolverError(
                f"Peak fit relative L2 error {relative_l2_error:.6g} exceeds "
                f"{peak_method}_max_relative_l2_error={limit:.6g}."
            )
        if limit is None and relative_l2_error > _MATERIALLY_POOR_RELATIVE_L2_WARNING:
            warn_in_run(
                f"Peak fit relative L2 error {relative_l2_error:.6g} exceeds {_MATERIALLY_POOR_RELATIVE_L2_WARNING:g}."
            )

    result = PeakAnalysisResult(
        options=options,
        simple=simple,
        gamma_fit_tot=gamma_fit_tot,
        component_curves=np.array([peaks.gaussian_sum(theta[None, :], log_tau) for theta in components]),
        column_headings=[f"Gaussian_{i + 1}" for i in range(N_peaks)],
        candidates=candidates,
        selected_candidates=selected_candidates,
        component_seed_origins=seed_origins,
        component_centers_log_tau=theta_fit_tot[1::3],
        component_amplitudes=theta_fit_tot[0::3] ** 2,
        component_widths_log_tau=1.0 / theta_fit_tot[2::3],
        optimizer_diagnostics=optimizer_diagnostics,
        relative_l2_error=relative_l2_error,
        warnings=tuple(simple.warnings) + tuple(peak_warnings),
    )
    report_progress(progress_callback, "peak_complete", "Peak analysis complete.")
    return result
