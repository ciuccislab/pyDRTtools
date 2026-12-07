"""DRT peak detection and Gaussian peak deconvolution."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_POSITIVE_LOWER_BOUND = np.finfo(float).tiny


@dataclass(frozen=True)
class PeakCandidate:
    """One detected DRT maximum.

    ``index`` is the position in the original DRT grid; ``width`` is in
    grid-index units and ``width_log_tau`` is the same half-prominence width
    in natural-log tau.
    ``basin_bounds`` are log-tau centre bounds between neighbouring valleys.
    """

    index: int
    log_tau_center: float
    height: float
    prominence: float
    width: float
    basin_bounds: tuple[float, float]
    width_log_tau: float

    @property
    def tau_center(self) -> float:
        return float(np.exp(self.log_tau_center))


def _neighbor_boundary(left_index, right_index, gamma, log_tau):
    """Lowest valley between two maxima (closest to their midpoint on ties).

    find_peaks never returns adjacent maxima, so at least one grid point lies between them.
    """
    interior = np.arange(left_index + 1, right_index, dtype=int)
    valley_indices = interior[gamma[interior] == np.min(gamma[interior])]
    distances = np.abs(log_tau[valley_indices] - 0.5 * (log_tau[left_index] + log_tau[right_index]))
    return float(log_tau[int(valley_indices[np.lexsort((valley_indices, distances))[0]])])


def detect_peak_candidates(gamma, tau_vec, *, height_threshold=None, prominence=0.0, distance=1, width=0.0):
    """Detect DRT maxima and return them in increasing-tau order.

    Parameters
    ----------
    gamma, tau_vec : array-like
        DRT and its strictly monotonic positive relaxation times.
    height_threshold, prominence : float, optional
        Minimum height and prominence in gamma units.
    distance : int, optional
        Minimum separation in grid points.
    width : float, optional
        Minimum half-prominence width in grid points; 0 keeps every maximum.

    Returns
    -------
    tuple of PeakCandidate
        The accepted maxima.
    """
    gamma_values = np.asarray(gamma, dtype=float)
    tau_values = np.asarray(tau_vec, dtype=float)
    if gamma_values.ndim != 1 or gamma_values.shape != tau_values.shape or gamma_values.size == 0:
        raise ValueError("gamma and tau_vec must be non-empty one-dimensional vectors with matching lengths.")
    if not np.all(np.isfinite(gamma_values)) or not np.all(np.isfinite(tau_values)) or np.any(tau_values <= 0.0):
        raise ValueError("gamma must be finite and tau_vec finite and positive.")
    tau_differences = np.diff(tau_values)
    if not (np.all(tau_differences > 0.0) or np.all(tau_differences < 0.0)):
        raise ValueError("tau_vec must be strictly monotonic for peak-candidate detection.")

    descending_input = tau_values[0] > tau_values[-1]
    order = slice(None, None, -1) if descending_input else slice(None)
    detection_gamma = gamma_values[order]
    detection_tau = tau_values[order]
    original_indices = np.arange(tau_values.size, dtype=int)[order]

    from scipy.signal import find_peaks, peak_widths  # scipy.signal imports scipy.stats, about 0.3 s

    # No maximum, or none wide enough, leaves every array below empty and the result ().
    peak_indices, properties = find_peaks(
        detection_gamma, height=height_threshold, prominence=prominence, distance=int(distance)
    )
    prominences = np.asarray(properties["prominences"], dtype=float)
    widths, _, left_ips, right_ips = peak_widths(
        detection_gamma,
        peak_indices,
        rel_height=0.5,
        prominence_data=(
            prominences,
            np.asarray(properties["left_bases"], dtype=np.intp),
            np.asarray(properties["right_bases"], dtype=np.intp),
        ),
    )
    retained = widths >= width
    peak_indices, prominences, widths, left_ips, right_ips = (
        values[retained] for values in (peak_indices, prominences, widths, left_ips, right_ips)
    )

    log_tau = np.log(detection_tau)
    boundaries = [float(log_tau[0])]
    boundaries.extend(
        _neighbor_boundary(int(left), int(right), detection_gamma, log_tau)
        for left, right in zip(peak_indices[:-1], peak_indices[1:])
    )
    boundaries.append(float(log_tau[-1]))
    grid = np.arange(log_tau.size, dtype=float)
    left_log_tau = np.interp(left_ips, grid, log_tau)
    right_log_tau = np.interp(right_ips, grid, log_tau)

    return tuple(
        PeakCandidate(
            index=int(original_indices[peak_index]),
            log_tau_center=float(log_tau[peak_index]),
            height=float(detection_gamma[peak_index]),
            prominence=float(prominences[position]),
            width=float(widths[position]),
            basin_bounds=(boundaries[position], boundaries[position + 1]),
            width_log_tau=float(right_log_tau[position] - left_log_tau[position]),
        )
        for position, peak_index in enumerate(peak_indices)
    )


def parameter_bounds(
    N_peaks,
    log_tau_min,
    log_tau_max,
    amplitude_upper,
    center_bounds: Sequence[tuple[float, float]] | None = None,
    tau_vec=None,
):
    """Optimizer bounds of the Gaussian :func:`peak_fct` parameters.

    Parameters
    ----------
    N_peaks : int
        Number of peaks.
    log_tau_min, log_tau_max : float
        Log-tau domain of the centres.
    amplitude_upper : float
        Upper bound of ``sigma_f``.
    center_bounds : sequence of (float, float), optional
        Per-peak centre bounds replacing the whole domain.
    tau_vec : array-like, optional
        Grid of the DRT: a peak may be as narrow as its smallest log-tau spacing
        (at most 1000 in inverse width). Without it the inverse width is at most 10.

    Returns
    -------
    list of (float, float)
        One bound per parameter.
    """
    location_bounds = [(log_tau_min, log_tau_max)] * int(N_peaks) if center_bounds is None else center_bounds
    amplitude_bound = (_POSITIVE_LOWER_BOUND, float(amplitude_upper))
    inverse_width_upper = 10.0
    if tau_vec is not None:
        min_dlog_tau = float(np.min(np.abs(np.diff(np.log(tau_vec)))))
        inverse_width_upper = max(10.0, 1.0 / max(min_dlog_tau, 1e-3))
    inverse_width_bound = (1.0 / (log_tau_max - log_tau_min), inverse_width_upper)
    return [bound for location in location_bounds for bound in (amplitude_bound, location, inverse_width_bound)]


def half_maximum_window(values, log_tau, index):
    """Log-tau interval around ``index`` where ``max(values, 0)`` exceeds half of ``values[index]``.

    ``log_tau`` is increasing and ``values[index]`` positive. Each end is the linearly
    interpolated half-height crossing, or the end of the grid when there is none.
    """
    positive = np.maximum(np.asarray(values, dtype=float), 0.0)
    half = 0.5 * positive[index]
    ends = []
    for step in (-1, 1):
        inside = int(index)
        while 0 <= inside + step < positive.size and positive[inside + step] > half:
            inside += step
        outside = inside + step
        if 0 <= outside < positive.size:
            fraction = (positive[inside] - half) / (positive[inside] - positive[outside])
            ends.append(float(log_tau[inside] + fraction * (log_tau[outside] - log_tau[inside])))
        else:
            ends.append(float(log_tau[inside]))
    return ends[0], ends[1]


def gaussian_sum(parameters, log_tau) -> np.ndarray:
    """Sum of the Gaussians in the rows ``(sigma_f, mu_log_tau, inv_sigma)`` of ``parameters`` on the row ``log_tau``.

    The unchecked kernel of :func:`peak_fct`, for an optimizer that evaluates it many times on checked input.
    """
    sigma_f, mu_log_tau, inv_sigma = (parameters[:, k, None] for k in range(3))
    return np.sum(sigma_f**2 * np.exp(-(inv_sigma**2) / 2 * ((log_tau - mu_log_tau) ** 2)), axis=0)


def peak_fct(p, tau_vec, N_peaks):
    """Sum of ``N_peaks`` Gaussian peaks evaluated on ``tau_vec``.

    Parameters
    ----------
    p : array-like
        Stacked parameters ``(sigma_f, mu_log_tau, inv_sigma)`` per peak.
    tau_vec : array-like
        Positive relaxation times.
    N_peaks : int
        Number of peaks.

    Returns
    -------
    numpy.ndarray
        The fitted DRT.
    """
    tau_vec = np.asarray(tau_vec, dtype=float)
    if tau_vec.ndim != 1 or tau_vec.size == 0 or np.any(tau_vec <= 0) or not np.all(np.isfinite(tau_vec)):
        raise ValueError("tau_vec must be a non-empty vector of finite positive timescales.")
    parameters = np.asarray(p, dtype=float)
    if parameters.size != 3 * int(N_peaks):
        raise ValueError(
            f"p must contain exactly {3 * int(N_peaks)} parameters for N_peaks={N_peaks}; got {parameters.size}."
        )
    return gaussian_sum(parameters.reshape(int(N_peaks), 3), np.log(tau_vec)[None, :])
