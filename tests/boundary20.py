"""The Boundary20 spectra: 20 sums of ideal RC elements that probe the fast end of the collocation grid.

The circuits are in ``fixtures/boundary20/cases.json``. The 17 noise-free spectra are regenerated from
them; the three noisy ones (C12 to C14) are read from their CSV copies. A fit scores its target by the counted
maximum of ``out_tau`` nearest the true time (``target_peak_ratio``) or by the study's own rule (``study_status``,
``catchment_area``).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from types import MappingProxyType

import numpy as np
from scipy import signal, special

from pyDRTtools import api, rbf_kernels

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "boundary20"

# The common options of the study (its "GUI default" workflow adds cv_type="custom", reg_param=1e-3).
STUDY_OPTIONS = dict(
    rbf_type="Gaussian",
    der_used="1st order",
    induct_used=0,
    data_used="Combined Re-Im Data",
    shape_control="FWHM Coefficient",
    coeff=0.5,
)
# The grid the study calls the default: nodes at 1/f, not extended. Tests that mean it pass it explicitly. Read-only,
# as pyDRTtools.LEGACY_GRID.
LEGACY_GRID = MappingProxyType(dict(tau_mode="1/f", tau_extension=(0.0, 0.0)))
# A target is recovered when its fitted peak lies within 0.10 decades of the true time (a factor 1.259).
RECOVERED = 0.10
# A local maximum counts when its prominence reaches this fraction of the reference height R_target * epsilon / sqrt(pi).
PROMINENCE_FRACTION = 0.01


@cache
def boundary20_cases() -> dict[str, dict]:
    """The circuits of the 20 cases by id."""
    with open(FIXTURES / "cases.json", encoding="utf-8") as handle:
        return {case["id"]: case for case in json.load(handle)}


def boundary20_target(case_id) -> dict:
    """The target component of a case: ``{"R_ohm": ..., "tau_s": ...}``."""
    case = boundary20_cases()[case_id]
    return case["components"][case["target_index"]]


def boundary20_spectrum(case_id) -> api.EIS_object:
    """``R_inf + sum R / (1 + 2j pi f tau)`` on the frequencies of the case; C12 to C14 from their CSV."""
    case = boundary20_cases()[case_id]
    if case["noise_sd_per_component_ohm"] > 0.0:
        return api.load_eis_file(FIXTURES / f"{case_id}.csv")
    freq = np.logspace(np.log10(case["f_max_Hz"]), np.log10(case["f_min_Hz"]), case["n_points"])
    Z = np.full(freq.shape, case["R_inf_ohm"], dtype=complex)
    for component in case["components"]:
        Z += component["R_ohm"] / (1.0 + 2j * np.pi * freq * component["tau_s"])
    return api.EIS_object(freq, Z.real, Z.imag, imaginary="Zpp")


def _prominences(gamma, peaks):
    """Topographic prominence of each index of ``peaks``; a side that reaches the end of ``gamma`` with no point
    after the peak (an end maximum) does not count, as there is no valley on it."""
    out = []
    for i in peaks:
        bases = []
        for side in (gamma[i::-1], gamma[i:]):
            higher = np.flatnonzero(side > gamma[i])
            stretch = side[: higher[0]] if higher.size else side
            if stretch.size > 1:
                bases.append(stretch.min())
        out.append(gamma[i] - max(bases))
    return np.array(out)


def target_peaks(result, case_id) -> np.ndarray:
    """Times of the local maxima of ``result.gamma`` on ``result.out_tau`` whose prominence reaches
    ``PROMINENCE_FRACTION`` of the reference height ``R_target * epsilon / sqrt(pi)``; an end value higher than
    its neighbour is a maximum."""
    tau = np.asarray(result.out_tau, float)
    gamma = np.asarray(result.gamma, float)
    padded = np.concatenate(([-np.inf], gamma, [-np.inf]))
    peaks = np.flatnonzero((padded[1:-1] > padded[:-2]) & (padded[1:-1] >= padded[2:]))
    reference = boundary20_target(case_id)["R_ohm"] * result.epsilon / np.sqrt(np.pi)
    return tau[peaks[_prominences(gamma, peaks) >= PROMINENCE_FRACTION * reference]]


def target_peak_ratio(result, case_id) -> float:
    """Time of the counted maximum nearest (in log tau) to the true target time, over that time; NaN without one."""
    true_tau = boundary20_target(case_id)["tau_s"]
    peaks = target_peaks(result, case_id)
    if peaks.size == 0:
        return float("nan")
    return float(peaks[np.argmin(np.abs(np.log(peaks / true_tau)))] / true_tau)


def is_recovered(ratio) -> bool:
    """True when ``ratio`` (a ``target_peak_ratio``) is within ``RECOVERED`` decades of 1; False for NaN."""
    return bool(abs(np.log10(ratio)) <= RECOVERED)


# The study's own rule (protocol.json, "evaluation"): the maxima of the fitted model on a dense grid, restricted to
# the truth catchment of the target, give its status.
# The dense grid has at least this many points per decade ...
STUDY_POINTS_PER_DECADE = 2000
# ... and spans the collocation grid plus this many 1/epsilon in ln tau on each side.
STUDY_REACH = 8.0
# The four statuses: exactly one maximum within RECOVERED decades, exactly one farther away, more than one, none.
STUDY_STATUSES = ("recovered", "displaced", "multiple", "unresolved")


def target_catchment(case_id) -> tuple[float, float]:
    """The truth catchment of the target of a case, in seconds: from and to the geometric midpoints to the
    neighbouring true times, 0 and infinity at the outer ends."""
    times = sorted(component["tau_s"] for component in boundary20_cases()[case_id]["components"])
    i = times.index(boundary20_target(case_id)["tau_s"])
    low = np.sqrt(times[i - 1] * times[i]) if i > 0 else 0.0
    high = np.sqrt(times[i] * times[i + 1]) if i + 1 < len(times) else np.inf
    return float(low), float(high)


def study_gamma(result) -> tuple[np.ndarray, np.ndarray]:
    """``(tau, gamma)``: the Gaussian model of ``result.x`` on ``result.tau`` with ``result.epsilon``, on a grid of at
    least ``STUDY_POINTS_PER_DECADE`` points per decade that spans the collocation grid plus ``STUDY_REACH`` /
    epsilon in ln tau on each side."""
    log_tau = np.log(np.asarray(result.tau, float))
    reach = STUDY_REACH / result.epsilon
    low, high = log_tau.min() - reach, log_tau.max() + reach
    points = int(np.ceil((high - low) / np.log(10.0) * STUDY_POINTS_PER_DECADE)) + 1
    tau = np.exp(np.linspace(low, high, points))
    return rbf_kernels.x_to_gamma(np.asarray(result.x, float), tau, result.tau, result.epsilon, "Gaussian")


def study_candidates(result, case_id) -> np.ndarray:
    """Times of the local maxima of :func:`study_gamma` whose prominence reaches ``PROMINENCE_FRACTION`` of
    ``R_target * epsilon / sqrt(pi)`` and that lie in the :func:`target_catchment`, highest first."""
    tau, gamma = study_gamma(result)
    reference = boundary20_target(case_id)["R_ohm"] * result.epsilon / np.sqrt(np.pi)
    peaks, _ = signal.find_peaks(gamma, prominence=PROMINENCE_FRACTION * reference)
    low, high = target_catchment(case_id)
    peaks = peaks[(tau[peaks] > low) & (tau[peaks] < high)]
    return tau[peaks[np.argsort(-gamma[peaks], kind="stable")]]


def study_status(result, case_id) -> tuple[str, float]:
    """The status of the target by the study's rule, one of ``STUDY_STATUSES``, and the time of the highest of its
    :func:`study_candidates` over the true time (NaN without one)."""
    candidates = study_candidates(result, case_id)
    if candidates.size == 0:
        return "unresolved", float("nan")
    ratio = float(candidates[0] / boundary20_target(case_id)["tau_s"])
    if candidates.size > 1:
        return "multiple", ratio
    return ("recovered" if is_recovered(ratio) else "displaced"), ratio


def catchment_area(result, case_id) -> float:
    """The resistance of the Gaussian model of ``result`` in the :func:`target_catchment`, in Ohm: each basis function
    integrated exactly (erf) between its bounds."""
    low, high = (np.log(bound) if bound > 0.0 else -np.inf for bound in target_catchment(case_id))
    centres = np.log(np.asarray(result.tau, float))
    eps = result.epsilon
    # exp(-(eps (u - c))^2) integrates over [a, b] in u to sqrt(pi) / (2 eps) (erf(eps (b - c)) - erf(eps (a - c))).
    weights = np.sqrt(np.pi) / (2.0 * eps) * (special.erf(eps * (high - centres)) - special.erf(eps * (low - centres)))
    return float(np.dot(weights, np.asarray(result.x, float)))
