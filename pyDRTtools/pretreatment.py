"""Opt-in sorting, outlier flags and inductive-tail correction of EIS arrays.

Every function validates its data as :class:`EIS_object` does (``EISInputError``
with the reason), rejects a bad argument with ``OptionError`` as the run options
do, and returns copies; only the two inductance helpers and a sorting
``prepare_eis_arrays`` accept any frequency order. Caller arrays are never modified.
The run functions call one helper, ``discard_high_freq_inductive``, and only for
``induct_used=2``. Nothing is averaged, merged or silently dropped: flagged outliers
and the inductive high-frequency points are excluded only on request.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .exceptions import EISInputError, OptionError
from .run_warnings import warn
from .spectrum import MIN_SPECTRUM_FREQUENCIES, EIS_object, _validated_input
from .validation import (
    _validate_bool,
    _validate_finite_real_scalar,
    _validate_positive_integer,
    _validate_positive_scalar,
)

__all__ = ["InductanceEstimate", "PretreatmentResult", "correct_inductive_tail"]
__all__ += ["discard_high_freq_inductive", "estimate_high_frequency_inductance", "prepare_eis_arrays"]

# An outlier must also exceed its larger neighbour residual by this factor.
_LOCAL_OUTLIER_MIN_PROMINENCE = 1.5
# A flag on the second row from an end moves to the end row when the third row's residual is below this
# fraction of what an outlier in the second row would give it (an outlier in the end row gives it nothing).
_LOCAL_OUTLIER_END_FRACTION = 0.5


@dataclass(frozen=True)
class PretreatmentResult:
    """EIS copies (``freq``, ``Z_prime``, signed ``Z_double_prime``), the original row of each returned
    point (``indices``) and the original rows flagged as local outliers (``outliers``)."""

    freq: np.ndarray
    Z_prime: np.ndarray
    Z_double_prime: np.ndarray
    indices: tuple[int, ...]
    outliers: tuple[int, ...] = ()


@dataclass(frozen=True)
class InductanceEstimate:
    """Least-squares fit ``Z'' = intercept_ohm + omega * inductance_h`` on the ``selected_indices`` rows."""

    inductance_h: float
    intercept_ohm: float
    r_squared: float
    rmse_ohm: float
    selected_indices: tuple[int, ...]


def _argument(check, name, value):
    """Return ``check(name, value)``; a bad argument is an ``OptionError``, like a bad run option."""
    try:
        return check(name, value)
    except ValueError as exc:
        raise OptionError(str(exc)) from None


def _count(name, value, low, high=None) -> int:
    count = _argument(_validate_positive_integer, name, value)
    if count < low or (high is not None and count > high):
        raise OptionError(f"{name} must be an integer in [{low}, {high if high is not None else 'inf'}]; got {count}.")
    return count


def _local_outliers(freq, z, threshold, min_points) -> tuple[int, ...]:
    """Rows far (robust score) from the log-frequency interpolation of their two neighbours."""
    if freq.size < min_points:
        warn(f"Outlier flagging skipped: fewer than outlier_min_points={min_points} points.")
        return ()
    order = np.argsort(freq, kind="stable")
    x, z = np.log10(freq[order]), z[order]
    fraction = (x[1:-1] - x[:-2]) / (x[2:] - x[:-2])
    residuals = np.abs(z[1:-1] - (z[:-2] + fraction * (z[2:] - z[:-2])))
    scale = 1.4826 * np.median(np.abs(residuals - np.median(residuals)))
    if not scale > 0.0:
        warn("Outlier flagging skipped: the robust local residual scale is zero.")
        return ()
    neighbours = np.maximum(np.r_[0.0, residuals[:-1]], np.r_[residuals[1:], 0.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        prominent = residuals / neighbours > _LOCAL_OUTLIER_MIN_PROMINENCE
    rows = [int(k) + 1 for k in np.flatnonzero((residuals / scale > threshold) & prominent)]
    # An end row has no residual of its own; it shows in the residual of row 1 (or n-2) only, as an outlier
    # there would. Row 2 (or n-3) tells them apart: an outlier in row 1 gives it (1 - f_2) times the residual.
    n = freq.size
    if n >= 4:
        end = _LOCAL_OUTLIER_END_FRACTION
        if 1 in rows and residuals[1] < end * (1.0 - fraction[1]) * residuals[0]:
            rows[rows.index(1)] = 0
        if n - 2 in rows and residuals[-2] < end * fraction[-2] * residuals[-1]:
            rows[rows.index(n - 2)] = n - 1
    return tuple(sorted(int(order[k]) for k in rows))


def prepare_eis_arrays(
    freq,
    Z_prime,
    Z_double_prime,
    *,
    imaginary="Zpp",
    sort=False,
    flag_outliers=False,
    outlier_threshold=8.0,
    outlier_min_points=7,
    filter_outliers=False,
) -> PretreatmentResult:
    """Return validated EIS copies, optionally sorted and with local outliers flagged or excluded.

    Parameters
    ----------
    freq : array-like
        Frequency values in Hz.
    Z_prime, Z_double_prime : array-like
        Real and imaginary impedance values.
    imaginary : {"Zpp", "-Zpp"}, default="Zpp"
        Input imaginary convention; the result always uses signed ``Z''``.
    sort : {False, "ascending", "descending"}, default=False
        Keep the input order (which must then be monotonic) or sort the copies by frequency.
    flag_outliers : bool, default=False
        Flag points whose robust local complex-residual score exceeds ``outlier_threshold``
        (default 8), for at least ``outlier_min_points`` (default 7) points. An end point is
        flagged in place of its neighbour when the next point inward does not share the deviation.
    filter_outliers : bool, default=False
        Exclude the flagged points from the copies; requires ``flag_outliers=True``.

    Returns
    -------
    PretreatmentResult
        The copies, the original row of each returned point and the flagged rows.

    Raises
    ------
    OptionError
        If ``sort``, a flag, ``outlier_threshold`` or ``outlier_min_points`` is invalid.
    EISInputError
        If the arrays are not a valid spectrum.
    """
    if sort is not False and sort not in ("ascending", "descending"):
        raise OptionError(f"sort must be False, 'ascending' or 'descending'; got {sort!r}.")
    flag_outliers = _argument(_validate_bool, "flag_outliers", flag_outliers)
    if _argument(_validate_bool, "filter_outliers", filter_outliers) and not flag_outliers:
        raise OptionError("filter_outliers=True requires flag_outliers=True, so only flagged outliers are excluded.")
    freq, z_real, z_imag, z = _validated_input(freq, Z_prime, Z_double_prime, imaginary, monotonic=sort is False)[:4]
    outliers = ()
    if flag_outliers:
        threshold = _argument(_validate_positive_scalar, "outlier_threshold", outlier_threshold)
        outliers = _local_outliers(freq, z, threshold, _count("outlier_min_points", outlier_min_points, 3))
    keep = np.flatnonzero(~np.isin(np.arange(freq.size), outliers if filter_outliers else ()))
    if sort is not False:
        keep = keep[np.argsort(freq[keep] if sort == "ascending" else -freq[keep], kind="stable")]
    return PretreatmentResult(freq[keep], z_real[keep], z_imag[keep], tuple(int(i) for i in keep), outliers)


def estimate_high_frequency_inductance(
    freq, Z_prime, Z_double_prime, *, n_points=5, indices=None, imaginary="Zpp"
) -> InductanceEstimate:
    """Estimate the inductance from the high-frequency imaginary impedance.

    Parameters
    ----------
    freq : array-like
        Frequency values in Hz.
    Z_prime, Z_double_prime : array-like
        Real and imaginary impedance values.
    n_points : int, default=5
        Number of highest-frequency rows to fit when ``indices`` is omitted.
    indices : array-like of int, optional
        Explicit original-row indices of the fit window (at least three).
    imaginary : {"Zpp", "-Zpp"}, default="Zpp"
        Signed ``Z''`` input, or a positive ``-Z''`` column.

    Returns
    -------
    InductanceEstimate
        ``Z'' = intercept + omega * L`` fitted by least squares in signed ``Z''``.

    Raises
    ------
    OptionError
        If ``n_points`` or ``indices`` is invalid.
    EISInputError
        If the arrays are not a valid spectrum.
    """
    freq, _, signed = _validated_input(freq, Z_prime, Z_double_prime, imaginary, monotonic=False)[:3]
    if indices is not None:
        selected = np.atleast_1d(np.asarray(indices))
        integer = selected.ndim == 1 and np.issubdtype(selected.dtype, np.integer)
        valid = integer and selected.size >= 3 and np.unique(selected).size == selected.size
        if not valid or np.any(selected < 0) or np.any(selected >= freq.size):
            raise OptionError("indices must be at least three distinct in-range original-row indices.")
    else:
        selected = np.argsort(-freq, kind="stable")[: _count("n_points", n_points, 3, freq.size)]
    omega, z = 2.0 * np.pi * freq[selected], signed[selected]
    design = np.column_stack((omega, np.ones_like(omega)))
    coefficients, *_ = np.linalg.lstsq(design, z, rcond=None)
    ss_res = float(np.sum((z - design @ coefficients) ** 2))
    ss_tot = float(np.sum((z - np.mean(z)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else (1.0 if ss_res <= np.finfo(float).eps else 0.0)
    inductance, intercept = (float(value) for value in coefficients)
    rmse = float(np.sqrt(ss_res / z.size))
    return InductanceEstimate(inductance, intercept, r_squared, rmse, tuple(int(i) for i in selected))


def correct_inductive_tail(freq, Z_prime, Z_double_prime, inductance_h, *, imaginary="Zpp") -> PretreatmentResult:
    """Return EIS copies with ``omega * L`` subtracted from the signed imaginary part.

    Parameters
    ----------
    freq : array-like
        Frequency values in Hz.
    Z_prime, Z_double_prime : array-like
        Real and imaginary impedance values.
    inductance_h : float or InductanceEstimate
        Finite inductance in henries, or a previous estimate.
    imaginary : {"Zpp", "-Zpp"}, default="Zpp"
        Input imaginary convention; the result always uses signed ``Z''``.

    Returns
    -------
    PretreatmentResult
        Copies with ``Z_double_prime = Z_double_prime_signed - omega * L``.

    Raises
    ------
    OptionError
        If ``inductance_h`` is not a finite number or an estimate.
    EISInputError
        If the arrays are not a valid spectrum.
    """
    freq, z_real, signed = _validated_input(freq, Z_prime, Z_double_prime, imaginary, monotonic=False)[:3]
    value = inductance_h.inductance_h if isinstance(inductance_h, InductanceEstimate) else inductance_h
    inductance = _argument(_validate_finite_real_scalar, "inductance_h", value)
    return PretreatmentResult(freq, z_real, signed - 2.0 * np.pi * freq * inductance, tuple(range(freq.size)))


def discard_high_freq_inductive(entry: EIS_object) -> EIS_object:
    """Return ``entry`` without its inductive high-frequency points, as ``induct_used=2`` fits it.

    From the highest frequency downward, the points are dropped until the first with
    ``Z'' < 0``: only that contiguous run with ``Z'' >= 0`` goes. A point with
    ``Z'' >= 0`` at a lower frequency, such as a noisy one of a capacitive arc, is kept.

    Parameters
    ----------
    entry : EIS_object
        Validated spectrum; it is not modified.

    Returns
    -------
    EIS_object
        The remaining points in the order of ``entry``; ``entry`` itself when no
        point is dropped.

    Raises
    ------
    EISInputError
        If fewer frequencies remain than a spectrum needs (five).
    """
    order = np.argsort(-entry.freq, kind="stable")
    capacitive = entry.Z_double_prime[order] < 0.0
    dropped = int(np.argmax(capacitive)) if capacitive.any() else capacitive.size
    if dropped == 0:
        return entry
    remaining = entry.freq.size - dropped
    if remaining < MIN_SPECTRUM_FREQUENCIES:
        raise EISInputError(
            f"induct_used=2 discards the {dropped} highest frequencies, the inductive points (Z'' >= 0), and "
            f"leaves {remaining}; at least {MIN_SPECTRUM_FREQUENCIES} must remain. Use another inductance option."
        )
    keep = np.sort(order[dropped:])
    kept = EIS_object.__new__(EIS_object)
    kept._set_input(_validated_input(entry.freq[keep], entry.Z_prime[keep], entry.Z_double_prime[keep]))
    return entry._keep_convention(kept)
