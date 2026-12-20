"""Run options: choice types, user-facing defaults and one validated dataclass per method.

Options are validated here and nowhere else: building a dataclass checks and
normalizes every field and raises :class:`~pyDRTtools.exceptions.OptionError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from numbers import Integral
from types import MappingProxyType
from typing import Any, Literal, get_args

import numpy as np

from .exceptions import OptionError
from .validation import (
    _is_bool_like,
    _validate_bool,
    _validate_choice,
    _validate_finite_real_scalar,
    _validate_nonnegative_finite_scalar,
    _validate_nonnegative_integer,
    _validate_positive_integer,
    _validate_positive_scalar,
    _validate_unit_interval_scalar,
)

DataUsed = Literal["Combined Re-Im Data", "Im Data", "Re Data"]
DerivativeOrder = Literal["0th order", "1st order", "2nd order", "coefficient identity"]
ShapeControl = Literal["FWHM Coefficient", "Shape Factor"]
RBFType = Literal[
    "Gaussian",
    "C0 Matern",
    "C2 Matern",
    "C4 Matern",
    "C6 Matern",
    "Inverse Quadratic",
    "PWL",
]
CVType = Literal["GCV", "mGCV", "rGCV", "LC", "re-im", "kf", "blocked-kf-1se", "custom"]
InductUsed = Literal[0, 1, 2]
PeakMethod = Literal["separate", "combine"]
PeakSelectionPolicy = Literal["most_prominent", "high_frequency_first", "low_frequency_first"]
# Collocation nodes tau_m = 1/f_m, or 1/(2 pi f_m), where a Debye element has its -Z'' apex at f_m
# (MATLAB DRTtools' 'reciprocal_frequency' and 'characteristic_time').
TauMode = Literal["1/f", "1/(2pi f)"]
FallbackMode = Literal["auto"] | bool
Sampler = Literal["auto", "rejection", "hmc"]
SAMPLER_OPTIONS = get_args(Sampler)

DATA_USED_OPTIONS = get_args(DataUsed)
# The L2 penalties of int (gamma^(k)(u))**2 du, u = ln(tau), offered by the GUI and CLI, as in MATLAB DRTtools;
# "coefficient identity" is accepted as well.
DERIVATIVE_OPTIONS = ("0th order", "1st order", "2nd order")
SHAPE_CONTROL_OPTIONS = get_args(ShapeControl)
RBF_TYPES = get_args(RBFType)
# MATLAB DRTtools' names of two bases.
RBF_TYPE_ALIASES = {"Piecewise linear": "PWL", "Inverse quadratic": "Inverse Quadratic"}
CV_TYPE_OPTIONS = get_args(CVType)
INDUCT_USED_OPTIONS = get_args(InductUsed)
PEAK_METHOD_OPTIONS = get_args(PeakMethod)
PEAK_SELECTION_POLICY_OPTIONS = get_args(PeakSelectionPolicy)
TAU_MODE_OPTIONS = get_args(TauMode)
TAU_MODE_ALIASES = {
    "1/(2πf)": "1/(2pi f)",
    "reciprocal_frequency": "1/f",
    "characteristic_time": "1/(2pi f)",
}
# The default collocation grid of the ridge, Bayesian and peak runs (BHT uses the legacy grid): nodes at
# the characteristic times 1/(2 pi f), continued 0.8 decade toward slow times, so that it covers the window
# [1/(2 pi f_max), 1/(2 pi f_min)] the data constrain and still reaches as far toward slow times as the legacy grid.
DEFAULT_TAU_MODE = "1/(2pi f)"
DEFAULT_TAU_EXTENSION = (0.0, 0.8)
# The legacy grid, the default of MATLAB DRTtools ('reciprocal_frequency'): nodes at 1/f, not extended. Pass it to a
# run to collocate on that grid. Read-only, so that no script can change the grid of every later run that unpacks it.
LEGACY_GRID = MappingProxyType({"tau_mode": "1/f", "tau_extension": (0.0, 0.0)})
# The default grid of the Bayesian Hilbert transform: the legacy grid. On the nodes 1/(2 pi f) it tells a
# Kramers-Kronig consistent spectrum from an inconsistent one much less well (see BHTOptions).
BHT_TAU_MODE, BHT_TAU_EXTENSION = LEGACY_GRID["tau_mode"], LEGACY_GRID["tau_extension"]

COMBINED, RE_DATA, IM_DATA = "Combined Re-Im Data", "Re Data", "Im Data"
# Bases that are not accepted: their slowly decaying tails take up the series resistance (R_inf comes out as 0)
# and leave residuals far above the noise.
REFUSED_RBF_TYPES = ("Inverse Quadric", "Cauchy")
_REFUSED_PWL_PENALTY_MODE = (
    "pwl_penalty_mode is not available: PWL penalizes the integral of the squared first or second derivative of its interpolant in log(tau). "
    "Remove the pwl_penalty_mode option."
)
_REFUSED_RBF_FORWARD_WINDOW = (
    "rbf_forward_window is not available: the A matrix is always integrated over the full line of "
    "x = ln(tau/tau_m). Remove the rbf_forward_window option."
)
_REFUSED_SHAPE_OPTIONS = {
    "pwl_penalty_mode": _REFUSED_PWL_PENALTY_MODE,
    "rbf_forward_window": _REFUSED_RBF_FORWARD_WINDOW,
}
_REFUSED_BHT_START = (
    "{0} is not available: BHT fits once from its deterministic start, with no random restarts. Remove the {0} option."
)
# Options that are not accepted, with the message that passing one raises; a class also rejects those of its bases.
REFUSED_OPTIONS = {
    "RidgeOptions": _REFUSED_SHAPE_OPTIONS,
    "BHTOptions": {
        **_REFUSED_SHAPE_OPTIONS,
        "rng": _REFUSED_BHT_START.format("rng"),
        "bht_seed": _REFUSED_BHT_START.format("bht_seed"),
    },
    "BayesianOptions": {
        "chunk_size": "chunk_size is not available: the band quantiles are evaluated in fixed chunks of 64 "
        "output-tau rows. Remove the chunk_size option.",
    },
}
# "0th order" penalizes int gamma(u)**2 du, the L2 Gram matrix of the basis (MATLAB DRTtools' '0th-order');
# "coefficient identity" penalizes x.T @ I @ x, whose meaning changes with the grid spacing and basis width.
ZEROTH_ORDER = "0th order"
COEFFICIENT_IDENTITY = "coefficient identity"
DERIVATIVE_ALIASES = {
    "zeroth order": ZEROTH_ORDER,
    # MATLAB DRTtools' penalty_type values and the labels of its window.
    "0th-order L2": ZEROTH_ORDER,
    "0th-order": ZEROTH_ORDER,
    "1st-order L2": "1st order",
    "1st-order": "1st order",
    "2nd-order L2": "2nd order",
    "2nd-order": "2nd order",
}
_DERIVATIVE_CHOICES = get_args(DerivativeOrder)

# Ten decades, searched in log(lambda), so differently scaled spectra rarely pin the selector to a boundary.
DEFAULT_LAMBDA_INTERVAL = (1e-8, 1e2)
DEFAULT_LAMBDA_EXPANSION_FACTOR = 100.0
DEFAULT_MAX_LAMBDA_INTERVAL_EXPANSIONS = 3
# Output relaxation times per collocation time.
DEFAULT_OUTPUT_TAU_DENSITY = 10
# A quarter period of the whitened oscillation.
DEFAULT_TRAJECTORY_TIME = math.pi / 2
DEFAULT_MAX_BOUNCES = 10_000
# The ESS of split chains needs at least three draws in each half of a chain.
MIN_RETAINED_DRAWS = 6
# The most decades by which tau_extension may continue the collocation grid of tau_mode past either end.
MAX_TAU_EXTENSION_DECADES = 10.0
# The most nodes of any collocation grid: the grid that tau_mode and tau_extension make of a spectrum, the measured
# grid, a tau_grid, a Custom range of the GUI and a --tau-grid of the command line (the Custom range limit of MATLAB
# DRTtools). A run holds several dense matrices of this order and factorizes them in a time that grows with the cube
# of the count: a Simple run with automatic lambda takes about 30 s at 2000 nodes and 100 s at 3000 on a desktop.
MAX_COLLOCATION_NODES = 2000
# The points per decade of the bounded tau_grid that a refused grid proposes, those of the GUI's Custom range default.
SUGGESTED_TAU_POINTS_PER_DECADE = 10
# A measured band narrower than this many decades limits what any grid can resolve; a refusal says so.
NARROW_BAND_DECADES = 1.0
# The most Gaussian components of a peak fit; each has three parameters, so it also needs three frequencies.
MAX_PEAKS = 10


def collocation_size_problem(nodes, spacing, log_tau_range, *, source="", alternative="", band=None) -> str:
    """Return ``""`` for a collocation grid of at most :data:`MAX_COLLOCATION_NODES` nodes, else why it is refused.

    The text gives ``nodes`` (an int, or ``math.inf`` when the spacing is too small to count them), the mean
    ``spacing`` in decades and ``source``, where the grid comes from, the size of one dense float64 matrix of the fit,
    ``8 (nodes + 2)**2`` bytes, a bounded ``tau_grid`` over ``log_tau_range`` (log10 of the end times in s) and
    ``alternative``; with ``band``, the width in decades of a measured band narrower than :data:`NARROW_BAND_DECADES`,
    it adds that such a band limits the DRT whatever the grid.
    """
    if nodes <= MAX_COLLOCATION_NODES:
        return ""
    if math.isfinite(nodes):
        count, size = f"{nodes:,} nodes", 8.0 * (nodes + 2) ** 2
        memory = f"{size / 2**30:.3g} GiB" if size >= 2**30 else f"{size / 2**20:.3g} MiB"
        memory = f"one dense matrix of the fit would take {memory}"
    else:
        count, memory = "more nodes than a float can count", "its dense matrices would not fit in any memory"
    low, high = log_tau_range
    points = min(MAX_COLLOCATION_NODES, max(2, math.ceil((high - low) * SUGGESTED_TAU_POINTS_PER_DECADE) + 1))
    text = (
        f"The collocation grid would have {count} at a mean spacing of {spacing:.3g} decades"
        f"{f' ({source})' if source else ''}, above the limit of "
        f"{MAX_COLLOCATION_NODES} (MAX_COLLOCATION_NODES): {memory}; a fit holds several and factorizes them in a "
        "time that grows with the cube of the count. Nothing was computed. Collocate on a bounded grid instead, such "
        f"as tau_grid=np.logspace({low:.4g}, {high:.4g}, {points}) over the same span"
    )
    text += f", {alternative}." if alternative else "."
    if band is not None and band < NARROW_BAND_DECADES:
        text += (
            " A smaller grid makes the fit feasible, but the measured band spans only "
            f"{band:.3g} decades, and that still limits what the DRT can resolve."
        )
    return text


def data_parts(data_used, real, imag) -> tuple:
    """Return the values among ``(real, imag)`` that ``data_used`` fits: both, ``(real,)`` or ``(imag,)``."""
    return {COMBINED: (real, imag), RE_DATA: (real,), IM_DATA: (imag,)}[data_used]


def _validate_derivative_order(name, der_used) -> str:
    canonical = DERIVATIVE_ALIASES.get(der_used, der_used) if isinstance(der_used, str) else None
    if canonical not in _DERIVATIVE_CHOICES:
        raise ValueError(
            f"{name} must be {ZEROTH_ORDER!r}, '1st order', '2nd order', or {COEFFICIENT_IDENTITY!r} "
            f"(the DRTtools spellings such as '1st-order L2' are accepted); got {der_used!r}"
        )
    return canonical


def _validate_rbf_type(name, rbf_type) -> str:
    """Return the canonical basis name; the DRTtools spellings are accepted."""
    if isinstance(rbf_type, str) and rbf_type in REFUSED_RBF_TYPES:
        raise ValueError(
            f"{name}={rbf_type!r} is not available: with this basis the fit takes the series resistance "
            "into the DRT (R_inf comes out as 0). Use 'Gaussian' or a Matern basis."
        )
    canonical = RBF_TYPE_ALIASES.get(rbf_type, rbf_type) if isinstance(rbf_type, str) else None
    if canonical not in RBF_TYPES:
        raise ValueError(
            f"Unknown {name} {rbf_type!r}; valid options are {RBF_TYPES} "
            "(the DRTtools spellings 'Piecewise linear' and 'Inverse quadratic' are accepted)."
        )
    return canonical


def _interval(name, value, check) -> tuple[float, float]:
    """Return ``(lower, upper)`` with both values passing ``check`` and ``lower < upper``."""
    try:
        if isinstance(value, (str, bytes)):
            raise TypeError
        lower, upper = value
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a two-value (lower, upper) interval; got {value!r}.") from None
    lower, upper = check(f"{name}[0]", lower), check(f"{name}[1]", upper)
    if not lower < upper:
        raise ValueError(f"{name} must satisfy lower < upper; got {value!r}.")
    return lower, upper


def _validate_rbf_derivative_combination(rbf_type, der_used) -> None:
    """Reject RBF/regularization pairs without a defined derivative Gram."""
    if der_used != COEFFICIENT_IDENTITY:
        from .rbf_kernels import penalty_problem  # rbf_kernels imports this module

        if problem := penalty_problem(rbf_type, der_used):
            raise OptionError(problem)


def _validate_tau_extension(name, value) -> tuple[float, float]:
    """Return ``(fast, slow)`` decades of collocation-grid extension: two numbers in ``[0, MAX_TAU_EXTENSION_DECADES]``."""
    try:
        if isinstance(value, (str, bytes)):
            raise TypeError
        fast, slow = value
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a (fast, slow) pair of decades; got {value!r}.") from None
    decades = (
        _validate_nonnegative_finite_scalar(f"{name}[0]", fast),
        _validate_nonnegative_finite_scalar(f"{name}[1]", slow),
    )
    for side, extension in zip(("fast", "slow"), decades):
        if extension > MAX_TAU_EXTENSION_DECADES:
            raise ValueError(
                f"{name} extends the {side} side by {extension:g} decades; "
                f"the most is {MAX_TAU_EXTENSION_DECADES:g} decades on each side."
            )
    return decades


def _validate_tau_grid(name, value) -> tuple[float, ...]:
    """Return a custom collocation grid: from two to :data:`MAX_COLLOCATION_NODES` finite, positive, strictly
    monotonic timescales."""
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of timescales; got {value!r}.")
    try:
        grid = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a sequence of real timescales; got {value!r}.") from None
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError(
            f"{name} must be a one-dimensional sequence of at least two timescales; got shape {grid.shape}."
        )
    if not (np.all(np.isfinite(grid)) and np.all(grid > 0.0)):
        raise ValueError(f"{name} must hold finite, positive timescales.")
    spacing = np.diff(grid)
    if not (np.all(spacing > 0.0) or np.all(spacing < 0.0)):
        raise ValueError(f"{name} must be strictly monotonic (ascending or descending).")
    ends = np.log10([grid.min(), grid.max()])
    spacing = (ends[1] - ends[0]) / (grid.size - 1)
    if problem := collocation_size_problem(
        grid.size, spacing, tuple(ends), source=f"the {grid.size:,} timescales of {name}"
    ):
        raise ValueError(f"{name}: {problem}")
    return tuple(float(tau) for tau in grid)


def _validate_tau_mode(name, value) -> str:
    """Return the canonical collocation-node rule, ``"1/f"`` or ``"1/(2pi f)"``; the aliases are accepted."""
    if isinstance(value, str):
        value = TAU_MODE_ALIASES.get(value.strip(), value.strip())
    if value not in TAU_MODE_OPTIONS:
        raise ValueError(
            f"{name} must be '1/f' or '1/(2pi f)' (aliases '1/(2πf)', 'reciprocal_frequency', "
            f"'characteristic_time'); got {value!r}."
        )
    return value


def _validate_sampler(name, value) -> str:
    """Return one of :data:`SAMPLER_OPTIONS`; ``"gibbs"`` is rejected with a message of its own."""
    if isinstance(value, str) and value == "gibbs":
        raise ValueError(
            "sampler='gibbs' is not available: a coordinate Gibbs sampler does not mix on the "
            "correlated DRT posterior. Use 'auto' (the default), 'rejection' or 'hmc'."
        )
    return _validate_choice(name, value, SAMPLER_OPTIONS)


def _validate_fallback_on_boundary(name, value) -> str | bool:
    """Return ``"auto"``, ``True`` or ``False``; numbers and other text are rejected like a non-boolean."""
    if isinstance(value, str) and value == "auto":
        return "auto"
    if _is_bool_like(value):
        return bool(value)
    raise ValueError(f"{name} must be 'auto', True, or False; got {value!r}.")


def _check_collocation_grid(options) -> None:
    """Reject a custom ``tau_grid`` together with a nonzero ``tau_extension`` other than the default of the
    options class, which defines the grid too, and a ``tau_grid`` too short for the PWL second-derivative penalty.

    A ``tau_grid`` replaces the nodes of ``tau_mode`` and the default extension: they are stored as those of the
    legacy grid, ``"1/f"`` and ``(0, 0)``. The default ``tau_mode`` cannot be told from one given, so a
    ``tau_mode`` beside a ``tau_grid`` is not used.
    """
    if options.tau_grid is not None:
        object.__setattr__(options, "tau_mode", LEGACY_GRID["tau_mode"])
        if options.tau_extension == type(options).tau_extension:
            object.__setattr__(options, "tau_extension", LEGACY_GRID["tau_extension"])
    if options.tau_grid is not None and any(options.tau_extension):
        raise OptionError(
            "tau_grid and a nonzero tau_extension both define the collocation grid; give one of them "
            f"(got tau_extension={options.tau_extension!r})."
        )
    if (
        options.tau_grid is not None
        and len(options.tau_grid) < 3
        and (options.rbf_type, options.der_used) == ("PWL", "2nd order")
    ):
        raise OptionError(
            "rbf_type='PWL' with der_used='2nd order' needs a tau_grid of at least 3 timescales: the second "
            f"derivative is taken at the interior nodes; got {len(options.tau_grid)}."
        )


def _validate_sigma_n(name, value):
    """Validate a shared or ``(sigma_re, sigma_im)`` noise level."""
    if not isinstance(value, (str, bytes)) and getattr(value, "shape", ()) in ((), None):
        try:
            sigma = _validate_positive_scalar(name, value)
        except ValueError:
            pass
        else:
            return _check_noise_precision(sigma)
    try:
        values = tuple(value) if not isinstance(value, (str, bytes)) else ()
    except TypeError:
        values = ()
    if len(values) != 2:
        raise ValueError(f"{name} must be a positive finite scalar or a (sigma_re, sigma_im) pair; got {value!r}.")
    return _check_noise_precision(
        (_validate_positive_scalar(f"{name}[0]", values[0]), _validate_positive_scalar(f"{name}[1]", values[1]))
    )


def _check_noise_precision(sigma_n):
    """Return ``sigma_n`` if its noise precision ``1 / sigma_n**2`` (and their mean for a pair) is finite and positive."""
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        precision = 1.0 / np.square(np.atleast_1d(np.asarray(sigma_n, dtype=float)))
        usable = np.all(np.isfinite(precision) & (precision > 0)) and np.isfinite(precision.mean())
    if not usable:
        raise ValueError(
            f"sigma_n={sigma_n!r} is too extreme: its noise precision 1/sigma_n**2 is not a finite number."
        )
    return sigma_n


def _validate_de_mutation(name, value) -> float | tuple[float, float]:
    if isinstance(value, (tuple, list)):
        values = _interval(name, value, _validate_finite_real_scalar)
    else:
        values = (_validate_finite_real_scalar(name, value),)
    if not (0 <= values[0] and values[-1] < 2):
        raise ValueError(f"{name} must be a finite real scalar or (lower, upper) pair in [0, 2); got {value!r}.")
    return values if len(values) == 2 else values[0]


def _validate_selection_policy(name, value) -> str:
    """Canonical peak selection policy; spaced or hyphenated spellings are accepted."""
    if isinstance(value, str):
        value = value.strip().lower().replace("-", " ").replace(" ", "_")
    return _validate_choice(name, value, PEAK_SELECTION_POLICY_OPTIONS)


def _validate_peak_rng(name, value):
    """A local Generator or RandomState, or a non-negative integer seed; accepted, the peak fit is deterministic."""
    if value is None or (isinstance(value, Integral) and not _is_bool_like(value) and value >= 0):
        return value
    if isinstance(value, (np.random.Generator, np.random.RandomState)) and value is not np.random.mtrand._rand:
        return value
    raise ValueError(
        f"{name} must be a numpy.random.Generator, a RandomState or a non-negative integer seed, "
        f"not NumPy's global RNG; got {value!r}."
    )


def max_peak_count(n_frequencies) -> int:
    """Return the most peaks that ``n_frequencies`` support: three per peak, at most ``MAX_PEAKS``."""
    return min(MAX_PEAKS, int(n_frequencies) // 3)


def check_peak_count(N_peaks, n_frequencies) -> None:
    """Raise OptionError if ``N_peaks`` exceeds the peaks that the fitted ``n_frequencies`` support."""
    limit = max_peak_count(n_frequencies)
    if N_peaks > limit:
        raise OptionError(
            f"N_peaks={N_peaks} exceeds the {limit} peaks that {n_frequencies} frequencies support "
            f"(three parameters per peak, at most {MAX_PEAKS})."
        )


def _induct_used(name, value) -> int:
    if _is_bool_like(value) or not isinstance(value, Integral) or int(value) not in INDUCT_USED_OPTIONS:
        raise ValueError(f"{name} must be 0, 1, or 2; got {value!r}")
    return int(value)


def _open_unit_interval(name, value) -> float:
    value = _validate_finite_real_scalar(name, value)
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1; got {value!r}.")
    return value


def _expansion_factor(name, value) -> float:
    value = _validate_positive_scalar(name, value)
    if value <= 1.0:
        raise ValueError(f"{name} must be finite and greater than 1; got {value!r}.")
    return value


# Fields whose None means "not given" and is kept as is.
_OPTIONAL_FIELDS = frozenset(
    {"sigma_n", "seed", "tau_grid", "separate_max_relative_l2_error", "combine_max_relative_l2_error"}
)


def _validate_fields(options, checks) -> None:
    """Normalize every field named in ``checks`` in place, turning failures into OptionError.

    A check is a tuple of the allowed values or a ``check(name, value)`` callable.
    """
    try:
        for name, check in checks.items():
            value = getattr(options, name)
            if value is None and name in _OPTIONAL_FIELDS:
                continue
            value = _validate_choice(name, value, check) if isinstance(check, tuple) else check(name, value)
            object.__setattr__(options, name, value)
    except (TypeError, ValueError) as exc:
        raise OptionError(str(exc)) from exc


def _reject_removed(cls, kwargs) -> None:
    for base in cls.__mro__:
        for name, message in REFUSED_OPTIONS.get(base.__name__, {}).items():
            if name in kwargs:
                raise OptionError(message)


class _Options:
    def __new__(cls, *args, **kwargs):
        # Here, not in __post_init__, so that a rejected option raises its own message, not the unknown-keyword error.
        _reject_removed(cls, kwargs)
        return super().__new__(cls)

    def as_kwargs(self) -> dict:
        """Return the options as a plain keyword dictionary.

        Returns
        -------
        dict
            Field name to validated value.
        """
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def build(cls, **kwargs):
        """Return validated options; an unknown keyword raises ``OptionError`` like an invalid value.

        Returns
        -------
        _Options
            An instance of ``cls``.
        """
        _reject_removed(cls, kwargs)
        valid = [f.name for f in fields(cls)]
        unknown = [name for name in kwargs if name not in valid]
        if unknown:
            raise OptionError(f"Unknown {cls.__name__} option {unknown[0]!r}; valid options are {', '.join(valid)}.")
        return cls(**kwargs)


_SHAPE_CHECKS = {
    "rbf_type": _validate_rbf_type,
    "der_used": _validate_derivative_order,
    "shape_control": SHAPE_CONTROL_OPTIONS,
    "coeff": _validate_positive_scalar,
    "output_tau_density": _validate_positive_integer,
}
_GRID_CHECKS = {
    "tau_mode": _validate_tau_mode,
    "tau_extension": _validate_tau_extension,
    "tau_grid": _validate_tau_grid,
}


@dataclass(frozen=True, kw_only=True)
class RidgeOptions(_Options):
    """Options of a Simple (ridge) run.

    Parameters
    ----------
    rbf_type : str, default="Gaussian"
        Radial basis function used for discretization, or ``"PWL"``. The
        MATLAB DRTtools names ``"Piecewise linear"`` and ``"Inverse
        quadratic"`` are accepted for ``"PWL"`` and ``"Inverse Quadratic"``.
    data_used : {"Combined Re-Im Data", "Im Data", "Re Data"}, default="Combined Re-Im Data"
        Impedance component or components used for regression.
    induct_used : {0, 1, 2}, default=1
        Inductance treatment: 1 includes a series inductance, 0 and 2 do not.
        2 ("discard inductive data") first drops the inductive points above the
        fastest point with ``Z'' < 0``; the result's ``frequency`` holds the
        points that were kept.
    der_used : {"0th order", "1st order", "2nd order", "coefficient identity"}, default="1st order"
        Regularization: ``"0th order"``, ``"1st order"`` and ``"2nd order"``
        penalize ``int (gamma^(k)(u))**2 du`` over ``u = ln(tau)``, the L2
        norm of the DRT or of its derivative, as in MATLAB DRTtools
        (``"zeroth order"`` is accepted for ``"0th order"``, and the DRTtools
        spellings ``"0th-order L2"``, ``"1st-order L2"``, ``"2nd-order L2"``
        and ``"0th-order"``, ``"1st-order"``, ``"2nd-order"`` for the three
        orders).
        ``"coefficient identity"`` penalizes the coefficients, ``x.T @ x``.
    cv_type : str, default="mGCV"
        Lambda selector: ``"GCV"``, ``"mGCV"``, ``"rGCV"``, ``"LC"``,
        ``"re-im"``, ``"kf"``, ``"blocked-kf-1se"``, or ``"custom"`` to use
        ``reg_param`` directly. GCV is available and tends to under-smooth
        noisy multi-arc spectra.
    reg_param : float, default=1e-3
        Regularization parameter of ``cv_type="custom"``.
    shape_control : {"FWHM Coefficient", "Shape Factor"}, default="FWHM Coefficient"
        ``"FWHM Coefficient"`` converts ``coeff`` through the mean log spacing
        of the collocation grid and the kernel FWHM; ``"Shape Factor"`` uses
        it as epsilon.
    coeff : float, default=0.5
        Positive shape-control value.
    sigma_n : float or tuple of float, optional
        Known noise standard deviation, shared or ``(sigma_re, sigma_im)``;
        a pair weights the two branches. ``None`` estimates the posterior
        scale from the residuals.
    lambda_interval : tuple of float, default=(1e-8, 1e2)
        Positive ``(minimum, maximum)`` selector interval.
    adaptive_lambda_interval : bool, default=False
        Widen the interval and search again when the optimum is on a boundary.
        ``blocked-kf-1se`` always widens its grid where its rule touches an end.
    lambda_expansion_factor : float, default=100.0
        Multiplicative interval-expansion factor, greater than 1.
    lambda_max_expansions : int, default=3
        Maximum number of interval expansions.
    fallback_on_boundary : {"auto", True, False}, default="auto"
        What happens when ``"GCV"``, ``"mGCV"``, ``"rGCV"`` or ``"kf"`` clip
        onto the lower end of ``lambda_interval``. ``"auto"`` switches to
        ``"blocked-kf-1se"`` when blocked validation finds a lambda that is
        not smaller (as on measured spectra with an inductive or diffusion
        mismatch; a selection of the lower end itself counts), and keeps the
        lower-end lambda when blocked validation follows its widened grid
        below it (as on noise-free spectra), or when its
        lambda lies on the upper end of its widened grid or above
        ``lambda_interval`` (its held-out loss is flat, as when the
        collocation grid stops short of a process), with a warning. On the
        grids of ``DEFAULT_TAU_MODE`` (the default grid and any other
        ``tau_extension`` of it, no ``tau_grid``) ``"auto"`` also asks blocked validation, by the same
        rule, after a GCV, mGCV or rGCV selection (not kf) inside the interval
        when the same selector selects the lower end on the legacy grid
        ``tau = 1/f``, so that default runs on measured spectra such as
        ``data_1.csv`` fall back as they do on the legacy grid (it costs one
        more scan on ``1/f``, and the blocked validation, about 13 s there,
        when it fires). ``True`` always
        switches to ``"blocked-kf-1se"`` from the lower end; ``False`` never
        switches and keeps the selection with its boundary warning.
    output_tau_density : int, default=10
        Output relaxation times per collocation time, over the collocation grid.
    tau_mode : {"1/f", "1/(2pi f)"}, default="1/(2pi f)"
        Collocation nodes of the basis functions. ``"1/(2pi f)"`` places them
        at the characteristic relaxation times ``tau_m = 1/(2 pi f_m)``, where
        a Debye element with relaxation time ``tau_m`` has its ``-Z''`` apex
        at ``f_m`` (MATLAB DRTtools' ``'characteristic_time'``); ``"1/f"``
        places them at the legacy nodes ``tau_m = 1/f_m`` (MATLAB DRTtools'
        default ``'reciprocal_frequency'``). ``"1/(2πf)"``,
        ``"reciprocal_frequency"`` and ``"characteristic_time"`` are accepted
        as aliases. It combines with ``tau_extension``, which continues the
        selected grid past its fast and slow ends. ``tau_mode="1/f"`` with
        ``tau_extension=(0, 0)`` gives the legacy grid.
    tau_extension : tuple of float, default=(0.0, 0.8)
        ``(fast, slow)`` decades by which the collocation grid of ``tau_mode``
        continues below its fast end and above its slow end, at the mean log
        spacing of the measured grid (the smallest whole number of steps that
        covers each amount). ``(0, 0)`` keeps the grid at the measured
        nodes; the default carries the ``1/(2pi f)`` grid as far toward slow
        times as the legacy grid ``1/f`` reaches. Each entry is at most
        ``MAX_TAU_EXTENSION_DECADES`` (10). A run whose grid would have more
        than ``MAX_COLLOCATION_NODES`` (2000) nodes, as a band of closely
        spaced frequencies gives, raises ``EISInputError`` before anything is
        built; the grid is never coarsened.
    tau_grid : tuple of float, optional
        Custom collocation grid: at least two finite, positive, strictly
        monotonic timescales (three with ``rbf_type="PWL"`` and
        ``der_used="2nd order"``) and at most ``MAX_COLLOCATION_NODES``
        (2000), used instead of the grid of ``tau_mode``;
        it may have more or fewer points than the spectrum has frequencies.
        ``None`` (default) keeps the grid of ``tau_mode``. It replaces the
        nodes of ``tau_mode`` and the default ``tau_extension``, which are
        then stored as ``"1/f"`` and ``(0, 0)``: a ``tau_mode`` beside it
        is not used, and a nonzero ``tau_extension`` other than the default
        raises ``OptionError``.
    grid_check : bool, default=True
        Compare the run with a refit at its lambda and basis width on its grid
        continued by one decade on each side, and warn when the refit moves
        resistance past the fast end (``SimpleResult.grid_sensitivity``). It
        costs one more assembly and solve; ``False`` skips it. It does not
        apply to a custom ``tau_grid``, and it is skipped, with a note, when
        the continued grid would have more than ``MAX_COLLOCATION_NODES``
        nodes.

    Raises
    ------
    OptionError
        If any option is invalid.
    """

    rbf_type: RBFType = "Gaussian"
    data_used: DataUsed = COMBINED
    induct_used: InductUsed = 1
    der_used: DerivativeOrder = "1st order"
    cv_type: CVType = "mGCV"
    reg_param: float = 1e-3
    shape_control: ShapeControl = "FWHM Coefficient"
    coeff: float = 0.5
    sigma_n: float | tuple[float, float] | None = None
    lambda_interval: tuple[float, float] = DEFAULT_LAMBDA_INTERVAL
    adaptive_lambda_interval: bool = False
    lambda_expansion_factor: float = DEFAULT_LAMBDA_EXPANSION_FACTOR
    lambda_max_expansions: int = DEFAULT_MAX_LAMBDA_INTERVAL_EXPANSIONS
    fallback_on_boundary: FallbackMode = "auto"
    output_tau_density: int = DEFAULT_OUTPUT_TAU_DENSITY
    tau_mode: TauMode = DEFAULT_TAU_MODE
    tau_extension: tuple[float, float] = DEFAULT_TAU_EXTENSION
    tau_grid: tuple[float, ...] | None = None
    grid_check: bool = True

    def __post_init__(self) -> None:
        _validate_fields(
            self,
            {
                **_SHAPE_CHECKS,
                **_GRID_CHECKS,
                "grid_check": _validate_bool,
                "data_used": DATA_USED_OPTIONS,
                "induct_used": _induct_used,
                "cv_type": CV_TYPE_OPTIONS,
                "reg_param": _validate_positive_scalar,
                "sigma_n": _validate_sigma_n,
                "lambda_interval": lambda name, value: _interval(name, value, _validate_positive_scalar),
                "adaptive_lambda_interval": _validate_bool,
                "lambda_expansion_factor": _expansion_factor,
                "lambda_max_expansions": _validate_nonnegative_integer,
                "fallback_on_boundary": _validate_fallback_on_boundary,
            },
        )
        if self.cv_type == "re-im" and self.data_used != COMBINED:
            raise OptionError(
                "The re-im selector requires data_used='Combined Re-Im Data'; a single branch cannot be "
                f"predicted from the other (got {self.data_used!r})."
            )
        _check_collocation_grid(self)
        _validate_rbf_derivative_combination(self.rbf_type, self.der_used)


@dataclass(frozen=True, kw_only=True)
class BayesianOptions(RidgeOptions):
    """Options of a Bayesian run: the ridge options plus the sampler controls.

    The ridge fields are documented on :class:`RidgeOptions`; ``sigma_n=None``
    estimates the noise from the ridge residuals and records the value.
    ``der_used`` must be ``"0th order"``, ``"1st order"`` or ``"2nd order"``:
    the prior is a function-space L2 penalty of the DRT or of its derivative,
    not the coefficient identity.

    Parameters
    ----------
    sampler : {"auto", "rejection", "hmc"}, default="auto"
        ``"rejection"`` draws independent, exact samples with an orthant
        rejection envelope (MATLAB DRTtools); ``"hmc"`` runs exact HMC.
        ``"auto"`` tries the envelope on 256 pilot proposals from a fixed
        random stream, independent of ``seed``, and uses rejection when at
        least 8 are accepted, else HMC; the pilot draws are discarded.
        Rejection fills the same chains (``NMC_sample`` per chain, ``burn_in``
        discarded) and ignores the HMC controls below. A forced
        ``"rejection"`` run stops with a ``SolverError`` after 65 536
        consecutive rejected proposals. ``"gibbs"`` is not accepted.
    NMC_sample : int, default=750
        Stored draws per chain, burn-in included.
    burn_in : int, optional
        Leading draws per chain discarded, during which the HMC trajectory
        time adapts; at least six must remain. ``None`` (the default) discards
        half, ``NMC_sample // 2``.
    n_chains : int, default=4
        Independent chains, seeded by ``SeedSequence(seed).spawn(n_chains)``.
    seed : int, optional
        Root seed; ``None`` draws fresh entropy and records it in
        ``diagnostics["seed"]``.
    credible_level : float, default=0.99
        Central credible probability, strictly between 0 and 1.
    trajectory_time : float, default=pi/2
        HMC travel time per draw; with ``random_trajectory_time`` the upper
        end of the drawn times.
    random_trajectory_time : {"auto", True, False}, default="auto"
        ``True`` draws each travel time uniformly from ``(0, trajectory_time]``,
        independently of the state, so the target is unchanged. It about halves
        the reflections on spectra whose MAP lies on many walls gamma = 0, and
        lets chains mix that the fixed time leaves stuck, but on an ordinary
        spectrum it gives 3 to 5 times fewer effective draws per draw (the
        fixed pi/2 decorrelates a Gaussian best). ``"auto"`` keeps the fixed
        time until a warmup trajectory needs more than
        ``max_bounces_per_trajectory`` reflections, and draws the time from
        then on; like the warmup halving, the choice is frozen after burn-in.
        ``False`` always keeps the fixed time. MATLAB DRTtools always
        draws it (``True``). ``diagnostics["random_trajectory_time"]`` says,
        per chain, whether it was drawn.
    max_bounces_per_trajectory : int, default=10000
        HMC reflections allowed per trajectory; a trajectory that needs more
        is rejected and the chain stays put. A chain of which more than half
        of the first 100 trajectories need more, or fewer than 5 move it,
        stops the run with a ``SolverError``: raising this cap is one remedy.
        10 000 as in MATLAB DRTtools.
    parallel : bool, default=False
        Run the chains in worker processes with identical draws; a script must
        start the run under ``if __name__ == "__main__":``. When the processes
        cannot start, the chains run one after the other with a warning. The
        GUI and ``pyDRTtools batch`` set it.

    Raises
    ------
    OptionError
        If any option is invalid.
    """

    sampler: Sampler = "auto"
    NMC_sample: int = 750
    burn_in: int | None = None
    n_chains: int = 4
    seed: int | None = None
    credible_level: float = 0.99
    trajectory_time: float = DEFAULT_TRAJECTORY_TIME
    max_bounces_per_trajectory: int = DEFAULT_MAX_BOUNCES
    random_trajectory_time: FallbackMode = "auto"
    parallel: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_fields(
            self,
            {
                "sampler": _validate_sampler,
                "NMC_sample": _validate_positive_integer,
                # NMC_sample is checked first; None is the 50% default.
                "burn_in": lambda name, value: (
                    self.NMC_sample // 2 if value is None else _validate_nonnegative_integer(name, value)
                ),
                "n_chains": _validate_positive_integer,
                "seed": _validate_nonnegative_integer,
                "credible_level": _open_unit_interval,
                "trajectory_time": _validate_positive_scalar,
                "max_bounces_per_trajectory": _validate_positive_integer,
                "random_trajectory_time": _validate_fallback_on_boundary,
                "parallel": _validate_bool,
            },
        )
        if self.NMC_sample - self.burn_in < MIN_RETAINED_DRAWS:
            raise OptionError(
                f"burn_in must leave at least {MIN_RETAINED_DRAWS} draws per chain "
                f"(NMC_sample - burn_in >= {MIN_RETAINED_DRAWS})."
            )
        # The prior is the non-hierarchical function-space penalty; "0th order" is the L2 Gram matrix of the basis.
        if self.der_used == COEFFICIENT_IDENTITY:
            raise OptionError(
                "The Bayesian run takes a function-space prior: der_used must be '0th order', '1st order' or "
                f"'2nd order', not {COEFFICIENT_IDENTITY!r}."
            )


@dataclass(frozen=True, kw_only=True)
class BHTOptions(_Options):
    """Options of a Bayesian Hilbert transform (BHT) consistency run.

    BHT collocates on the legacy grid ``tau = 1/f`` by default
    (``BHT_TAU_MODE``, ``BHT_TAU_EXTENSION``), not on the default grid of the
    ridge runs; ``tau_mode``, ``tau_extension`` or ``tau_grid`` changes the
    grid. On the nodes ``1/(2 pi f)`` BHT tells a Kramers-Kronig consistent
    spectrum from an inconsistent one much less well, and it resolves the
    series inductance about ten times less precisely. For an exact ZARC
    against the same spectrum with ``Z''`` halved, ``s_HD`` of the real part:

    ==============================  ==========  ======
    Grid                            consistent  halved
    ==============================  ==========  ======
    ``1/f`` (default)               0.77        0.11
    ``1/(2 pi f)`` + 0.8 slow       0.61        0.42
    ==============================  ==========  ======

    Parameters
    ----------
    rbf_type, der_used, shape_control, coeff, output_tau_density, tau_grid
        As in :class:`RidgeOptions`. ``der_used="coefficient identity"``
        needs ``legacy_prior=True``: with the ridge prior of ``sigma_beta`` an
        identity penalty duplicates it and ``sigma_lambda`` is not identified.
        ``"0th order"`` is allowed: its L2 Gram matrix is not the identity,
        but on a grid much coarser than the basis width it approaches a
        multiple of it, and ``sigma_lambda`` is then weakly identified.
    tau_mode : {"1/f", "1/(2pi f)"}, default="1/f"
        As in :class:`RidgeOptions`, with the legacy nodes ``tau_m = 1/f_m``
        as the default.
    tau_extension : tuple of float, default=(0.0, 0.0)
        As in :class:`RidgeOptions`; by default the grid is not extended.
    induct_used : {0, 1, 2}, default=0
        Every BHT run fits a series inductance L_0, the ``2 pi f`` column of
        the imaginary branch, as Liu et al. (2020) did: 0 and 1 give the same
        run, and 2 first discards the inductive points above the fastest point
        with ``Z'' < 0``. Without L_0 an inductive tail is fitted by a negative
        DRT at short tau, whose Hilbert transform shifts the predicted real part
        and collapses the real-part scores; on a spectrum without inductance the
        fitted L_0 is close to 0 and the scores are unchanged.
    legacy_prior : bool, default=False
        Use the prior of Liu et al. (2020): R_inf and L_0 are shrunk towards 0
        by the Gaussian prior of the DRT coefficients.
        By default R_inf and L_0 have a flat prior and are projected out of the
        evidence (REML), so the fit does not depend on how large they are.

    Raises
    ------
    OptionError
        If any option is invalid.
    """

    rbf_type: RBFType = "Gaussian"
    der_used: DerivativeOrder = "1st order"
    shape_control: ShapeControl = "FWHM Coefficient"
    coeff: float = 0.5
    output_tau_density: int = DEFAULT_OUTPUT_TAU_DENSITY
    tau_mode: TauMode = BHT_TAU_MODE
    tau_extension: tuple[float, float] = BHT_TAU_EXTENSION
    tau_grid: tuple[float, ...] | None = None
    induct_used: InductUsed = 0
    legacy_prior: bool = False

    def __post_init__(self) -> None:
        _validate_fields(
            self, {**_SHAPE_CHECKS, **_GRID_CHECKS, "induct_used": _induct_used, "legacy_prior": _validate_bool}
        )
        _check_collocation_grid(self)
        _validate_rbf_derivative_combination(self.rbf_type, self.der_used)
        if self.der_used == COEFFICIENT_IDENTITY and not self.legacy_prior:
            raise OptionError(
                f"BHT with der_used={COEFFICIENT_IDENTITY!r} needs legacy_prior=True: the identity penalty "
                "duplicates the sigma_beta prior and leaves sigma_lambda unidentified. Use '1st order' or '2nd order'."
            )


@dataclass(frozen=True, kw_only=True)
class PeakOptions(RidgeOptions):
    """Options of a peak analysis: the ridge options plus the Gaussian peak fit.

    Parameters
    ----------
    peak_method : {"combine", "separate"}, default="combine"
        ``"combine"`` fits one Gaussian after the other, each to the positive
        residual of the previous ones, then refines all of them jointly, as
        MATLAB DRTtools does. ``"separate"`` keeps the one-by-one fit.
    N_peaks : int, default=1
        Number of components, at most ``min(10, floor(N / 3))`` for the
        ``N`` frequencies of the fitted spectrum (after the inductive
        discard of ``induct_used=2``): each peak has three parameters. A
        larger count raises ``OptionError`` before the ridge run; a DRT
        without positive residual for all of them raises ``SolverError``.
    rng : numpy.random.Generator, optional
        Accepted for compatibility (a RandomState or an integer seed also
        work) and unused: the fit is deterministic.
    height_threshold_factor : float, default=0.05
        Minimum candidate height as a multiple of ``mean(gamma)``.
    peak_distance : int, default=5
        Minimum candidate separation in grid points.
    selection_policy : {"most_prominent", "high_frequency_first", "low_frequency_first"}, default="most_prominent"
        Seeds of separate mode: the tallest positive maximum of the residual
        after the first one, or one seed per maximum of the DRT passing the
        thresholds, smallest or largest tau first, then the largest positive
        residual once those are used up (with a warning). Combine mode always
        uses ``"most_prominent"``. Spaced spellings are accepted.
    peak_prominence, peak_width : float, default=0.0
        Minimum prominence (gamma units) and half-prominence width (grid points).
    separate_max_relative_l2_error, combine_max_relative_l2_error : float, optional
        Fit-quality limits; by default the relative L2 error is only reported.
    de_popsize, de_mutation, de_recombination, de_maxiter
        Accepted and validated for compatibility, and unused: no differential
        evolution runs.

    Raises
    ------
    OptionError
        If any option is invalid.
    """

    peak_method: PeakMethod = "combine"
    N_peaks: int = 1
    rng: Any | None = field(default=None, compare=False)
    height_threshold_factor: float = 0.05
    peak_distance: int = 5
    selection_policy: PeakSelectionPolicy = "most_prominent"
    peak_prominence: float = 0.0
    peak_width: float = 0.0
    separate_max_relative_l2_error: float | None = None
    combine_max_relative_l2_error: float | None = None
    de_popsize: int = 30
    de_mutation: float | tuple[float, float] = (0.5, 1.5)
    de_recombination: float = 0.9
    de_maxiter: int = 200

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_fields(
            self,
            {
                "peak_method": PEAK_METHOD_OPTIONS,
                "N_peaks": _validate_positive_integer,
                "rng": _validate_peak_rng,
                "height_threshold_factor": _validate_nonnegative_finite_scalar,
                "peak_distance": _validate_positive_integer,
                "selection_policy": _validate_selection_policy,
                "peak_prominence": _validate_nonnegative_finite_scalar,
                "peak_width": _validate_nonnegative_finite_scalar,
                "separate_max_relative_l2_error": _validate_nonnegative_finite_scalar,
                "combine_max_relative_l2_error": _validate_nonnegative_finite_scalar,
                "de_popsize": _validate_positive_integer,
                "de_mutation": _validate_de_mutation,
                "de_recombination": _validate_unit_interval_scalar,
                "de_maxiter": _validate_nonnegative_integer,
            },
        )


__all__ = [
    "RidgeOptions",
    "BayesianOptions",
    "BHTOptions",
    "PeakOptions",
    "DEFAULT_TAU_MODE",
    "DEFAULT_TAU_EXTENSION",
    "LEGACY_GRID",
]
