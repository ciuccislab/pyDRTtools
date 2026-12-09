"""Scalar and EIS-array checks shared by the options and the run functions, plus ``readonly``."""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral
from types import MappingProxyType

import numpy as np


class _BooleanNumericTypeError(TypeError, ValueError):
    """Boolean supplied where a numeric scalar or integer is required."""


def _input_error_message(what_happened: str, next_step: str) -> str:
    """Return the standard two-part input error text."""

    def sentence(text):
        text = str(text).strip()
        return text if text.endswith((".", "!", "?")) else text + "."

    return f"What happened: {sentence(what_happened)} Next step: {sentence(next_step)}"


def _is_bool_like(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def _reject_bool(name: str, expected: str, value) -> None:
    if _is_bool_like(value):
        raise _BooleanNumericTypeError(f"{name} must be {expected}; boolean values are not accepted; got {value!r}.")


def _scalar(name: str, value, expected: str) -> float:
    """Return a real number as a float; text is not a number, whatever it spells."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    _reject_bool(name, expected, value)
    if np.iscomplexobj(value) or isinstance(value, (str, bytes)) or getattr(value, "shape", ()) not in ((), None):
        raise ValueError(f"{name} must be {expected}; got {value!r}.")
    try:
        return float(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{name} must be {expected}; got {value!r}.") from None


def _validate_finite_real_scalar(name: str, value) -> float:
    scalar = _scalar(name, value, "a finite scalar")
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return scalar


def _validate_positive_scalar(name: str, value) -> float:
    scalar = _scalar(name, value, "a positive finite scalar")
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a positive finite scalar; got {value!r}.")
    return scalar


def _validate_nonnegative_finite_scalar(name: str, value) -> float:
    scalar = _validate_finite_real_scalar(name, value)
    if scalar < 0:
        raise ValueError(f"{name} must be non-negative; got {value!r}.")
    return scalar


def _validate_unit_interval_scalar(name: str, value) -> float:
    scalar = _validate_finite_real_scalar(name, value)
    if not 0 <= scalar <= 1:
        raise ValueError(f"{name} must be in [0, 1]; got {value!r}.")
    return scalar


def _validate_integer(name: str, value, minimum: int) -> int:
    sign = "positive" if minimum > 0 else "non-negative"
    _reject_bool(name, f"a {sign} integer", value)
    if not isinstance(value, Integral):
        raise ValueError(f"{name} must be a {sign} integer; got {value!r}.")
    if int(value) < minimum:
        raise ValueError(f"{name} must be {sign}; got {int(value)!r}.")
    return int(value)


def _validate_positive_integer(name: str, value) -> int:
    return _validate_integer(name, value, 1)


def _validate_nonnegative_integer(name: str, value) -> int:
    return _validate_integer(name, value, 0)


def _validate_bool(name: str, value) -> bool:
    if not _is_bool_like(value):
        raise ValueError(f"{name} must be a boolean; got {value!r}.")
    return bool(value)


def _validate_choice(name: str, value, choices):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"Unknown {name} {value!r}; valid options are {tuple(choices)}.")
    return value


def _as_finite_1d_real_array(name, value, *, min_size: int = 1, allow_scalar: bool = False, copy: bool = False):
    """Return *value* as a finite C-contiguous one-dimensional float array."""
    try:
        raw = np.asarray(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{name} must be a one-dimensional numeric vector.") from None
    if np.iscomplexobj(raw) or (raw.dtype.kind == "O" and any(np.iscomplexobj(item) for item in raw.flat)):
        raise ValueError(f"{name} must contain only real values; complex input with shape {raw.shape} is not accepted.")
    if raw.ndim == 0 and allow_scalar:
        raw = raw.reshape(1)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional numeric vector; got shape {raw.shape}.")
    try:
        vector = np.array(raw, dtype=float, copy=True, order="C") if copy else np.ascontiguousarray(raw, dtype=float)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{name} must be a one-dimensional numeric vector.") from None
    if vector.size < min_size:
        raise ValueError(
            f"{name} must be a non-empty vector."
            if min_size == 1
            else f"{name} must contain at least {min_size} value(s)."
        )
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values.")
    return vector


def _as_positive_finite_vector(name, value, *, min_size: int = 1, require_unique: bool = False):
    """Return *value* as a positive finite 1D vector."""
    vector = _as_finite_1d_real_array(name, value, min_size=min_size)
    if np.any(vector <= 0.0):
        raise ValueError(f"{name} must contain strictly positive values.")
    if require_unique and np.unique(vector).size != vector.size:
        raise ValueError(f"{name} must contain distinct values.")
    return vector


def readonly(value):
    """Return ``value`` read-only: arrays as non-writeable (copied when writeable), mappings as proxies of a copy."""
    if isinstance(value, np.ndarray):
        if value.flags.writeable:
            value = value.copy()
            value.setflags(write=False)
        return value
    if isinstance(value, Mapping) and not isinstance(value, MappingProxyType):
        return MappingProxyType(dict(value))
    return value
