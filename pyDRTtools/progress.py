"""Headless progress events and cooperative cancellation.

Every run emits a ``<method>_start`` event first and a ``<method>_complete``
event last. A Bayesian run forwards the events of its ridge run
(``simple_*`` and ``lambda_selection_candidate``), then reports
``sampler_progress`` once per stored draw (``current`` counts draws over all
chains, 1-based, up to ``total``). With ``parallel=True`` it reports
``sampler_progress`` when chains finish and ``sampler_waiting`` twice a second
in between (``current`` counts the finished chains, ``total`` is ``None``), so
a cancel takes effect within half a second. Then comes
``credible_band_start``. Lambda selection emits ``lambda_selection_candidate``
before each score evaluation with ``total=None``.

Returning ``False`` from the callback raises :class:`CancelledByCallback` at
the next checkpoint; an exception raised by the callback becomes
:class:`ProgressCallbackError`. Either way the run returns no result and the entry is not modified.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .exceptions import CancelledByCallback, OptionError, ProgressCallbackError


@dataclass(frozen=True)
class ProgressEvent:
    """One immutable progress notification with a 1-based counter.

    ``metadata`` values are JSON-safe scalars, lists, or mappings. ``total``
    may be ``None`` only when a phase cannot know its eventual size.
    """

    phase: str
    current: int
    total: int | None
    message: str
    metadata: Mapping[str, Any]


def check_callback(callback):
    """Return ``callback`` after checking it is callable or ``None``."""
    if callback is not None and not callable(callback):
        raise OptionError(f"progress_callback must be callable or None; got {callback!r}.")
    return callback


def emit_progress(callback, event: ProgressEvent) -> None:
    """Call *callback* once, translating failures and ``False`` cancellation."""
    if callback is None:
        return
    try:
        keep_going = callback(event)
    except (CancelledByCallback, ProgressCallbackError):
        raise
    except Exception as exc:
        raise ProgressCallbackError(f"progress callback failed {_where(event)}: {exc}") from exc
    if keep_going is False:
        raise CancelledByCallback(f"progress callback cancelled {_where(event)}.")


def _where(event):
    return f"during phase {event.phase!r} at progress {event.current}/{'?' if event.total is None else event.total}"


def report_progress(callback, phase, message, current=1, total=None, **metadata) -> None:
    """Emit ``ProgressEvent(phase, current, total, message, metadata)`` through :func:`emit_progress`."""
    emit_progress(callback, ProgressEvent(phase, current, total, message, metadata))


__all__ = ["ProgressEvent", "check_callback", "emit_progress", "report_progress"]
