"""Public exception hierarchy for pyDRTtools."""

from collections.abc import Mapping
from typing import Any


class PyDRTtoolsError(Exception):
    """Base class for public pyDRTtools exceptions.

    ``details`` holds structured context for callers: ``method`` (the run that
    failed, set by :mod:`pyDRTtools.api`) and, for a Bayesian run that failed
    after its ridge MAP, ``simple_result``.
    """

    def __init__(self, *args, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(*args)
        self.details: dict[str, Any] = dict(details or {})


class EISInputError(PyDRTtoolsError, ValueError):
    """Raised when public EIS input validation or parsing fails."""


class OptionError(PyDRTtoolsError, ValueError):
    """Raised when public run options are invalid."""


class SolverError(PyDRTtoolsError, RuntimeError):
    """Raised when a public solver workflow fails at runtime."""


class ExportError(PyDRTtoolsError, OSError):
    """Raised when exporting pyDRTtools outputs fails."""


class CancelledByCallback(PyDRTtoolsError):
    """Raised when a progress callback cooperatively cancels a run."""


class ProgressCallbackError(PyDRTtoolsError):
    """Raised when a progress callback fails while handling an event."""


__all__ = [
    "PyDRTtoolsError",
    "EISInputError",
    "OptionError",
    "SolverError",
    "ExportError",
    "CancelledByCallback",
    "ProgressCallbackError",
]
