"""
pyDRTtools: deconvolution of the distribution of relaxation times (DRT)
from electrochemical impedance spectroscopy (EIS) data.

Submodules are imported lazily, so importing pyDRTtools does not pull in the
GUI stack (PyQt5) or matplotlib. The numerical core can therefore be used
headless, e.g.:

    from pyDRTtools import load_eis_file, run_simple
"""

import importlib
import os
import sys

# Intel MKL repeats its last bits from process to process (and so a seeded Bayesian run) only in a conditional
# numerical reproducibility mode, which it reads when NumPy loads it; a mode the user set is kept.
if "numpy" not in sys.modules:
    os.environ.setdefault("MKL_CBWR", "AUTO")

from ._version import __version__ as __version__
from .about import AUTHORS
from .about import about as about
from .exceptions import CancelledByCallback as CancelledByCallback
from .exceptions import EISInputError as EISInputError
from .exceptions import ExportError as ExportError
from .exceptions import OptionError as OptionError
from .exceptions import ProgressCallbackError as ProgressCallbackError
from .exceptions import PyDRTtoolsError as PyDRTtoolsError
from .exceptions import SolverError as SolverError

__authors__ = ", ".join(AUTHORS)

# Public name -> defining submodule, imported on first access (PEP 562).
_LAZY_EXPORTS = {
    **dict.fromkeys(
        (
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
        ),
        "api",
    ),
    "example_eis_path": "io",
    # The options of the legacy grid (nodes at tau = 1/f, as in MATLAB DRTtools): run_simple(path, **LEGACY_GRID).
    "LEGACY_GRID": "options",
    "ProgressEvent": "progress",
}

__all__ = [
    "__version__",
    "about",
    *_LAZY_EXPORTS,
    "PyDRTtoolsError",
    "EISInputError",
    "OptionError",
    "SolverError",
    "ExportError",
    "CancelledByCallback",
    "ProgressCallbackError",
]


def __getattr__(name):
    """Import public names and submodules on first attribute access."""
    if name in _LAZY_EXPORTS:
        value = getattr(importlib.import_module(f".{_LAZY_EXPORTS[name]}", __name__), name)
    else:
        try:
            value = importlib.import_module(f".{name}", __name__)
        except ModuleNotFoundError as exc:
            if exc.name != f"{__name__}.{name}":
                raise
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
