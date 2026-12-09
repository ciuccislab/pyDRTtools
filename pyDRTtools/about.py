"""Package, Python, platform and dependency versions for bug reports."""

from __future__ import annotations

import importlib
import platform

from ._version import __version__

_DEPENDENCIES = ("numpy", "scipy", "pandas", "matplotlib", "threadpoolctl")

# As in pyproject.toml and CITATION.cff; Help > About lists them.
AUTHORS = ("Francesco Ciucci", "Adeleke Maradesa", "Baptiste Py", "Ting Hei Wan", "Mohammed B. Effat")
HOMEPAGE = "https://github.com/ciuccislab/pyDRTtools"
ISSUES = f"{HOMEPAGE}/issues"
CITATION = f"{HOMEPAGE}/blob/master/CITATION.cff"


def about() -> dict:
    """Return the versions needed to reproduce a pyDRTtools run.

    Returns
    -------
    dict
        ``pyDRTtools``, ``python`` and ``platform`` strings plus one entry per
        dependency, PyQt5 with its Qt version included (``None`` when that package is not installed).
    """
    info = {
        "pyDRTtools": __version__,
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "platform": platform.platform(),
    }
    for name in _DEPENDENCIES:
        try:
            info[name] = importlib.import_module(name).__version__
        except ImportError:
            info[name] = None
    try:
        from PyQt5 import QtCore

        info["PyQt5"] = f"{QtCore.PYQT_VERSION_STR} (Qt {QtCore.QT_VERSION_STR})"
    except (ImportError, RuntimeError):  # missing or broken Qt
        info["PyQt5"] = None
    return info


def about_text() -> str:
    """Return :func:`about` as printable ``name: version`` lines."""
    return "\n".join(f"{name}: {value or 'not installed'}" for name, value in about().items())
