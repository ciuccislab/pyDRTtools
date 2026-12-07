"""Shared test configuration: a headless backend, roundoff tolerances and synthetic spectra.

Tolerances for two evaluations of one backward-stable computation are derived,
never fitted: ``atol = F * n * eps * kappa * S`` with safety factor ``F = 10``,
reduction length ``n``, condition number ``kappa`` and magnitude scale ``S``.
"""

import os

# Intel MKL repeats its last bits from process to process only in a reproducibility mode, read when NumPy loads it.
os.environ.setdefault("MKL_CBWR", "AUTO")

import contextlib
import csv
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32" and os.environ["QT_QPA_PLATFORM"] == "offscreen":
    # Qt's offscreen platform finds no fonts on Windows unless it is pointed at them; widget sizes need them.
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
try:  # point Qt at the plugins of the installed PyQt5, not at a system Qt
    from PyQt5.QtCore import QLibraryInfo
except ImportError:
    pass
else:
    _plugins = Path(QLibraryInfo.location(QLibraryInfo.PluginsPath))
    os.environ.setdefault("QT_PLUGIN_PATH", str(_plugins))
    os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(_plugins / "platforms"))
# make the package importable when the tests are run from the repository root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "pyDRTtools" / "example_data" / "1ZARC.csv"
EPS = float(np.finfo(float).eps)


def run_python(code, *arguments, flags=(), first="", env=None, **kwargs):
    """Run ``code`` in a fresh interpreter that imports this checkout, whatever the working directory of pytest.

    ``PYTHONPATH`` and the working directory are the repository root, and the code first asserts that
    ``pyDRTtools`` came from there: an installed copy of another version must not be the one under test.
    ``first`` runs before that import; ``env`` sets environment variables, and removes those given as None.
    """
    package = str(ROOT / "pyDRTtools")
    check = (
        "import pathlib, pyDRTtools\n"
        f"assert pathlib.Path(pyDRTtools.__file__).resolve().parent == pathlib.Path({package!r}).resolve(), "
        "f'imported {pyDRTtools.__file__}'\n"
    )
    environment = {**os.environ, "PYTHONPATH": str(ROOT)}
    for name, value in (env or {}).items():
        if value is None:
            environment.pop(name, None)
        else:
            environment[name] = value
    command = [sys.executable, *flags, "-c", (first + "\n" if first else "") + check + code, *arguments]
    return subprocess.run(command, capture_output=True, text=True, cwd=ROOT, env=environment, **kwargs)


@contextlib.contextmanager
def expected_warnings(*required, allowed=()):
    """Record the warnings of the block and check them when it ends; the yielded list holds them.

    Every pattern of ``required`` must match (``re.search``) the text of one warning, and every warning must
    match a pattern of ``required`` or ``allowed``. For a call that raises several distinct warnings, where
    ``pytest.warns(match=...)`` would let the others through to the filters.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught
    texts = [str(record.message) for record in caught]
    unexpected = [text for text in texts if not any(re.search(p, text) for p in (*required, *allowed))]
    missing = [pattern for pattern in required if not any(re.search(pattern, text) for text in texts)]
    assert not unexpected and not missing, f"unexpected warnings: {unexpected}; no warning matched: {missing}"


# The warnings of a Bayesian run with a few dozen draws: the two ESS warnings are certain, R-hat nearly so.
FEW_DRAWS = dict(required=(r"Bulk ESS is \d+ \(< 200\)", r"Tail ESS is \d+ \(< 200\)"), allowed=(r"R-hat is ",))


def roundoff_budget(reference, *, dimension=None, condition_number=1.0, reference_scale=None):
    """Absolute budget ``10 * n * eps * kappa * S`` for reproducing ``reference``."""
    array = np.asarray(reference, dtype=float)
    scale = abs(float(reference_scale)) if reference_scale is not None else float(np.max(np.abs(array), initial=0.0))
    scale = scale if np.isfinite(scale) and scale > 0.0 else 1.0
    n = dimension if dimension is not None else max(array.size, 1)
    return 10.0 * n * EPS * condition_number * scale


def assert_roundoff_equal(actual, reference, **budget):
    np.testing.assert_allclose(
        np.asarray(actual, float), np.asarray(reference, float), rtol=0.0, atol=roundoff_budget(reference, **budget)
    )


def brent_resolution(log_lambda):
    """Distance in ln(lambda) within which the bounded Brent refinement of lambda_selection locates a minimiser.

    SciPy stops when the bracket is within ``tol2 = 2 * (sqrt(eps) * |x| + xatol / 3)`` of its best point.
    """
    from pyDRTtools.lambda_selection import BRENT_OPTIONS

    return 2.0 * (np.sqrt(EPS) * abs(float(log_lambda)) + BRENT_OPTIONS["xatol"] / 3.0)


def zarc_impedance(freq, elements=((50.0, 0.1, 0.8),), R_inf=10.0, L=0.0):
    """``R_inf + sum R / (1 + (j omega tau)^phi) + j omega L`` for ``(R, tau, phi)`` elements."""
    omega = 2.0 * np.pi * np.asarray(freq, float)
    Z = np.full(omega.shape, R_inf, dtype=complex) + 1j * omega * L
    for R, tau, phi in elements:
        Z += R / (1.0 + (1j * omega * tau) ** phi)
    return Z


def zarc_entry(freq=None, noise=0.0, seed=0, **kwargs):
    from pyDRTtools import api

    freq = np.logspace(-2.0, 6.0, 81) if freq is None else np.asarray(freq, float)
    Z = zarc_impedance(freq, **kwargs)
    if noise:
        rng = np.random.default_rng(seed)
        Z = Z + noise * (rng.normal(size=freq.size) + 1j * rng.normal(size=freq.size))
    return api.EIS_object(freq, Z.real, Z.imag, imaginary="Zpp")


def example_subset():
    """Every third point of the example spectrum: the same physics, faster runs."""
    from pyDRTtools import api

    full = api.load_eis_file(EXAMPLE)
    return api.EIS_object(full.freq[::3], full.Z_prime[::3], full.Z_double_prime[::3])


def design_matrix(A_re, A_im, b_re, b_im, data_used, w=(1.0, 1.0)):
    """Rows of the branches that ``data_used`` fits, weighted by ``sqrt(w)``, stacked."""
    rows = {"Combined Re-Im Data": (0, 1), "Re Data": (0,), "Im Data": (1,)}[data_used]
    A = np.vstack([np.sqrt(w[i]) * (A_re, A_im)[i] for i in rows])
    b = np.concatenate([np.sqrt(w[i]) * (b_re, b_im)[i] for i in rows])
    return A, b


def read_table(path):
    """Rows of a CSV, or of a tab-separated ``.txt``, export."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return [row for row in csv.reader(handle, delimiter="\t" if str(path).endswith(".txt") else ",") if row]


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    for item in items:  # everything that needs a QApplication is a GUI test
        if "app" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.gui)


@pytest.fixture
def example():
    from pyDRTtools import api

    return api.load_eis_file(EXAMPLE)
