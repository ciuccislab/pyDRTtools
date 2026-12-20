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
import errno
import multiprocessing
import re
import socket
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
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


def broad_overlapping_zarcs():
    """The D01 spectrum of the 2.5.1 audit: 30 Ohm at 1 ms and 15 Ohm at 1 s, both ZARCs with phi = 0.4, noiseless,
    101 frequencies from 1 MHz to 0.1 mHz. Its analytical DRT has one maximum, near 1 ms."""
    from pyDRTtools import api

    freq = np.logspace(6.0, -4.0, 101)
    Z = sum(R / (1.0 + (2j * np.pi * freq * tau) ** 0.4) for R, tau in ((30.0, 1e-3), (15.0, 1.0)))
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


ZPLOT_COLUMNS = ("Freq(Hz)", "Ampl", "Bias", "Time(Sec)", "Z'(a)", "Z''(b)", "GD", "Err", "Range")


def write_zplot(path, freq, impedance, *, layout="zplot2", separator="\t", column_header=True, newline="\n"):
    """Write a spectrum as Scribner's ZPlot writes a .z file and return the (freq, Z', Z'') that the file holds.

    ``layout`` "zplot2" (ZPlot 2 and 3) is a block of settings that ends at "End Comments", with the column header
    of ZPLOT_COLUMNS as its last line (``column_header=False`` leaves it out); "zplotw" (ZPlotW) has quoted title
    lines, settings that are numbers, and the quoted column header just above the rows. The values are written to
    the digits that ZPlot writes. The amplitude and the bias columns hold 2 Z' and 3 Z'': a spectrum in their own
    right, which a reading of the first three columns would load without an error or a warning.
    """
    rows = [
        [f"{f:.6E}", f"{2 * z.real:.4E}", f"{3 * z.imag:.4E}", f"{2.5 + 0.7 * i:.6E}"]
        + [f"{z.real:.4E}", f"{z.imag:.4E}", "0.0000E+00", "0", "4"]
        for i, (f, z) in enumerate(zip(freq, impedance))
    ]
    if layout == "zplotw":
        head = [
            '"ZPlotW Data File: Version 3.2c"', '"Raw Data"', '"Sweep Frequency: Control Voltage"',
            "Date: 12-11-2026    Time: 10:31:54", '"Frequency"', "0,3,0,1,100000,0.1", str(len(rows)),
            '"  ' + "    ".join(ZPLOT_COLUMNS) + '"',
        ]  # fmt: skip
    else:
        head = [
            "ZPLOT2 ASCII", "  Measured Data, ZPlot:       3.2c",
            "  Experiment Type:            Sweep Frequency, Control Voltage", "  Date:                       12-11-2026",
            "  Begin User Comments:        0", "  End User Comments:          0",
            "  Null Configuration:         0,3,0,1,100000,0.1", f"  Data Points:                {len(rows)}",
            *(["  " + "\t".join(ZPLOT_COLUMNS)] if column_header else []), "End Comments",
        ]  # fmt: skip
    lines = head + [separator.join(row) for row in rows]
    Path(path).write_bytes("".join(line + newline for line in lines).encode("ascii"))
    return tuple(np.array([float(row[column]) for row in rows]) for column in (0, 4, 5))


def read_table(path):
    """Rows of a CSV, or of a tab-separated ``.txt``, export."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return [row for row in csv.reader(handle, delimiter="\t" if str(path).endswith(".txt") else ",") if row]


# The start method of the worker processes of parallel chains, chosen as bayesian._sample_parallel chooses it.
WORKER_START_METHOD = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"


def refuse_worker_processes(monkeypatch):
    """Make the operating system refuse the worker processes of parallel chains; return the error's text.

    The refusal comes where a restricted host raises it: with the fork server (Linux, macOS), at the creation of
    its AF_UNIX socket, which the sandbox of the 2.5.1 audit forbade; with spawn (Windows), in CreateProcess.
    Other sockets and processes are left alone.
    """
    if WORKER_START_METHOD == "forkserver":

        def error():
            return PermissionError(errno.EACCES, os.strerror(errno.EACCES))

        class RefusedUnixSocket(socket.socket):
            def __init__(self, family=-1, *args, **kwargs):
                if family == socket.AF_UNIX:
                    raise error()
                super().__init__(family, *args, **kwargs)

        monkeypatch.setattr(socket, "socket", RefusedUnixSocket)
    else:
        import _winapi

        def error():
            return PermissionError(errno.EACCES, "Access is denied", None, 5)  # [WinError 5]

        create_process = _winapi.CreateProcess

        def refused(application, command_line, *args):
            if "multiprocessing" in (command_line or ""):  # spawn starts its workers with multiprocessing.spawn
                raise error()
            return create_process(application, command_line, *args)

        monkeypatch.setattr(_winapi, "CreateProcess", refused)
    return f"{type(error()).__name__}: {error()}"


def pytest_addoption(parser):
    parser.addoption(
        "--refuse-worker-processes",
        action="store_true",
        help="run as on a host that refuses the worker processes of parallel chains (see refuse_worker_processes)",
    )


def pytest_configure(config):
    if config.getoption("--refuse-worker-processes"):
        patch = pytest.MonkeyPatch()
        refuse_worker_processes(patch)
        config.add_cleanup(patch.undo)


@pytest.fixture(scope="session")
def worker_startup_error():
    """Why this host cannot start a worker process for parallel chains, or None when it can.

    It starts one with the start method of the sampler. Where that fails the sampler runs the chains one after the
    other and warns; tests that need real workers skip through :func:`worker_processes`.
    """
    context = multiprocessing.get_context(WORKER_START_METHOD)
    if WORKER_START_METHOD == "forkserver":
        context.set_forkserver_preload([])  # as the sampler: the fork server is started once, with its settings
    pool = None
    try:
        pool = ProcessPoolExecutor(max_workers=1, mp_context=context)
        pool.submit(os.getpid).result(timeout=120)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
    return None


@pytest.fixture
def worker_processes(worker_startup_error):
    """Skip the test where worker processes for parallel chains cannot start; their fallback is tested without them."""
    if worker_startup_error is not None:
        pytest.skip(
            f"this host refuses the worker processes of parallel chains ({worker_startup_error}); "
            "the sampler's sequential fallback is tested without them"
        )


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    for item in items:  # everything that needs a QApplication is a GUI test
        if "app" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.gui)


@pytest.fixture
def example():
    from pyDRTtools import api

    return api.load_eis_file(EXAMPLE)
