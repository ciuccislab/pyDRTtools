"""Command-line entry point: launch the GUI, run a headless batch, or print version information."""

import argparse
import glob
import importlib.util
import math
import os
import sys
import warnings

import numpy as np

from . import __version__
from .about import about_text
from .exceptions import ExportError, OptionError
from .options import (
    CV_TYPE_OPTIONS,
    DATA_USED_OPTIONS,
    DERIVATIVE_OPTIONS,
    MAX_CUSTOM_TAU_NODES,
    MAX_TAU_EXTENSION_DECADES,
    SHAPE_CONTROL_OPTIONS,
    TAU_MODE_OPTIONS,
    BHTOptions,
    RidgeOptions,
)


def _decades(extension):
    """``0 0.8``: a ``tau_extension`` as it is typed after --tau-extension."""
    return " ".join(f"{decades:g}" for decades in extension)


def _listed(values):
    """``'a', 'b' or 'c'``: the accepted values of an option, for its help text."""
    quoted = [f"'{value}'" for value in values]
    return f"{', '.join(quoted[:-1])} or {quoted[-1]}"


EXIT_OK = 0
EXIT_GUI_IMPORT_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_GUI_RUNTIME_ERROR = 3
EXIT_BATCH_FAILURE = 4
EXIT_BATCH_INFRASTRUCTURE_ERROR = 5
# 128 + SIGINT, as shells report a command stopped by Ctrl-C.
EXIT_INTERRUPTED = 130

_GUI_DEPENDENCIES = {"PyQt5": "PyQt5", "matplotlib": "Matplotlib"}
_IMAGINARY = {"auto": None, "Zpp": "Zpp", "minus-Zpp": "-Zpp"}
# (flag, option field, type, help); a flag left out keeps the option default.
_RUN_FLAGS = (
    (
        "--rbf-type",
        "rbf_type",
        str,
        "radial basis function, e.g. Gaussian, C2 Matern or PWL (DRTtools spellings such as 'Piecewise linear' "
        "are accepted)",
    ),
    ("--data-used", "data_used", str, _listed(DATA_USED_OPTIONS)),
    (
        "--induct-used",
        "induct_used",
        int,
        "inductance mode: 1 fits a series inductance, 0 or 2 do not; 2 drops the inductive high-frequency points",
    ),
    (
        "--der-used",
        "der_used",
        str,
        f"regularization: {_listed(DERIVATIVE_OPTIONS)} (DRTtools spellings such as '1st-order L2' are accepted)",
    ),
    (
        "--cv-type",
        "cv_type",
        str,
        f"lambda selector: {_listed(CV_TYPE_OPTIONS)} (default {RidgeOptions.cv_type})",
    ),
    ("--reg-param", "reg_param", float, "regularization parameter of --cv-type custom"),
    ("--shape-control", "shape_control", str, _listed(SHAPE_CONTROL_OPTIONS)),
    ("--coeff", "coeff", float, "RBF shape-control value"),
    (
        "--tau-mode",
        "tau_mode",
        str,
        f"collocation basis grid: {_listed(TAU_MODE_OPTIONS)} (default {RidgeOptions.tau_mode}; '1/f' with "
        "--tau-extension 0 0 is the legacy grid of pyDRTtools 2.4.3 and MATLAB DRTtools, and the default of the "
        "Hilbert transform)",
    ),
    ("--chains", "n_chains", int, "Bayesian: independent chains"),
    ("--seed", "seed", int, "Bayesian: root seed; drawn and recorded when omitted"),
    ("--nmc-sample", "NMC_sample", int, "Bayesian: stored draws per chain, burn-in included"),
    ("--burn-in", "burn_in", int, "Bayesian: leading draws discarded per chain (default: half of --nmc-sample)"),
    ("--credible-level", "credible_level", float, "Bayesian: central credible probability"),
)


def _sigma_n(text):
    """Parse ``SIGMA`` or ``SIGMA_RE,SIGMA_IM``; the GUI's sigma_n field separates the two with a semicolon
    instead, since it reads a comma as a decimal comma and refuses it."""
    try:
        values = tuple(float(value) for value in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a number or two numbers separated by a comma; got {text!r}"
        ) from None
    return values[0] if len(values) == 1 else values


def _log_tau_grid(tau_min, tau_max, count):
    """The ``--tau-grid`` timescales: ``count`` log-spaced values from ``tau_min`` to ``tau_max``; the three
    numbers are checked before ``count`` is converted to an integer."""
    finite = all(np.isfinite(value) for value in (tau_min, tau_max, count))
    whole = finite and count == math.floor(count) and 2 <= count <= MAX_CUSTOM_TAU_NODES
    if not (whole and tau_min > 0.0 and tau_max > 0.0 and tau_min != tau_max):
        raise OptionError(
            "--tau-grid needs two distinct positive finite timescales and a whole number N from 2 to "
            f"{MAX_CUSTOM_TAU_NODES} of points; got {tau_min:g} {tau_max:g} {count:g}."
        )
    return tuple(np.geomspace(tau_min, tau_max, int(count)))


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="pyDRTtools",
        description="Launch the pyDRTtools GUI, run headless batches, or print package information.",
    )
    parser.add_argument("--version", action="store_true", help="print the pyDRTtools version and exit")
    parser.add_argument("--about", action="store_true", help="print package, Python and dependency versions and exit")
    subparsers = parser.add_subparsers(dest="command")
    batch = subparsers.add_parser("batch", help="run a headless Simple or Bayesian workflow on several EIS files")
    batch.add_argument("inputs", nargs="+", metavar="INPUT", help="input .csv or .txt EIS file, or a pattern (*.csv)")
    batch.add_argument("--output-dir", required=True, help="directory receiving one folder per input")
    batch.add_argument("--method", choices=("simple", "bayesian"), default="simple", help="workflow (default: simple)")
    batch.add_argument(
        "--imaginary",
        choices=tuple(_IMAGINARY),
        default="auto",
        help="imaginary column: auto takes the sign from the header (a column named -Z'', -Zim or "
        "negative_Z_double_prime stores -Z''; any other is kept and warns when mostly positive), Zpp is Z'', "
        "minus-Zpp is -Z'' (default: auto)",
    )
    for flag, dest, kind, text in _RUN_FLAGS:
        batch.add_argument(flag, dest=dest, type=kind, default=None, help=text)
    batch.add_argument(
        "--tau-extension",
        type=float,
        nargs=2,
        metavar=("FAST", "SLOW"),
        help="decades by which the collocation grid of --tau-mode (tau = 1/f or 1/(2pi f)) continues past its fast "
        f"and slow ends, each at most {MAX_TAU_EXTENSION_DECADES:g} "
        f"(default {_decades(RidgeOptions.tau_extension)}; the Hilbert transform defaults to "
        f"{_decades(BHTOptions.tau_extension)})",
    )
    batch.add_argument(
        "--tau-grid",
        type=float,
        nargs=3,
        metavar=("TAU_MIN", "TAU_MAX", "N"),
        help=f"custom collocation grid of N (2 to {MAX_CUSTOM_TAU_NODES}) log-spaced timescales from TAU_MIN to TAU_MAX "
        "seconds, "
        "instead of the --tau-mode grid tau = 1/f or 1/(2pi f); not with --tau-mode '1/(2pi f)' or a nonzero "
        "--tau-extension given beside it",
    )
    batch.add_argument(
        "--no-grid-check",
        dest="grid_check",
        action="store_const",
        const=False,
        default=None,
        help="skip the grid comparison, the refit of each run on its grid continued by one decade on each side",
    )
    batch.add_argument(
        "--sigma-n",
        type=_sigma_n,
        metavar="SIGMA[,SIGMA_IM]",
        help="shared noise sigma, or real and imaginary sigmas separated by a comma; in the impedance unit after the "
        "import's conversion (Ohm, or Ohm cm2 for area-specific data); the value itself is not converted",
    )
    batch.add_argument("--allow-failures", action="store_true", help="exit with 0 even if some inputs fail")
    return parser, batch


def _parse(argv):
    """Parse ``argv``; batch options may come before, between or after the input files."""
    parser, batch = _build_parser()
    # The top-level options take no value, so the first other token is the command.
    command = next((position for position, token in enumerate(argv) if not token.startswith("-")), None)
    if command is None or argv[command] != "batch":
        return parser.parse_args(argv)
    args = batch.parse_intermixed_args(argv[command + 1 :], namespace=parser.parse_args(argv[:command]))
    args.command = "batch"
    return args


def _text(exc):
    """Text of an error at the start of the GUI; an OSError with its path as typed, not its repr."""
    if not isinstance(exc, OSError):
        return str(exc)
    from .io import os_error_text  # imported lazily: --version does not need pandas

    return os_error_text(exc)


def _launch_gui():
    try:
        from . import GUI  # imported lazily so a headless CLI never loads Qt
    except ImportError as exc:
        root = (getattr(exc, "name", None) or "").split(".")[0]
        if root not in _GUI_DEPENDENCIES:
            raise
        # Name every missing GUI dependency, not only the one imported first.
        missing = [label for name, label in _GUI_DEPENDENCIES.items() if importlib.util.find_spec(name) is None]
        print(
            f"pyDRTtools {__version__} GUI cannot start: optional dependencies unavailable: "
            f"{', '.join(missing or [_GUI_DEPENDENCIES[root]])}.\n"
            'Install the GUI extra, e.g. python -m pip install "pyDRTtools[gui]".\n'
            f"Import error: {exc}",
            file=sys.stderr,
        )
        return EXIT_GUI_IMPORT_ERROR
    except OSError as exc:
        print(f"pyDRTtools {__version__} GUI failed during initialization: {_text(exc)}", file=sys.stderr)
        return EXIT_GUI_RUNTIME_ERROR
    try:
        GUI.launch_gui()
    except (RuntimeError, OSError) as exc:
        print(f"The pyDRTtools GUI failed to start: {_text(exc)}", file=sys.stderr)
        return EXIT_GUI_RUNTIME_ERROR
    return EXIT_OK


def _expand(inputs):
    """Expand ``*``, ``?`` and ``[...]`` patterns, which cmd.exe and PowerShell pass on as typed."""
    names = []
    for name in inputs:
        files = []
        if any(character in name for character in "*?[") and not os.path.isfile(name):
            folder, file_name = os.path.split(name)
            # A folder that exists as typed is taken literally, although its name may contain "[".
            pattern = os.path.join(glob.escape(folder), file_name) if os.path.isdir(folder) else name
            files = sorted(match for match in glob.glob(pattern) if os.path.isfile(match))
        # A pattern without a matching file stays, so that the error names it.
        names += files or [name]
    return names


def _writable_folder(path):
    """Create the output folder and write a probe file there, so an unusable folder stops the batch before its runs."""
    import tempfile

    from .io import normalize_filesystem_path, os_error_text

    folder = normalize_filesystem_path(path)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError as exc:
        raise ExportError(f"Could not write batch outputs in {folder}: {os_error_text(exc)}") from exc


def _reject_spaced_sigma_n(inputs):
    """Name the removed form ``--sigma-n 1 2``, whose second number argparse takes for an input file."""
    for name in inputs:
        try:
            float(name)
        except ValueError:
            continue
        raise OptionError(
            f"input {name!r} is a number: the space-separated form '--sigma-n SIGMA_RE SIGMA_IM' is not available "
            "since 2.4.1; separate the two sigmas with a comma, as in '--sigma-n 1,2'."
        )


def _reject_grid_flags_beside_tau_grid(overrides):
    """Refuse a --tau-mode other than '1/f' or a nonzero --tau-extension beside --tau-grid: the options replace a
    tau_mode or tau_extension at its default by the custom grid, but a flag given asks for that grid."""
    if RidgeOptions.build(tau_mode=overrides.get("tau_mode", "1/f")).tau_mode != "1/f":
        raise OptionError("--tau-grid and --tau-mode '1/(2pi f)' both define the collocation grid; give one of them.")
    if any(overrides.get("tau_extension", (0.0, 0.0))):
        raise OptionError(
            "--tau-grid and a nonzero --tau-extension both define the collocation grid; give one of them."
        )


def _show_other_warnings(shown, items):
    """Show the recorded warnings that no item keeps; those of the items are printed with their file names."""
    kept = {text for item in items for text in item.warnings}
    for record in shown:
        if str(record.message) not in kept:
            warnings.showwarning(record.message, record.category, record.filename, record.lineno)


def _run_batch(args):
    from . import api
    from .batch import export_batch

    overrides = {dest: getattr(args, dest) for _, dest, _, _ in _RUN_FLAGS if getattr(args, dest) is not None}
    if args.method != "bayesian" and set(overrides) - set(RidgeOptions.__dataclass_fields__):
        raise OptionError("Bayesian sampling options require --method bayesian.")
    if "reg_param" in overrides and overrides.get("cv_type", RidgeOptions.cv_type) != "custom":
        raise OptionError("--reg-param requires --cv-type custom; the other selectors choose lambda themselves.")
    if args.tau_extension is not None:
        overrides["tau_extension"] = tuple(args.tau_extension)
    if args.tau_grid is not None:
        _reject_grid_flags_beside_tau_grid(overrides)
        overrides["tau_grid"] = _log_tau_grid(*args.tau_grid)
    if args.grid_check is not None:
        overrides["grid_check"] = args.grid_check
    if args.sigma_n is not None:
        _reject_spaced_sigma_n(args.inputs)
        overrides["sigma_n"] = args.sigma_n
    if args.method == "bayesian":
        overrides["parallel"] = True  # one process per chain, with the draws of a sequential run
    imaginary = _IMAGINARY[args.imaginary]
    api.build_options(args.method, **overrides)  # a usage error leaves no output folder behind
    _writable_folder(args.output_dir)
    inputs = _expand(args.inputs)
    try:
        # The items keep their warnings, printed below with the file name; others are shown when the batch ends.
        with warnings.catch_warnings(record=True) as shown:
            result = api.run_batch(inputs, method=args.method, imaginary=imaginary, **overrides)
    except BaseException as exc:
        # An interrupted batch keeps the files it finished.
        partial = getattr(exc, "partial_result", None)
        _show_other_warnings(shown, partial.items if partial is not None else ())
        if partial is not None and partial.total:
            export_batch(partial, args.output_dir, run_options={"imaginary": imaginary})
            print(
                f"pyDRTtools batch: stopped after {partial.total} of {len(inputs)} files; "
                f"their results are in {args.output_dir}",
                file=sys.stderr,
            )
        if isinstance(exc, KeyboardInterrupt):
            return EXIT_INTERRUPTED
        raise
    _show_other_warnings(shown, result.items)
    export_batch(result, args.output_dir, run_options={"imaginary": imaginary})
    for item in result.items:
        ridge = getattr(item.result, "ridge", None)
        if ridge is not None:
            print(f"{item.input}: {ridge.lambda_selection.describe()}", flush=True)
        if args.method == "bayesian" and item.result is not None:
            # The summary line; the warnings that follow it in the message are printed below with the file name.
            print(f"{item.input}: {item.result.message.splitlines()[0]}", flush=True)
        for text in item.warnings:
            print(f"WARNING {item.input}: {text}", flush=True)
    files = "file" if result.total == 1 else "files"
    warned = sum(1 for item in result.items if item.status == "succeeded" and item.warnings)
    succeeded = f"{result.succeeded} succeeded" + (f" ({warned} with warnings)" if warned else "")
    print(f"processed {result.total} {files}: {succeeded}, {result.failed} failed", flush=True)
    for item in result.items:
        if item.status == "failed":
            print(f"FAILED {item.input}: {item.error}", file=sys.stderr)
    return EXIT_BATCH_FAILURE if result.failed and not args.allow_failures else EXIT_OK


# Error handlers that never raise on a character the encoding cannot hold.
_ESCAPING_HANDLERS = frozenset({"backslashreplace", "namereplace", "xmlcharrefreplace", "replace", "ignore"})


def _tolerant_output():
    """Print what the output encoding cannot hold as escapes instead of failing.

    On Windows, output into a pipe or a file is encoded with the ANSI code page (cp1252 in Western Europe), which
    has no Greek or CJK letters: a file name with one, or a warning that writes a unit with the symbol Omega, ended a finished
    batch with a UnicodeEncodeError. Such a stream may have the handler "surrogateescape" rather than "strict";
    both raise on these letters, so every handler that can raise is replaced.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and getattr(stream, "errors", None) not in _ESCAPING_HANDLERS:
            stream.reconfigure(errors="backslashreplace")


def main(argv=None):
    """Run the pyDRTtools command-line interface and return its exit code."""
    _tolerant_output()
    try:
        args = _parse(sys.argv[1:] if argv is None else list(argv))
    except SystemExit as exc:
        return int(exc.code)
    if args.version:
        print(f"pyDRTtools {__version__}")
        return EXIT_OK
    if args.about:
        print(about_text())
        return EXIT_OK
    if args.command != "batch":
        return _launch_gui()
    try:
        return _run_batch(args)
    except OptionError as exc:
        print(f"pyDRTtools batch: error: {exc}", file=sys.stderr)
        return EXIT_USAGE_ERROR
    except ExportError as exc:
        message = str(exc).replace("\r", " ").replace("\n", " ")
        print(f"pyDRTtools: batch infrastructure error: {message}", file=sys.stderr)
        return EXIT_BATCH_INFRASTRUCTURE_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
