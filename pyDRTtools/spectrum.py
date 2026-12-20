"""EIS spectrum input object and file-loading helpers."""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from . import io as _io
from .exceptions import EISInputError, OptionError
from .options import (
    DEFAULT_OUTPUT_TAU_DENSITY,
    MAX_COLLOCATION_NODES,
    _validate_tau_mode,
    collocation_size_problem,
)
from .run_warnings import warn, warn_in_run
from .validation import _as_finite_1d_real_array, _input_error_message

IMAGINARY_CONVENTIONS = ("Zpp", "-Zpp")
MIN_SPECTRUM_FREQUENCIES = 5


def imaginary_sign_warning(Z_double_prime) -> str:
    """Return a warning text when most nonzero imaginary values are positive (a likely -Z'' column), else ``""``."""
    nonzero_imag = Z_double_prime[Z_double_prime != 0.0]
    if nonzero_imag.size and np.count_nonzero(nonzero_imag > 0.0) > nonzero_imag.size / 2:
        return "Most imaginary impedance values are positive; pyDRTtools expects Z'' with capacitive arcs negative."
    return ""


def _whole_steps(steps) -> int | float:
    """``ceil(steps)`` as an int, or ``math.inf`` when ``steps`` is not finite."""
    return math.ceil(steps) if math.isfinite(steps) else math.inf


def _collocation_steps(freq, extension, tau_mode):
    """Return ``(tau, step, n_before, n_after)``: the measured nodes, the mean step of ``ln(tau)`` along the order of
    ``freq`` and the whole steps that the extension adds before and after them. Only ``tau`` is an array; a count is
    ``math.inf`` when the step is too small for a finite one."""
    tau_mode = _validate_tau_mode("tau_mode", tau_mode)
    try:
        if isinstance(extension, (str, bytes)):
            raise TypeError
        fast, slow = (float(amount) for amount in extension)
    except (TypeError, ValueError):
        raise ValueError(f"extension must be a (fast, slow) pair of decades; got {extension!r}.") from None
    if not (np.isfinite(fast) and np.isfinite(slow) and fast >= 0.0 and slow >= 0.0):
        raise ValueError(f"extension must hold two finite, nonnegative numbers of decades; got {extension!r}.")
    with np.errstate(divide="ignore", over="ignore"):
        if tau_mode == "1/f":
            tau = np.divide(1.0, freq)
        else:
            tau = np.divide(1.0, (2.0 * np.pi) * np.asarray(freq, dtype=float))
    if fast == 0.0 and slow == 0.0:
        return tau, 0.0, 0, 0
    if tau.ndim != 1 or tau.size < 2:
        raise ValueError("Extending the collocation grid needs at least two frequencies.")
    # Mean step of ln(tau) along the order of freq: positive when tau ascends (freq descending).
    step = (np.log(tau[-1]) - np.log(tau[0])) / (tau.size - 1)
    if not np.isfinite(step) or not (tau[0] > 0.0 and tau[-1] > 0.0) or tau[0] == tau[-1]:
        raise ValueError("Extending the collocation grid needs distinct, positive, finite frequencies.")
    decades_per_step = abs(step) / np.log(10.0)
    # The tolerance keeps an amount that is a whole number of steps from gaining one to roundoff; a step too small
    # to divide by leaves no finite count.
    n_fast, n_slow = (
        0 if amount == 0.0 else _whole_steps(amount / decades_per_step - 1e-9 if decades_per_step else math.inf)
        for amount in (fast, slow)
    )
    n_before, n_after = (n_fast, n_slow) if step > 0.0 else (n_slow, n_fast)
    return tau, step, n_before, n_after


def collocation_node_count(freq, extension=(0.0, 0.0), tau_mode="1/f") -> int | float:
    """Return the number of nodes of :func:`collocation_tau` for the same arguments without building the grid.

    The count is ``math.inf`` when the log spacing of ``freq`` is too small for a finite one.
    """
    tau, _, n_before, n_after = _collocation_steps(freq, extension, tau_mode)
    return n_before + int(tau.size) + n_after


def require_collocation_size(freq, extension=(0.0, 0.0), tau_mode="1/f") -> int:
    """Return :func:`collocation_node_count`; raise ``EISInputError`` when it exceeds
    :data:`~pyDRTtools.options.MAX_COLLOCATION_NODES`, before any grid or matrix is built.

    The message gives the node count, the mean spacing in decades, the size of one dense matrix and a bounded
    ``tau_grid``, and ``tau_extension=(0, 0)`` where the measured nodes alone are within the limit.
    """
    tau, step, n_before, n_after = _collocation_steps(freq, extension, tau_mode)
    nodes = n_before + int(tau.size) + n_after
    if nodes <= MAX_COLLOCATION_NODES:
        return nodes
    with np.errstate(divide="ignore", invalid="ignore"):
        log_tau = np.log10(tau)
    band = float(np.max(log_tau) - np.min(log_tau))
    spacing = abs(step) / np.log(10.0) if any(extension) else band / (tau.size - 1)
    if any(extension):
        # The span of the refused grid: the measured window continued by the requested decades.
        fast, slow = (float(amount) for amount in extension)
        span = (float(np.min(log_tau)) - fast, float(np.max(log_tau)) + slow)
        source = f"tau_extension={tuple(extension)!r} continues the {tau.size} nodes of tau_mode={tau_mode!r}"
    else:
        span = (float(np.min(log_tau)), float(np.max(log_tau)))
        source = f"tau_mode={tau_mode!r} puts one node at each of the {tau.size:,} frequencies"
    alternative = "or tau_extension=(0, 0) to keep the measured nodes" if tau.size <= MAX_COLLOCATION_NODES else ""
    problem = collocation_size_problem(nodes, spacing, span, source=source, alternative=alternative, band=band)
    raise EISInputError(problem, details={"collocation_nodes": nodes})


def collocation_tau(freq, extension=(0.0, 0.0), tau_mode="1/f") -> np.ndarray:
    """Return the collocation relaxation times of ``freq``, continued past both ends of the measured grid.

    ``tau_mode`` sets the measured nodes: ``"1/f"`` gives ``1/freq``, ``"1/(2pi f)"`` the characteristic
    relaxation times ``1/(2 pi freq)`` (the aliases of :data:`pyDRTtools.options.TAU_MODE_ALIASES` are
    accepted). ``extension`` is ``(fast, slow)`` in decades: the grid gains the smallest whole number of steps
    of the mean log spacing of the nodes that covers ``fast`` below the fastest node and ``slow`` above the
    slowest one. The order of ``freq`` is kept and the measured nodes are kept exactly; with ``"1/f"`` and
    ``(0, 0)`` the result is ``np.divide(1.0, freq)``.

    An extension that would give more than :data:`~pyDRTtools.options.MAX_COLLOCATION_NODES` nodes, as closely
    spaced frequencies do, raises ``EISInputError`` (:func:`require_collocation_size`) before the grid is built.
    """
    tau, step, n_before, n_after = _collocation_steps(freq, extension, tau_mode)
    if n_before == n_after == 0:
        return tau
    require_collocation_size(freq, extension, tau_mode)
    before = tau[0] * np.exp(-step * np.arange(n_before, 0, -1))
    after = tau[-1] * np.exp(step * np.arange(1, n_after + 1))
    return np.concatenate((before, tau, after))


def resolve_collocation_tau(entry, options) -> np.ndarray:
    """Return the collocation grid of a run: ``options.tau_grid`` when set, the nodes of ``options.tau_mode``
    extended by ``options.tau_extension`` when either differs from the legacy grid (``"1/f"``, ``(0, 0)``), else
    ``entry.tau``, the measured grid ``1/f``.

    A grid of more than :data:`~pyDRTtools.options.MAX_COLLOCATION_NODES` nodes raises ``EISInputError``
    (:func:`require_collocation_size`) before it is built; options refuse such a ``tau_grid`` already.
    """
    if options.tau_grid is not None:
        return np.asarray(options.tau_grid, dtype=float)
    require_collocation_size(entry.freq, options.tau_extension, options.tau_mode)
    if options.tau_mode != "1/f" or any(options.tau_extension):
        return collocation_tau(entry.freq, options.tau_extension, options.tau_mode)
    return entry.tau


FINE_TAU_BASE_PAD_DECADES = 0.5
FINE_TAU_MAX_PAD_DECADES = 3.0
# The output grid samples every basis with at least this many points per full width at half maximum, so the DRT,
# its peaks and its area do not depend on output_tau_density; at most MAX_OUTPUT_TAU_POINTS points in all.
MIN_POINTS_PER_FWHM = 5
MAX_OUTPUT_TAU_POINTS = 100_000


@cache
def _rbf_fwhm(rbf_type: str) -> float:
    """Return the full width at half maximum of the basis ``rbf_type`` in units of ``epsilon * ln(tau)``."""
    from .rbf_kernels import _rbf_fwhm_coefficient  # lazily, as in _rbf_display_pad

    return _rbf_fwhm_coefficient(rbf_type)


@cache
def _rbf_display_pad(rbf_type: str) -> float:
    """Return the distance ``x`` (in units of ``epsilon * ln(tau)``) at which the basis ``rbf_type`` has decayed.

    The exponential bases reach ``exp(-9)`` there; the algebraic Inverse Quadratic tail reaches ``1e-2``. PWL
    is 0 outside the collocation grid and needs no pad.
    """
    if rbf_type == "PWL":
        return 0.0
    if rbf_type == "Gaussian":
        return 3.0
    if rbf_type == "C0 Matern":
        return 9.0
    if rbf_type == "Inverse Quadratic":
        return float(np.sqrt(99.0))
    from scipy.optimize import root_scalar

    from .rbf_kernels import rbf_eval  # lazily: rbf_kernels is not needed to build an EIS_object

    def excess(x):
        return float(rbf_eval(rbf_type, x) - np.exp(-9.0))

    return float(root_scalar(excess, bracket=(0.0, 60.0), xtol=1e-12, rtol=1e-12).root)


def fine_tau_grid(tau, density=DEFAULT_OUTPUT_TAU_DENSITY, *, rbf_type=None, epsilon=None) -> np.ndarray:
    """Output relaxation times: ``density`` points per frequency over the tau range widened by half a decade.

    Given ``rbf_type`` and ``epsilon``, a basis whose tail at ``min(tau)`` or ``max(tau)`` still has not decayed
    (see :func:`_rbf_display_pad`) half a decade out widens the range on both sides until it has, by at most
    3 decades per side; the number of points then grows with the span so the log spacing does not coarsen.
    A basis narrower than the grid spacing (a large ``coeff``) also adds points until each FWHM holds at least
    ``MIN_POINTS_PER_FWHM`` of them, up to ``MAX_OUTPUT_TAU_POINTS`` with a warning; ``density`` points per
    frequency alone would step over such bases and lose half of the DRT area at ``coeff=20``.
    """
    pad = FINE_TAU_BASE_PAD_DECADES
    narrow = rbf_type is not None and rbf_type != "PWL" and epsilon is not None and epsilon > 0
    if narrow:
        tail = _rbf_display_pad(rbf_type) / (float(epsilon) * np.log(10.0))
        pad = min(max(FINE_TAU_BASE_PAD_DECADES, tail), FINE_TAU_MAX_PAD_DECADES)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        log_min, log_max = np.log10(tau.min()), np.log10(tau.max())
        if pad == FINE_TAU_BASE_PAD_DECADES:
            n_points = density * tau.size
        else:
            base_span = log_max - log_min + 2.0 * FINE_TAU_BASE_PAD_DECADES
            new_span = log_max - log_min + 2.0 * pad
            n_points = max(density * tau.size, int(np.ceil(density * tau.size * new_span / base_span)))
        if narrow:
            span_ln = (log_max - log_min + 2.0 * pad) * np.log(10.0)
            fwhm_ln = _rbf_fwhm(rbf_type) / float(epsilon)
            needed = int(np.ceil(MIN_POINTS_PER_FWHM * span_ln / fwhm_ln)) + 1 if np.isfinite(span_ln) else 0
            if needed > MAX_OUTPUT_TAU_POINTS:
                warn_in_run(
                    f"The basis is {fwhm_ln / np.log(10.0):.3g} decades wide at half maximum: sampling it with "
                    f"{MIN_POINTS_PER_FWHM} points per width would take {needed} output times, so the output grid "
                    f"stops at {MAX_OUTPUT_TAU_POINTS} and may step over its peaks. Lower coeff (the basis width)."
                )
            n_points = max(n_points, min(needed, MAX_OUTPUT_TAU_POINTS))
        if pad == FINE_TAU_BASE_PAD_DECADES:
            return np.logspace(log_min - 0.5, log_max + 0.5, n_points)
        return np.logspace(log_min - pad, log_max + pad, n_points)


def check_imaginary(imaginary) -> None:
    """Raise ``OptionError`` unless ``imaginary`` is ``None``, ``"Zpp"`` or ``"-Zpp"``: an argument, not data."""
    if imaginary is not None and imaginary not in IMAGINARY_CONVENTIONS:
        raise OptionError(
            f"imaginary must be None, 'Zpp' or '-Zpp'; got {imaginary!r}. Pass 'Zpp' for signed Z'' input or "
            "'-Zpp' when the column stores -Z''."
        )


def _validated_input(freq, Z_prime, Z_double_prime, imaginary="Zpp", monotonic=True):
    """Return owned copies of the triplet and the derived ``(Z_exp, tau, tau_fine)`` after validation."""
    check_imaginary(imaginary)
    try:
        freq, Z_prime, Z_double_prime = [
            _as_finite_1d_real_array(name, values, min_size=0, allow_scalar=True, copy=True)
            for name, values in (("freq", freq), ("Z_prime", Z_prime), ("Z_double_prime", Z_double_prime))
        ]
    except ValueError as exc:
        raise EISInputError(
            _input_error_message(str(exc), "provide finite, real, one-dimensional values for each EIS component")
        ) from None
    if not (freq.shape == Z_prime.shape == Z_double_prime.shape):
        problem = (
            "freq, Z_prime, and Z_double_prime must have the same length; "
            f"got {freq.size}, {Z_prime.size}, and {Z_double_prime.size}"
        )
        fix = "remove incomplete rows or align the three arrays before using the EIS input"
    elif freq.size < MIN_SPECTRUM_FREQUENCIES:
        problem = f"a spectrum needs at least {MIN_SPECTRUM_FREQUENCIES} frequencies; got {freq.size}"
        fix = "measure or load more frequencies"
    elif np.any(freq <= 0.0):
        problem = "All frequencies must be strictly positive"
        fix = "remove zero/negative frequencies or correct frequency units before using the EIS input"
    elif np.unique(freq).size != freq.size:
        problem = "Frequencies must be unique; duplicated frequencies are not allowed"
        fix = "remove duplicate frequency rows or combine them explicitly before constructing an EIS_object"
    elif monotonic and not (np.all(np.diff(freq) > 0.0) or np.all(np.diff(freq) < 0.0)):
        problem = "Frequencies must be strictly monotonic (ascending or descending)"
        fix = "sort the data consistently before using the EIS input"
    else:
        if imaginary == "-Zpp":
            Z_double_prime = -Z_double_prime
        # The collocation timescale is 1/frequency in Hz, not 1/(2*pi*frequency).
        tau = collocation_tau(freq)
        if np.all(np.isfinite(tau)) and np.unique(tau).size == tau.size:
            tau_fine = fine_tau_grid(tau)
            if np.all(np.isfinite(tau_fine)) and np.all(tau_fine > 0.0):
                return freq, Z_prime, Z_double_prime, Z_prime + 1j * Z_double_prime, tau, tau_fine
        problem = "the frequency reciprocals and their half-decade extension must be finite and distinct"
        fix = "use positive frequencies whose reciprocals are representable in double precision"
    raise EISInputError(_input_error_message(problem, fix))


class EIS_object:
    """
    The EIS_object class stores a validated EIS spectrum.

    Inputs:
        freq: frequencies of the EIS measurement. Frequencies must be strictly
            monotonic (ascending or descending) and unique; EIS_object preserves
            the input order and does not sort internally.
        Z_prime: real part of the impedance
        Z_double_prime: imaginary part of the impedance
        imaginary: sign convention for Z_double_prime. Use "Zpp" when the input
            is Z'' (default behavior) and "-Zpp" when the input column is -Z''.
            If omitted, the values are preserved. With every convention, a
            warning is emitted when most nonzero imaginary values of the
            result have the unexpected positive capacitive sign.

    ``Z_exp`` is ``Z_prime + 1j * Z_double_prime``, ``tau`` the measured grid
    ``1/freq`` and ``tau_fine`` the output grid. ``imaginary`` is the
    convention that was applied, ``"Zpp"`` when the values were kept, and
    ``imaginary_source`` where it came from: ``"argument"``, ``"header"`` (a
    file header that marks the column as -Z'') or ``"default"``.
    ``impedance_unit`` is the unit of the values, ``"Ω"`` unless a file
    header gives an area-specific unit such as ``"Ω cm²"``, and
    ``impedance_unit_source`` the unit the file was written in (``"kΩ"``,
    ``"mΩ cm²"``; ``""`` without one): :meth:`from_file` converts a prefixed
    unit to ``impedance_unit``. The object holds no run result: the
    ``pyDRTtools.api.run_*`` functions return one.
    """

    imaginary = "Zpp"
    imaginary_source = "default"
    impedance_unit = "Ω"
    impedance_unit_source = ""

    def __init__(
        self,
        freq: ArrayLike,
        Z_prime: ArrayLike,
        Z_double_prime: ArrayLike,
        *,
        imaginary: str | None = None,
    ) -> None:
        self._set_input(_validated_input(freq, Z_prime, Z_double_prime, imaginary=imaginary))
        if imaginary is not None:
            self.imaginary, self.imaginary_source = imaginary, "argument"
        if text := imaginary_sign_warning(self.Z_double_prime):
            hint = (
                "Pass imaginary='-Zpp' if the input column contains -Z''; the values were kept as signed Z''."
                if imaginary is None
                else f"Check imaginary={imaginary!r}, the convention the values were read with."
            )
            warn(f"{text} {hint}", UserWarning)

    def _set_input(self, state) -> None:
        self.freq, self.Z_prime, self.Z_double_prime, self.Z_exp, self.tau, self.tau_fine = state

    def _keep_convention(self, entry) -> EIS_object:
        """Give ``entry``, made from the values of this spectrum, its imaginary convention and impedance unit;
        return ``entry``."""
        for name in ("imaginary", "imaginary_source", "impedance_unit", "impedance_unit_source"):
            if name in vars(self):  # else the class default ("Zpp" kept by default, Ohm) applies to both
                setattr(entry, name, getattr(self, name))
        return entry

    def refresh_input(self) -> None:
        """Revalidate the (possibly reassigned) input arrays and rebuild ``Z_exp``, ``tau`` and ``tau_fine``."""
        self._set_input(_validated_input(self.freq, self.Z_prime, self.Z_double_prime))

    def copy_input(self) -> EIS_object:
        """Return a revalidated copy of the input arrays, with the imaginary convention they were read with."""
        entry = EIS_object.__new__(EIS_object)
        entry._set_input(_validated_input(self.freq, self.Z_prime, self.Z_double_prime))
        return self._keep_convention(entry)

    @classmethod
    def from_file(cls, filename: str | Path, *, imaginary: str | None = None) -> EIS_object:
        """
        Create an EIS_object from a csv, txt or z file with columns freq, Z', Z''.

        CSV files with recognized headers are read by column name, including
        common pandas exports that include a leading unnamed index column.
        Multiple headers matching the same required column are rejected.
        Headerless numeric files are read by position: the first three
        columns are freq, Z', Z''. Comma and semicolon are both
        accepted as separators, and a semicolon file may use decimal commas.
        TXT files may have one fully textual header
        before their measurements, split at tabs if it has any, else at spaces:
        it must have one name per column and is read by name like a CSV
        header, and any other header is rejected. In CSV and TXT files, blank
        lines and comment lines, which start with #, % or //, are ignored, and
        so is the text after a # in a TXT file. "signed_Z_double_prime", as
        DRTtools writes it, names the signed Z''.

        A column name may end in a unit: "(Hz)", "[Ohm]", "/ Hz", "_Hz",
        "_hertz", "_Ohm" or "_ohms"; the frequency must be in Hz (or hertz),
        and the real and the imaginary column, when both carry a unit, must
        carry the same unit of impedance ("Ohm", "Ω" and "ohms" agree). A
        prefixed unit (mOhm, kOhm, ...) is converted to Ohm, and an
        area-specific one (Ohm cm², mOhm cm², ...) to Ohm with the same area,
        which ``impedance_unit`` records; ``impedance_unit_source`` records the
        unit of the file. A unit on one column only is taken for both, with
        a UserWarning when it converts or relabels them (a prefixed or an
        area-specific unit). A sign marker before
        the name of the imaginary column ("-", "−", "minus" or "negative", as
        in "-Z''" or "negative_Z_double_prime") says that the column stores
        -Z''. A TXT header split at spaces cannot hold a space inside a name.

        A .z file (suffix in any case) written by Scribner's ZPlot, recognized
        by its comment block that ends at "End Comments", its column header
        "Freq(Hz) Ampl Bias Time(Sec) Z'(a) Z''(b) GD Err Range" or a first
        line that starts with "ZPlot", is read with its columns found by name
        in that header, separated by tabs, commas or blanks; without a column
        header, at the positions of that layout (Z'(a) and Z''(b), the signed
        Z'' in Ohm, are the fifth and sixth columns). Any other .z file is read
        as a TXT file, and without a header it must have exactly three columns:
        more unlabelled columns raise EISInputError.

        Frequencies must be unique. Rows in no monotonic order, as in a
        file of several sweeps, are sorted by descending frequency in memory;
        the file is never modified, and ascending or descending rows keep
        their order.

        A table that pyDRTtools exported (DRT, EIS fit, peak companion,
        batch tables) is no spectrum and raises EISInputError naming the
        table (:func:`pyDRTtools.io.export_refusal`).

        ``imaginary`` omitted takes the convention from the header: a column
        marked as -Z'' is read as with imaginary="-Zpp", and the values of
        any other column are kept as signed Z''. Pass imaginary="-Zpp" when
        the column stores -Z'' as a positive capacitive quantity, whatever its
        name; imaginary="Zpp" keeps the values and raises EISInputError when
        the header marks the column as -Z''. The object records the applied
        convention in ``imaginary`` and its origin in ``imaginary_source``.
        """

        check_imaginary(imaginary)
        path = _io.normalize_filesystem_path(filename)
        filename_text = str(path)
        suffix = path.suffix.lower()
        readers = {".csv": _io._read_csv_eis_columns, ".txt": _io._read_txt_eis_columns, ".z": _io._read_z_eis_columns}
        if suffix not in readers:
            raise EISInputError(
                f"Unsupported file format for '{filename_text}' (detected suffix {suffix!r}); "
                "expected a .csv, .txt or .z file."
            )
        try:
            *columns, negative_cell, unit, unit_warning = readers[suffix](path)
        except UnicodeDecodeError as exc:
            raise EISInputError(f"Could not read '{filename_text}' as text: {exc}.") from None
        except ValueError as exc:
            raise EISInputError(_io.export_refusal(path) or str(exc)) from None
        if negative_cell is not None and imaginary == "Zpp":
            raise EISInputError(
                f"The header of '{filename_text}' names the imaginary column {negative_cell!r}: it stores -Z'' "
                "(imaginary='-Zpp'), but imaginary='Zpp' says that it stores signed Z''. Pass imaginary='-Zpp', "
                "or omit imaginary to take the convention from the header, or rename the column.",
                details={"negative_header": negative_cell},
            )
        from_header = negative_cell is not None and imaginary is None
        factor, impedance_unit, written_unit = _io.impedance_unit_scale(unit)
        if factor != 1.0:
            columns[1], columns[2] = factor * columns[1], factor * columns[2]
        try:
            entry = cls(*_io.sort_non_monotonic_rows(*columns), imaginary="-Zpp" if from_header else imaginary)
        except ValueError as exc:
            raise EISInputError(f"Invalid EIS data in '{filename_text}': {exc}") from None
        if from_header:
            entry.imaginary_source = "header"
        if written_unit:
            entry.impedance_unit, entry.impedance_unit_source = impedance_unit, written_unit
        if unit_warning:
            warn(unit_warning, UserWarning)
        return entry
