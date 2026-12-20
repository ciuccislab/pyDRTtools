"""Write :func:`pyDRTtools.api.run_batch` results to one folder per input."""

from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path

from .exceptions import ExportError
from .io import (
    BATCH_ITEM_TABLES,
    BAYESIAN_SUMMARY_KEYS,
    SERIES_DIAGNOSTIC_KEYS,
    bayesian_drt_columns,
    bayesian_summary,
    eis_table,
    export_metadata,
    json_error,
    json_writer,
    lambda_rows,
    normalize_filesystem_path,
    os_error_text,
    peak_companion_writer,
    series_terms,
    spreadsheet_safe_cell,
    table_writer,
    write_together,
)
from .results import METHOD_BAYESIAN, METHOD_BHT_CONSISTENCY, METHOD_PEAK_ANALYSIS, WINDOW_FRACTION_KEYS, BatchResult

# The scalar grid state of a ridge-based item in batch_summary.csv; metadata.json holds all of it.
GRID_SUMMARY_COLUMNS = (
    "edge_peak",
    "edge_level_fast",
    "grid_moved_fraction_fast",
    "grid_moved_resistance_fast",
    "grid_peak_shift_decades",
    "unstable_peaks",
    "requested_lambda",
    "n_notes",
)
SUMMARY_COLUMNS = (
    "input_file",
    "output_dir",
    "status",
    "error",
    "exception_type",
    "warnings",
    "method",
    "imaginary",
    "lambda",
    "lambda_requested_method",
    "lambda_selection_method",
    "lambda_fallback_reason",
    "lambda_at_boundary",
    "resistance",
    "inductance",
    *WINDOW_FRACTION_KEYS,
    *(f"bayesian_{key}" for key in BAYESIAN_SUMMARY_KEYS + ("warnings",)),
    *GRID_SUMMARY_COLUMNS,
    # Last, so that a script that reads the columns by position finds the others where they were.
    "impedance_unit",
    *SERIES_DIAGNOSTIC_KEYS,
)
# The columns that io.series_terms fills for every result, BHT included.
SERIES_SUMMARY_COLUMNS = ("resistance", "inductance", *SERIES_DIAGNOSTIC_KEYS)
_UNSAFE_CHARACTERS = re.compile(r"[^A-Za-z0-9_.-]+")
_WINDOWS_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", *(f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10))}


def _safe_stem(label: str) -> str:
    """Folder name for an input: its ASCII basename without suffix, safe on every platform."""
    stem = Path(str(label).replace("\\", "/")).stem
    stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii")
    stem = re.sub(r"_+", "_", _UNSAFE_CHARACTERS.sub("_", stem)).strip(" ._-")[:120].rstrip(" ._-") or "eis"
    # Device names stay reserved when followed by an extension (e.g. CON.backup).
    first, dot, rest = stem.partition(".")
    return f"{first}_file{dot}{rest}" if first.upper() in _WINDOWS_RESERVED_NAMES else stem


def _output_dirs(output_root: Path, labels) -> list:
    """One new folder per input; repeated or existing names get a numeric suffix."""
    used, dirs = set(), []
    for label in labels:
        base = _safe_stem(label)
        name, number = base, 1
        while name.casefold() in used or (output_root / name).exists():
            number += 1
            name = f"{base}_{number}"
        used.add(name.casefold())
        dirs.append(output_root / name)
    return dirs


def _batch_error(output_root: Path):
    """The ``error(exc)`` of :func:`~pyDRTtools.io.write_together` for every file of a batch but ``metadata.json``."""
    return lambda exc: ExportError(f"Could not write batch outputs in {output_root}: {os_error_text(exc)}")


def _item_files(result, folder: Path, error) -> list:
    """The ``(path, write, error)`` of the tables of a successful Simple, Bayesian or peak item."""
    simple = result.ridge
    if result.method == METHOD_BAYESIAN:
        header, columns = bayesian_drt_columns(result)
    else:
        header, columns = ["tau", "gamma"], [simple.out_tau, simple.gamma]
    rows = lambda_rows(simple)
    # UTF-8 with a BOM, like the GUI exports and batch_summary.csv, so that Excel decodes non-ASCII text.
    drt, eis_fit, peaks = (folder / name for name in BATCH_ITEM_TABLES)
    files = [
        (drt, table_writer(drt, header, columns, rows, encoding="utf-8-sig"), error),
        (eis_fit, table_writer(eis_fit, *eis_table(result)[1:], rows, encoding="utf-8-sig"), error),
    ]
    if result.method == METHOD_PEAK_ANALYSIS:
        files.append((peaks, peak_companion_writer(peaks, result, encoding="utf-8-sig"), error))
    return files


def _grid_summary(simple) -> dict:
    """The :data:`GRID_SUMMARY_COLUMNS` of a ridge result: empty where the comparison or the sensitivity was not run."""
    comparison, sensitivity = simple.grid_sensitivity, simple.lambda_sensitivity
    shift = getattr(comparison, "peak_shift_decades", None)  # None without a peak near the fast end
    return {
        "edge_peak": bool(simple.edge_peak),
        "edge_level_fast": simple.edge_level[0],
        "grid_moved_fraction_fast": "" if comparison is None else comparison.moved_fraction[0],
        "grid_moved_resistance_fast": "" if comparison is None else comparison.moved_resistance[0],
        "grid_peak_shift_decades": "" if shift is None else shift,
        "unstable_peaks": "" if sensitivity is None else len(sensitivity["unstable_peaks"]),
        "requested_lambda": simple.lambda_selection.requested_lambda,
        "n_notes": len(simple.notes),
    }


def _summary_row(item, folder: Path) -> dict:
    result = item.result
    method = getattr(result, "method", None)
    simple = getattr(result, "ridge", None)  # None for a failed item or a BHT run
    row = {
        "input_file": item.input,
        "output_dir": str(folder),
        "status": item.status,
        "error": item.error or "",
        "exception_type": item.exception_type or "",
        # Those of reading the file and of the run, for every method; bayesian_warnings keeps the band's own.
        "warnings": " | ".join(item.warnings),
        "method": item.method,
        "imaginary": item.imaginary or "",
        **dict.fromkeys((key for key in SUMMARY_COLUMNS if key.startswith("lambda")), ""),
        # That of the result, as in metadata.json; empty for an input that could not be read.
        "impedance_unit": getattr(result, "impedance_unit", None) or item.impedance_unit or "",
    }
    if simple is not None:
        selection = simple.lambda_selection
        row.update(
            {
                "lambda": simple.lambda_value,
                "lambda_requested_method": selection.requested_method,
                "lambda_selection_method": selection.effective_method,
                "lambda_fallback_reason": selection.fallback_reason,
                "lambda_at_boundary": selection.at_boundary,
                **simple.window_fractions(),
            }
        )
    if simple is not None:
        row.update(_grid_summary(simple))
    if result is not None:
        # A BHT item gives the R_inf and L_0 of its own fit; its lambda stays empty.
        terms = series_terms(result)
        row.update({key: "" if terms[key] is None else terms[key] for key in SERIES_SUMMARY_COLUMNS})
    if method == METHOD_BAYESIAN:
        for key, value in bayesian_summary(result.diagnostics, result.warnings).items():
            row[f"bayesian_{key}"] = "|".join(map(str, value)) if isinstance(value, (list, tuple)) else value
    return row


def _summary_writer(rows):
    """Return a ``write(file)`` for :func:`~pyDRTtools.io.write_together` that writes the summary of ``rows``."""

    def write(file):
        with open(file, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS, restval="")
            writer.writeheader()
            writer.writerows({key: spreadsheet_safe_cell(value) for key, value in row.items()} for row in rows)

    return write


def export_batch(results: BatchResult, output_dir, *, run_options=None) -> list:
    """Write a :func:`pyDRTtools.api.run_batch` result to ``output_dir``.

    Every item gets a folder named after its input holding ``metadata.json``,
    which records a failure too, with the error and the run options of the
    batch (``results.options``); a successful Simple or Bayesian item adds
    ``drt.csv`` and ``eis_fit.csv``, and a peak-analysis item also
    ``drt_peaks.csv``, laid out as by :func:`pyDRTtools.io.export_drt`, with
    the peaks in ``metadata.json``. The root receives
    ``batch_summary.csv``, whose ``warnings`` column joins the warnings of
    each item with `` | ``, whose columns :data:`GRID_SUMMARY_COLUMNS`
    hold the scalar grid state of a ridge-based item (empty where it was not
    computed), whose column ``impedance_unit`` gives the unit of the item's
    resistance and inductance ("Ω", or an area-specific unit such as
    "Ω cm²"; empty for an input that could not be read), and whose last
    columns are the :func:`pyDRTtools.io.series_terms` ``inductance_mode``,
    ``discarded_inductive_points`` and ``relative_residual`` of the fit
    (``resistance`` and ``inductance`` are those of the BHT fit for a BHT
    item, whose ``lambda`` and ``relative_residual`` stay empty), and, when an
    item failed, ``failures.csv``, with the same columns. Every
    file is written to a temporary name first and then renamed. The files
    of one item are written as one unit, as :func:`pyDRTtools.io.export_drt`
    writes its own (:func:`pyDRTtools.io.write_together`), and so are
    ``batch_summary.csv`` and ``failures.csv`` (or the removal of a
    ``failures.csv`` left by an earlier batch): a failure leaves the
    summary pair of the earlier batch as it was, never one file of each.

    Parameters
    ----------
    results : BatchResult
        Return value of :func:`pyDRTtools.api.run_batch`.
    output_dir : path-like
        Output root; created when missing.
    run_options : mapping, optional
        Options outside the results (such as ``imaginary``), recorded in
        ``metadata.json``. The imaginary convention applied to an item
        that was read, and its ``imaginary_source``, replace the requested
        one there; ``batch_summary.csv`` lists it in ``imaginary``.

    Returns
    -------
    list of dict
        The rows of ``batch_summary.csv``.

    Raises
    ------
    ExportError
        If a folder or file cannot be written.
    """
    if not isinstance(results, BatchResult):
        raise TypeError("export_batch expects the BatchResult returned by pyDRTtools.api.run_batch.")
    output_root = normalize_filesystem_path(output_dir)
    error = _batch_error(output_root)
    rows = []
    try:
        output_root.mkdir(parents=True, exist_ok=True)
        for item, folder in zip(results.items, _output_dirs(output_root, [item.input for item in results.items])):
            folder.mkdir()
            options = dict(run_options or {})
            if item.result is None and results.options is not None:
                # A failed item records the options asked for, in the block a successful item writes.
                options = {**results.options.as_kwargs(), **options}
            if item.imaginary is not None:
                options.update(imaginary=item.imaginary, imaginary_source=item.imaginary_source)
            payload = {
                **export_metadata(item.result, options, impedance_unit=item.impedance_unit),
                "input": item.input,
                "method": item.method,
                "status": item.status,
                "error": item.error,
                "exception_type": item.exception_type,
                "warnings": list(item.warnings),
            }
            files = []
            if item.status == "succeeded" and item.result.method != METHOD_BHT_CONSISTENCY:
                files = _item_files(item.result, folder, error)
            metadata = folder / "metadata.json"
            write_together([*files, (metadata, json_writer(payload), json_error(metadata))])
            rows.append(_summary_row(item, folder))
        failed = [row for row in rows if row["status"] == "failed"]
        write_together(
            [
                (output_root / "batch_summary.csv", _summary_writer(rows), error),
                # No failures: a failures.csv of an earlier batch is removed.
                (output_root / "failures.csv", _summary_writer(failed) if failed else None, error),
            ]
        )
    except ExportError:
        raise
    except OSError as exc:
        raise ExportError(f"Could not write batch outputs in {output_root}: {os_error_text(exc)}") from exc
    return rows
