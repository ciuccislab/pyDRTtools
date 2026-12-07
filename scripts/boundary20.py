#!/usr/bin/env python3
"""The Boundary20 study on this tree: 20 RC spectra, three workflows, four grids, one row per fit.

Every fit passes its grid explicitly, so a row means the same whatever the package default is; the grid equal to
the default of ``RidgeOptions`` is marked ``*``. The spectra, options and scoring are those of
``tests/boundary20.py``. Each target is scored by the study's own rule (``study_status``): the maxima of the
fitted model on a dense grid whose prominence reaches 1 % of ``R_target * epsilon / sqrt(pi)``, restricted to the
truth catchment (bounded by the geometric midpoints to the neighbouring true times), give the status: none
``unresolved``, more than one ``multiple``, exactly one ``recovered`` within 0.10 decade of the true time and
``displaced`` farther away. ``time_ratio`` is the time of the highest of them over the true time;
``catchment_area`` is the resistance of the model in the catchment, with its error against the target's. The
nearest counted maximum of ``out_tau`` (``target_peak_ratio``, ``nearest_recovered``) is the second measure.
The summary counts, for the 13 targets between ``1/(2 pi f_max)`` and ``1/f_max`` (C05 to C17), the fits that
recover the target by the study's rule (in brackets by the nearest maximum where that differs), the fits whose
fast end is flagged (edge peak, end level or a grid comparison graded ``"warning"``), the fits that are not
flagged and carry a grid-comparison note (on a grid that reaches ``1/(2 pi f_max)`` the comparison grades at
most ``"note"``), the missed fits that are not flagged, and the missed fits that ran silently (no warning and no
note).

Usage::

    python scripts/boundary20.py                          # all 240 fits: rows and summary
    python scripts/boundary20.py --csv rows.csv --jobs 8  # also write the rows; eight worker processes
    python scripts/boundary20.py --cases C01 C06 --workflows gui low_lambda
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Fit this tree, never an installed copy; the spectra and their peak measure come from the test helper.
sys.path[:0] = [str(ROOT / "tests"), str(ROOT)]

from boundary20 import (  # noqa: E402
    STUDY_OPTIONS,
    boundary20_cases,
    boundary20_spectrum,
    boundary20_target,
    catchment_area,
    is_recovered,
    study_status,
    target_peak_ratio,
)

from pyDRTtools import api  # noqa: E402
from pyDRTtools.options import RidgeOptions  # noqa: E402

# The three workflows of the study.
WORKFLOWS = {
    "gui": dict(cv_type="custom", reg_param=1e-3),
    "low_lambda": dict(cv_type="custom", reg_param=1e-5),
    "mgcv": dict(cv_type="mGCV", fallback_on_boundary="auto"),
}
# The four grids, each passed explicitly.
GRIDS = {
    "legacy": dict(tau_mode="1/f", tau_extension=(0.0, 0.0)),
    "legacy-extended": dict(tau_mode="1/f", tau_extension=(1.5, 1.5)),
    "characteristic": dict(tau_mode="1/(2pi f)", tau_extension=(0.0, 0.0)),
    "characteristic-slow": dict(tau_mode="1/(2pi f)", tau_extension=(0.0, 0.8)),
}
# Targets between 1/(2 pi f_max) = 1.59 us and the first node 1/f_max = 10 us of the legacy grid.
GAP_CASES = tuple(f"C{i:02d}" for i in range(5, 18))
COLUMNS = (
    "case",
    "workflow",
    "grid",
    "default_grid",
    "lambda_requested",
    "lambda_used",
    "selector",
    "status",
    "time_ratio",
    "catchment_area",
    "catchment_area_error_percent",
    "target_peak_ratio",
    "nearest_recovered",
    "R_inf",
    "relative_Z_error_percent",
    "edge_peak",
    "edge_level_fast",
    "grid_moved_fraction_fast",
    "grid_peak_shift_decades",
    "grid_level",
    "noted",
    "unstable_peaks",
    "n_warnings",
    "n_notes",
)


def default_grid() -> str | None:
    """The name of the grid of ``GRIDS`` that equals the default of ``RidgeOptions``; None if none does."""
    options = RidgeOptions()
    default = (options.tau_mode, tuple(options.tau_extension))
    return next((name for name, grid in GRIDS.items() if (grid["tau_mode"], grid["tau_extension"]) == default), None)


def fit(case_id, workflow, grid) -> dict:
    """One row: ``case_id`` under ``workflow`` on ``grid``, with the warnings kept in the result, not shown."""
    entry = boundary20_spectrum(case_id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = api.run_simple(entry, **STUDY_OPTIONS, **WORKFLOWS[workflow], **GRIDS[grid])
    status, time_ratio = study_status(result, case_id)
    area, target = catchment_area(result, case_id), boundary20_target(case_id)["R_ohm"]
    ratio = target_peak_ratio(result, case_id)
    residual = np.hypot(result.residual_real, result.residual_imag)
    comparison, sensitivity = result.grid_sensitivity, result.lambda_sensitivity
    shift = None if comparison is None else comparison.peak_shift_decades
    row = {
        "case": case_id,
        "workflow": workflow,
        "grid": grid,
        "default_grid": grid == default_grid(),
        "lambda_requested": result.lambda_selection.requested_lambda,
        "lambda_used": result.lambda_value,
        "selector": result.lambda_selection.effective_method,
        "status": status,
        "time_ratio": time_ratio,
        "catchment_area": area,
        "catchment_area_error_percent": 100.0 * (area - target) / target,
        "target_peak_ratio": ratio,
        "nearest_recovered": is_recovered(ratio),
        "R_inf": result.resistance,
        "relative_Z_error_percent": 100.0 * np.linalg.norm(residual) / np.linalg.norm(entry.Z_exp),
        "edge_peak": bool(result.edge_peak),
        "edge_level_fast": result.edge_level[0],
        "grid_moved_fraction_fast": math.nan if comparison is None else comparison.moved_fraction[0],
        "grid_peak_shift_decades": math.nan if shift is None else shift,
        "grid_level": "" if comparison is None else comparison.level or "",
        "noted": False,
        "unstable_peaks": -1 if sensitivity is None else len(sensitivity["unstable_peaks"]),
        "n_warnings": len(result.warnings),
        "n_notes": len(result.notes),
    }
    row["noted"] = noted(row)
    return row


def _fit(job):
    return fit(*job)


def flagged(row) -> bool:
    """Whether the fast end of the fit is flagged: an edge peak or end level, or a grid comparison warning."""
    return row["edge_peak"] or row["grid_level"] == "warning"


def noted(row) -> bool:
    """Whether the fit is not :func:`flagged` and carries the note of a grid comparison graded ``"note"``, as a fit
    that the comparison would flag on a grid short of ``1/(2 pi f_max)`` may on one that reaches it."""
    return not flagged(row) and row["grid_level"] == "note"


def summary(rows) -> list[dict]:
    """Per grid and workflow, the counts over the gap cases among ``rows``."""
    out = []
    for grid in GRIDS:
        for workflow in WORKFLOWS:
            gap = [r for r in rows if r["grid"] == grid and r["workflow"] == workflow and r["case"] in GAP_CASES]
            if not gap:
                continue
            missed = [r for r in gap if r["status"] != "recovered"]
            out.append(
                {
                    "grid": grid,
                    "workflow": workflow,
                    "default_grid": grid == default_grid(),
                    "fits": len(gap),
                    "recovered": len(gap) - len(missed),
                    "nearest_recovered": sum(r["nearest_recovered"] for r in gap),
                    "flagged": sum(flagged(r) for r in gap),
                    "noted": sum(noted(r) for r in gap),
                    "neither": sum(not flagged(r) for r in missed),
                    "silent_missed": [r["case"] for r in missed if r["n_warnings"] + r["n_notes"] == 0],
                }
            )
    return out


def _cell(value, digits=4) -> str:
    """``value`` as text: a float to ``digits`` significant digits (all with None), NaN as an empty cell."""
    if isinstance(value, float):
        return "" if math.isnan(value) else repr(float(value)) if digits is None else f"{value:.{digits}g}"
    return str(value)


def print_rows(rows) -> None:
    labels = [*COLUMNS[:3], *COLUMNS[4:]]
    table = [labels] + [
        [_cell(r[c]) + ("*" if c == "grid" and r["default_grid"] else "") for c in labels] for r in rows
    ]
    widths = [max(len(line[i]) for line in table) for i in range(len(labels))]
    for line in table:
        print("  ".join(cell.rjust(width) for cell, width in zip(line, widths, strict=True)))


def print_summary(table) -> None:
    print(f"\nGap cases C05 to C17 ({len(GAP_CASES)} targets between 1/(2 pi f_max) and 1/f_max); * the default grid")
    print(f"{'grid':<21}{'workflow':<12}{'recovered':>10}{'flagged':>9}{'noted':>7}{'neither':>9}  silent misses")
    for line in table:
        grid = line["grid"] + ("*" if line["default_grid"] else "")
        silent = " ".join(line["silent_missed"]) or "-"
        nearest = "" if line["nearest_recovered"] == line["recovered"] else f" ({line['nearest_recovered']})"
        recovered = f"{line['recovered']}/{line['fits']}{nearest}"
        counts = f"{line['flagged']:>9}{line['noted']:>7}{line['neither']:>9}"
        print(f"{grid:<21}{line['workflow']:<12}{recovered:>10}{counts}  {silent}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="+", default=list(boundary20_cases()), choices=list(boundary20_cases()))
    parser.add_argument("--workflows", nargs="+", default=list(WORKFLOWS), choices=list(WORKFLOWS))
    parser.add_argument("--grids", nargs="+", default=list(GRIDS), choices=list(GRIDS))
    parser.add_argument("--csv", type=Path, metavar="PATH", help="also write the rows to PATH")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes (default 1)")
    args = parser.parse_args(argv)
    jobs = [(case, workflow, grid) for case in args.cases for workflow in args.workflows for grid in args.grids]
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(_fit, jobs))
    else:
        rows = [_fit(job) for job in jobs]
    print_rows(rows)
    print_summary(summary(rows))
    if args.csv is not None:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, COLUMNS)
            writer.writeheader()
            writer.writerows({key: _cell(value, None) for key, value in row.items()} for row in rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
