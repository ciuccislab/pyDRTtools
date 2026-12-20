"""EIS file readers and result writers (CSV, JSON and PNG, written atomically), shared by the GUI and batches."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import shutil
import stat
import sys
import uuid
from collections.abc import Mapping, Set
from contextlib import suppress
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from importlib import resources
from numbers import Integral
from pathlib import Path, PurePath, PureWindowsPath

import numpy as np
import pandas as pd

from ._version import __version__
from .exceptions import EISInputError, ExportError
from .results import METHOD_BAYESIAN, METHOD_BHT_CONSISTENCY, METHOD_PEAK_ANALYSIS, PEAK_TABLE_COLUMNS

# --- readers ---------------------------------------------------------------

FREQUENCY_COLUMN_ALIASES = ("freq", "frequency", "f")
REAL_COLUMN_ALIASES = (
    "real", "zreal", "z'", "z_re", "zre", "z_prime", "zprime",
    "z_real", "re(z)", "re z", "re_z", "rez", "z′",
)  # fmt: skip
IMAGINARY_COLUMN_ALIASES = (
    "imag", "imaginary", "zimag", "z''", "z_im", "zim", "z_double_prime", "zdoubleprime",
    "z_imag", "z_imaginary", "im(z)", "im z", "im_z", "imz", 'z"', "z″", "z′′",
    # DRTtools writes signed_Z_double_prime: signed Z'', not a sign marker.
    "signed_z_double_prime", "signed_zdoubleprime",
)  # fmt: skip
_EIS_COLUMN_QUANTITIES = (
    ("frequency", FREQUENCY_COLUMN_ALIASES),
    ("real impedance", REAL_COLUMN_ALIASES),
    ("imaginary impedance", IMAGINARY_COLUMN_ALIASES),
)
# A unit after a column name: "(Hz)", "[Ohm]", "/ Hz", or one of the suffixes _Hz, _hertz, _Ohm and _ohms, the ohm
# with a prefix too (_mOhm, _kohm, _uOhm, _MOhm; the case of the prefix is read from the header as written).
_COLUMN_UNIT = re.compile(
    r"\s*(?:\((?P<paren>[^()]*)\)|\[(?P<bracket>[^\[\]]*)\]|/\s*(?P<slash>[^/]*))\s*$"
    r"|_(?P<suffix>hz|hertz|[uµμmk]?ohms?)$"
)
# A sign before the name of the imaginary column that says the column stores -Z''.
_NEGATIVE_MARKER = re.compile(r"(?:-|−|minus|negative)[\s_]*")
# The marks that start a comment line of a CSV or TXT file, after blanks; ";" is a CSV delimiter, not a mark.
_COMMENT_MARKS = ("#", "%", "//")
_ANGULAR_FREQUENCY = re.compile(r"omega|ω|angular|rad\s*/\s*s")
# The units of a frequency in Hz, as they read after _normalize_column_name ("" when a name carries none).
_HERTZ = ("", "hz", "hertz")
# A unit of impedance once its blanks are removed: an SI prefix (m and M apart), the ohm in any case (Ω, the
# ohm sign, ohm, ohms) and, for an area-specific impedance, an area (Ohm cm², ohm*m^2).
_IMPEDANCE_UNIT = re.compile(
    r"(?P<prefix>[yzafpnuµμmckKMGT]?)(?i:\u03a9|\u2126|\u03c9|ohms?)(?:[·⋅*.]?(?P<area>(?i:[cm]?m))(?:2|²|\^2))?"
)


class _HeaderColumnsError(ValueError):
    """A CSV or TXT header does not name each of freq, Z' and Z'' exactly once."""


class _AmbiguousCSVColumnsError(_HeaderColumnsError):
    """Recognized CSV headers assign multiple columns to one EIS quantity."""


class _ImpedanceUnitError(_HeaderColumnsError):
    """The real and the imaginary column of a header carry different units, or a unit that is not of impedance."""


class _CSVRowError(ValueError):
    """A row of a CSV table is not numeric; ``line_number`` is its line in the file."""

    def __init__(self, message: str, line_number: int):
        super().__init__(message)
        self.line_number = line_number


def example_eis_path(name: str = "1ZARC") -> Path:
    """Return the filesystem path to a packaged EIS example."""

    if name != "1ZARC":
        raise EISInputError(f"Unknown packaged EIS example {name!r}; available names: '1ZARC'.")

    resource = resources.files("pyDRTtools").joinpath("example_data").joinpath("1ZARC.csv")
    with resources.as_file(resource) as path:
        return path


def normalize_filesystem_path(path) -> Path:
    """Return a filesystem Path, with a leading ``~`` expanded and Windows separators accepted at path boundaries."""

    raw_path = os.path.expanduser(os.fspath(path))
    native_path = Path(raw_path)
    if os.sep == "\\" or not isinstance(raw_path, str) or "\\" not in raw_path or native_path.exists():
        return native_path

    windows_path = PureWindowsPath(raw_path)
    if windows_path.drive or not windows_path.parts:
        return native_path
    first, *rest = windows_path.parts
    return Path("/" if first == "\\" else first, *rest)


def _column_text(name) -> str:
    if pd.isna(name):
        return ""
    text = str(name).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()  # a quoted TXT name (R's write.table); the CSV reader has unquoted already
    return text


def _normalize_column_name(name) -> str:
    return _column_text(name).lower()


def _column_unit(name: str, aliases) -> str | None:
    """Return the unit of a normalized header name that is one of ``aliases`` ("" without a unit), else ``None``.

    The name is compared exactly, first as written, then without a trailing unit: "re(z)" stays a name.
    """
    if name in aliases:
        return ""
    match = _COLUMN_UNIT.search(name)
    if match is None or name[: match.start()].strip() not in aliases:
        return None
    return next(unit for unit in match.groups() if unit is not None).strip()


def _unit_stem(name: str) -> str:
    """Return a normalized header name without the unit at its end."""
    match = _COLUMN_UNIT.search(name)
    return name if match is None else name[: match.start()]


def _written_unit(header) -> str:
    """Return the unit at the end of a header cell as written, in its case ("" without one)."""
    match = re.search(_COLUMN_UNIT.pattern, _column_text(header), re.IGNORECASE)
    return "" if match is None else next(unit for unit in match.groups() if unit is not None).strip()


def _impedance_unit(unit: str) -> str | None:
    """Return a unit of impedance in one spelling ("kohm", "mohm·cm2"), or ``None`` when it is none."""
    match = _IMPEDANCE_UNIT.fullmatch(re.sub(r"\s+", "", unit))
    if match is None:
        return None
    prefix = {"µ": "u", "μ": "u", "K": "k"}.get(match["prefix"], match["prefix"])
    return f"{prefix}ohm" + (f"·{match['area'].lower()}2" if match["area"] else "")


def _one_sided_unit_warning(headers, columns, units, spelled, header_location: str) -> str:
    """Return the warning for a unit of impedance on one column only that converts or relabels both columns
    (a prefixed or an area-specific unit), else ``""``. ``units`` are the units as written, ``spelled`` as
    :func:`_impedance_unit` spells them, both "" for a column without one."""
    if all(spelled) or not any(spelled):
        return ""
    with_unit = 0 if spelled[0] else 1
    factor, unit, written = impedance_unit_scale(spelled[with_unit])
    if factor == 1.0 and unit == "Ω":  # a plain Ohm reads the values as they are
        return ""
    named = [f"{str(headers[index]).strip()!r} (column {index + 1})" for index in columns]
    applied = f"converts both to {unit}" if factor != 1.0 else f"labels both {unit}"
    return (
        f"The {header_location} gives a unit of impedance on the {('real', 'imaginary')[with_unit]} column only: "
        f"{named[with_unit]} is in {units[with_unit]!r} and {named[1 - with_unit]} has no unit. pyDRTtools takes "
        f"{written} for both columns and {applied}. Write the unit on both columns, or on neither (both are then "
        "read in Ohm as written), to read the file without this warning."
    )


def _check_impedance_units(headers, columns, found_units, header_location: str) -> tuple[str, str]:
    """Return the unit of impedance of the real and the imaginary column as :func:`_impedance_unit` spells it
    ("" when neither carries one) and the warning of :func:`_one_sided_unit_warning` ("" without one); raise
    unless both carry the same unit, or one of them none.

    ``columns`` are the indices of the two columns and ``found_units`` their units as :func:`_column_unit` reads
    them ("" without one, so that "Re(Z)" keeps its name). :func:`impedance_unit_scale` converts the values.
    """
    units = [_written_unit(headers[index]) if unit else "" for index, unit in zip(columns, found_units)]
    spelled = [_impedance_unit(unit) if unit else "" for unit in units]
    if None not in spelled and (not all(spelled) or spelled[0] == spelled[1]):
        warning = _one_sided_unit_warning(headers, columns, units, spelled, header_location)
        return next((unit for unit in spelled if unit), ""), warning
    named = [f"{str(headers[index]).strip()!r} (column {index + 1})" for index in columns]
    columns = " and ".join(f"{name} in {unit!r}" if unit else name for name, unit in zip(named, units))
    wrong = [repr(unit) for unit, spelling in zip(units, spelled) if spelling is None]
    problem = (
        "the two columns are in different units"
        if not wrong
        else f"{wrong[0]} is not a unit of impedance"
        if len(wrong) == 1
        else f"{wrong[0]} and {wrong[1]} are not units of impedance"
    )
    advice = (
        "Label both columns with the one unit of impedance their values are in."
        if wrong
        else f"Convert one column to the unit of the other and label both: {_unit_conversion_example(units, spelled)}."
    )
    raise _ImpedanceUnitError(
        f"The {header_location} gives the real and the imaginary impedance as {columns}: {problem}. Both must be "
        "in one unit of impedance (Ohm, mOhm, kOhm, Ohm cm², ...); pyDRTtools converts a prefixed unit to Ohm "
        "(or Ohm cm²). Removing the units from the header converts nothing: both columns are then read in Ohm, as "
        f"written. {advice}"
    )


def _unit_size(spelled: str) -> tuple[float, bool]:
    """Return the size of a unit spelled as :func:`_impedance_unit` spells it, in Ohm or Ohm m², and whether it is
    area-specific."""
    factor = impedance_unit_scale(spelled)[0]
    area = re.search(r"·(?P<area>[a-z]+)2$", spelled)
    return (factor * _AREA_FACTORS[area["area"]], True) if area else (factor, False)


def _unit_conversion_example(written, spelled) -> str:
    """Return how to bring the real and the imaginary column to one unit, in the units ``written`` in the file
    (:func:`_impedance_unit` spells them as ``spelled``), as "divide the mOhm column by 1000 and label it Ohm".

    The column converted is the one with a prefix when the other has none (pyDRTtools works in Ohm), else the one
    in the smaller unit. An impedance and an area-specific impedance differ by the electrode area, not a factor.
    """
    (size_a, area_a), (size_b, area_b) = (_unit_size(unit) for unit in spelled)
    if area_a != area_b:
        source, target = written if area_b else written[::-1]
        return (
            f"convert the {source} column to {target} with the area of the electrode (an area-specific impedance is "
            f"the impedance times that area) and label it {target}"
        )
    unprefixed = [impedance_unit_scale(unit)[0] == 1.0 for unit in spelled]
    to_b = unprefixed[1] if unprefixed[0] != unprefixed[1] else size_b > size_a
    (source, target), ratio = (written, size_a / size_b) if to_b else (written[::-1], size_b / size_a)
    exponent = round(math.log10(ratio))  # SI prefixes and the areas of _AREA_FACTORS are powers of ten
    if exponent == 0:  # MOhm mm² and Ohm m²
        return f"the two units are equal, so label the {source} column {target}"
    factor = f"{10 ** abs(exponent)}" if abs(exponent) <= _PLAIN_EXPONENT_LIMIT else f"1e{abs(exponent)}"
    operation = "multiply" if exponent > 0 else "divide"
    return f"{operation} the {source} column by {factor} and label it {target}"


def _imaginary_column_unit(name: str) -> tuple[str | None, bool]:
    """Return the unit of a name of the imaginary column (as :func:`_column_unit`) and whether it is marked -Z''."""
    unit = _column_unit(name, IMAGINARY_COLUMN_ALIASES)
    if unit is not None:
        return unit, False
    marker = _NEGATIVE_MARKER.match(name)
    if marker is None or marker.end() == len(name):
        return None, False
    unit = _column_unit(name[marker.end() :], IMAGINARY_COLUMN_ALIASES)
    return unit, unit is not None


# Factors of the SI prefixes of a unit of impedance, as _impedance_unit spells them.
_UNIT_PREFIX_FACTORS = {
    "y": 1e-24, "z": 1e-21, "a": 1e-18, "f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "c": 1e-2,
    "": 1.0, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12,
}  # fmt: skip
_UNIT_PREFIX_SYMBOLS = {"u": "µ"}
# The areas of an area-specific unit of impedance in m², as _impedance_unit spells them.
_AREA_FACTORS = {"m": 1.0, "cm": 1e-4, "mm": 1e-6}
# The largest power of ten the mixed-unit message writes out in digits (1000000); larger ones read as 1e9.
_PLAIN_EXPONENT_LIMIT = 6


def impedance_unit_scale(unit: str) -> tuple[float, str, str]:
    """Return ``(factor, unit, written)`` for a unit of impedance spelled as :func:`_impedance_unit` spells it.

    Multiplying the values by ``factor`` expresses them in ``unit``: "Ω", or "Ω cm²" (with the area of the
    header) for an area-specific impedance, whose area is kept. ``written`` is the unit of the file in symbols,
    as "kΩ" or "mΩ cm²" ("" without one). An empty ``unit`` gives ``(1.0, "Ω", "")``.
    """
    if not unit:
        return 1.0, "Ω", ""
    match = re.fullmatch(r"(?P<prefix>[A-Za-z]?)ohm(?:·(?P<area>[a-z]+)2)?", unit)
    if match is None or match["prefix"] not in _UNIT_PREFIX_FACTORS:
        raise ValueError(f"{unit!r} is not a unit of impedance as _impedance_unit spells it.")
    area = f" {match['area']}²" if match["area"] else ""
    symbol = _UNIT_PREFIX_SYMBOLS.get(match["prefix"], match["prefix"])
    return _UNIT_PREFIX_FACTORS[match["prefix"]], f"Ω{area}", f"{symbol}Ω{area}"


def _is_recorded_unit(unit) -> bool:
    """Whether ``unit`` is one an :class:`~pyDRTtools.spectrum.EIS_object` records: "Ω" or "Ω" with an area."""
    spelled = _impedance_unit(unit.replace("Ω", "Ohm")) if isinstance(unit, str) else None
    return spelled is not None and impedance_unit_scale(spelled)[::2] == (1.0, unit)


def _is_comment_line(line: str) -> bool:
    return line.lstrip().startswith(_COMMENT_MARKS)


def _as_floats(frame):
    """Return a DataFrame or one of its rows as a float array, or ``None`` when a cell is not a number."""
    try:
        return frame.to_numpy(dtype=float)
    except (TypeError, ValueError):
        return None


def _expected_eis_column_message(
    header_location: str, headers, named_matches, hint: str = "", unnamed_hint: str = ""
) -> str:
    named = [
        f"{quantity} as {_format_column_positions(headers, matches)}" for quantity, matches in named_matches if matches
    ]
    missing = [quantity for quantity, matches in named_matches if not matches]
    recognized = (
        f"it names {', '.join(named)} but no {' or '.join(missing)}"
        if named
        else f"it names none of frequency, real impedance and imaginary impedance{unnamed_hint}"
    )
    expected = [f"{quantity} ({', '.join(map(repr, aliases))})" for quantity, aliases in _EIS_COLUMN_QUANTITIES]
    return (
        f"Could not identify required impedance columns from the {header_location}; {recognized}.{hint} "
        f"Expected columns named {expected[0]}, {expected[1]}, and {expected[2]}. "
        "A name may end in a unit, as 'Frequency (Hz)', 'freq_Hz' or \"Z' / Ohm\"; the frequency must be in Hz and "
        "the two impedance columns in one unit; "
        "'-', 'minus' or 'negative' before the name of the imaginary column says that it stores -Z''. "
        "A file without a header must contain only numbers, with these three in its first columns; "
        "name the columns in a header row to keep other columns."
    )


def _format_column_positions(headers, positions: tuple[int, ...]) -> str:
    return ", ".join(f"{headers[index]!r} (column {index + 1})" for index in positions)


def _unparsable_numeric_data_message(filename: str) -> str:
    return (
        f"Could not parse '{filename}' as numeric data; expected numeric columns freq, Z', Z''. "
        "Supported separators are comma and semicolon; a semicolon file may use decimal commas."
    )


def _invalid_numeric_row(line: str) -> str:
    row = repr(line.strip()).replace("\\\\", "\\")  # a backslash as written, not doubled
    return f"invalid numeric row {row}; expected numeric columns freq, Z', Z''"


def _csv_numbers(frame: pd.DataFrame, used: list[int], filename: str, lines: list[tuple[int, str]]) -> np.ndarray:
    """Return the cells of ``frame`` as floats, or raise naming the line of the first row with a cell that is not
    a number or an empty cell in one of the columns ``used``.

    The index of ``frame`` counts the lines of the file that are not blank, which ``lines`` lists as (number, text).
    """
    data = _as_floats(frame)
    if data is not None and not np.isnan(data[:, used]).any():
        return data
    for index, row in frame.iterrows():
        values = _as_floats(row)
        if (values is None or np.isnan(values[used]).any()) and index < len(lines):
            line_number, line = lines[index]
            raise _CSVRowError(
                f"Could not parse '{filename}' as numeric data at line {line_number}: {_invalid_numeric_row(line)}.",
                line_number,
            )
    raise ValueError(_unparsable_numeric_data_message(filename))


def _is_empty_row(row: pd.Series, index, lines: list[tuple[int, str]]) -> bool:
    """Whether row ``index`` of a CSV reading has only empty cells: its line holds nothing but separators.

    pandas reads both ``,,`` and ``nan,nan`` as NaN cells, so the text of the line decides; a row past ``lines``
    (which cannot occur for a reading of those lines) falls back to its cells.
    """
    if isinstance(index, Integral) and 0 <= index < len(lines):
        return not re.sub(r"[,;\s]", "", lines[index][1])
    return bool(row.isna().all())


def _read_csv_table(raw: pd.DataFrame, filename: str, lines: list[tuple[int, str]]):
    """freq, Z', Z'' of a CSV table read without a header row, and the header cell that marks Z'' as -Z''.

    Rows of empty cells, which Excel writes below edited cells, are skipped like blank lines. A row that writes
    a value, ``nan`` included, is kept, so an explicit NaN is refused with its line as in a TXT file, not dropped.
    A numeric first row starts a headerless table of numbers; any other first row is the header. ``lines`` are the
    lines of the file that are not blank, as (number, text), to name the line of a row that is not numeric.
    """
    raw = raw.drop(index=[index for index in raw.index if _is_empty_row(raw.loc[index], index, lines)])
    if raw.empty:
        return *_validate_positional_data(np.empty((0, 0)), filename), None, "", ""
    if _as_floats(raw.iloc[0]) is None:
        return _read_named_csv_columns(raw, filename, lines)
    data = _csv_numbers(raw, list(range(min(3, raw.shape[1]))), filename, lines)
    return *_validate_positional_data(data, filename), None, "", ""


def _validate_positional_data(data: np.ndarray, filename: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a two-dimensional table of numbers into its first three columns."""
    if data.shape[1] < 3:
        raise ValueError(f"'{filename}' must contain at least three columns (freq, Z', Z''); got {data.shape[1]}.")
    return data[:, 0], data[:, 1], data[:, 2]


def _named_eis_columns(
    headers, header_location: str, unnamed_hint: str = ""
) -> tuple[tuple[int, int, int], str | None, str, str]:
    """Return the columns of freq, Z', Z'' that the CSV or TXT header names, each exactly once, the header
    cell of the imaginary column when it is marked as -Z'' (else ``None``), the unit of impedance of the
    header as :func:`_impedance_unit` spells it ("" without one) and the warning about a unit on one column
    only ("" without one; see :func:`_one_sided_unit_warning`).

    A name may end in a unit (:data:`_COLUMN_UNIT`); the frequency must be in Hz, and the units of the real and
    the imaginary column must agree (:func:`_check_impedance_units`). Only the name of the imaginary column may start with a sign marker: "-", "−", "minus" or "negative". Columns with other names are extra
    columns and are not read. ``unnamed_hint`` ends the message of a header that names none of the three.
    """
    names = [_normalize_column_name(header) for header in headers]
    frequency_units = [_column_unit(name, FREQUENCY_COLUMN_ALIASES) for name in names]
    imaginary = [_imaginary_column_unit(name) for name in names]
    found = (
        [unit in _HERTZ for unit in frequency_units],
        [_column_unit(name, REAL_COLUMN_ALIASES) is not None for name in names],
        [unit is not None for unit, _ in imaginary],
    )
    named_matches = [
        (quantity, tuple(index for index, hit in enumerate(hits) if hit))
        for (quantity, _), hits in zip(_EIS_COLUMN_QUANTITIES, found)
    ]
    conflicts = [
        f"{quantity}: {_format_column_positions(headers, matches)}"
        for quantity, matches in named_matches
        if len(matches) > 1
    ]
    if conflicts:
        raise _AmbiguousCSVColumnsError(
            f"Ambiguous {header_location}; duplicate semantic columns for "
            + "; ".join(conflicts)
            + ". Each EIS quantity must have exactly one named column."
        ) from None
    if any(not matches for _, matches in named_matches):
        hint = ""
        # Only columns that name no impedance, and only the name before a unit: the ohm sign is an omega.
        impedance = set(named_matches[1][1] + named_matches[2][1])
        other = [
            index
            for index, (name, unit) in enumerate(zip(names, frequency_units))
            if index not in impedance and (unit not in (None, *_HERTZ) or _ANGULAR_FREQUENCY.search(_unit_stem(name)))
        ]
        if not named_matches[0][1] and other:
            hint = (
                f" The frequency must be in Hz: {_format_column_positions(headers, other)} gives it in another unit "
                "or as an angular frequency (rad/s), which pyDRTtools does not read."
            )
        raise _HeaderColumnsError(
            _expected_eis_column_message(header_location, headers, named_matches, hint, unnamed_hint)
        )
    columns = tuple(matches[0] for _, matches in named_matches)
    found_units = (_column_unit(names[columns[1]], REAL_COLUMN_ALIASES), imaginary[columns[2]][0])
    unit, unit_warning = _check_impedance_units(headers, columns[1:], found_units, header_location)
    return columns, (str(headers[columns[2]]).strip() if imaginary[columns[2]][1] else None), unit, unit_warning


def _read_named_csv_columns(raw: pd.DataFrame, filename: str, lines: list[tuple[int, str]]):
    headers = list(raw.iloc[0])
    row = "row 1" if not lines or lines[0][0] == 1 else f"line {lines[0][0]}"
    columns, negative_cell, unit, unit_warning = _named_eis_columns(
        headers,
        f"CSV header in '{filename}' at {row}",
        f"; {row} is not a header of column names; start lines that are not data with #",
    )
    data = _csv_numbers(raw.iloc[1:, list(columns)], [0, 1, 2], filename, lines)
    return data[:, 0], data[:, 1], data[:, 2], negative_cell, unit, unit_warning


def text_encoding(filename) -> str:
    """Return the encoding of a text file from its bytes: a BOM, else UTF-8 if it decodes, else cp1252.

    A NUL byte without a UTF-16 BOM, or bytes that cp1252 cannot decode either, raise UnicodeDecodeError.
    """
    data = Path(filename).read_bytes()
    if data.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"  # strips the BOM and takes its byte order
    if b"\x00" in data:
        position = data.index(b"\x00")
        raise UnicodeDecodeError("utf-8", data, position, position + 1, "a NUL byte and no UTF-16 BOM")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        try:
            data.decode("cp1252")
        except UnicodeDecodeError:
            raise exc from None
        return "cp1252"
    return "utf-8"


def _decimal_commas(raw: pd.DataFrame) -> pd.DataFrame:
    """Return ``raw`` with a decimal comma read as a point in every cell that then parses as a number."""

    def convert(cell):
        if isinstance(cell, str) and cell.count(",") == 1:
            candidate = cell.replace(",", ".")
            with suppress(ValueError):
                float(candidate)
                return candidate
        return cell

    return raw.map(convert)


def _with_first_row_delimiter(kept: list[tuple[int, str]]) -> str:
    """The text of the ``kept`` lines; when every row after the first ends in one delimiter and the first does not,
    with that delimiter added to the first row too.

    pandas takes the width of a table from its first row, so it refuses rows that are one cell wider, as a
    spreadsheet writes them when it ends every data row in a delimiter but not the header.
    """
    rows = [index for index, (_, line) in enumerate(kept) if line.strip()]
    if len(rows) > 1:
        first, *others = (kept[index][1].rstrip("\r\n") for index in rows)
        ends = {line[-1:] for line in others}
        if len(ends) == 1 and (end := ends.pop()) in (",", ";", "\t") and not first.endswith(end):
            kept = list(kept)
            kept[rows[0]] = (kept[rows[0]][0], first + end + "\n")
    return "".join(line for _, line in kept)


def _read_sniffed(text: str) -> pd.DataFrame | None:
    """Read ``text`` at the delimiter that pandas sniffs from its first line; ``None`` when that delimiter is a
    character of a number or a word (a digit, a letter, a sign or a decimal point), which no table is split at."""
    with suppress(csv.Error):  # then pandas raises it too
        delimiter = csv.Sniffer().sniff(io.StringIO(text).readline()).delimiter
        if delimiter.isalnum() or delimiter in "+-.":
            return None
    return pd.read_csv(io.StringIO(text), header=None, sep=None, engine="python")


def _read_csv_eis_columns(filename):
    """Read a CSV file at commas, else with a sniffed delimiter, else at semicolons with decimal commas.

    Lines that start with #, % or // (after blanks) are comment lines and are skipped, above the header and
    between rows. Returns freq, Z', Z'', the header cell that marks the imaginary column as -Z'' (``None``
    without one), the unit of impedance of the header ("" without one; see :func:`impedance_unit_scale`) and the
    warning about a unit on one column only ("" without one). When no delimiter gives a valid table, the most specific error is raised: that of a reading that split the
    first row into at least three cells before any other, then a diagnosis of the header, then the error of a
    row further down the file; among equals, that of the reading tried first.
    """
    path = normalize_filesystem_path(filename)
    display_name = str(path)
    encoding = text_encoding(path)
    with path.open(encoding=encoding) as stream:
        kept = [(number, line) for number, line in enumerate(stream, start=1) if not _is_comment_line(line)]
    text = _with_first_row_delimiter(kept)
    # pandas skips blank lines, so row k of a reading is the k-th line that is neither blank nor a comment.
    lines = [(number, line) for number, line in kept if line.strip()]
    error = rank = None
    try:
        raw = pd.read_csv(io.StringIO(text), header=None)
    except pd.errors.EmptyDataError as exc:
        # An empty file stays empty under every delimiter, so no retry applies.
        raise ValueError(_unparsable_numeric_data_message(display_name)) from exc
    except pd.errors.ParserError as exc:
        # Tokenizing at commas fails whenever a semicolon file has commas in its other fields,
        # which says nothing about the file being unreadable.
        raw = None
        error, rank = ValueError(_unparsable_numeric_data_message(display_name)), (False, False, 0)
        error.__cause__ = exc
    readings = (
        lambda: raw,
        lambda: _read_sniffed(text),
        # A semicolon file with decimal commas, as Excel writes CSV in many European locales.
        lambda: _decimal_commas(pd.read_csv(io.StringIO(text), header=None, sep=";", dtype=str)),
    )
    for read in readings:
        try:
            table = read()
        except (pd.errors.EmptyDataError, pd.errors.ParserError, csv.Error):
            # csv.Error: the sniffer finds no delimiter, as in a file that starts with a blank line.
            continue
        if table is None:  # the comma reading failed to tokenize, or the sniffed delimiter is part of a number
            continue
        try:
            return _read_csv_table(table, display_name, lines)
        except (_AmbiguousCSVColumnsError, _ImpedanceUnitError):
            # A recognized but ambiguous header, or one whose impedance units disagree, must never be
            # reinterpreted with another delimiter in an attempt to make the file acceptable.
            raise
        except ValueError as exc:
            # A delimiter that splits the first row into the three columns read the file as it is written,
            # what its header says about the columns is more to the point than any other failure, and a
            # reading that fails at a later row has read more of the file.
            first_row = table.dropna(how="all").head(1)
            this_rank = (
                int(first_row.count(axis=1).sum()) >= 3,
                isinstance(exc, _HeaderColumnsError),
                getattr(exc, "line_number", 0),
            )
            if rank is None or this_rank > rank:
                error, rank = exc, this_rank
    raise error


def _is_textual_txt_header(fields: list[str]) -> bool:
    """Recognize text without numeric or damaged numeric fields as a header."""
    for field in fields:
        try:
            float(field)
        except ValueError:
            # Damaged numbers remain data even with signs, quotes, or brackets.
            prefix = next((character for character in field if character.isalnum() or character == "."), "")
            if prefix.isdigit() or prefix == ".":
                return False
        else:
            # This also keeps NaN/Inf in the data for ordinary input validation.
            return False
    return any(character.isalpha() for field in fields for character in field)


def _txt_header_fields(line: str) -> list[str]:
    """Split a TXT header by tab when it has one, else by runs of spaces; a leading tab gives an empty field."""
    text = line.partition("#")[0].rstrip()
    return [field.strip() for field in text.split("\t")] if "\t" in text else re.split(" +", text.strip())


def _txt_header_columns(fields: list[str], text: str, line_number: int, data: np.ndarray, filename: str):
    """Return the columns of freq, Z', Z'' that a textual TXT header names, read by name like a CSV header, the
    name that marks the imaginary column as -Z'', the unit of impedance and the warning about a unit on one column
    only (see :func:`_named_eis_columns`)."""
    location = f"header {text!r} at line {line_number} of '{filename}'"
    if len(fields) != data.shape[1]:
        raise EISInputError(
            f"The {location} has {len(fields)} names for {data.shape[1]} data columns. Write one name per column, "
            "in the order of the columns; extra columns may have any name. Or delete the header."
        )
    # An empty first name (pandas' index) or any other name that is no alias marks an extra column.
    return _named_eis_columns(fields, location)


def _read_txt_eis_columns(path: Path, *, unnamed_columns: int | None = None):
    """Read TXT data by position, or in the order of an optional, fully textual first line naming the columns.

    Lines that start with % or // (after blanks) are comment lines, and so is the text after a #.
    ``unnamed_columns`` set, a file without a header must have exactly that many columns (a plain .z file).

    Returns freq, Z', Z'', the header name that marks the imaginary column as -Z'' (``None`` without one), the
    unit of impedance of the header ("" without one) and the warning about a unit on one column only ("" without
    one).
    """
    filename = str(path)
    with path.open(encoding=text_encoding(path)) as stream:
        records = [
            (line_number, line)
            for line_number, line in enumerate(stream, start=1)
            if line.partition("#")[0].strip() and not _is_comment_line(line)
        ]

    header = None
    if records and _is_textual_txt_header(fields := _txt_header_fields(records[0][1])):
        header = (fields, records[0][1].partition("#")[0].rstrip(), records[0][0])
        records = records[1:]
    if not records:
        return *_validate_positional_data(np.empty((0, 0)), filename), None, "", ""

    try:
        data = np.loadtxt([line for _, line in records], ndmin=2)
    except ValueError as exc:
        # Diagnose only on failure: retain NumPy's numeric grammar and fast
        # whole-file parsing, but report physical lines, including comments.
        expected_columns = None
        for line_number, line in records:
            column_count = len(line.partition("#")[0].split())
            if column_count < 3:
                detail = f"expected at least three columns (freq, Z', Z''); got {column_count}"
            elif expected_columns is not None and column_count != expected_columns:
                detail = f"expected {expected_columns} columns; got {column_count}"
            else:
                try:
                    np.loadtxt([line], ndmin=2)
                except ValueError:
                    detail = _invalid_numeric_row(line)
                else:
                    expected_columns = column_count
                    continue
            raise ValueError(f"Could not parse '{filename}' as numeric data at line {line_number}: {detail}.") from None
        raise ValueError(f"Could not parse '{filename}' as numeric data: {exc}") from None

    try:
        _validate_positional_data(data, filename)
    except ValueError as exc:
        raise ValueError(f"{exc} First data is at line {records[0][0]}.") from None
    if header is None and unnamed_columns is not None and data.shape[1] != unnamed_columns:
        raise ValueError(_unnamed_z_columns_message(filename, data.shape[1], records[0][0]))
    columns, negative_cell, unit, unit_warning = (
        ((0, 1, 2), None, "", "") if header is None else _txt_header_columns(*header, data, filename)
    )
    return *(data[:, column] for column in columns), negative_cell, unit, unit_warning


# Scribner's ZPlot writes a .z file either as a block of settings that ends at the line "End Comments", the column
# header its last line ("ZPLOT2 ASCII", tab-separated), or, in ZPlotW, as quoted title lines with the quoted column
# header just above rows separated by ", ". Its columns are _ZPLOT_COLUMNS: Z'(a) and Z''(b), the signed Z'' in Ohm,
# come fifth and sixth, after the amplitude, the bias and the time, which a reading by position would take instead.
_ZPLOT_COLUMNS = ("Freq(Hz)", "Ampl", "Bias", "Time(Sec)", "Z'(a)", "Z''(b)", "GD", "Err", "Range")
_ZPLOT_POSITIONS = (0, 4, 5)
_ZPLOT_OTHER_NAMES = frozenset(name.lower() for name in _ZPLOT_COLUMNS[1:])
# The header reader would take "(a)" and "(b)" for units, so the ZPlot names of Z' and Z'' are given in its names.
_ZPLOT_IMPEDANCE_NAMES = {"z'(a)": "Z'", "z''(b)": "Z''"}


def _zplot_text(line: str) -> str:
    return line.strip().strip('"').strip()


def _zplot_fields(line: str) -> list[str]:
    """Split a line of a ZPlot file at tabs, else at commas, else at blanks, without the quotes around it."""
    text = _zplot_text(line)
    return [field.strip() for field in text.split("\t" if "\t" in text else "," if "," in text else None)]


def _is_zplot_header(fields: list[str]) -> bool:
    """Whether a split line is a ZPlot column header: it names Freq(Hz) and another of the ZPlot columns."""
    names = {field.lower() for field in fields}
    return "freq(hz)" in names and not names.isdisjoint(_ZPLOT_OTHER_NAMES)


def _unnamed_z_columns_message(filename: str, count: int, line_number: int) -> str:
    return (
        f"'{filename}' has {count} unlabelled columns (first data at line {line_number}) and no ZPlot comment block "
        "or column header, so pyDRTtools cannot tell which columns hold the impedance. A .z file without a header is "
        "read by position only when it has exactly three columns: freq, Z', Z''. A ZPlot file has nine (Freq(Hz), "
        "Ampl, Bias, Time(Sec), Z'(a), Z''(b), GD, Err, Range), and its first three are the frequency, the amplitude "
        "and the bias. Keep the comment block that ends at 'End Comments' or the column header line of the file as "
        "ZPlot wrote it, or name the columns in a header line."
    )


def _zplot_header_columns(fields: list[str], line: str, line_number: int, filename: str):
    """The columns of freq, Z', Z'' that a ZPlot column header names, as :func:`_named_eis_columns` returns them."""
    location = f"ZPlot column header {_zplot_text(line)!r} at line {line_number} of '{filename}'"
    try:
        return _named_eis_columns([_ZPLOT_IMPEDANCE_NAMES.get(field.lower(), field) for field in fields], location)
    except (_AmbiguousCSVColumnsError, _ImpedanceUnitError):
        raise
    except _HeaderColumnsError:
        raise _HeaderColumnsError(
            f"Could not find the impedance columns in the {location}: ZPlot names them Z'(a) and Z''(b), and the "
            "names of a CSV or TXT header (Z', Zreal, Z'', Zimag, ...) are read too. The columns of a ZPlot file with "
            "a column header are read by name only, never by position, so that the amplitude or the bias cannot be "
            "read as the impedance. Name the real part Z'(a) and the imaginary part Z''(b)."
        ) from None


def _read_z_eis_columns(path: Path):
    """Read a .z file: a ZPlot file by the names of its column header, or without one at the positions of the
    ZPlot layout; any other .z file as a TXT file whose columns, without a header, are exactly freq, Z', Z''.

    A file is ZPlot output when it has a line "End Comments", a column header that names Freq(Hz) and another
    ZPlot column, or a first line that starts with "ZPlot". Its rows follow "End Comments", or the column
    header in a file without that line; they are split at tabs, else at commas, else at blanks, and blank and
    comment lines among them are skipped. Returns what :func:`_read_txt_eis_columns` returns.
    """
    filename = str(path)
    with path.open(encoding=text_encoding(path)) as stream:
        lines = stream.read().splitlines()
    fields = [_zplot_fields(line) if line.strip() else [""] for line in lines]
    end = next((index for index, line in enumerate(lines) if _zplot_text(line).lower() == "end comments"), None)
    headers = [index for index in range(len(lines) if end is None else end) if _is_zplot_header(fields[index])]
    if end is not None:
        below = next((index for index in range(end + 1, len(lines)) if lines[index].strip()), None)
        headers += [below] if below is not None and _is_zplot_header(fields[below]) else []
    header = None if not headers else headers[0] if end is None else headers[-1]
    if end is None and header is None:
        first = next((line for line in lines if line.strip()), "")
        if not _zplot_text(first).lower().startswith("zplot"):
            return _read_txt_eis_columns(path, unnamed_columns=3)
        raise ValueError(
            f"'{filename}' starts as a ZPlot file ({_zplot_text(first)!r}) but has neither the line 'End Comments' "
            "that ends its comment block nor a column header that names Freq(Hz), so pyDRTtools cannot tell "
            "where its data start. Keep the file as ZPlot wrote it."
        )
    start = end if header is None or (end is not None and header < end) else header
    names = list(_ZPLOT_COLUMNS) if header is None else fields[header]
    columns, negative_cell, unit, unit_warning = (
        (_ZPLOT_POSITIONS, None, "", "")
        if header is None
        else _zplot_header_columns(fields[header], lines[header], header + 1, filename)
    )
    rows = []
    for line_number, line in enumerate(lines[start + 1 :], start=start + 2):
        if not line.strip() or _is_comment_line(line):
            continue
        values = _zplot_fields(line)
        if len(values) != len(names):
            layout = (
                f"one for each name of the column header at line {header + 1}"
                if header is not None
                else f"one for each column of the ZPlot layout ({' '.join(_ZPLOT_COLUMNS)}), which a file without a "
                "column header is read with: add its column header above 'End Comments' to read other columns by name"
            )
            raise ValueError(
                f"Could not parse '{filename}' as ZPlot data at line {line_number}: expected {len(names)} values, "
                f"{layout}; got {len(values)}."
            )
        try:
            rows.append([float(value) for value in values])
        except ValueError:
            row = repr(line.strip()).replace("\\\\", "\\")
            raise ValueError(
                f"Could not parse '{filename}' as ZPlot data at line {line_number}: invalid numeric row {row}."
            ) from None
    if not rows:
        after = "its column header" if start == header else "its line 'End Comments'"
        raise ValueError(
            f"'{filename}' has no data rows after {after} (line {start + 1}): expected one row of {len(names)} "
            "numbers per frequency."
        )
    data = np.array(rows)
    return *(data[:, column] for column in columns), negative_cell, unit, unit_warning


def sort_non_monotonic_rows(freq, Z_prime, Z_double_prime) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the columns of a file by descending frequency when its rows are in no monotonic order.

    The sort is in memory: the file is never rewritten. Monotonic columns, ascending or descending, are
    returned as read, and so are columns that validation rejects (non-finite or duplicated frequencies).
    """
    freq = np.asarray(freq)
    steps = np.diff(freq)
    if not np.all(np.isfinite(freq)) or np.all(steps > 0.0) or np.all(steps < 0.0):
        return freq, Z_prime, Z_double_prime
    if np.unique(freq).size != freq.size:
        return freq, Z_prime, Z_double_prime
    order = np.argsort(-freq, kind="stable")
    return freq[order], np.asarray(Z_prime)[order], np.asarray(Z_double_prime)[order]


# What a table that pyDRTtools exports is, by the first cells of its first two rows: the metadata keys that start
# it (lambda_rows, drt_table, eis_table; the batch tables start with lambda_rows too). A table with the header of
# _EXPORTED_FIT_COLUMNS is an EIS fit export whatever rows come before it, none included.
_EXPORT_FIRST_COLUMN = {
    ("lambda_selection_requested_method", "lambda_selection_effective_method"): "a DRT export",
    ("L", "R"): "a DRT export",
    ("bht_status", "bht_message"): "a DRT export",
    ("rbf_shape_control", "rbf_shape_value"): "the export of a failed BHT run",
}
# The first row of a peak companion, which starts with the table of the fitted peaks.
_PEAK_COMPANION_START = PEAK_TABLE_COLUMNS[:2]
# The fitted spectrum of an EIS fit export: the first three names of its header (FIT_HEADER, and that of BHT).
_EXPORTED_FIT_COLUMNS = ("freq", "mu_Z_re", "mu_Z_im")
# The fit export of MATLAB DRTtools: the first three names of the header below its # comment lines, in lower
# case. It writes _ohm in them whatever the unit; its "# impedance_unit: <unit>" comment holds the unit.
_MATLAB_FIT_COLUMNS = ("observation_frequency_hz", "mu_z_re_ohm", "mu_z_im_ohm")
_MATLAB_UNIT_COMMENT = re.compile(r"\s*#\s*impedance_unit\s*:(?P<unit>.*)")
# The tables that pyDRTtools.batch writes into the folder of an item (the DRT, the EIS fit and the peak companion),
# beside the metadata.json that records their unit; no other table takes its unit from a folder's metadata.json.
BATCH_ITEM_TABLES = ("drt.csv", "eis_fit.csv", "drt_peaks.csv")


def _recorded_unit(path: Path) -> tuple[str, str] | None:
    """Return the ``impedance_unit`` that the metadata of an exported table records, and the name of that file:
    ``<table>.metadata.json``, else, for a table of :data:`BATCH_ITEM_TABLES`, the ``metadata.json`` of its batch
    item folder; ``None`` when neither does."""
    candidates = [Path(f"{path}.metadata.json")]
    if path.name in BATCH_ITEM_TABLES:
        candidates.append(path.with_name("metadata.json"))
    for metadata in candidates:
        with suppress(OSError, ValueError, AttributeError):
            unit = json.loads(metadata.read_text(encoding="utf-8")).get("impedance_unit")
            if isinstance(unit, str) and _impedance_unit(unit.replace("Ω", "Ohm")):
                return unit, metadata.name
    return None


def _ascii_unit(unit: str) -> str:
    """Return a unit of impedance in ASCII, as "Ohm cm^2": a header that DRTtools reads too."""
    return unit.replace("Ω", "Ohm").replace("²", "^2")


def _matlab_fit_refusal(path: Path, comments: list[str]) -> str:
    """Return why the fit export of MATLAB DRTtools at ``path`` is refused, with the unit of its
    ``# impedance_unit:`` comment among ``comments`` when it names one."""
    units = [match["unit"].strip() for line in comments if (match := _MATLAB_UNIT_COMMENT.match(line))]
    unit = units[0] if units and _impedance_unit(units[0]) else None
    label = _ascii_unit(unit) if unit else "<unit>"
    where = (
        f"in {unit}, as its # impedance_unit: comment records"
        if unit
        else "in the unit that its # impedance_unit: comment records"
    )
    return (
        f"'{path}' is an EIS fit export of MATLAB DRTtools, not a measured impedance spectrum, and pyDRTtools "
        "does not import fit exports: a fitted spectrum is the model of a run, and its DRT would be the DRT of that "
        "model. Import the measured spectrum that the run was made from. To analyse the fitted spectrum anyway: its "
        f"columns observation_frequency_hz (Hz), mu_Z_re_ohm and mu_Z_im_ohm are {where}; delete the rows above its "
        f"header and rename observation_frequency_hz to 'freq (Hz)', mu_Z_re_ohm to 'Zreal ({label})' and mu_Z_im_ohm "
        f"to 'Zimag ({label})', or to '-Zimag ({label})' if it holds -Z''. Its other columns are then ignored. "
        "DRTtools writes _ohm in these names even for area-specific data (Ohm cm^2), so take the unit from its "
        "# impedance_unit: comment, not from the names."
    )


def export_refusal(path) -> str | None:
    """Return why ``path`` cannot be imported if it is a table that pyDRTtools exported, else ``None``.

    pyDRTtools does not import its own exports: a DRT export holds no spectrum, and the spectrum of an EIS fit
    export is the model of a run, not a measurement. The message names the file type, says to import the measured
    spectrum and, for an EIS fit export, how to make a spectrum of its fitted columns, in the unit that the metadata
    of the export records (``<table>.metadata.json``, or for a table of :data:`BATCH_ITEM_TABLES` the
    ``metadata.json`` of its batch item). The fit export of MATLAB DRTtools is refused the same way, with
    its unit taken from its ``# impedance_unit:`` comment. The loaders ask only about a file that their readers
    refused, so a readable file is always read.
    """
    path = normalize_filesystem_path(path)
    try:
        with path.open(encoding=text_encoding(path), newline="") as stream:
            text = [line for line in stream if line.strip()]
    except (OSError, UnicodeDecodeError):
        return None
    lines = [line for line in text if not _is_comment_line(line)]
    if not lines:
        return None
    # Its header is the first line that is no comment; CSV, tab- or space-separated TXT.
    if tuple(name.strip("\"'").lower() for name in re.split(r"[\s,;]+", lines[0].strip())[:3]) == _MATLAB_FIT_COLUMNS:
        return _matlab_fit_refusal(path, [line for line in text if _is_comment_line(line)])
    delimiter = "\t" if "\t" in lines[0] else ","  # those of the TXT and the CSV exports
    try:
        rows = [[cell.strip() for cell in row] for row in csv.reader(lines, delimiter=delimiter)]
    except csv.Error:  # such as an unclosed quote whose field exceeds the limit of the csv module: not an export
        return None
    if len(rows) < 2 or not all(rows[:2]):
        return None
    if tuple(rows[0][:2]) == _PEAK_COMPANION_START:
        kind = "the peak companion of a DRT export"
    else:
        kind = _EXPORT_FIRST_COLUMN.get((rows[0][0], rows[1][0]))
    fitted = any(tuple(row[:3]) == _EXPORTED_FIT_COLUMNS for row in rows)  # also once its metadata rows are deleted
    if kind is None and not fitted:
        return None
    refusal = (
        f"'{path}' is {'an EIS fit export' if fitted else kind} of pyDRTtools, not a measured impedance spectrum, "
        "and pyDRTtools does not import its own exports"
    )
    if not fitted:
        return f"{refusal}. Import the spectrum that the run was made from."
    recorded = _recorded_unit(path)
    label = _ascii_unit(recorded[0] if recorded else "Ω")
    where = (
        f"in {recorded[0]}, as {recorded[1]} records"
        if recorded
        else "in the unit of the run (Ohm, unless the measured spectrum was area-specific: see impedance_unit in "
        "the metadata of the export: <table>.metadata.json, or for the tables of a batch item "
        f"({', '.join(BATCH_ITEM_TABLES)}) the metadata.json of its folder)"
    )
    return (
        f"{refusal}: a fitted spectrum is the model of a run, and its DRT would be the DRT of that model. Import the "
        "measured spectrum that the run was made from. To analyse the fitted spectrum anyway: its columns freq (Hz), "
        f"mu_Z_re and mu_Z_im (the signed Z'') are {where}; delete the rows above its header and rename mu_Z_re to "
        f"'Zreal ({label})' and mu_Z_im to 'Zimag ({label})'. Its other columns are then ignored."
    )


# --- writers ---------------------------------------------------------------


def json_safe(value):
    """Return ``value`` as JSON-native data; non-finite floats become ``None`` and a caller's RNG ``"provided"``."""

    def convert(item):
        # A Generator, a RandomState or any other RNG that PeakOptions accepts: something with uniform().
        if not isinstance(item, type) and callable(getattr(item, "uniform", None)):
            return "provided"
        if isinstance(item, PurePath):
            return item.as_posix()
        if is_dataclass(item) and not isinstance(item, type):
            return {field.name: convert(getattr(item, field.name)) for field in fields(item)}
        if isinstance(item, (np.ndarray, np.generic)):
            return convert(item.tolist())
        if isinstance(item, float) and not math.isfinite(item):
            return None
        if isinstance(item, Mapping):
            return {str(key): convert(entry) for key, entry in item.items()}
        if isinstance(item, (list, tuple)):
            return [convert(entry) for entry in item]
        if isinstance(item, Set):
            return sorted((convert(entry) for entry in item), key=repr)
        return item

    return convert(value)


def csv_metadata_cell(value):
    """Flatten one metadata value into a single CSV cell."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return ";".join(f"{key}={csv_metadata_cell(item)}" for key, item in value.items())
    if isinstance(value, (list, tuple, Set)):
        return ";".join(str(item) for item in value)
    array = np.asarray(value)
    if array.ndim == 0:
        scalar = array.reshape(-1)[0]
        # Object-dtype scalars (e.g. very large seeds) are already Python ints.
        if isinstance(scalar, int) and not isinstance(scalar, bool):
            return int(scalar)
        return scalar.item()
    return ";".join(str(item) for item in array.ravel())


# Cells starting with these characters are evaluated as formulas by spreadsheet programs.
_SPREADSHEET_RISKY_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


def spreadsheet_safe_cell(value):
    """Prefix text that a spreadsheet would interpret as a formula with a quote."""
    if isinstance(value, str) and value.startswith(_SPREADSHEET_RISKY_PREFIXES):
        return "'" + value
    return value


def spreadsheet_safe_row(row):
    """Apply :func:`spreadsheet_safe_cell` to every cell of ``row``."""
    return [spreadsheet_safe_cell(value) for value in row]


def os_error_text(exc, path=True):
    """Return the reason of an ``OSError`` as a sentence, with its file when ``path`` is true.

    ``str(exc)`` shows the paths through ``repr``, which doubles the backslashes of a Windows path.
    """
    text = str(exc) or type(exc).__name__
    name = exc.filename if exc.filename2 is None else exc.filename2
    if exc.strerror:
        text = exc.strerror if name is None or not path else f"{exc.strerror}: '{name}'"
    text = text.rstrip(".") + "."
    if sys.platform == "win32" and isinstance(exc, PermissionError) and name is not None and os.path.isfile(name):
        # Windows refuses to open or replace a file that another program holds open, or one with the read-only
        # attribute. A file that does not exist yet is refused for another reason, such as a folder without write
        # permission.
        if not os.access(name, os.W_OK):
            text += " The file is read-only: clear its read-only attribute or export under another name."
        else:
            text += " Close the file if another program, such as Excel, has it open."
    return text


def _extended_length_path(path):
    """The ``\\\\?\\`` form of an absolute Windows path, which the 260-character limit does not apply to."""
    return "\\\\?\\UNC\\" + path[2:] if path.startswith("\\\\") else "\\\\?\\" + path


def _names_beside(path, *suffixes):
    """``path`` made absolute, and one new hidden name beside it per suffix in ``suffixes``.

    Every name is in the ``\\\\?\\`` form on Windows when one of them reaches MAX_PATH.
    """
    directory, name = os.path.split(os.path.abspath(path))
    target = os.path.join(directory, name)
    # Do not repeat the target basename: a valid name near the filesystem's
    # component-length limit must still fit when written through a temporary.
    names = [os.path.join(directory, f".{uuid.uuid4().hex}{suffix}") for suffix in suffixes]
    if sys.platform == "win32" and max(map(len, (target, *names))) >= 260 and not target.startswith("\\\\?\\"):
        # Without long-path support Windows refuses paths of MAX_PATH (260)
        # characters or more; the \\?\ form has no such limit.
        target, *names = (_extended_length_path(p) for p in (target, *names))
    return target, *names


# Suffix of the copy that write_together keeps of a file it replaces until the whole unit is in place.
BACKUP_SUFFIX = ".bak"


def _remove_quietly(path):
    """Remove ``path`` if it exists, also when it is read-only (a backup keeps the mode of its target); never raise."""
    with suppress(OSError):
        os.chmod(path, os.stat(path).st_mode | stat.S_IWRITE)
        os.unlink(path)


def write_together(files):
    """Write several files as one unit: either every target is replaced, or none is.

    ``files`` holds ``(path, write, error)`` triples. ``write(temporary)`` writes the new content of ``path`` to the
    temporary name it is given, beside ``path`` and with its extension, so that format-sniffing writers (Qt image
    export) behave as for the final name; ``write=None`` removes ``path`` instead. Once
    every temporary file is written, the targets are replaced in order with :func:`os.replace` (which on Windows
    fails on a file another program holds open), each after a backup copy of the file it replaces. If a write or a
    replacement fails, the targets already replaced get their backups back, a target that did not exist is removed
    again, every temporary and backup file is removed (also a read-only one), and ``error(exc)`` of the file that
    failed, an :class:`ExportError`, is raised from the ``OSError`` ``exc``. A backup that cannot be put back stays
    beside its target rather than be lost, and the message names it: "The previous <path> is kept as <backup>;
    rename it back."
    """
    entries = [
        (*_names_beside(os.fspath(path), os.path.splitext(path)[1], BACKUP_SUFFIX), write, error)
        for path, write, error in files
    ]
    # The name of each backup as the message shows it: in the folder of its path as given, after that path.
    shown = {
        entry[2]: (os.fspath(path), os.path.join(os.path.dirname(os.fspath(path)), os.path.basename(entry[2])))
        for entry, (path, _, _) in zip(entries, files, strict=True)
    }
    replaced, backups, kept = [], [], set()  # replaced: (target, its backup or None), in order
    error = None
    try:
        for _, temporary, _, write, error in entries:
            if write is not None:
                write(temporary)
        for target, temporary, backup, write, error in entries:
            if os.path.isfile(target):
                backups.append(backup)  # before the copy, which can leave a partial file
                shutil.copy2(target, backup)
            else:
                backup = None
            if write is not None:
                os.replace(temporary, target)
            elif backup is not None:
                os.unlink(target)
            replaced.append((target, backup))
    except BaseException as exc:
        for target, backup in reversed(replaced):
            try:
                if backup is None:
                    os.unlink(target)
                else:
                    os.replace(backup, target)
            except FileNotFoundError:
                pass
            except OSError:
                kept.add(backup)
        for leftover in [entry[1] for entry in entries] + backups:
            if leftover not in kept:
                _remove_quietly(leftover)
        if isinstance(exc, OSError) and error is not None:
            failure = error(exc)
            notes = [
                "The previous {} is kept as {}; rename it back.".format(*shown[backup])
                for backup in backups
                if backup in kept
            ]
            if notes:
                failure = type(failure)(" ".join([str(failure), *notes]))
            raise failure from exc
        raise
    for backup in backups:
        _remove_quietly(backup)


def json_writer(payload):
    """Return a ``write(file)`` for :func:`write_together` that writes ``payload`` as indented strict JSON.

    The text is made at once, so a payload that is not JSON fails before any file is written.
    """
    text = json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"

    def write(file):
        with open(file, "w", encoding="utf-8") as handle:
            handle.write(text)

    return write


def json_error(path):
    """Return the ``error(exc)`` of :func:`write_together` for the JSON file ``path``, as :func:`write_json` raises it."""
    return lambda exc: ExportError(f"Could not write JSON output {path}: {os_error_text(exc, path=False)}")


def write_json(path, payload):
    """Atomically write ``payload`` as indented strict JSON: :func:`write_together` with one file."""
    write_together([(path, json_writer(payload), json_error(path))])


BAYESIAN_SUMMARY_KEYS = (
    "sampler",
    "proposal_acceptance_rate",
    "n_chains",
    "draws_per_chain",
    "seed",
    "rhat_max",
    "ess_bulk_min",
    "ess_tail_min",
    "sigma_n",
    "sigma_n_estimated",
)


def bayesian_summary(diagnostics, warning_texts):
    """Return the exported Bayesian diagnostics: :data:`BAYESIAN_SUMMARY_KEYS` plus ``warnings``."""
    return {**{key: diagnostics.get(key) for key in BAYESIAN_SUMMARY_KEYS}, "warnings": list(warning_texts or ())}


# The fitted series terms of a BHT run, exported in its diagnostics: its R_inf and L_0 are not those of a ridge fit.
BHT_SERIES_KEYS = ("resistance", "resistance_var", "inductance", "inductance_var")
# How a fit treats the series inductance, by induct_used: 2 fits without L and without the inductive points.
INDUCTANCE_MODES = {0: "excluded", 1: "fitted", 2: "discarded"}
# The series_terms that export_metadata adds to the diagnostics of every result.
SERIES_DIAGNOSTIC_KEYS = ("inductance_mode", "discarded_inductive_points", "relative_residual")


def series_terms(result) -> dict:
    """Return the series terms of the fit of ``result``, as the summaries and the sidecar give them.

    ``inductance_mode`` (:data:`INDUCTANCE_MODES` of ``induct_used``: ``"fitted"``, ``"excluded"`` or
    ``"discarded"``; ``"fitted"`` for every BHT run, which fits L_0 whatever ``induct_used`` is), the
    ``discarded_inductive_points`` of ``induct_used=2``, the fitted ``inductance`` and ``resistance`` (those of the
    BHT fit for a BHT result; NaN where the fitted part does not determine them), the ``lambda`` used and the
    ``relative_residual`` (:attr:`~pyDRTtools.results.SimpleResult.relative_residual`) of a ridge fit, ``None``
    for BHT.
    """
    if result.method == METHOD_BHT_CONSISTENCY:
        mode, discarded = "fitted", result.optimizer_diagnostics["discarded_inductive_points"]
        fit, lambda_value, residual = result, None, None
    else:
        fit = result.ridge
        mode, discarded = INDUCTANCE_MODES[fit.options.induct_used], fit.discarded_inductive_points
        lambda_value, residual = fit.lambda_value, fit.relative_residual
    return {
        "inductance_mode": mode,
        "discarded_inductive_points": int(discarded),
        "inductance": float(fit.inductance),
        "resistance": float(fit.resistance),
        "lambda": lambda_value,
        "relative_residual": residual,
    }


def ridge_diagnostics(simple, warning_texts):
    """Return the exported diagnostics of the ridge result ``simple``, as ``export_metadata`` writes them.

    ``lambda_selection`` (:meth:`~pyDRTtools.lambda_selection.LambdaSelection.summary`, with the
    ``requested_lambda``, ``fallback`` and ``fallback_trigger``), ``noise_diagnostics``, ``window_fractions``, ``warnings`` (``warning_texts``, those of
    the whole run), and the grid state: ``edge_peak``, ``edge_level``, ``suggested_tau_extension``, ``notes``,
    ``lambda_sensitivity`` and ``grid_sensitivity`` (every field of
    :class:`~pyDRTtools.results.GridSensitivity`), as on :class:`~pyDRTtools.results.SimpleResult`. Not yet
    JSON-native: pass the mapping through :func:`json_safe`.
    """
    return {
        "lambda_selection": simple.lambda_selection.summary(),
        "noise_diagnostics": simple.noise_diagnostics,
        "window_fractions": simple.window_fractions(),
        "warnings": list(warning_texts),
        "edge_peak": bool(simple.edge_peak),
        "edge_level": simple.edge_level,
        "suggested_tau_extension": simple.suggested_tau_extension,
        "notes": list(simple.notes),
        "lambda_sensitivity": simple.lambda_sensitivity,
        "grid_sensitivity": simple.grid_sensitivity,
    }


def export_metadata(result, extra_options=None, *, impedance_unit=None):
    """Return the flat metadata written beside exported results.

    Parameters
    ----------
    result : run result or None
        A result of :mod:`pyDRTtools.results`, or ``None`` for a failed run
        or a figure of data only (``method`` is then ``"none"``).
    extra_options : mapping, optional
        Options outside the result, such as the input ``imaginary`` convention.
    impedance_unit : str, optional
        The :attr:`~pyDRTtools.spectrum.EIS_object.impedance_unit` of the
        spectrum, such as ``"Ω cm²"``, recorded when ``result`` is ``None``.
        A result records the unit it was fitted in, which takes precedence.

    Returns
    -------
    dict
        JSON-native ``package_version``, ``method``, ``run_options``,
        ``lambda``, the fitted series ``resistance`` and ``inductance``
        (``None`` for BHT and for a value the fitted part does not
        determine), the ``impedance_unit`` of every impedance value ("Ω"
        unless the file gave an area-specific unit such as "Ω cm²"; that of
        the result, else ``impedance_unit``, else "Ω"),
        ``timestamp`` and the method's ``diagnostics``. Every result's
        diagnostics hold :data:`SERIES_DIAGNOSTIC_KEYS` of
        :func:`series_terms`: the ``inductance_mode``, the
        ``discarded_inductive_points`` and the ``relative_residual`` of a
        ridge fit (``None`` for BHT). Those of a
        ridge-based run (Simple, and the ridge run under a Bayesian or a peak
        run) are :func:`ridge_diagnostics`: the lambda selection, with the
        ``requested_lambda``, the ``window_fractions``
        (:meth:`~pyDRTtools.results.SimpleResult.window_fractions`), the
        ``warnings`` and ``notes``, and the grid state ``edge_peak``,
        ``edge_level``, ``suggested_tau_extension``, ``lambda_sensitivity``
        and ``grid_sensitivity``, tuples as lists and NaN as ``None``; a peak
        analysis adds ``peaks``, one mapping per row of
        :meth:`~pyDRTtools.results.PeakAnalysisResult.peak_table`, each with
        the ``seed_origin`` of its peak, and the ``relative_l2_error`` of the
        fit against the ridge DRT. Those of a BHT run hold its status
        and, when it succeeded, its scores, its own fitted series terms
        :data:`BHT_SERIES_KEYS` and ``sigma_lambda_limit_status``, the
        ``"real"`` and ``"imag"`` outcome of the check of ``sigma_lambda`` at
        the upper end of its search: ``"at_limit"``, ``"interior"`` or
        ``"undetermined"`` (see :func:`~pyDRTtools.BHT.HT_single_est`).

    Raises
    ------
    ValueError
        If ``impedance_unit`` is not a unit that a spectrum records: "Ω", or
        "Ω" with an area such as "Ω cm²".
    """
    if impedance_unit is not None and not _is_recorded_unit(impedance_unit):
        raise ValueError(
            f"impedance_unit must be the impedance_unit of a spectrum, 'Ω' or an area-specific unit such as "
            f"'Ω cm²'; got {impedance_unit!r}."
        )
    method = getattr(result, "method", "none")
    options = result.options.as_kwargs() if result is not None else {}
    options.update(extra_options or {})
    # Impedance-valued columns ("_ohm") and fields are in this unit, "Ω" unless the file gave an area-specific one.
    impedance_unit = getattr(result, "impedance_unit", "Ω") if result is not None else impedance_unit or "Ω"
    simple = getattr(result, "ridge", None)
    if method == METHOD_BHT_CONSISTENCY:
        diagnostics = {"status": result.status, "message": result.message}
        if result.status == "ok":
            diagnostics["scores"] = result.scores
            diagnostics.update({key: getattr(result, key) for key in BHT_SERIES_KEYS})
            diagnostics["sigma_lambda_limit_status"] = {
                part: result.optimizer_diagnostics[part]["sigma_lambda_limit_status"] for part in ("real", "imag")
            }
    else:
        diagnostics = {}
        if simple is not None:
            diagnostics.update(ridge_diagnostics(simple, result.warnings))
        if method == METHOD_BAYESIAN:
            diagnostics.update(bayesian_summary(result.diagnostics, result.warnings))
        if method == METHOD_PEAK_ANALYSIS:
            table = result.peak_table()
            diagnostics["peaks"] = [dict(zip(table, row, strict=True)) for row in zip(*table.values())]
            diagnostics["relative_l2_error"] = result.relative_l2_error
    if result is not None:
        terms = series_terms(result)
        diagnostics.update({key: terms[key] for key in SERIES_DIAGNOSTIC_KEYS})
    return json_safe(
        {
            "package_version": __version__,
            "method": method,
            "run_options": options,
            "lambda": None if simple is None else simple.lambda_value,
            "resistance": None if simple is None else simple.resistance,
            "inductance": None if simple is None else simple.inductance,
            "impedance_unit": impedance_unit,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "diagnostics": diagnostics,
        }
    )


BHT_NO_DRT_NOTE = (
    "BHT scores Kramers-Kronig consistency; it does not estimate a DRT. Use a Simple or Bayesian run for the DRT."
)
FIT_HEADER = ["freq", "mu_Z_re", "mu_Z_im", "Z_re_res", "Z_im_res"]
_SCORE_NAMES = ("s_mu_re", "s_mu_im", "s_HD_re", "s_HD_im", "s_JSD_re", "s_JSD_im")


def table_writer(path, header, columns, metadata_rows=(), *, leading_table=None, encoding="utf-8", **csv_format):
    """Return a ``write(file)`` for :func:`write_together` that writes the table of ``path``.

    The table holds key/value ``metadata_rows`` padded to the header width, then ``header`` and the aligned
    ``columns``. A ``leading_table`` ``(header, columns)`` comes first, followed by an empty line; its integer columns
    are written as integers. Every cell is protected against spreadsheet formula injection; ``csv_format`` goes to
    :func:`csv.writer`. Columns of different lengths fail at once, before any file is written.
    """
    arrays = [np.asarray(column, dtype=float).ravel() for column in columns]
    if len({array.size for array in arrays}) > 1:
        raise ExportError(f"Cannot export arrays of different lengths to {path}.")

    def write(file):
        with open(file, "w", newline="", encoding=encoding) as handle:
            writer = csv.writer(handle, **csv_format)
            if leading_table is not None:
                leading_header, leading_columns = leading_table
                writer.writerow(spreadsheet_safe_row(leading_header))
                writer.writerows(zip(*(np.asarray(column).ravel() for column in leading_columns)))
                writer.writerow([])
            for row in metadata_rows:
                cells = [csv_metadata_cell(value) for value in row]
                writer.writerow(spreadsheet_safe_row(cells + [""] * (len(header) - len(cells))))
            if header:
                writer.writerow(spreadsheet_safe_row(header))
                writer.writerows(zip(*arrays))

    return write


def lambda_rows(simple):
    """The lambda metadata rows of the exports: the selector asked for, the one that selected, and its lambda."""
    selection = simple.lambda_selection
    return [
        ("lambda_selection_requested_method", selection.requested_method),
        ("lambda_selection_effective_method", selection.effective_method),
        ("lambda_selected", simple.lambda_value),
    ]


def _shape_rows(result):
    simple = result.ridge or result  # a BHT result holds its own basis
    return [
        ("rbf_shape_control", result.options.shape_control),
        ("rbf_shape_value", result.options.coeff),
        ("effective_epsilon", simple.epsilon),
    ]


def _bht_failed_rows(result):
    return [*_shape_rows(result), ("bht_status", "failed"), ("bht_failure_message", result.message)]


def bayesian_drt_columns(result):
    """Return the header and columns of a Bayesian DRT table: tau, MAP, mean and the credible band."""
    header = ["tau", "MAP", "Mean", "Upperbound", "Lowerbound"]
    return header, [result.out_tau, result.simple.gamma, result.mean, result.upper_bound, result.lower_bound]


def peak_table_columns(result):
    """Return the header and columns of the table of the fitted peaks: :data:`~pyDRTtools.results.PEAK_TABLE_COLUMNS`."""
    table = result.peak_table()
    return list(table), list(table.values())


def peak_companion_writer(path, result, *, encoding, **csv_format):
    """Return the :func:`table_writer` of the peak companion ``path`` of a peak analysis.

    The companion holds the table of the fitted peaks, an empty line and the component curves ``tau_s``,
    ``Gaussian_k``.
    """
    return table_writer(
        path,
        ["tau_s", *result.column_headings],
        [result.simple.out_tau, *result.component_curves],
        leading_table=peak_table_columns(result),
        encoding=encoding,
        **csv_format,
    )


def drt_table(result):
    """Return the ``(metadata_rows, header, columns)`` of the DRT export of a run result.

    A Simple, Bayesian or peak table starts with the rows ``L`` and ``R``: the fitted series inductance and R_inf,
    each followed by a third cell, the ``inductance_mode`` of :func:`series_terms` (``"fitted"``, ``"excluded"``
    or ``"discarded"``) for ``L`` and the ``impedance_unit`` of the result (``"Ω"``, ``"Ω cm²"``, ...) for
    ``R``, as the sidecar records them. Then come the shape rows and :func:`lambda_rows`.
    BHT estimates no DRT: its table holds the status, the scores and the
    branch coefficient curves; a failed BHT run has no table.
    """
    if result.method == METHOD_BHT_CONSISTENCY:
        if result.status != "ok":
            return _bht_failed_rows(result), [], []
        rows = [("bht_status", result.status), ("bht_message", result.message), *_shape_rows(result)]
        rows += [("bht_scores", result.scores), ("bht_note", BHT_NO_DRT_NOTE)]
        header = ["tau_s", "bht_real_branch_coeff_diagnostic", "bht_imag_branch_coeff_diagnostic"]
        return rows, header, [result.out_tau, result.mu_gamma_fine_re, result.mu_gamma_fine_im]
    simple = result.ridge
    # The third cell of the L and R rows, empty padding before 2.5.3, holds how L was treated and the unit of the
    # table, so that the table states them without its sidecar; the rows and their order are unchanged.
    series = (
        ("L", simple.inductance, series_terms(result)["inductance_mode"]),
        ("R", simple.resistance, result.impedance_unit),
    )
    rows = [*series, *_shape_rows(result), *lambda_rows(simple)]
    if result.method == METHOD_BAYESIAN:
        rows.append(("credible_level", result.options.credible_level))
        rows += [
            (f"bayesian_{key}", value) for key, value in bayesian_summary(result.diagnostics, result.warnings).items()
        ]
        return rows, *bayesian_drt_columns(result)
    if result.method == METHOD_PEAK_ANALYSIS:
        return rows, ["tau", "gamma", "gamma_fit_tot"], [simple.out_tau, simple.gamma, result.gamma_fit_tot]
    n = simple.out_tau.size
    columns = [np.full(n, simple.inductance), np.full(n, simple.resistance), simple.out_tau, simple.gamma]
    return rows, ["L", "R", "tau", "gamma"], columns


def eis_table(result):
    """Return the ``(metadata_rows, header, columns)`` of the impedance-fit export of a run result."""
    if result.method == METHOD_BHT_CONSISTENCY:
        if result.status != "ok":
            return _bht_failed_rows(result), [], []
        scores = result.scores
        rows = [("bht_status", result.status), ("bht_message", result.message)]
        rows += [(name, *scores[name][:3]) for name in ("s_res_re", "s_res_im")]
        rows += [(name, scores[name]) for name in _SCORE_NAMES]
        named_columns = [
            ("freq", result.frequency),
            ("mu_Z_re", result.z_real_fit),
            ("mu_Z_im", result.z_imag_fit),
            ("mu_H_re", result.mu_Z_H_re_agm),
            ("mu_H_im", result.mu_Z_H_im_agm),
            ("Z_H_re_band", result.band_re_agm),
            ("Z_H_im_band", result.band_im_agm),
            ("Z_H_re_res", result.res_H_re),
            ("Z_H_im_res", result.res_H_im),
        ]
        return rows, [name for name, _ in named_columns], [column for _, column in named_columns]
    simple = result.ridge
    columns = [simple.frequency, simple.z_real_fit, simple.z_imag_fit, simple.residual_real, simple.residual_imag]
    return lambda_rows(simple), FIT_HEADER, columns


def _write_export(path, table, result, extra_options, peaks=False):
    path = os.path.expanduser(os.fspath(path))
    suffix = os.path.splitext(path)[1].lower()
    if suffix not in (".csv", ".txt"):
        raise ExportError(f"Export path must end in .csv or .txt; got '{path}'.")
    rows, header, columns = table
    delimiter, encoding = ("\t", "utf-8") if suffix == ".txt" else (",", "utf-8-sig")
    error = _export_error(path)
    files = [(path, table_writer(path, header, columns, rows, delimiter=delimiter, encoding=encoding), error)]
    if peaks and result.method == METHOD_PEAK_ANALYSIS:
        p = Path(path)
        companion = str(p.with_name(f"{p.stem}_peaks{p.suffix or '.csv'}"))
        # The delimiter, encoding and CRLF of the main table, on every platform.
        write = peak_companion_writer(companion, result, delimiter=delimiter, encoding=encoding)
        files.append((companion, write, _export_error(companion)))
    sidecar = path + ".metadata.json"
    files.append((sidecar, json_writer(export_metadata(result, extra_options)), json_error(sidecar)))
    write_together(files)
    return [target for target, _, _ in files]


def _export_error(path):
    """The ``error(exc)`` of :func:`write_together` for the files of the export ``path`` other than its sidecar."""
    return lambda exc: ExportError(f"Could not write {path}: {os_error_text(exc, path=False)}")


def export_drt(result, path, extra_options=None):
    """Write the DRT of a run result to a CSV (comma) or TXT (tab) file with a metadata sidecar.

    Parameters
    ----------
    result : SimpleResult, BayesianResult, BHTConsistencyResult or PeakAnalysisResult
        Run result; see :func:`drt_table` for the layout.
    path : path-like
        Target ending in ``.csv`` or ``.txt``. A peak analysis also writes
        ``<stem>_peaks<suffix>`` beside it (``fit.csv`` gives
        ``fit_peaks.csv``), in the same format: the table of the fitted peaks
        (:func:`peak_table_columns`), an empty line, then its component
        curves; every export adds ``<path>.metadata.json``
        (:func:`export_metadata`). The files are written as one unit
        (:func:`write_together`): either all of them replace the files of
        an earlier export or, when one cannot be written or replaced (on
        Windows, a file another program holds open), none does, and no
        temporary file is left.
    extra_options : mapping, optional
        Options outside the result recorded in the metadata, such as the input ``imaginary`` convention.

    Returns
    -------
    list of str
        The files written.

    Raises
    ------
    ExportError
        If the suffix is unsupported or a file cannot be written: "Could
        not write JSON output <path>.metadata.json: <reason>" for the
        sidecar, "Could not write <path>: <reason>" for the other files.
    """
    return _write_export(path, drt_table(result), result, extra_options, peaks=True)


def export_eis(result, path, extra_options=None):
    """Write the impedance fit and residuals of a run result; see :func:`export_drt` for the parameters and files."""
    return _write_export(path, eis_table(result), result, extra_options)


def export_figure(figure, path, result=None, extra_options=None, *, impedance_unit=None):
    """Save a Matplotlib figure as PNG with :func:`export_metadata` embedded and in ``<path>.metadata.json``.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to save.
    path : path-like
        Target PNG path.
    result : run result, optional
        Result shown in the figure, or ``None`` for data only.
    extra_options : mapping, optional
        As in :func:`export_drt`.
    impedance_unit : str, optional
        The ``impedance_unit`` of the spectrum shown, as in :func:`export_metadata`: pass it for a figure of data
        only, whose metadata would otherwise record "Ω". The unit of ``result`` takes precedence.

    Returns
    -------
    list of str
        The files written.

    Raises
    ------
    ExportError
        As :func:`export_drt`, which writes its files as one unit in the same way: the PNG and its sidecar
        both replace those of an earlier export, or neither does.
    ValueError
        As :func:`export_metadata`, for an ``impedance_unit`` that no spectrum records; nothing is written.

    Examples
    --------
    A figure of data only records the unit of its spectrum when you pass it (``"Ω cm²"`` for a header in Ohm cm2):

    >>> spectrum = api.load_eis_file("cell.csv")
    >>> io.export_figure(figure, "raw.png", impedance_unit=spectrum.impedance_unit)
    """
    path = os.path.expanduser(os.fspath(path))
    if not path.lower().endswith(".png"):
        raise ExportError(f"Figure export path must end in .png; got '{path}'.")
    metadata = export_metadata(result, extra_options, impedance_unit=impedance_unit)
    text = json.dumps(metadata, sort_keys=True, allow_nan=False)

    def save(temporary):
        figure.savefig(temporary, format="png", metadata={"pyDRTtools.ExportMetadata": text})

    sidecar = path + ".metadata.json"
    write_together([(path, save, _export_error(path)), (sidecar, json_writer(metadata), json_error(sidecar))])
    return [path, sidecar]
