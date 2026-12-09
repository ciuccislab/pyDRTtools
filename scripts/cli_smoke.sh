#!/usr/bin/env bash
# Run the pyDRTtools CLI on bundled data (one-file simple run, multi-file batch,
# tiny Bayesian run, a run with --imaginary minus-Zpp) and check that every output
# exists and parses.
set -euo pipefail

# The interpreter of the active environment; a Mac without one has python3 only.
PY="${PY:-$(command -v python || command -v python3)}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/pydrttools-cli-smoke.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
cd "$TMP"  # make sure the CLI does not depend on the working directory
export PYTHONPATH="$ROOT"  # run this tree, never an installed copy
export MKL_CBWR="${MKL_CBWR:-AUTO}"  # Intel MKL: the same last bits in every process
"$PY" -c 'import pathlib, sys, pyDRTtools
imported = pathlib.Path(pyDRTtools.__file__).resolve().parent
sys.exit(None if imported == pathlib.Path(sys.argv[1]).resolve() / "pyDRTtools" else f"CLI smoke imported {imported}")' "$ROOT"

EXAMPLE="$ROOT/pyDRTtools/example_data/1ZARC.csv"
BATCH_INPUTS=("$EXAMPLE" "$ROOT/tutorial/data/2ZARC1.csv" "$ROOT/tutorial/data/measured/zarc_data.txt")

"$PY" -m pyDRTtools --version

echo "CLI smoke: simple run on $(basename "$EXAMPLE")"
"$PY" -m pyDRTtools batch "$EXAMPLE" --output-dir "$TMP/simple" --cv-type GCV

echo "CLI smoke: batch run on ${#BATCH_INPUTS[@]} files"
"$PY" -m pyDRTtools batch "${BATCH_INPUTS[@]}" --output-dir "$TMP/batch" --cv-type custom --reg-param 1e-3 \
    --der-used "2nd order"

echo "CLI smoke: tiny Bayesian run on $(basename "$EXAMPLE")"
"$PY" -W ignore::RuntimeWarning -m pyDRTtools batch "$EXAMPLE" --output-dir "$TMP/bayesian" --method bayesian \
    --nmc-sample 30 --burn-in 10 --chains 2 --seed 1

echo "CLI smoke: simple run on $(basename "$EXAMPLE") with its imaginary column stored as -Z''"
"$PY" - "$EXAMPLE" "$TMP/minus_zpp.csv" <<'EOF'
import sys

lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
rows = [line.split(",") for line in lines[1:] if line]
# The sign is changed in the text, so every digit of the example is kept.
flipped = [",".join((f, re, im[1:] if im.startswith("-") else "-" + im)) for f, re, im in rows]
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("\n".join([lines[0], *flipped]) + "\n")
EOF
"$PY" -m pyDRTtools batch "$TMP/minus_zpp.csv" --output-dir "$TMP/minus" --cv-type GCV --imaginary minus-Zpp

"$PY" - "$TMP/simple" "$TMP/batch" "$TMP/bayesian" "$TMP/minus" <<'EOF'
import csv
import json
import math
import sys
from pathlib import Path

csv.field_size_limit(2**31 - 1)  # a C long, 32 bits on Windows


def numeric_rows(path):
    """Rows whose non-empty cells are all numbers; at least two per row."""
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            cells = [c for c in row if c.strip()]
            try:
                values = [float(c) for c in cells]
            except ValueError:
                continue
            if len(values) >= 2:
                rows.append(values)
    return rows


def check_run(out_dir, n_expected):
    summary = out_dir / "batch_summary.csv"
    with summary.open(newline="", encoding="utf-8-sig") as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == n_expected, f"{summary}: {len(records)} rows, expected {n_expected}"
    for record in records:
        assert record["status"] == "succeeded", f"{record['input_file']}: {record['status']} {record.get('error')}"
        folder = Path(record["output_dir"])
        drt, fit = numeric_rows(folder / "drt.csv"), numeric_rows(folder / "eis_fit.csv")
        assert len(drt) >= 50 and len(fit) >= 50, f"{folder}: drt {len(drt)} rows, fit {len(fit)} rows"
        assert all(math.isfinite(v) for row in drt + fit for v in row), f"{folder}: non-finite values"
        for meta in folder.glob("*.json"):
            json.loads(meta.read_text(encoding="utf-8"))
    for meta in out_dir.glob("*.json"):
        json.loads(meta.read_text(encoding="utf-8"))
    print(f"  {out_dir.name}: {len(records)} file(s) ok")


check_run(Path(sys.argv[1]), 1)
check_run(Path(sys.argv[2]), 3)
check_run(Path(sys.argv[3]), 1)
check_run(Path(sys.argv[4]), 1)
# --imaginary minus-Zpp reads the sign-changed copy as the example itself.
for table in ("drt.csv", "eis_fit.csv"):
    signed = numeric_rows(Path(sys.argv[1]) / "1ZARC" / table)
    minus = numeric_rows(Path(sys.argv[4]) / "minus_zpp" / table)
    assert minus == signed, f"--imaginary minus-Zpp: {table} differs from the run on the signed column"
print("  minus-Zpp run equals the signed run")
EOF
echo "CLI smoke passed"
