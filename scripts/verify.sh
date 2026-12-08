#!/usr/bin/env bash
# Verification gate: ruff, full pytest suite, golden check, GUI smoke, CLI smoke.
# Stops at the first failure.
set -euo pipefail

# The interpreter of the active environment; a Mac without one has python3 only.
PY="${PY:-$(command -v python || command -v python3)}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QT_QPA_PLATFORM=offscreen
case "$(uname -s)" in  # Qt's offscreen platform finds no fonts on Windows unless it is pointed at them
    MINGW* | MSYS* | CYGWIN*) export QT_QPA_FONTDIR="${QT_QPA_FONTDIR:-$(cygpath -m "${WINDIR:-C:\\Windows}")/Fonts}" ;;
esac
export MKL_CBWR="${MKL_CBWR:-AUTO}"  # Intel MKL: the same last bits in every process
START=$SECONDS

stage() { printf '\n=== %s (%ss elapsed)\n' "$1" "$((SECONDS - START))"; }

stage "ruff check and format"
"$PY" -m ruff check .
"$PY" -m ruff format --check .

stage "pytest (all lanes and markers)"
"$PY" -m pytest -m "slow or not slow" -q -p no:cacheprovider

stage "golden check"
"$PY" scripts/golden.py --check

stage "GUI smoke"
"$PY" scripts/gui_smoke.py

stage "CLI smoke"
PY="$PY" bash scripts/cli_smoke.sh

printf '\nverify.sh passed in %ss\n' "$((SECONDS - START))"
