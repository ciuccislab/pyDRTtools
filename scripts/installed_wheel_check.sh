#!/usr/bin/env bash
# Checks an installed pyDRTtools (a wheel in the active environment), from a folder outside the checkout:
# the package data (bundled example), both console scripts and the worker processes of a Bayesian run must come
# from the installed files. Used by the CI job "wheel"; run it by hand before a release:
#     cd /tmp && bash /path/to/checkout/scripts/installed_wheel_check.sh
set -euo pipefail
PY="${PY:-$(command -v python || command -v python3)}"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

"$PY" - <<'PYEOF'
import pathlib

import pyDRTtools
from pyDRTtools import api, example_eis_path

where = pathlib.Path(pyDRTtools.__file__).resolve()
assert "site-packages" in where.parts, f"{where} is not an installed copy: run this outside the checkout, without PYTHONPATH"
result = api.run_simple(example_eis_path())
assert 9.9 < result.resistance < 10.1, result.resistance
print(where, pyDRTtools.__version__, result.lambda_selection.describe())
PYEOF
pyDRTtools --version
launchGUI --version
pyDRTtools batch "$("$PY" -c 'from pyDRTtools import example_eis_path; print(example_eis_path())')" \
    --output-dir "$OUT/wheel-batch" --method bayesian --nmc-sample 60 --burn-in 20 --chains 2 --seed 1
test -f "$OUT/wheel-batch/1ZARC/drt.csv"
echo "installed wheel check passed"
