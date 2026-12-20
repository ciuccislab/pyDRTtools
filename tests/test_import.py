"""Importing pyDRTtools must not pull in the GUI stack or matplotlib; the declared minimum versions are the tested ones."""

import re
import tomllib

import pytest
from conftest import ROOT, run_python

CHECK = "import sys, pyDRTtools; print(sorted(m for m in ('PyQt5', 'matplotlib') if m in sys.modules))"


def test_import_does_not_load_pyqt5_or_matplotlib():
    result = run_python(CHECK)
    assert (result.returncode, result.stdout.strip()) == (0, "[]"), result.stderr


def test_a_fresh_interpreter_imports_this_checkout_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # pytest started elsewhere, as from an IDE or from tests/
    result = run_python("print(pyDRTtools.__version__)")
    assert result.returncode == 0, result.stderr
    version = re.search(r'__version__ = "([^"]+)"', (ROOT / "pyDRTtools" / "_version.py").read_text(encoding="utf-8"))
    assert result.stdout.strip() == version.group(1)


@pytest.mark.skipif(
    not (ROOT / ".github" / "minimum-constraints.txt").exists(),
    reason="the shared copy has no .github; the constraints of the CI job minimum-versions exist only in the repository",
)
def test_minimum_constraints_pin_every_lower_bound_of_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = project["dependencies"] + project["optional-dependencies"]["test"]
    declared = dict(re.fullmatch(r"([\w-]+)>=([\w.]+)(?:,<\w+)?", r).groups() for r in requirements)
    lines = (ROOT / ".github" / "minimum-constraints.txt").read_text(encoding="utf-8").splitlines()
    pinned = dict(line.split("==") for line in lines if line and not line.startswith("#"))
    assert pinned == declared


MKL_MODE = "import os; print(os.environ.get('MKL_CBWR'))"


def test_import_requests_mkl_reproducibility_before_numpy_loads():
    result = run_python(MKL_MODE, env={"MKL_CBWR": None})
    assert (result.returncode, result.stdout.strip()) == (0, "AUTO"), result.stderr


def test_import_keeps_an_mkl_reproducibility_mode_the_user_set():
    result = run_python(MKL_MODE, env={"MKL_CBWR": "COMPATIBLE"})
    assert (result.returncode, result.stdout.strip()) == (0, "COMPATIBLE"), result.stderr


def test_import_after_numpy_leaves_the_mkl_mode_alone():
    # MKL reads the variable when NumPy loads it; setting it later would only mislead.
    result = run_python(MKL_MODE, first="import numpy", env={"MKL_CBWR": None})
    assert (result.returncode, result.stdout.strip()) == (0, "None"), result.stderr
