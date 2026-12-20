"""The checkout itself: no tracked file carries the executable bit, so a Windows checkout with core.filemode = true is
clean; and the documentation builds in the encoding of the console, without Python's UTF-8 mode."""

import importlib.util
import os
import shutil
import subprocess
import sys

import pytest
from conftest import ROOT, run_python


@pytest.mark.parametrize("module, loader", [("test_golden", "_import_golden"), ("test_boundary20", "_import_report")])
def test_importing_a_script_preserves_the_environment_inherited_by_children(module, loader):
    # On Windows, clearing os.environ and restoring it can drop empty values from the native
    # environment while they remain visible to Python. A subsequent git command can then fail.
    code = """
import importlib, subprocess, sys
sys.path.insert(0, "tests")
getattr(importlib.import_module(sys.argv[1]), sys.argv[2])()
check = "import os; assert os.environ['PYDRTTOOLS_EMPTY'] == '' and os.environ['OMP_NUM_THREADS'] == '2'"
subprocess.run([sys.executable, "-c", check], check=True)
"""
    result = run_python(code, module, loader, env={"PYDRTTOOLS_EMPTY": "", "OMP_NUM_THREADS": "2"})
    assert result.returncode == 0, result.stderr


def test_no_tracked_file_is_executable():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout, or git is not available")
    listing = subprocess.run(["git", "ls-files", "-s"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    executable = [line.split("\t", 1)[1] for line in listing.splitlines() if line.startswith("100755 ")]
    assert executable == []


@pytest.mark.slow
def test_the_documentation_builds_without_utf8_mode(tmp_path):
    """``mkdocs build --strict`` succeeds in an interpreter whose UTF-8 mode is off, as on a Windows console.

    mkdocstrings-python pipes every signature to ``ruff format`` in the locale encoding. Under code page 1252 the
    default ``impedance_unit="Ω"`` of the result classes then stops the build with a ``UnicodeEncodeError``; the hook
    ``scripts/mkdocs_hooks.py`` runs the build in UTF-8 mode instead. Where the locale encoding is UTF-8 already
    (Linux, macOS) the build never failed, and this test only checks that it still succeeds.
    """
    if importlib.util.find_spec("mkdocs") is None or importlib.util.find_spec("mkdocstrings") is None:
        pytest.skip("the docs extra (mkdocs, mkdocstrings) is not installed")
    env = {name: value for name, value in os.environ.items() if name not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    site = tmp_path / "site"
    build = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-m", "mkdocs", "build", "--strict", "--site-dir", str(site)],
        cwd=ROOT,
        env=env,
        capture_output=True,
    )
    assert build.returncode == 0, build.stderr.decode("utf-8", "replace")[-3000:]
    assert "impedance_unit" in (site / "api-reference" / "index.html").read_text(encoding="utf-8")
