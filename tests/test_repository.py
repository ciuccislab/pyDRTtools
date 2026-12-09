"""The checkout itself: no tracked file carries the executable bit, so a Windows checkout with core.filemode = true is clean."""

import shutil
import subprocess

import pytest
from conftest import ROOT


def test_no_tracked_file_is_executable():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout, or git is not available")
    listing = subprocess.run(["git", "ls-files", "-s"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    executable = [line.split("\t", 1)[1] for line in listing.splitlines() if line.startswith("100755 ")]
    assert executable == []
