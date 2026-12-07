"""Exports on Windows, where a file that another handle holds cannot be replaced and paths have a length limit."""

import json
import os
import stat
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from conftest import example_subset
from matplotlib.figure import Figure

from pyDRTtools import api, io
from pyDRTtools.exceptions import ExportError

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows file semantics")


@pytest.fixture(scope="module")
def result():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return api.run_simple(example_subset(), cv_type="custom", reg_param=1e-3)


def test_export_over_a_file_held_open_raises_export_error(result, tmp_path):
    path = tmp_path / "drt.csv"
    io.export_drt(result, path)
    # A second export writes the same bytes, so the old file must differ to show that it was kept.
    previous = b"previous export\n"
    path.write_bytes(previous)

    # Opened without FILE_SHARE_DELETE, as Excel does, so the finished temporary file cannot replace it.
    with open(path, "rb"), pytest.raises(ExportError) as caught:
        io.export_drt(result, path)

    message = str(caught.value)
    assert str(path) in message and "\\\\" not in message  # the path as typed, not its repr
    assert "Close the file if another program" in message
    assert path.read_bytes() == previous
    assert sorted(child.name for child in tmp_path.iterdir()) == ["drt.csv", "drt.csv.metadata.json"]


def test_export_over_a_sidecar_held_open_keeps_the_previous_pair(result, tmp_path):
    # Verification report of 2.4.3, page 4: the table held the new fit and the sidecar, held open, the old one.
    path = tmp_path / "drt.csv"
    sidecar = tmp_path / "drt.csv.metadata.json"
    io.export_drt(result, path)
    previous = {child.name: child.read_bytes() for child in tmp_path.iterdir()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refit = api.run_simple(example_subset(), cv_type="custom", reg_param=0.1)

    with open(sidecar, "rb"), pytest.raises(ExportError) as caught:
        io.export_drt(refit, path)

    message = str(caught.value)
    assert message.startswith(f"Could not write JSON output {sidecar}: ")
    assert "Close the file if another program" in message
    assert {child.name: child.read_bytes() for child in tmp_path.iterdir()} == previous


@pytest.fixture
def writable_afterwards(tmp_path):
    """Clear the read-only attribute of every file in ``tmp_path`` after the test, so that it can be removed."""
    yield
    for child in tmp_path.iterdir():
        os.chmod(child, stat.S_IWRITE | stat.S_IREAD)


@pytest.mark.parametrize("locked", ["drt.csv", "drt.csv.metadata.json"])
def test_export_over_a_read_only_file_leaves_no_backup_and_says_read_only(
    result, tmp_path, locked, writable_afterwards
):
    # Follow-up 2a of 2.4.6: the backup copied the read-only attribute, so its removal failed and a .<uuid>.bak stayed.
    path = tmp_path / "drt.csv"
    io.export_drt(result, path)
    path.write_bytes(b"previous export\n")
    (tmp_path / "drt.csv.metadata.json").write_bytes(b"previous metadata\n")
    previous = {child.name: child.read_bytes() for child in tmp_path.iterdir()}
    target = tmp_path / locked
    os.chmod(target, stat.S_IREAD)

    with pytest.raises(ExportError) as caught:
        io.export_drt(result, path)

    message = str(caught.value)
    prefix = "Could not write JSON output" if locked.endswith(".json") else "Could not write"
    assert message.startswith(f"{prefix} {target}: ")
    assert "The file is read-only" in message and "Excel" not in message
    assert {child.name: child.read_bytes() for child in tmp_path.iterdir()} == previous  # no .bak, no temporary
    assert not os.access(target, os.W_OK)


@pytest.fixture(scope="module")
def peak_result():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return api.run_peak_analysis(example_subset(), cv_type="custom", reg_param=1e-3, N_peaks=1)


def test_a_locked_peak_companion_is_named_in_the_error(peak_result, tmp_path):
    # Follow-up 2b of 2.4.6: the error of the companion named the main table.
    path, companion = tmp_path / "fit.csv", tmp_path / "fit_peaks.csv"
    io.export_drt(peak_result, path)
    previous = {child.name: child.read_bytes() for child in tmp_path.iterdir()}

    with open(companion, "rb"), pytest.raises(ExportError) as caught:
        io.export_drt(peak_result, path)

    assert str(caught.value).startswith(f"Could not write {companion}: ")
    assert "Close the file if another program" in str(caught.value)
    assert {child.name: child.read_bytes() for child in tmp_path.iterdir()} == previous


def test_export_after_reading_back_succeeds(result, tmp_path):
    path = tmp_path / "drt.csv"
    io.export_drt(result, path)
    table = pd.read_csv(path, header=None, encoding="utf-8-sig")
    header = table.index[table[0] == "L"][-1]
    np.testing.assert_array_equal(table.iloc[header + 1 :, 3].to_numpy(dtype=float), result.gamma)

    # A handle left open by the first export or by the read would make this replace fail.
    assert io.export_drt(result, path) == [str(path), str(path) + ".metadata.json"]
    assert sorted(child.name for child in tmp_path.iterdir()) == ["drt.csv", "drt.csv.metadata.json"]


def test_export_into_a_folder_near_the_260_character_limit(result, tmp_path):
    # Without long-path support Windows refuses paths of 260 characters or more (MAX_PATH). The folder fits, drt.csv
    # fits but its temporary file and metadata file do not.
    folder = tmp_path / ("x" * (240 - len(str(tmp_path)) - 1))
    folder.mkdir()
    figure = Figure()
    figure.add_subplot().plot(result.gamma)

    written = io.export_drt(result, folder / "drt.csv") + io.export_figure(figure, folder / "plot.png", result)

    assert [len(path) for path in written] == [248, 262, 249, 263]
    assert sorted(os.listdir("\\\\?\\" + str(folder))) == sorted(os.path.basename(path) for path in written)
    with open("\\\\?\\" + str(folder / "drt.csv.metadata.json"), encoding="utf-8") as handle:
        assert json.load(handle)["method"] == result.method
