"""Golden outputs of the bundled spectra: ``scripts/golden.py --check`` on a subset (verify.sh checks all)."""

import importlib.util
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest
from conftest import ROOT


def _import_golden():
    """Import scripts/golden.py for its storage functions, undoing the thread variables it sets for its workers."""
    environment = dict(os.environ)
    spec = importlib.util.spec_from_file_location("golden", ROOT / "scripts" / "golden.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        os.environ.clear()
        os.environ.update(environment)
    return module


golden = _import_golden()
GOLDEN = ROOT / "tests" / "golden"
EXAMPLE = "example__1ZARC"
THIS_MACHINE = golden.machine()
CUSTOM = "simple|api|custom|Gaussian|1st order|Combined Re-Im Data"
SEARCHED = "simple|api|GCV|Gaussian|1st order|Combined Re-Im Data"
OTHER_SEARCHED = "simple|api|mGCV|Gaussian|1st order|Combined Re-Im Data"


def _run(mode, *arguments):
    command = [sys.executable, str(ROOT / "scripts" / "golden.py"), mode, *arguments]
    environment = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run(command, capture_output=True, text=True, cwd=ROOT, env=environment)


def _check(*arguments):
    completed = _run("--check", *arguments)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _stamp(directory, recorded_on):
    """Write the index of the goldens to ``directory`` with another recording environment; return its text."""
    index = json.loads((GOLDEN / "index.json").read_text())
    index["recorded_on"] = recorded_on
    (directory / "index.json").write_text(json.dumps(index))
    return (directory / "index.json").read_text()


def _check_example_copy(directory, recorded_on, scalars=None, arrays=None, extra=()):
    """Check the simple group against a copy of the example goldens with edited values and recording environment."""
    _stamp(directory, recorded_on)
    cases = golden.load(EXAMPLE)
    for (case, key), edit in {**(scalars or {}), **(arrays or {})}.items():
        cases[case]["values"][key] = edit(cases[case]["values"][key])
    golden.save(EXAMPLE, cases, directory)
    return _run("--check", "--golden-dir", str(directory), "--dataset", EXAMPLE, "--group", "simple", *extra)


def _mismatches(completed):
    return [line for line in completed.stderr.splitlines() if line.startswith(EXAMPLE)]


def test_example_spectrum_reproduces_the_simple_bht_and_peak_goldens():
    _check("--dataset", EXAMPLE, "--group", "simple", "--group", "bht", "--group", "peak")


@pytest.mark.slow  # a test of the script's modes, run on stamped copies of the example goldens
def test_on_the_recording_machine_a_searched_lambda_must_match_its_recorded_class(tmp_path):
    # 1e-6 relative is 1000 times the rtol of class "exact".
    completed = _check_example_copy(
        tmp_path, THIS_MACHINE, scalars={(SEARCHED, "lambda_value"): lambda v: v * (1 + 1e-6)}
    )
    assert f"recording-machine mode (goldens recorded on {THIS_MACHINE}" in completed.stdout
    assert completed.returncode == 1
    assert any(line.startswith(f"{EXAMPLE} {SEARCHED} [exact] lambda_value:") for line in _mismatches(completed))


@pytest.mark.slow  # a test of the script's modes, run on stamped copies of the example goldens
def test_on_another_machine_a_searched_lambda_passes_while_it_is_a_minimum_of_its_score(tmp_path):
    # 1e-6 relative fails class "exact", and moves the score, which is flat at its minimum, by about 1e-12.
    unedited, edited = tmp_path / "unedited", tmp_path / "edited"
    unedited.mkdir(), edited.mkdir()
    baseline = _check_example_copy(unedited, "Elsewhere-none")
    completed = _check_example_copy(
        edited, "Elsewhere-none", scalars={(SEARCHED, "lambda_value"): lambda v: v * (1 + 1e-6)}
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert re.search(r"^searched lambda: \d+ cases, largest .* / score \S+e-1\d ", completed.stdout, flags=re.MULTILINE)
    assert (
        f"cross-machine mode (goldens recorded on Elsewhere-none, this machine is {THIS_MACHINE})" in completed.stdout
    )

    def largest(run):
        report = run.stdout.split("information", 1)[1]
        return float(re.search(r"^simple +lambda_value .* rel (\S+) ", report, flags=re.MULTILINE).group(1))

    # The reported maximum is at least the change made here, less the distance of this machine's lambda from the
    # golden one, which the unedited check bounds (1.3e-7 on Windows with Intel MKL in its reproducible mode, against
    # goldens of a Mac); 1e-6 itself is not a double.
    assert largest(completed) >= 0.99e-6 - largest(baseline)


@pytest.mark.slow  # a test of the script's modes, run on stamped copies of the example goldens
def test_on_another_machine_a_golden_lambda_that_is_no_minimum_of_its_score_is_a_mismatch(tmp_path):
    # Twice the selected lambda is what a changed scorer or a search that missed its minimum would record.
    completed = _check_example_copy(tmp_path, "Elsewhere-none", scalars={(SEARCHED, "lambda_value"): lambda v: 2.0 * v})
    assert completed.returncode == 1
    mismatches = _mismatches(completed)
    assert len(mismatches) == 1, completed.stderr
    assert mismatches[0].startswith(f"{EXAMPLE} {SEARCHED} [selection optimality] lambda_value: the score of")


@pytest.mark.slow  # a test of the script's modes, run on stamped copies of the example goldens
def test_the_flags_select_either_mode_in_any_environment(tmp_path):
    changed = {(SEARCHED, "lambda_value"): lambda v: v * (1 + 1e-6)}
    completed = _check_example_copy(tmp_path, THIS_MACHINE, scalars=changed, extra=["--cross-machine"])
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"cross-machine mode (goldens recorded on {THIS_MACHINE}" in completed.stdout
    completed = _check_example_copy(tmp_path, "Elsewhere-none", scalars=changed, extra=["--strict"])
    assert "strict mode (goldens recorded on Elsewhere-none" in completed.stdout
    assert completed.returncode == 1


@pytest.mark.slow  # a test of the script's modes, run on stamped copies of the example goldens
def test_on_another_machine_a_fixed_lambda_result_and_every_shape_are_gated(tmp_path):
    completed = _check_example_copy(
        tmp_path,
        "Elsewhere-none",
        arrays={(CUSTOM, "gamma"): lambda v: 2.0 * v, (OTHER_SEARCHED, "z_real_fit"): lambda v: v[:-1]},
    )
    assert completed.returncode == 1
    mismatches = _mismatches(completed)
    assert len(mismatches) == 2, completed.stderr
    assert mismatches[0].startswith(f"{EXAMPLE} {CUSTOM} [roundoff budget] gamma:")
    assert mismatches[1].startswith(f"{EXAMPLE} {OTHER_SEARCHED} [fields, shapes, non-floats] z_real_fit: shape")


@pytest.mark.parametrize(
    "reference,actual",
    [(1.0, value) for value in (None, float("nan"), float("inf"), -float("inf"), np.array([1.0]))]
    + [(np.array([1.0]), np.array([value])) for value in (float("nan"), float("inf"), -float("inf"))],
)
def test_cross_machine_check_rejects_nonfinite_and_shape_changes(reference, actual):
    problems, _ = golden.compare_cross_machine(
        golden._record(lambda_value=reference), golden._record(lambda_value=actual)
    )
    assert len(problems) == 1 and problems[0][0] == golden.CROSS_MACHINE_RULE


@pytest.mark.parametrize("reference,actual", [(1.0, 2.0), (np.array([1.0]), np.array([2.0]))])
def test_cross_machine_check_reports_finite_changes_without_gating_them(reference, actual):
    problems, differences = golden.compare_cross_machine(
        golden._record(lambda_value=reference), golden._record(lambda_value=actual)
    )
    assert not problems and differences[0][1] > 0.0


@pytest.mark.parametrize(
    ("excess", "mismatch"), [(1e-9, False), (-1e-9, False), (1e-3, True), (-1e-3, True), (np.nan, True)]
)
def test_cross_machine_check_requires_the_golden_lambda_to_score_as_the_one_selected_here(excess, mismatch):
    record = golden._record(lambda_value=2e-4)
    record["selection_excess"] = excess
    problems, _ = golden.compare_cross_machine(golden._record(lambda_value=1e-4), record)
    assert [rule for rule, _ in problems] == [golden.SELECTION_RULE] * mismatch


def _fixed_lambda_record(change, budget):
    """A fresh fixed-lambda record whose values are ``1 + change`` times the reference below, with its budgets."""
    record = golden._record(gamma=np.array([1.0, 2.0, 4.0]) * (1.0 + change), R=10.0 * (1.0 + change))
    record["budget"], record["kappa"] = {"gamma": np.full(3, budget), "R": budget}, 1e10
    return record


def test_cross_machine_check_caps_the_fixed_lambda_budget_at_1e_8_of_the_field():
    reference = golden._record(gamma=np.array([1.0, 2.0, 4.0]), R=10.0)
    # A budget of 0.5 would admit 5 % of R and 12 % of the gamma peak: 1e-6 relative is now a mismatch of both.
    problems, _ = golden.compare_cross_machine(reference, _fixed_lambda_record(1e-6, budget=0.5))
    assert [rule for rule, _ in problems] == [golden.BUDGET_RULE] * 2
    assert problems[0][1].startswith("gamma: max |diff|=4.000e-06 (1.00e+02x the tolerance")
    # 1e-10 relative, a difference between machines, passes; the reported ratio is against the cap, 1e-8 * 4.
    problems, differences = golden.compare_cross_machine(reference, _fixed_lambda_record(1e-10, budget=0.5))
    assert not problems
    assert {key: ratio for key, _error, _relative, ratio in differences} == pytest.approx({"gamma": 0.01, "R": 0.01})
    # A budget below the cap still binds.
    problems, _ = golden.compare_cross_machine(reference, _fixed_lambda_record(1e-10, budget=1e-11))
    assert [rule for rule, _ in problems] == [golden.BUDGET_RULE] * 2


def _same_case(a, b):
    """Whether two loaded cases have the same class, options and values (arrays bit for bit, NaN equal to NaN)."""

    def same(x, y):
        if isinstance(x, np.ndarray):
            return np.array_equal(x, y, equal_nan=True)
        return x == y or (isinstance(x, float) and np.isnan(x) and np.isnan(y))

    return (a["class"], a["options"]) == (b["class"], b["options"]) and all(
        a[part].keys() == b[part].keys() and all(same(a[part][k], b[part][k]) for k in a[part])
        for part in ("values", "mcse")
    )


def test_storage_keeps_every_value_and_stores_an_array_shared_by_cases_once(tmp_path):
    cases = golden.load(EXAMPLE)
    reim = "simple|api|re-im|Gaussian|1st order|Combined Re-Im Data"
    cases[reim]["values"]["gamma"] = 2.0 * cases[reim]["values"]["gamma"]  # now equal to no other array
    golden.save(EXAMPLE, cases, tmp_path)

    reloaded = golden.load(EXAMPLE, tmp_path)
    assert set(reloaded) == set(cases) and all(_same_case(reloaded[cid], cases[cid]) for cid in cases)
    meta = json.loads((tmp_path / f"{EXAMPLE}.json").read_text())
    assert meta[reim]["arrays"]["gamma"] == f"{reim}::gamma"
    # The Gaussian and PWL cases and the Bayesian bands report on the same half-decade fine tau grid, which the file
    # holds once; C2 Matern and Inverse Quadratic widen it until their tails decay, one wider grid for each basis.
    grids = {}
    for cid, entry in meta.items():
        if "tau" in entry["arrays"]:
            basis = next((name for name in ("C2 Matern", "Inverse Quadratic") if f"|{name}|" in cid), "half-decade")
            grids.setdefault(basis, set()).add(entry["arrays"]["tau"])
    assert {basis: len(refs) for basis, refs in grids.items()} == {
        "half-decade": 1,
        "C2 Matern": 1,
        "Inverse Quadratic": 1,
    }
    assert len(set.union(*grids.values())) == 3
    assert any("|PWL|" in cid for cid, entry in meta.items() if "tau" in entry["arrays"])
    refs = {ref for entry in meta.values() for part in ("arrays", "mcse") for ref in entry.get(part, {}).values()}
    with np.load(tmp_path / f"{EXAMPLE}.npz") as stored:
        assert set(stored.files) == refs
        contents = [(stored[key].shape, stored[key].tobytes()) for key in stored.files]
    assert len(set(contents)) == len(contents)  # no array is stored twice
    with pytest.raises(ValueError):  # an in-place edit would change every case that shares the array
        reloaded[reim]["values"]["tau"] *= 2.0


@pytest.mark.slow  # a test of the script's modes, run on stamped copies of the example goldens
def test_update_of_one_case_prefix_keeps_every_other_case(tmp_path):
    index = _stamp(tmp_path, THIS_MACHINE)  # a restricted update is for the environment that recorded the goldens
    reim = "simple|api|re-im|Gaussian|1st order|Combined Re-Im Data"
    # Edited cases show which ones the update rewrote: re-im must be, the searched one must not.
    edited = golden.load(EXAMPLE)
    edited[reim]["class"] = "unstable"
    edited[SEARCHED]["values"]["lambda_value"] *= 2.0
    for case in (reim, SEARCHED):
        edited[case]["values"]["gamma"] = 2.0 * edited[case]["values"]["gamma"]
    golden.save(EXAMPLE, edited, tmp_path)
    restricted = ("--golden-dir", str(tmp_path), "--dataset", EXAMPLE, "--case", "simple|api|re-im|", "--repeats", "1")
    completed = _run("--update", *restricted)
    assert completed.returncode == 0, completed.stdout + completed.stderr

    after = golden.load(EXAMPLE, tmp_path)
    assert set(after) == set(edited)
    assert {cid for cid in edited if not _same_case(after[cid], edited[cid])} == {reim}
    assert after[reim]["class"] in ("exact", "loose")
    assert (tmp_path / "index.json").read_text() == index

    # Elsewhere the same update is refused: goldens of two environments meet the recorded classes in neither.
    _stamp(tmp_path, "Elsewhere-none")
    completed = _run("--update", *restricted)
    assert completed.returncode == 2 and "a restricted --update keeps recorded_on" in completed.stderr
    assert all(_same_case(case, after[cid]) for cid, case in golden.load(EXAMPLE, tmp_path).items())


@pytest.mark.slow
def test_measured_spectrum_reproduces_the_bayesian_goldens():
    _check("--dataset", "eisdata__negami_data", "--group", "bayesian")


def test_goldens_are_written_with_lf_and_the_index_with_posix_paths(tmp_path):
    """Recorded on Windows, the goldens of 2.4.3 came out with CRLF and backslash paths; they must not depend on the OS."""
    case = {"class": "exact", "options": {}, "values": {"x": np.arange(3.0), "flag": "a"}}
    golden.save("probe", {"simple|probe": case}, tmp_path)
    assert b"\r\n" not in (tmp_path / "probe.json").read_bytes()
    assert golden.load("probe", tmp_path)["simple|probe"]["values"]["flag"] == "a"
    index = json.loads((GOLDEN / "index.json").read_text())
    assert all("\\" not in path and (ROOT / path).is_file() for path in index["datasets"].values())
    assert b"\r\n" not in (GOLDEN / "index.json").read_bytes()
