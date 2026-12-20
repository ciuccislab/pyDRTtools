"""The node limit of collocation grids (MAX_COLLOCATION_NODES): counted before any grid or matrix is built."""

import json
import math
import re
import time
import tracemalloc
import warnings

import numpy as np
import pytest
from conftest import expected_warnings

from pyDRTtools import api, cli, io, rbf_kernels, ridge_core
from pyDRTtools.exceptions import EISInputError, OptionError
from pyDRTtools.lambda_selection import suggest_lambda_by_envelope
from pyDRTtools.options import (
    DEFAULT_TAU_EXTENSION,
    DEFAULT_TAU_MODE,
    LEGACY_GRID,
    MAX_COLLOCATION_NODES,
    RidgeOptions,
)
from pyDRTtools.spectrum import EIS_object, collocation_node_count, collocation_tau, resolve_collocation_tau

# The audit's five frequencies 100 + h * [0, 1, 2, 3, 4] Hz and the nodes of their default grid, 1/(2 pi f) continued
# 0.8 decade toward slow times: one dense matrix of the last is 253 GiB.
REPORT_NODES = {1.0: 193, 0.1: 1851, 0.01: 18430, 0.001: 184216}
REFUSAL = r"The collocation grid would have (\d[\d,]*) nodes"


class ReachedAssembly(BaseException):
    """Raised by the test doubles of the assemblers; a BaseException, so that no handler of the package takes it."""


@pytest.fixture
def no_assembly(monkeypatch):
    """Make the assemblers of the ridge and BHT systems fail at once (the size check comes before them, inside
    ``prepare_ridge_system``); the list records each one reached."""
    reached = []

    def refuse(name):
        def assembler(*args, **kwargs):
            reached.append(name)
            raise ReachedAssembly(name)

        return assembler

    for name in ("compute_epsilon", "assemble_A_re_im", "assemble_regularization_M"):
        monkeypatch.setattr(rbf_kernels, name, refuse(name))
    return reached


def narrow(h, size=5):
    """A one-RC spectrum at the frequencies 100 + h * arange(size) Hz."""
    freq = 100.0 + h * np.arange(size)
    Z = 1.0 + 1.0 / (1.0 + 1j * 2.0 * np.pi * freq * 1e-3)
    return EIS_object(freq, Z.real, Z.imag)


def at_default_nodes(nodes):
    """Five frequencies whose default grid has exactly ``nodes`` nodes: 0.8 decade takes ``nodes - 5`` steps."""
    freq = 100.0 * 10.0 ** (0.8 / (nodes - 5.5) * np.arange(5))
    Z = 1.0 + 1.0 / (1.0 + 1j * 2.0 * np.pi * freq * 1e-3)
    return EIS_object(freq, Z.real, Z.imag)


def wide(size):
    """``size`` frequencies over seven decades."""
    freq = np.logspace(5.0, -2.0, size)
    Z = 0.1 + 1.0 / (1.0 + (1j * 2.0 * np.pi * freq * 1e-3) ** 0.8)
    return EIS_object(freq, Z.real, Z.imag)


def refused_quickly(call, error=EISInputError, match=REFUSAL):
    """Return the ``error`` that ``call`` raises within a second, allocating less than 4 MiB until it does (the copy
    of a spectrum of 2001 frequencies takes 1.1 MiB; one dense matrix of the refused grids 31 MiB to 253 GiB)."""
    caught = None
    tracemalloc.start()
    start = time.perf_counter()
    try:
        call()
    except error as exc:  # caught here, so that the trace does not count what pytest stores of it
        caught = exc
    finally:
        elapsed, peak = time.perf_counter() - start, tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert caught is not None and re.search(match, str(caught)), caught
    assert elapsed < 1.0 and peak < 4 * 2**20
    return caught


# The count


@pytest.mark.parametrize(("h", "nodes"), REPORT_NODES.items())
def test_the_count_of_the_report_spacings_needs_no_grid(h, nodes):
    freq = narrow(h).freq
    tracemalloc.start()
    count = collocation_node_count(freq, DEFAULT_TAU_EXTENSION, DEFAULT_TAU_MODE)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert count == nodes
    assert peak < 8 * 1024  # 1851 nodes would take 14.8 kB, 184216 nodes 1.5 MB
    if nodes <= MAX_COLLOCATION_NODES:
        assert collocation_tau(freq, DEFAULT_TAU_EXTENSION, DEFAULT_TAU_MODE).size == nodes


def test_the_count_is_that_of_the_grid_for_any_extension_and_order():
    freq = np.logspace(5.0, -1.0, 37)
    for extension in ((0.0, 0.0), (1.0, 0.0), (0.0, 0.8), (1.01, 2.5), (10.0, 10.0)):
        for mode in ("1/f", "1/(2pi f)"):
            for ordered in (freq, freq[::-1]):
                assert (
                    collocation_node_count(ordered, extension, mode) == collocation_tau(ordered, extension, mode).size
                )


def test_a_spacing_too_small_to_count_gives_an_infinite_count_and_a_refusal():
    # Five consecutive doubles: the logarithms of their reciprocals, near 460, round to the same double.
    freq = 1e-200 * (1.0 + np.finfo(float).eps * np.arange(5))
    assert len(set(freq)) == 5 and np.log(1.0 / freq[0]) == np.log(1.0 / freq[-1])
    assert collocation_node_count(freq, (0.0, 0.8), "1/f") == math.inf
    with pytest.raises(EISInputError, match="more nodes than a float can count"):
        collocation_tau(freq, (0.0, 0.8), "1/f")


# Requested fits: refused before anything is built


@pytest.mark.parametrize("h", [0.01, 0.001])
def test_the_report_spectra_are_refused_with_an_actionable_message(h, no_assembly):
    entry = narrow(h)
    error = refused_quickly(lambda: api.run_simple(entry))
    text = str(error)
    assert f"{REPORT_NODES[h]:,} nodes" in text and "above the limit of 2000" in text
    assert "mean spacing of 4.34e-0" in text and "decades" in text  # log10(1 + h / 100) / 4 per step
    assert ("2.53 GiB" if h == 0.01 else "253 GiB") in text  # one dense matrix, 8 (N + 2)**2 bytes
    assert "tau_grid=np.logspace(-2.798, -1.998, 10)" in text and "tau_extension=(0, 0)" in text
    assert "A smaller grid makes the fit feasible" in text and "still limits what the DRT can resolve" in text
    assert error.details == {"collocation_nodes": REPORT_NODES[h], "method": "simple"}
    assert no_assembly == []


def test_the_proposed_tau_grid_runs():
    entry = narrow(0.001)
    with pytest.raises(EISInputError) as caught:
        api.run_simple(entry)
    proposal = str(caught.value).split("such as tau_grid=")[1].split(" over")[0]
    tau_grid = eval(proposal, {"np": np})  # the text a user would paste
    assert tau_grid.size == 10
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # this spectrum warns about its R_inf and its fast end; not the subject here
        result = api.run_simple(entry, tau_grid=tau_grid, cv_type="custom", reg_param=1e-3)
    np.testing.assert_array_equal(result.tau, tau_grid)


@pytest.mark.parametrize(
    "run",
    [
        lambda entry: api.run_simple(entry),
        lambda entry: api.run_bayesian(entry, NMC_sample=20, burn_in=10, n_chains=1, seed=1),
        lambda entry: api.run_peak_analysis(entry),
        lambda entry: api.run_bht_consistency(entry, tau_extension=(0.0, 0.8)),
        lambda entry: api.run_bht_consistency(entry, tau_mode="1/(2pi f)", tau_extension=(1.0, 0.0)),
        lambda entry: api.compare_grids(entry),
        lambda entry: api.compare_grids(entry, RidgeOptions(tau_extension=(0.0, 0.0))),
        lambda entry: suggest_lambda_by_envelope(entry),
    ],
    ids=["simple", "bayesian", "peak", "bht", "bht-angular", "compare_grids", "compare_grids-first", "envelope"],
)
def test_every_requested_run_refuses_the_grid_before_any_assembly(run, no_assembly):
    refused_quickly(lambda: run(narrow(0.001)))
    assert no_assembly == []


def test_compare_grids_refuses_a_continued_grid_above_the_limit_before_its_first_run(no_assembly):
    # The first grid has the 5 measured nodes; continued by one decade on each side it would have 460,533.
    error = refused_quickly(lambda: api.compare_grids(narrow(0.001), RidgeOptions(tau_extension=(0.0, 0.0))))
    assert "460,533 nodes" in str(error) and "tau_extension=(1.0, 1.0)" in str(error)
    assert error.details["method"] == "simple"
    assert no_assembly == []


def test_a_batch_records_each_refused_item_and_runs_none_of_them(no_assembly):
    batch = api.run_batch([narrow(0.01), narrow(0.001)])
    assert [item.status for item in batch.items] == ["failed", "failed"]
    assert [item.exception_type for item in batch.items] == ["EISInputError", "EISInputError"]
    assert "18,430 nodes" in batch.items[0].error and "184,216 nodes" in batch.items[1].error
    assert no_assembly == []


def test_the_cli_batch_writes_the_refusal_to_its_failures(tmp_path, no_assembly):
    entry = narrow(0.001)
    path = tmp_path / "narrow.csv"
    np.savetxt(path, np.column_stack((entry.freq, entry.Z_prime, entry.Z_double_prime)), delimiter=",")
    assert cli.main(["batch", str(path), "--output-dir", str(tmp_path / "out")]) != cli.EXIT_OK
    failures = (tmp_path / "out" / "failures.csv").read_text(encoding="utf-8")
    assert "184,216 nodes" in failures and "above the limit of 2000" in failures
    assert no_assembly == []


# The limit: 2000 nodes run, 2001 are refused, for every kind of grid


@pytest.mark.parametrize(
    ("make", "options"),
    [
        (at_default_nodes, {}),  # the default grid of a narrow band
        (wide, dict(LEGACY_GRID)),  # the measured grid 1/f: one node per frequency
        (wide, {"tau_mode": "1/(2pi f)", "tau_extension": (0.0, 0.0)}),
    ],
    ids=["extended", "measured", "measured-angular"],
)
def test_a_grid_at_the_limit_reaches_assembly_and_one_node_more_is_refused(make, options, no_assembly):
    with pytest.raises(ReachedAssembly):
        api.run_simple(make(MAX_COLLOCATION_NODES), **options)
    assert no_assembly == ["compute_epsilon"]  # the first step of every assembly
    bht_options = {"tau_mode": DEFAULT_TAU_MODE, "tau_extension": DEFAULT_TAU_EXTENSION, **options}
    with pytest.raises(ReachedAssembly):
        api.run_bht_consistency(make(MAX_COLLOCATION_NODES), **bht_options)
    assert no_assembly == ["compute_epsilon"] * 2
    entry = make(MAX_COLLOCATION_NODES + 1)
    for run in (lambda: api.run_simple(entry, **options), lambda: api.run_bht_consistency(entry, **bht_options)):
        assert "2,001 nodes" in str(refused_quickly(run))
    assert len(no_assembly) == 2


def test_the_grid_of_a_run_at_the_limit_has_the_limit_of_nodes():
    entry = at_default_nodes(MAX_COLLOCATION_NODES)
    assert resolve_collocation_tau(entry, api.build_options("simple")).size == MAX_COLLOCATION_NODES
    with pytest.raises(EISInputError, match="2,001 nodes"):
        resolve_collocation_tau(at_default_nodes(MAX_COLLOCATION_NODES + 1), api.build_options("simple"))


def test_a_spectrum_of_more_frequencies_than_the_limit_proposes_a_tau_grid_and_no_unextended_grid():
    error = refused_quickly(lambda: api.run_simple(wide(2500), **LEGACY_GRID))
    text = str(error)
    assert "2,500 nodes" in text and "one node at each of the 2,500 frequencies" in text
    assert "tau_grid=np.logspace(-5, 2, 71)" in text
    assert "tau_extension=(0, 0)" not in text and "A smaller grid makes the fit feasible" not in text


def test_a_tau_grid_above_the_limit_is_an_invalid_option():
    ascending = np.logspace(-9.0, -2.0, MAX_COLLOCATION_NODES)
    for method in ("simple", "bayesian", "bht", "peak"):
        assert len(api.build_options(method, tau_grid=ascending).tau_grid) == MAX_COLLOCATION_NODES
        for grid in (np.logspace(-9.0, -2.0, MAX_COLLOCATION_NODES + 1), np.logspace(-2.0, -9.0, 10**6)):
            with pytest.raises(OptionError, match=r"tau_grid: The collocation grid would have [\d,]+ nodes"):
                api.build_options(method, tau_grid=grid)
    error = refused_quickly(
        lambda: api.run_simple(wide(71), tau_grid=np.logspace(-9.0, -2.0, 3000)), OptionError, "3,000 nodes"
    )
    assert "the 3,000 timescales of tau_grid" in str(error) and "68.8 MiB" in str(error)
    assert "tau_grid=np.logspace(-9, -2, 71)" in str(error)


# Optional comparisons: skipped with a note, the fit is returned


def test_the_grid_comparison_above_the_limit_is_skipped_with_a_note(monkeypatch):
    prepared, prepare = [], ridge_core.prepare_ridge_system

    def counted(entry, options):
        prepared.append(options.tau_extension)
        return prepare(entry, options)

    monkeypatch.setattr(ridge_core, "prepare_ridge_system", counted)
    with warnings.catch_warnings(record=True) as caught:
        # The fit of these five points warns about its own R_inf, fast end, output grid and lambda.
        warnings.simplefilter("always")
        result = api.run_simple(narrow(0.001), tau_extension=(0.0, 0.0), cv_type="custom", reg_param=1e-3)
    assert result.tau.size == 5 and result.grid_sensitivity is None
    assert prepared == [(0.0, 0.0)]  # the comparison never assembled its grid
    note = (
        "No grid comparison: continued to tau_extension=(1.0, 1.0), the grid would have 460,533 nodes at the mean "
        "spacing of the measured grid, 4.34e-06 decades, above the limit of 2000 (MAX_COLLOCATION_NODES); the run "
        "itself used 5 nodes."
    )
    assert note in result.notes
    assert not any("No grid comparison" in str(warning.message) for warning in caught)
    metadata = json.loads(json.dumps(io.json_safe(io.export_metadata(result))))
    assert note in metadata["diagnostics"]["notes"]


def test_a_run_below_the_limit_keeps_its_grid_comparison():
    with expected_warnings(allowed=(r".",)):
        result = api.run_simple(narrow(1.0), cv_type="custom", reg_param=1e-3)
    assert result.tau.size == REPORT_NODES[1.0] and result.grid_sensitivity is not None
    assert not any(note.startswith("No grid comparison") for note in result.notes)


@pytest.mark.slow
def test_a_simple_run_with_automatic_lambda_at_the_limit_finishes():
    # About 30 s at 2000 nodes on a noisy spectrum, where mGCV selects inside its interval; the cost grows with the
    # cube of the count (100 s at 3000).
    rng = np.random.default_rng(0)
    entry = wide(71)
    noise = 1e-3 * (rng.normal(size=entry.freq.size) + 1j * rng.normal(size=entry.freq.size))
    noisy = EIS_object(entry.freq, entry.Z_prime + noise.real, entry.Z_double_prime + noise.imag)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = api.run_simple(noisy, tau_grid=np.logspace(-7.0, 3.0, MAX_COLLOCATION_NODES))
    assert result.tau.size == MAX_COLLOCATION_NODES and np.all(np.isfinite(result.gamma))
