"""The code cells of the tutorial notebook, read without running the notebook (``scripts/doc_examples.py`` runs it)."""

import ast
import json

import pytest
from conftest import ROOT

import pyDRTtools as drt
from pyDRTtools.progress import ProgressEvent

NOTEBOOK = ROOT / "tutorial" / "tutorial-pyDRTtools.ipynb"
DRAWS = 300  # draws per chain of the notebook's Bayesian cell (DRAWS)


def code_cells():
    """Return the parsed code cells of the notebook with their sources."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    return [(source, ast.parse(source)) for source in sources]


def code_cell(marker):
    """Return the parsed code cell whose source contains marker; there must be exactly one."""
    hits = [tree for source, tree in code_cells() if marker in source]
    assert len(hits) == 1, marker
    return hits[0]


def run_statements(nodes, namespace):
    """Run the statements nodes of a cell in namespace and return it."""
    exec(compile(ast.Module(body=list(nodes), type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace


def is_write_guard(node):
    return isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "WRITE_DOC_FIGURES"


def is_save(node):
    return isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "savefig"


def progress_callback():
    """Return a fresh print_progress of the Bayesian cell, with the module-level state it keeps."""
    cell = code_cell("def print_progress(event):")
    definitions = [
        node
        for node in cell.body
        if (isinstance(node, ast.FunctionDef) and node.name == "print_progress")
        or (isinstance(node, ast.Assign) and any(getattr(t, "id", "").startswith("progress") for t in node.targets))
    ]
    return run_statements(definitions, {})["print_progress"]


def sampler_events(chains, parallel):
    """Return the sampler events of a run: one per draw in series; in parallel, finished chains * draws as each
    chain finishes, with a sampler_waiting event before each."""
    total = chains * DRAWS
    if not parallel:
        return [ProgressEvent("sampler_progress", n, total, "", {}) for n in range(1, total + 1)]
    events = []
    for finished in range(1, chains + 1):
        events.append(ProgressEvent("sampler_waiting", finished - 1, None, "", {}))
        events.append(ProgressEvent("sampler_progress", finished * DRAWS, total, "", {}))
    return events


def printed_counts(callback, events, capsys):
    for event in events:
        callback(event)
    return [int(line.split()[0]) for line in capsys.readouterr().out.splitlines()]


@pytest.mark.parametrize(
    ("chains", "parallel", "counts"),
    [
        (1, False, [75, 150, 225, 300]),
        (3, False, [225, 450, 675, 900]),
        (5, False, [375, 750, 1125, 1500]),
        (1, True, [300]),
        # A line when a finished chain reaches a new quarter; before, 3 and 5 chains printed only the last line.
        (3, True, [300, 600, 900]),
        (4, True, [300, 600, 900, 1200]),
        (5, True, [600, 900, 1200, 1500]),
        (6, True, [600, 900, 1500, 1800]),
    ],
)
def test_the_progress_of_the_tutorial_prints_each_quarter_once(chains, parallel, counts, capsys):
    callback = progress_callback()
    assert printed_counts(callback, sampler_events(chains, parallel), capsys) == counts
    # The same callback serves the next run, as in the measured-spectrum cell: it starts over.
    assert printed_counts(callback, sampler_events(chains, parallel), capsys) == counts


@pytest.mark.parametrize("data_used", ["Combined Re-Im Data", "Re Data", "Im Data"])
def test_the_selector_comparison_of_the_tutorial_runs_re_im_only_on_both_parts(data_used):
    cell = code_cell("selectors = [")
    loop = next(i for i, node in enumerate(cell.body) if isinstance(node, ast.For))
    selectors = run_statements(cell.body[:loop], {"DATA_USED": data_used})["selectors"]
    assert ("re-im" in selectors) == (data_used == "Combined Re-Im Data")
    for cv in selectors:
        drt.RidgeOptions(cv_type=cv, data_used=data_used)  # an OptionError here would stop the cell


def test_the_tutorial_writes_the_documentation_figures_only_on_request():
    flags = [
        node.value
        for node in ast.walk(code_cell('FIG_DIR = ROOT / "docs" / "figures"'))
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["WRITE_DOC_FIGURES"]
    ]
    assert [ast.literal_eval(value) for value in flags] == [False]
    saves = guarded = 0
    for _, cell in code_cells():
        saves += sum(map(is_save, ast.walk(cell)))
        guarded += sum(is_save(node) for guard in ast.walk(cell) if is_write_guard(guard) for node in ast.walk(guard))
    assert saves >= 2  # two_zarc_recovery.png and bayesian_band.png
    assert guarded == saves


def test_the_peak_fitting_cell_of_the_tutorial_shows_the_peak_table():
    last = code_cell("drt.run_peak_analysis(").body[-1]
    assert isinstance(last, ast.Expr)  # the last expression of a cell is displayed
    calls = [n for n in ast.walk(last) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "peak_table"]
    assert [ast.unparse(call.func.value) for call in calls] == ["peaks"]
