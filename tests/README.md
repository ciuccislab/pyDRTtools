# The pyDRTtools test suite

Every test checks behaviour: numbers, user-visible outputs, or raised errors.

## Tolerances

- **Invariants** (counts, orderings, signs, statuses, shapes, physical ranges)
  use exact comparisons.
- **References** (a stored or recomputed value) use a tolerance derived from
  the computation, never fitted to an observed drift. For two evaluations of
  one backward-stable computation, `conftest.roundoff_budget` gives
  `atol = 10 * n * eps * kappa * S` (reduction length `n`, condition number
  `kappa`, magnitude scale `S`). Comment any other derivation next to the
  assertion. Two routes to one result, such as warm- and cold-started fold
  solves, agree to that budget, not bit for bit: Intel MKL can give other
  last bits for the same input even with `MKL_CBWR=AUTO`. A decision taken
  from such results (a selected λ) must agree exactly.
- **Time limits** guard against a slow code path, not against
  the speed of one machine. A timed call is compared with a reference timed
  in the same loop (shortest of three timings each), such as the same run on
  the default grid or at a fixed λ; the comment next to the limit names the
  slow path and how slow it is. Such a ratio needs a machine that is not
  overloaded: run at most two heavy suites at a time. With two running, the
  ratios of `tests/test_ridge.py` stayed as on an idle machine (at most 3.6
  against a limit of 10, and 1.84 against 2.5, over 30 measurements each on
  Windows and Linux); on a machine running five suites at full load one of them
  reached 14.9.

## Layout

| file | covers |
| --- | --- |
| `test_golden.py` | `scripts/golden.py --check` on a subset (`verify.sh` checks every dataset). In the environment named by `recorded_on` in `golden/index.json` (platform, CPU, Python, NumPy with its BLAS, SciPy) the check applies the recorded tolerance classes; in any other it compares fields, shapes and non-float values of every case, holds the fixed-lambda (`cv_type="custom"`) results to the smaller of their roundoff budget and `1e-8` of the largest magnitude of each golden field (the budget alone reaches percents where the condition number is 1e10; machines differ by 1e-11), requires the golden λ of a Simple case whose λ a score selected to be a minimum of that score here as well (within `1e-6` of the score) and only reports the other floats (`--strict` and `--cross-machine` force either mode). The tests of the script's own modes (recording environment, cross-machine, the two flags, a partial update) run its checks on stamped copies of the example goldens and are slow |
| `test_legacy_equivalence.py` | a verbatim reference GCV-family selector; a reference HMC credible band (slow) |
| `test_recovery.py` | analytic 1ZARC/2ZARC DRTs for every basis and penalty order |
| `test_boundary20.py` | the 20 RC spectra of the Boundary20 study (`boundary20.py`, `fixtures/boundary20/`): how the study's own rule scores a target (`study_status`: recovered, displaced, multiple, unresolved; `catchment_area`), which targets near and past the fast end of the grid each grid recovers, which fits the fast end level (`edge_level`) flags, which the grid comparison (`grid_sensitivity`) warns about, what a fast end at `1/(2 pi f_max)` says instead of an extension, and which peaks move with lambda (`lambda_sensitivity`), and the report script `scripts/boundary20.py` on three cases; every run passes its grid explicitly (`LEGACY_GRID` for `1/f`, not extended), except those of the default grid (its recovery counts and its fast end at the band limit), which pass none |
| `test_basis_and_quadrature.py`, `test_ridge.py`, `test_linalg.py`, `test_lambda_selection.py` | numerics core and lambda selection |
| `test_hmc.py`, `test_mcmc_diagnostics.py`, `test_bayesian.py` | HMC sampler, diagnostics, Bayesian runner |
| `test_gibbs.py` | `gibbs.py`, the coordinate Gibbs reference sampler of `test_legacy_equivalence.py` |
| `test_bht.py`, `test_peaks.py`, `test_pretreatment.py` | BHT, peak analysis, pretreatment |
| `test_api.py`, `test_input_validation.py`, `test_batch_cli.py`, `test_progress_cancel.py` | public API, input checks, exports/batch/CLI, progress |
| `test_grid_limit.py` | the node limit of collocation grids (`MAX_COLLOCATION_NODES`): the count without a grid, every requested run refused before its assemblers (test doubles that fail when reached), 2000 nodes admitted and 2001 refused for each kind of grid, the grid comparison skipped with a note |
| `test_gui.py`, `test_properties.py`, `test_import.py` | GUI and plots, Hypothesis invariants, headless import |
| `test_tutorial.py` | the code cells of the tutorial notebook, parsed and partly run without the notebook: the quarters its progress callback prints, the selectors of its λ comparison, its opt-in figure writing, its peak table (`scripts/doc_examples.py` runs the whole notebook) |
| `test_windows.py` | exports over a table or sidecar another program holds open (runs on Windows only) |
| `test_benchmark_spectra.py` | whole methods through the public API on three benchmark spectra (a noise-free two-RC spectrum, `zarc_data.txt`, `LIB_data.txt`): the grid, the Bayesian band, the BHT prior, the λ selection with and without the lower-end fallback, the inductive discard |
| `test_tau_extension.py` | collocation grids extended past the measured frequency window (`tau_extension`) |
| `test_orthant_rejection.py` | the orthant rejection sampler: analytic truncated-Gaussian moments, seeding, the pilot of `sampler="auto"` and the HMC fallback |
| `test_io.py`, `test_zplot_import.py` | the row order of imported files, the names of the exported tables and the refusal of reimported ones; ZPlot `.z` files |
| `test_plotting.py` | the axes conventions of the DRT views |
| `test_repository.py` | the checkout itself: no tracked file carries the executable bit; the documentation builds without Python's UTF-8 mode (slow) |

`inductive_bound.py` is not a test file: it holds the simulated spectra on which the 4 % threshold of the warning
for positive `Z''` values was chosen and is tested (`test_pretreatment.py`), and prints the table of every cell
when run as a script.

The default collocation grid is `tau_mode="1/(2pi f)"` with `tau_extension=(0, 0.8)`. A test whose
numbers, shapes or warnings belong to the legacy grid `1/f` passes `pyDRTtools.options.LEGACY_GRID` (or the equal
`LEGACY_GRID` of `boundary20.py`) to its runs, and one about the unextended `1/(2pi f)` grid passes
`tau_extension=(0, 0)` as well; a test without grid options tests the default grid. BHT uses the legacy grid as its
default (`BHTOptions`), so a BHT test without grid options tests `1/f`, and one about the `1/(2pi f)` grid names it.

Shared helpers and fixtures live in `conftest.py`; the Boundary20 spectra, their
options, their peak measure (`target_peak_ratio`, the counted maximum nearest the
true time) and the study's own rule (`study_status`, `catchment_area`) in
`boundary20.py`. A run
whose warnings a test expects is called from the test file itself, since the
filters match the module that called pyDRTtools.

## Markers

`slow` (deselected by default), `gui` (needs PyQt5; run with
`QT_QPA_PLATFORM=offscreen`), `property` (Hypothesis). Markers are strict.

The Hypothesis tests are derandomized and keep no database, so one command
draws the same examples every time. The examples still depend on the modules
imported before the test runs, because Hypothesis also tries the constants it
finds in them: a property can fail when its file runs after others and pass
alone. Give a failure found that way an explicit `@example`, as
`test_nnls_solution_is_a_kkt_point_to_roundoff` has.

## Warnings

A `RuntimeWarning` or `UserWarning` that a test does not expect fails it
(`filterwarnings` in `pyproject.toml`). pyDRTtools attributes its warnings to
the line that called it, so the filters match the module of the test file, not
`pyDRTtools`. Expect one warning with `pytest.warns(..., match=...)` and
several distinct ones of one call with `conftest.expected_warnings`, which also
fails on a warning that matches none of its patterns. `test_gui.py` is exempt.

## Worker processes

`parallel=True` samples the chains in worker processes, started with the fork
server on Linux and macOS and with spawn on Windows. Some hosts refuse them:
a sandbox that forbids the fork server's `AF_UNIX` socket, as on the host of
the 2.5.1 audit, or one that denies process creation. The sampler then runs
the chains one after the other, with the same draws, and warns. The tests
cover both paths:

- the session fixture `worker_startup_error` starts one worker process the way
  the sampler does and returns the error, or None. A test that needs real
  workers requests `worker_processes` and is skipped on such a host, with the
  error in the skip reason. `test_parallel_chains_give_the_sequential_draws`
  fails if a chain ran in the test's own process, and
  `test_parallel_cancellation_does_not_wait_for_a_chain_to_finish` fails if
  the workers did not start, or are still running after the cancellation;
- `conftest.refuse_worker_processes` simulates the refusal where a restricted
  host raises it (the fork server's `AF_UNIX` socket, or `CreateProcess` on
  Windows), and the fallback tests check the warning and the serial draws
  under it.

A skip therefore means the host, not the sampler, could not start the
workers: the parallel path is verified only where these tests ran. To run
the suite as on a host that refuses the workers:

```bash
python -m pytest --refuse-worker-processes
```

## Other interpreters

A test that starts another interpreter uses `conftest.run_python`, which puts
this checkout on `PYTHONPATH`, runs in the repository root and asserts that
`pyDRTtools` was imported from there.

`conftest.py` sets `MKL_CBWR=AUTO` unless it is set, before it imports NumPy:
Intel MKL repeats its last bits from process to process only in that mode,
and the tests that compare a seeded Bayesian run bit for bit across
processes need it. The interpreters of
`run_python` inherit it.

`conftest.py` selects Qt's offscreen platform unless `QT_QPA_PLATFORM` is set.
On Windows that platform finds no fonts by itself, so `conftest.py`, and
`scripts/gui_smoke.py` and `scripts/verify.sh` likewise, point it at the
Fonts folder of Windows (`QT_QPA_FONTDIR`, unless it is set); a test of
widget sizes skips itself where Qt still finds no font. A native run needs
`QT_QPA_PLATFORM=windows` and opens real windows. Such a run
can print `Windows fatal exception: code 0x8001...` lines: COM exceptions that
Windows handles itself while Qt starts and shuts down, not failures.

```bash
python -m pytest -q                      # default lane, a few minutes
python -m pytest -m "slow or not slow"   # everything
```
