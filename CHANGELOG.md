# Changelog

Notes for each release of pyDRTtools, newest first.

## 2.5.6 (unreleased)

Development version. It starts from the 2.5.5 development tree unchanged apart from the version number. 2.5.5 was verified on Windows and Linux but not released; its notes follow.

**Change: a legend inside a plot has a white box.** The legends of the Nyquist, Bode, DRT and peak views had no background, so the vertical grid lines of the window shone through their labels. They now have a white box without a border, and the grid lines stop at it. The legend of the EIS Scores view, above the axes, keeps no box.

**Fix (macOS): the Run details box shows its summary in plain text across a wide box.** macOS draws the main text of a message box bold, in a column about 290 points wide, so the summary of a run was bold throughout and wrapped every few words. On macOS the box now shows it in the normal weight, at least 520 pixels wide. The text is unchanged, and Windows and Linux are not affected.

**CI: one BLAS thread on macOS too.** The workflow limited OpenBLAS, OpenMP and MKL to one thread; NumPy and SciPy on macOS arm64 use Apple's Accelerate, which reads only `VECLIB_MAXIMUM_THREADS`, now set to 1 as well.

## 2.5.5 (unreleased)

Development version. It starts from 2.5.4 unchanged apart from the version number; the line ends of four files are now LF, as `.gitattributes` asks, and the repository files `.gitattributes` and `.gitignore` are back in the tree. The sampler, the solvers, the default grid, every threshold and every golden reference are those of 2.5.4. One rule of the λ selection changes in a tie (the third fix below), and the CSV reader reads one kind of file that it refused and refuses one that it read (the fourth and fifth fixes).

**Fix: an `NMC_sample` override on an options object keeps the default burn-in of half the draws.** `BayesianOptions` stores the burn-in as a number (375 of the default 750). `build_options("bayesian", options, NMC_sample=2000)`, and `run_bayesian` and `run_batch` called with an options object and that override, carried the 375 over, where `BayesianOptions(NMC_sample=2000)` gives 1000; `NMC_sample=300` was refused for a `burn_in` that the caller never set.

- A stored burn-in of half the draws is the default, and is now taken as half of the new `NMC_sample`.
- Any other stored burn-in, and a `burn_in` passed with the override, are kept.
- A call without an options object was not affected.

**Fix: a text file that the csv module cannot split is refused as input.** A `.txt` file that opens a quote and never closes it raised `_csv.Error: field larger than field limit` from `load_eis_file` and `EIS_object.from_file`, which document `EISInputError`, and it stopped `run_batch` at that file. It is now refused with `EISInputError`, and a batch records it as a failed item and goes on.

**Fix: a lower-end fallback that selects the lower end itself is decided the same way on every platform.** With the default `fallback_on_boundary="auto"`, a `GCV`, `mGCV`, `rGCV` or `kf` selection on the lower end of `lambda_interval` is replaced by the `blocked-kf-1se` selection when that is larger. The two values were compared as floats. When `blocked-kf-1se` selects the lower end itself, it holds that value exactly, while the scanned selection is `exp(log(lower))`, a few units in the last place below or above it. So the same tie was a fallback for one interval and none for another (1e-8: yes; 1e-6: no), and for the default interval on one platform and not on another: Boundary20 C06 under mGCV on the default grid fell back on Windows and on Linux with NumPy 2.5.5, and kept mGCV on Linux with NumPy 1.26.0, where the test of that fallback failed.

- A `blocked-kf-1se` selection within 1e-6 in ln λ of the lower-end selection now counts as the fallback (`fallback` is `"used"`), as it did for the default interval on the stacks on which the golden outputs were recorded.
- What changes: on Linux with NumPy 1.26.0, C06 reports `blocked-kf-1se` with λ = 1e-8 instead of mGCV with λ = 1.0000000000000018e-8. A tie in an interval whose lower end rounds the other way (1e-6, 1e-4 and 1e-3 on the stacks tested) now falls back too. λ moves by parts in 10¹⁵; the reported method and the warning change.
- What does not change: of 218 fallback decisions in the golden check and in ten test files on the recording stack, 2 are ties (both C06), and both fell back before. No golden output moves.
- The documentation said "strictly larger" and now says "not smaller". The other reading, that a tie keeps the lower-end selection, would change C06 on every platform; it was not taken.

**Fix: a CSV file whose data rows end in a delimiter that its first row lacks is read.** pandas takes the width of a table from its first row and refused the wider rows, so such a file was refused with "Could not identify required impedance columns". The reader now adds that delimiter (`,`, `;` or tab) to the first row, and the file loads as the same file with the delimiter on its header.

**Fix: a file is never split at a digit, a letter, a sign or a decimal point.** A file with one column of digits (10203, 40506, …) loaded as a spectrum, because the sniffer took the digit 0 as the delimiter. Such a sniffed delimiter is no longer used; the other ways of reading a file are unchanged. Every bundled data file and every input of the input tests other than the new cases gives the same arrays, or the same error, as before.

**Fix: a process pool that breaks after a chain has finished is reported as such.** A parallel Bayesian run whose pool lost its workers after one or more chains had finished said that `parallel=True` "could not start its worker processes". It now says that the pool lost its workers after k of n chains. The fallback is unchanged: the chains run again one after the other, with the same draws.

**Bayesian diagnostics are shown on the correct side of their cutoff.** An R-hat of 1.0104 was shown as "1.010 (> 1.01)", and an ESS just below its limit as the limit itself. Where the usual rounding would put a value that fails a check on its cutoff, the message, the run summary and the GUI now show more digits. The values and the checks are unchanged.

**The bound of the positive-Z″ warning at zero and at extreme scales.** A spectrum whose values are all zero gives a bound of 0, and spectra of very large or very small magnitude are scaled before the sums of squares, which overflowed or underflowed. Near the threshold the bound is computed as before; the threshold of 4 % is unchanged.

**The warning for positive Z″ names noise as a cause.** The warning of 2.5.4 lists an inductive tail, an instrument artefact and the opposite sign convention. Noise is a fourth cause: where −Z″ is small against the noise, half of the values are positive and b tends to σ / √2, which is 4 % at 5.7 % noise.

- Measured without any inductance on four circuits, 20,000 draws each: at 4 % noise or less at most 0.01 % of the spectra reach the threshold; at 5 % noise up to 5.6 % of them do, and at 6 % up to 50 %.
- The message, the user guide and the pretreatment page now name "noise of about 5 % of |Z| or more". The threshold and the rule are unchanged.
- The user guide and the pretreatment page state the measured sensitivity and false alarms of the warning and the limits of that validation (one circuit family, one noise model, 400 draws per cell), and that the warning suggests `induct_used=2` only if at least five points would remain.
- Scripts that match the list of causes in the message must be updated.

**Nearly equal collocation times: the stall message names its remedies without ranking them.** The note of 2.5.4 names a regular grid of the same span and size. Measured on the two examples with such times, with λ selected: on the shipped fixture `tests/fixtures/A_RC_Ohm_Ohm.csv` the regular grid changes the DRT by 15 % of the peak, the data without one of the two frequencies by 1.8 and 2.3 %, and the default grid without one of the two nodes by 1.7 %; on the 65-point synthetic spectrum of the 2.5.4 note the regular grid changes it by 0.01 % and the other two by 0.03 %. The order differs between the examples, so the message now names the three remedies, says that each changes the fit by an amount that depends on the spectrum and λ, and asks to compare the fits.

- A custom `tau_grid` is no longer blamed on two measured frequencies, and gets the remedies that apply to it.
- A printed grid recipe whose rounded ends coincide is printed with more digits.
- The note is given only when trajectories reached the reflection cap, and the stop message gives the move cutoff of the actual chain length.
- pyDRTtools still does not change the grid itself.

**Peak fits: the two sequential policies of `peak_method="separate"` can leave a large residual.** On two ZARCs (50 Ω at 1 ms, 30 Ω at 1 s, φ = 0.9, λ = 1e-3, three peaks) `low_frequency_first` and `high_frequency_first` leave relative errors of 0.797 and 0.516, and `most_prominent` 0.056. This is a property of fitting one peak after the other; the user guide now says so, and that the reported error is the check. Nothing numerical changes.

**Golden check (`scripts/golden.py`).**

- On every platform, time grids must be positive and strictly increasing, BHT scales positive, BHT scores in [0, 1], and the lower credible limit not above the upper one. These rules do not compare magnitudes, and no tolerance changes.
- An infinity now equals only the same infinity, in both modes. Before, the recording-machine mode took an infinity and the same infinity as a difference, and an infinity in a golden array made every tolerance of that array infinite. No stored golden case holds an infinity, so no result changes.
- When the environment differs from the recording, the check names each part that differs (platform, CPU, Python, NumPy with its BLAS, SciPy) and says that the recorded tolerance classes do not apply and that `--strict` applies them.

**Windows application.**

- The self-test of the built application fails when the chains of its Bayesian run fall back to one process. Before, a build whose worker processes could not start passed the self-test with a warning.
- `packaging/windows/build.bat` refuses a conda Python, from which PyInstaller builds an application that cannot start (it does not collect the `ffi` DLL of `_ctypes`), and names `py -3.12`. Its self-test step has a time limit; before, it waited without end on the error dialog of such a build. The readme names the supported interpreters (python.org, 3.12 to 3.14).

**The manual's figure script runs on Windows.** `manual/scripts/capture_gui.py` stopped with an access violation at the first dialog under the offscreen platform of Qt on Windows, and drew no text there. It now shows the dialogs as plain dialogs there and points Qt at the Windows fonts. Linux is unchanged.

**Repository: CI, the minimum-version constraints and the pre-commit configuration are back.** The contributing guide described them, and the tree of 2.5.4 had none.

- `.github/workflows/ci.yml`, the only workflow, has read access only and publishes nothing. On every push and pull request it runs the tests without the slow and GUI ones on Linux with Python 3.12 to 3.14 and on Windows and macOS with 3.12 and 3.14, the minimum versions of `pyproject.toml` on Linux and Windows, the GUI smoke test, the command line, the documentation examples and the GUI tests on the three systems, ruff, pre-commit and the documentation on Linux and Windows (there also with UTF-8 mode off), and the built wheel, installed and run from outside the checkout, on the three systems. Weekly and by hand it also runs the golden check, the whole suite with the slow tests on Linux and Windows, the manual and the build of the Windows application and installer with its self-test.
- Every job runs with one BLAS thread and `PYTHONHASHSEED=0`. The time limit of each job is at least three times the duration of its commands measured on Windows and Linux, and at least 30 minutes.
- `.github/minimum-constraints.txt` pins the lower bounds, so `tests/test_import.py` compares them with `pyproject.toml` again instead of skipping.
- `.pre-commit-config.yaml` runs `ruff check` and `ruff format --check` with one pinned Ruff version (`ruff-pre-commit` v0.15.22).
- These workflows have not run on GitHub yet. The commands of their jobs were run on Windows and on Linux; nothing was run on macOS. The first run of the `minimum-versions` commands on Linux found the tie above.

**The documentation builds on Windows without `PYTHONUTF8=1`.** mkdocstrings pipes each signature to a formatter in the encoding of the console, and under code page 1252 the default `impedance_unit="Ω"` stopped the build with a `UnicodeEncodeError`. A hook (`scripts/mkdocs_hooks.py`, named in `mkdocs.yml`) starts the build again in Python's UTF-8 mode when the encoding is another one.

**Tests.**

- Regression tests for every fix and change above, for the documentation build without UTF-8 mode (slow) and for two docstrings (below).
- Each of the three convergence checks of a Bayesian run (R-hat, bulk ESS, tail ESS) is tested alone just inside and just past its cut, with the value shown on its side of the cut.
- The timed LIB test (`test_lib_gcv_falls_back_to_blocked_kf_1se_by_default_and_keeps_its_lower_end_without_the_fallback`) was wrong. It showed that no blocked validation runs without the fallback by a limit of 0.5 s on one timing, and failed on a busy machine. It now counts the blocked validations of each run, and compares the time with that of the run with the fallback, timed in the same test, which is 50 to 60 times slower: the limit is a fifth of it.
- Three seeded tests of a Bayesian run that cannot sample sat near the mixing cut: on other seeds, and on another platform, a run could complete with warnings instead of stopping. Their settings are changed so that the run stops for every seed tried on both systems: the LIB test runs on the legacy grid, and the two short tests run 100 draws with a burn-in of 50 instead of 60 and 30. Their assertions are unchanged.
- A test of the C06 fallback with a selection strictly larger than the lower end is added beside the test of the tie.
- Test subprocesses keep the import settings of the test run local, and keep empty environment variables on Windows.
- `test_run_simple_on_a_custom_grid_is_fast_and_recovers_the_two_rc_circuit` failed once on Linux on a machine under full load (a factor of 14.9 against its limit of 10). With two heavy test runs beside it, its ratio stayed as on an idle machine, below 3.6. It is unchanged; the test README says that such ratios need a machine that is not overloaded.

**Docs.** The Bayesian page says that the mixing check is a cut on a random count: near it the seed, and the platform, decide whether a run stops or completes with warnings. It gives the R-hat of the default run of the bundled example over 60 seeds on Windows (1.0040 to 1.0097) and over 12 seeds on Linux (1.0047 to 1.0075), close to the 1.01 at which a run warns, and how to lengthen a run; the user guide gives the Windows range. The README, the Bayesian page and the manual say how the band is sampled, that an estimated noise level is a residual scale that includes model misfit, and how to read the number of fitted peaks. The manual says that its figures and the numbers quoted from them are those of the legacy grid `1/f`, gives the numbers of the default grid beside them, and its listings of exported files are those of this version. Corrected: the default reflection cap in the docstring of the sampler (10,000, not 5000), seven keys missing from the documented `diagnostics` of a Bayesian result, the test README (eight files were missing from its table), the supported Python of the Windows build, and two sentences of the contributing guide.

**Not changed, for a decision.** Measured in the work on this version and left as they are:

- The default Bayesian run (4 × 375 retained draws) lies close to the R-hat limit of 1.01 that the run itself checks: on the bundled example 60 seeds gave 1.0040 to 1.0097 on Windows, and seed 20240601 gives 1.0103 on Linux. A longer default would move the Bayesian golden references.
- pyDRTtools does not merge two nearly equal collocation times; the stall message names the remedies (above).
- The mixing check keeps its cut at more than half of the first 100 trajectories capped.
- `ci.yml` publishes nothing: no release, documentation or installer workflow.
- The figures of the manual are not regenerated; they show the legacy grid `1/f`, as the manual now says.
- The cross-machine mode of the golden check gates no further class of values: BHT, peak and sampled values are only reported there.

**Correction to the 2.5.4 notes** (dated note of 2026-12-17; the 2.5.4 text below is left as published). See the note at the end of the 2.5.4 section.

## 2.5.4 (2026-12-14)

A patch of warnings, wording, documentation and tests. No fitted number changes: the golden outputs pass without any reference being re-recorded, and the status of a run, the exit code of the command line and the batch summary are as in 2.5.3.

**New warning: positive Z″ that a fit without inductance cannot follow, computed from the data alone.** The inductive-tail warning of 2.5.3 needs a run of at least 4 points with Z″ ≥ 0 at the high-frequency end, rising strictly with frequency. One value out of order silenced it: in a 65-point example with 20 µH in series (the second frequency 0.01 % below the first), multiplying one Z″ value by 1.0002 left the 99.59 % residual (0.995925) without a warning. With 3 % noise and 20 points per decade, the rule missed about one tail in ten.

- When that rule is silent, a fit without inductance of the imaginary part (`induct_used=0` and `data_used` other than `"Re Data"`) now warns if b = ‖max(Z″, 0)‖ / ‖Z‖ over the fitted points is at least 4 % (`pretreatment.INDUCTIVE_BOUND_THRESHOLD`). The DRT is nonnegative, so such a model gives Z″ ≤ 0 everywhere and b is a lower bound on its relative residual. The warning quotes b. It names the causes the data cannot tell apart: an inductive tail, an instrument artefact at high frequency, or an imaginary column of the opposite sign convention.
- The warning of 2.5.3 is unchanged and takes precedence; a run gives one of the two, never both. Like it, the new warning reaches `result.warnings` of Simple, Bayesian and peak runs, the `warnings` of a batch item, its `metadata.json` and `batch_summary.csv`, and the GUI Details. A Hilbert transform run fits L₀ and gives neither.
- A spectrum read with the wrong sign convention (−Z″ read as Z″) now gives this warning in a fit without inductance. A spectrum without positive Z″ is not affected. None of the bundled spectra reaches 4 % (the measured ones with an inductive tail have b below 0.5 %).
- The warning is meant to catch every tail whose noise-free bound is at least 5 %. Noise lowers b, by up to 0.35 points at 3 % noise, so the threshold lies below that, at 4 %. A threshold of 5 % missed up to 7.25 % of the tails at a noise-free bound of exactly 5 % (3 % noise).
- The threshold was checked out of sample on one circuit (a ZARC with a series L, 10 and 20 points per decade, 0.1 and 1 MHz top frequency, white multiplicative noise of 0.1 to 3 %, 400 draws per cell, on draws not used to choose it):
  - No tail whose noise-free bound is 5 % or more was missed (0 of 400 in each of 102 cells).
  - Without inductance the bound never reached 4 % (0 of 400 in each cell).
  - The run rule of 2.5.3 flagged at most 3 of 400 spectra without inductance at 3 % noise (0.75 %, at 20 points per decade to 1 MHz).

  This is not a calibration for measured spectra.

**Bayesian runs on nearly equal frequencies name the cause.** Two frequencies 0.01 % apart give two nearly equal collocation times. Their basis functions are nearly the same, so where the DRT is near zero the walls γ ≥ 0 of the two are nearly parallel, and HMC trajectories reflect between them. On the reference example of the inductive-tail checks, every Bayesian run on the default grid stopped with a `SolverError`, with or without the inductance. The error advised a larger λ or a narrower basis, which did not move these chains.

- When two neighbouring collocation times are closer than a tenth of the median step in ln τ, a stall error now names them and a regular grid of the same span and size (for that example, `tau_grid=np.logspace(-6.8, 2.08, 72)`). On that grid the run samples without a capped trajectory.
- An HMC run that completes without converging, and whose trajectories reached the reflection cap, adds the same note to its convergence warnings. A rejection-sampler run, or one whose nearly equal times lie on a peak where they do no harm, does not.
- The advice of 2.5.3 stays, after the new note. The sampler, its draws and every number are unchanged.

**Wording: the envelope review's noise is a residual scale.** The number that the envelope review compares with a known σ_n is the residual scale of a default ridge fit without σ_n. It holds the misfit of the model as well as the noise, and on a sharp spectrum the misfit dominates. On an ideal RC (0.3 Ω in series with 1 Ω and τ = 0.1 s, 41 frequencies) with 0.001 Ω of noise (0.000978 Ω realised) it is 0.00638 Ω, and the noise-free spectrum already gives 0.00652 Ω.

- The dialog now calls it a "residual scale (noise plus model misfit)" instead of a noise estimate.
- For a ratio above 1 it says that the supplied σ_n is probably too small or that the model does not fit the spectrum, and that on a sharp spectrum a ratio far above 1 indicates misfit.
- The number, the band built from it, the mismatch test and every key of the sidecars are unchanged. The descriptions of `EnvelopeSuggestion.sigma_ratio`, of `noise_diagnostics` and of the Bayesian `sigma_n` now say what an estimated value contains.
- Scripts that matched the old dialog text ("estimates the noise at") must be updated.

**BHT under a change of unit (release note).** Converting a spectrum from Ω to kΩ and back changes σ_β of the BHT by an amount that depends on the platform and on the numerical stack, not on the release.

- 0.135 ppm on Windows and 4.418 ppm on Linux (Ubuntu 26.04 under WSL2 on the same machine), both with NumPy 2.5.5 and SciPy 1.18.1, the same OpenBLAS versions and the same CPU kernel.
- 4.22 ppm on Windows with NumPy 1.26.0 and SciPy 1.16.2.
- The predicted impedance agrees to 4 × 10⁻¹⁰ Ω in every case.

`BHT.py` is byte-identical in 2.5.2, 2.5.3 and 2.5.4, and 2.5.2 gives bit-identical results on each platform. The smaller Windows value is therefore not an improvement of the code or of newer libraries. The fits stop on the relative-decrease test of L-BFGS-B, and the returned hyperparameters lie within 4.3 ppm of the stationary point. These numbers come from the example of an independent report and were measured on 2.5.3 for the plan of this release. The 2.5.3 notes give only the two Windows values.

Measured again for 2.5.4 on the bundled example (`io.example_eis_path()`, default options, converted to kΩ and back; σ_λ inside its search range in both units), the larger change of σ_β over the two parts is:

- 2.7 ppm on Windows with NumPy 2.5.5 and SciPy 1.18.1.
- 13.3 ppm on Windows with NumPy 1.26.0 and SciPy 1.16.2.
- 13.8 ppm on Linux (Ubuntu 26.04 under WSL2) with NumPy 2.5.5 and SciPy 1.18.1.

The predicted impedance moves by at most 1.1 × 10⁻⁸ Ω on Windows and 4.1 × 10⁻⁸ Ω on Linux. Every value is far inside the 1 × 10⁻⁴ relative tolerance of the unit-invariance tests.

**Docs.** The user guide explains the new warning and adds what a peak fit's components are: they describe the regularized DRT curve, their number is the user's choice, and the peak-fit error is measured against that curve, not against the truth. It includes an example of two broad ZARCs (φ = 0.4) whose fitted resistances come out the wrong way round. The exported peak table is unchanged: its first line must stay the column header, so this note is in the documentation, not in the file. The API reference of `io.export_figure` has a two-line example that passes `impedance_unit=` for a figure of data only, which otherwise records Ω.

**Correction to the 2.5.3 notes** (dated note of 2026-12-14; the 2.5.3 text below is left as published). See the note at the end of the 2.5.3 section.

**Tests.** Regression tests for the new warning on every path that gives the warning of 2.5.3, negative controls (no inductance, inductance fitted, inductive points discarded, real part only, a sign-reversed column read as such), a seeded Monte Carlo subset in the default lane and the out-of-sample Monte Carlo as a slow test (`tests/inductive_bound.py` prints its table). A text test of the envelope review's new wording. Tests of the note on nearly equal collocation times, for a stalled run and for a run that does not converge, of the regular grid that it names, and that a rejection-sampler run with nearly equal times on a peak is not given it. Tests of properties that 2.5.3 already has, none of which needed a code change:

- A parallel Bayesian run cancelled in the window leaves no worker process alive 30 s later.
- A batch item that follows a failed item in another unit keeps its own unit, and its result and exported files equal those of the same file run alone, bit for bit.
- A short Bayesian run reports each convergence threshold it misses.
- A slow test of the default Bayesian run of the bundled example, seeds 1 to 5: bulk and tail ESS ≥ 400 in every run, the median R-hat ≤ 1.01, and an R-hat warning exactly in the runs above 1.01. One seed alone is not enough: seed 20240601 gives 1.0078 on Windows and 1.0103 on Linux; seeds 1 to 5 give 1.0040 to 1.0085, median 1.0068, on both.

One existing test now fixes its seed. The GUI test of a Bayesian run that cannot sample left the seed blank, so each run drew a new one. The mixing check stops a chain of which more than 50 of the first 100 trajectories reach the reflection cap. The chain that stopped had 51 to 67 (60 seeds), so a run in which neither chain passed 50 completed, and the test failed once in a whole-suite run on Windows. It now uses seed 1 (60 capped); its assertions are unchanged.

**Correction (2026-12-17).** Eight statements above are corrected or made precise here; the text above is left as it was published.

- "Noise lowers b, by up to 0.35 points at 3 % noise": 0.35 points is the value on the draws that chose the threshold. On the two other seeds of `tests/inductive_bound.py` it is 0.43 and 0.42 points (smallest b of a tail at 5 %: 4.57 %). The margin to the threshold of 4 % is 0.57 points.
- "The run rule of 2.5.3 flagged at most 3 of 400 spectra without inductance at 3 % noise (0.75 %)": this is the largest of 24 cells of 400 draws, not a rate. With 200,000 draws per cell the rule flags 0 to 0.049 % of the spectra, and 22 / (64 × 720) = 0.048 % is expected from the rule itself, as the 2.5.3 notes say.
- "With 3 % noise and 20 points per decade, the rule missed about one tail in ten": this holds for tails with a noise-free bound near 9.4 % (8 to 10 % missed). The rule missed 17 to 38 % of the tails of 5 to 7 %, and 0.5 to 2.5 % of the tails of 68 % or more.
- The warning "names the causes the data cannot tell apart": it left out noise of about 5 % of |Z| or more, which reaches the threshold without any tail. 2.5.5 names it.
- "every Bayesian run on the default grid stopped with a `SolverError`, with or without the inductance": this holds with the default λ selection (3 of 3 seeds each), and without the inductance at λ = 1e-2, 0.1 and 1 as well. With the inductance and λ = 1e-2 the run completes without converging: R-hat 1.04 at the default length, and R-hat 1.30 with a tail ESS of 0 in a run of 100 draws per chain. With the inductance and λ = 0.1 or more the rejection sampler completes.
- BHT under a change of unit, the first three values (0.135, 4.418 and 4.22 ppm): they are those of a small problem, not of a spectrum. `BHT.HT_single_est` with the default prior on a toy problem drawn from `numpy.random.default_rng(3)` (an 8 × 6 Gaussian matrix A, the response A · `linspace(0.5, 1.5, 6)` plus Gaussian noise of 0.01, the first column of A and the other five as the two design matrices, a further 8 × 5 Gaussian matrix and an identity penalty), fitted as it is and multiplied by 1e-3, changes σ_β by 0.135 ppm on Windows and 4.418 ppm on Linux with NumPy 2.5.5, and by 4.22 ppm on Windows with NumPy 1.26.0.
- BHT under a change of unit, the bundled example: the three values (2.7, 13.3 and 13.8 ppm) are those of the conversion `Z * 1e-3`, the real and the imaginary arrays each multiplied by 0.001, and each is the larger change of the two parts; the moves of the predicted impedance (1.1 × 10⁻⁸ and 4.1 × 10⁻⁸ Ω) are the largest over the two fitted parts. On one and the same stack the change is 0 to 14 ppm, depending on the last bits of the input: dividing by 1000 instead gives 9.7, 2.0 and 9.7 ppm on the same three stacks, a factor that is a power of two gives exactly 0, and the spectrum multiplied by 1 + 2⁻⁵² gives 1.6 to 11.1 ppm. The values do not rank the stacks.
- The slow test of the default Bayesian run: "seeds 1 to 5 give 1.0040 to 1.0085, median 1.0068, on both" holds on Windows. On Linux seeds 1 to 5 give 1.0051 to 1.0072, with the same median.

The sentence on the GUI test ("The chain that stopped had 51 to 67 (60 seeds) ... seed 1 (60 capped)") is also made precise: over 240 seeds a chain has 42 to 74 capped trajectories, in 5 of them neither chain exceeds 50, and seed 1 has 59 and 60.

## 2.5.3 (2026-12-12)

This release answers the independent test report of 11 December 2026 on version 2.5.1. Fitted results on existing inputs are unchanged: the golden outputs, the legacy-equivalence tests and the analytic recovery tests all pass without any reference being re-recorded.

**Fix: collocation grids are bounded.** A spectrum whose frequencies lie very close together used to make pyDRTtools build a collocation grid of hundreds of thousands of nodes (18,430 nodes and 2.5 GiB for one matrix in the report's example), and the operating system killed the process. Now no collocation grid may have more than 2000 nodes. This covers the default grid continued by `tau_extension`, the measured grid, a `tau_grid` passed to the API, the GUI's Custom range and `--tau-grid`.

- A run whose grid would be larger stops at once, before any matrix is built, with an `EISInputError` (an `OptionError` for a `tau_grid` that is too long). The message gives the node count, the mean spacing, the size of one dense matrix and a bounded `tau_grid` to use instead, and says when the measured band itself is too narrow to resolve the DRT.
- A batch records the error for that spectrum and goes on. When only the grid comparison of a run would exceed the limit, the comparison is skipped with a note and the fit is returned.
- The GUI shows the message in the Effective epsilon field, and its proposed Custom range always stays within the limit. Grids are never coarsened silently.
- Fits of 2001 to about 3000 nodes that finished in 2.5.2 (in 30 s to 2 min) are now refused, with a bounded grid proposed instead.
- The constant `pyDRTtools.options.MAX_CUSTOM_TAU_NODES` is renamed `MAX_COLLOCATION_NODES` (still 2000), with no alias. Scripts that import the old name must change. New functions `spectrum.collocation_node_count()` and `spectrum.require_collocation_size()` count or check a grid without building it.

**Fix: units of figures exported before a fit, of the envelope dialog and of batches.** A figure exported before any fit recorded `impedance_unit: "Ω"` in its PNG metadata and `.metadata.json` sidecar even for an area-specific spectrum (Ω cm²). It now records the unit of the imported spectrum; after a fit, the run's unit is recorded as before. If you rely on the metadata of figures exported before a fit with an earlier version, check the unit against the original spectrum.

- The envelope review dialog states the estimated noise in the unit of the Known σ_n field (`Ohm` or `Ohm cm²`) instead of always Ω. The number is unchanged.
- In batches, each item records the unit of its file (`BatchItemResult.impedance_unit`), also when the run failed after the file was read.
- `io.export_figure` and `io.export_metadata` accept an optional `impedance_unit=` for figures of data only.

**New warning: unmodelled inductive tail.** The DRT cannot be negative, so a fit without a series inductance cannot follow the positive Z″ of cable or winding inductance at high frequency. The GUI starts at "Fitting w/o Inductance", as MATLAB DRTtools does, while the API defaults to `induct_used=1`. Such a run used to finish with status `ok` and no warning even when it missed the data almost entirely (a ZARC with 20 µH in series left a 99.5 % residual).

- A Simple, Bayesian or peak run without inductance now raises a `UserWarning` when the spectrum has an inductive tail: at least 4 points with Z″ ≥ 0 at the high-frequency end, rising with frequency. The warning gives the number of points and suggests "Fitting with Inductance" (`induct_used=1`) or "Discard Inductive Data" (`induct_used=2`). A few noisy points above zero do not trigger it. Among the bundled spectra it fires on `LIB_data.txt`, `LIB_data_2.txt` and `data_1.csv`.
- The GUI summary line and Details now show whether L was fitted, left out or its points discarded (and how many), the fitted L, R∞, λ and the relative residual ‖fit − data‖/‖data‖. BHT runs show their own L₀ and R∞. The residual is shown, not judged.
- `pyDRTtools.io.series_terms(result)` and `SimpleResult.relative_residual` give these values in scripts. The GUI default is unchanged.

**Boundary warnings and peak fits say only what was observed.** When the DRT peaks, or has not decayed, at the fast limit of the measured band, `1/(2π f_max)`, the warning used to say that "the fast process lies at or beyond it". It now reports what the grid comparison measured: how far the fastest peak moved and how R∞ changed when the grid was continued. It then names three possible causes without choosing one (a broad relaxation tail, truncation of the measured band with resistance moved into R∞, or an unresolved fast process); only a measurement to higher frequencies tells them apart. In the report's example, two broad ZARCs with φ = 0.4 and no process near 0.1 µs, the old message reported a fast process that was not there.

- The comparison's numbers now appear in this warning even when they are too small to grade.
- The note on resistance slower than the band no longer presumes a diffusion or blocking element.
- Peak analysis records where each Gaussian was seeded: `seed_origin` is `"drt_maximum"` or `"residual"`, in `peak_table()`, the `_peaks` export, the sidecar's `peaks` and the GUI Details.
- The relative L2 error of a peak fit is labelled as measured against the ridge DRT. A close fit to that curve does not show that overlapping processes were separated (see Accuracy in the peak guide).

**Which λ rule ran.** With the default mGCV, λ is often chosen by the blocked K-fold one-standard-error fallback; in the 2.5.1 test report this happened in 61 of 80 runs. The summary line, the top of the GUI Details and each file's line in the batch output now say so in words, as in "lambda = 0.001 (blocked-kf-1se, by fallback from the requested mGCV, which selected 2.19727e-06)", followed by the reason. A run that kept its selector names only that one.

- A new "Peak sensitivity" line counts the DRT peaks at λ/10, λ and 10λ and names each peak that moves or vanishes. In scripts, `result.ridge.lambda_summary()` gives the same text.
- `fallback_on_boundary=False` turns the fallback off. The lambda-selection guide shows with two Boundary20 cases that a run without warnings can still miss a weak process.

**New: ZPlot / ZView `.z` files.** pyDRTtools now imports `.z` files (also `.Z`) in the API (`load_eis_file`, `EIS_object.from_file`), the GUI's Import dialog and `pyDRTtools batch`. Files written by Scribner's ZPlot (the `ZPLOT2 ASCII` settings block ending at `End Comments`, or the ZPlotW layout) are read by the names in their column header: Z′ and Z″ come from `Z'(a)` and `Z''(b)`, never from the amplitude and bias columns that follow the frequency. Other `.z` files are read like TXT files; without a header they must have exactly three columns (frequency, Z′, Z″). A `.z` file with more unlabelled columns, or a ZPlot header that names no impedance columns, is refused with an error rather than read by guesswork. This follows the request in pull request 27 by @YegorBeskopylny, which this implementation supersedes.

**Changes to saved files that scripts may notice.** All are additions; existing columns and rows keep their positions.

- `batch_summary.csv` and `failures.csv` have four new last columns: `impedance_unit`, `inductance_mode`, `discarded_inductive_points` and `relative_residual`. BHT rows now fill `resistance` and `inductance` with their R∞ and L₀.
- The `_peaks` table has a new last column, `seed_origin`. It holds text, so scripts that read that table as all-numeric need a change.
- In the exported DRT table (CSV and TXT), the third cell of the `R` row now gives the unit (e.g. `R,0.1118,Ω cm²`) and that of the `L` row whether L was `fitted`, `excluded` or `discarded`. These cells used to be empty. The EIS fit table is unchanged; its unit, L and R∞ are in the `.metadata.json` sidecar.
- Sidecars gain `inductance_mode`, `discarded_inductive_points` and `relative_residual` in their diagnostics.
- `LambdaSelection.describe()` words a fallback differently (see above). Code that parsed the old `(blocked-kf-1se; mGCV selected …)` text must be updated.

**BHT unit invariance (re-checked).** The report found a 4.4 ppm change of σ_β after converting Ω to kΩ and back. 2.5.3 does not change the BHT. On the report's example it gives 4.22 ppm (largest change of the predicted impedance 3.6 × 10⁻¹⁰ Ω) with the minimum versions and 0.14 ppm (1.2 × 10⁻¹¹ Ω) with NumPy 2.5.5 and SciPy 1.18.1, with σ_λ at the limit in both units, the same values as 2.5.2. The eight unit-invariance tests pass on both stacks.

**Tests.** New regression tests for every finding of the report and for the sequences reported in GitHub issues 14, 15, 18, 20, 21, 22, 23 and 26. The tests that need real worker processes for parallel Bayesian chains are now skipped, naming the error, on hosts that cannot start them, such as the sandbox of the test report; elsewhere they now fail if the chains run serially or if a cancelled run leaves workers alive. `pytest --refuse-worker-processes` runs the suite as on such a host.

**Docs.** The pretreatment guide has a worked battery example with an inductive and a Warburg tail, fitted unchanged, with L fitted and on a frequency window, including BHT scores and what each choice assumes. The τ-convention page opens with a direct answer to "τ = 1/f or 1/(2πf)?", and the manual no longer says that pyDRTtools uses τ = 1/f. The Bayesian guide states what the credible band is conditional on. The contributing guide explains the import-path trap of a checkout folder beside an editable install. The README links point to the repository's `master` branch.

**Verified on Windows only.** This release was tested on Windows 11 with Python 3.12, NumPy 2.5.5, SciPy 1.18.1 and PyQt5 5.15.11 (offscreen): the full test suite including the slow tests, the golden comparison, the GUI and command-line smoke tests, and an installed wheel in a fresh environment. The tests without slow and GUI tests also ran with the minimum versions NumPy 1.26.0 and SciPy 1.16.2. Linux, macOS, Python 3.13 and 3.14, the Windows installer, and a real display (including 4K, issue 17) were not tested for this release. In particular, real parallel sampling on Linux and macOS and the BHT unit check on the report's Linux stack (NumPy 2.3.5, SciPy 1.17.0) remain to be run.

**Correction (2026-12-14).** Two statements above are corrected here; the text above is left as it was published.

- "18,430 nodes and 2.5 GiB for one matrix in the report's example), and the operating system killed the process": the 2.5 GiB (and the 253 GiB of the narrowest band, 184,216 nodes) are *estimates*, 8 (N + 2)² bytes for one dense matrix. The independent test report's probes stopped after building the one-dimensional grid; they allocated no such matrix, measured no peak memory, and the report records no killed process.
- "a ZARC with 20 µH in series left a 99.5 % residual": this is the residual of the 65-point example on a regular grid, 1 MHz to 0.01 Hz, λ = 1e-3 (0.995150, the example of the user guide). The example of the 2.5.4 notes, the same circuit with the second frequency 0.01 % below the first, leaves 0.995925 (99.59 %).

## 2.5.2 (2026-12-08)

**Fix: BHT boundary check.** In 2.5.1, when the fit with σ_λ at the upper end of its search failed to converge, the BHT reported the run as bounded by the data (`sigma_lambda_at_limit = False`). The result could then depend on the impedance unit. Now the endpoint fit is retried from the five starting points.

- `optimizer_diagnostics` gains `sigma_lambda_limit_status`: `"at_limit"`, `"interior"`, or `"undetermined"`. `"undetermined"` raises a `RuntimeWarning` and keeps the fit inside the search.
- `export_metadata` records the status of the real and imaginary parts.

**Fix: round-off in the BHT marginal likelihood.** 2.5.1 lost the prior σ_β on the null space of a derivative penalty when σ_λ lay many decades below σ_β. The evidence was then flat in σ_β, and a fit could end in a false optimum (seen on a synthetic problem with NumPy 1.26 and SciPy 1.16). The evidence is now evaluated in the eigenvectors of the penalty matrix, where that term is exact.

- On the bundled measured and noisy spectra the hyperparameters move by at most 1.3e-4 and the scores by at most 1.3e-5; no boundary status changes. On noise-free spectra, whose evidence is flat along σ_β, the scores move by up to 2e-3.
- A BHT run is about 1.8 times faster.

**Tests.** Fixed tests that failed on the declared minimum versions (NumPy 1.26, pytest 7.3.2), on Qt-free installs, or on other BLAS builds. Exact-zero and hyperparameter tolerances are now derived from the computation. The BHT reference outputs were re-recorded. The test that compares `.github/minimum-constraints.txt` with `pyproject.toml` is skipped in a copy without `.github`.

**Docs.** Corrected the example scores and the drift example in the BHT method page, and described how the evidence is computed.

**Verified on Windows only.** This release was tested on Windows 11 (Python 3.12) with NumPy 2.5.5 and SciPy 1.18.1, and with the minimum versions NumPy 1.26.0 and SciPy 1.16.2. Linux and macOS were not re-run for this release.
