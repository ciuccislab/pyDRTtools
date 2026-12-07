# Changelog

## 2.4.6 (2026-12-02)

2.4.6 is 2.4.5 tidied for release. The options and the public API are those
of 2.4.5, but for `compare_grids`. So are the λ, DRT and R_inf of every run
on the default grid, the legacy grid or a custom `tau_grid`; a GCV, mGCV or
rGCV run (Simple, Bayesian or peak analysis) under
`fallback_on_boundary="auto"` on another `tau_extension` of the grid
`tau = 1/(2 pi f)` can select another λ (below). Import and
export messages, the grid notes of area-specific data, the documentation
and the tutorial change as listed below.

### Fixed

- **Unit of `--sigma-n` and two docstrings.** The help of `--sigma-n` now
  says that the value is in the impedance unit after the import's conversion
  (Ω, or Ω cm² for area-specific data) and is not converted itself. The
  docstring of `load_eis_file` no longer says that the values are not
  converted: it names the conversion of prefixed and area-specific units and
  the unit on one column taken for both. The parser of `--sigma-n` no longer
  calls its comma form that of the GUI, which separates the two sigmas with a
  semicolon.
- **An export over a read-only or locked file leaves no backup behind and
  names the file.** Over a file with the Windows read-only attribute, an
  export left a read-only `.<uuid>.bak` beside it, because the backup copies
  the attribute and its removal failed silently; the backup is now made
  writable before it is removed, so the folder keeps only the earlier export.
  The message says that such a file is read-only (clear the attribute or
  export under another name) instead of asking to close it in Excel. A locked
  `_peaks` companion is named in the error instead of the main table. When a
  backup cannot be put back after a failed export, the error now ends with
  "The previous `<file>` is kept as `<backup>`; rename it back."
- **The fit export of MATLAB DRTtools 2.1.3 is refused as what it is, and a
  stray `metadata.json` no longer sets the unit of the advice.** Such a file
  (`#` comment lines, then the header `observation_frequency_hz,
  mu_Z_re_ohm, mu_Z_im_ohm, …`) failed with a generic error that called its
  header "not a header"; it is now refused, CSV or TXT, with the renaming
  advice of a pyDRTtools EIS fit export and the unit of its
  `# impedance_unit:` comment, as 2.1.3 writes `_ohm` in the names even for
  Ω cm² data. The refusal of a pyDRTtools EIS fit export takes the unit from
  the `metadata.json` of the folder only for the tables of a batch item
  (`drt.csv`, `eis_fit.csv`, `drt_peaks.csv`); an unrelated `metadata.json`
  beside a standalone export whose sidecar was deleted made it advise
  `Zreal (Ohm cm^2)` for a fit in Ω.
- **The grid warnings and notes give resistances in the unit of the data.**
  For an area-specific spectrum (`impedance_unit` "Ω cm²") the band-limit
  sentence, the grid comparison, the `R_inf` spread over lambda and the note
  of a DRT that is zero to working precision quoted them in "Ohm"; they now
  say "Ohm cm²", as the GUI does. The values, and which warnings and notes
  appear, are unchanged, and so is every text of Ω data.
- **Extending the default grid no longer switches off the legacy-grid test
  of `"auto"`.** The test, which asks `blocked-kf-1se` when a GCV, mGCV or
  rGCV selection lies on the lower end of its interval on the legacy grid
  `tau = 1/f`, was made on exactly `tau_extension=(0, 0.8)`. Any other
  extension of `tau = 1/(2 pi f)` kept the interior λ that the stopgap exists
  to replace. For example, mGCV on `LIB_data.txt` kept 1.7e-5 with
  `(0, 1.8)`, the extension that the grid diagnostics suggest on
  `LIB_data_2.txt`. That is 59 times below the 1e-3 of the default grid, with
  9 DRT peaks instead of 6. It also kept 2.4e-6 with `(1, 0.8)`, and
  `data_1.csv` kept 2.4e-6 with `(0, 1.8)`.
  `lambda_selection.tests_legacy_lower_end` now holds on every grid of
  `tau_mode="1/(2pi f)"` without a `tau_grid`. Those runs fall back to the
  `blocked-kf-1se` λ of their own grid: 2.5e-3 and 1e-3 on `LIB_data.txt`,
  1.6e-3 on `data_1.csv` and 4.0e-5 on `LIB_data_2.txt` with `(0, 1.8)`.
  Bayesian and peak-analysis runs select λ the same way and change alike: on
  `LIB_data.txt` under mGCV from 1.7e-5 to 2.5e-3 with `(0, 1.8)` and from
  2.4e-6 to 1e-3 with `(1, 0.8)`. The verdict of the legacy grid depends
  only on the spectrum and the selector, not on the grid of the run:
  - On white-noise controls (Boundary20 C01, C03 and C18 at SD 0.001 to
    0.05 Ω; 144 runs per grid) the test fires at SD 0.001 Ω only, on
    `(0, 0)`, `(0, 0.8)` and `(0, 1.8)` alike.
  - On the Boundary20 study under mGCV it changes C13 only on `(0, 0)` and
    `(0, 1.8)` (3.7e-7 and 5.8e-7 to 6.3e-7, still recovered), and 11 of the
    13 gap targets are recovered on each grid.

  Unchanged:
  - The default grid.
  - The legacy grid and every other grid of `tau = 1/f`, which keep the rule
    of the lower end alone, as 2.4.3 did.
  - A custom `tau_grid`.
  - kf, `fallback_on_boundary=True` and `False`.
  - The golden results.
- **`pyDRTtools batch` with its output redirected on Windows no longer ends
  with a `UnicodeEncodeError`.** Output into a file or a pipe is encoded with
  the ANSI code page, often with the error handler `surrogateescape`, which
  the CLI left as it was. A file name with a Greek or CJK letter, or a
  warning that writes Ω, then ended a finished batch with a traceback and
  exit code 1. Such characters are now printed as escapes (`\u03a9`), as
  they already were under a strict handler.
- **A run whose `impedance_unit` is not a string completes again.** A
  spectrum whose `impedance_unit` a script set to a number, such as `5`,
  stopped the run with an `AttributeError` from the unit of the grid notes;
  the notes now quote such data in Ohm, and the run is that of the spectrum
  with its unit untouched.

### Changed

- **Version 2.4.6** in the package, `CITATION.cff`, the user manual and the
  Windows installer notes.
- **The tutorial notebook prints every quarter of a parallel Bayesian run,
  writes the documentation figures only on request and shows the peak
  table** (testing and tutorial suggestions). The progress callback
  printed one line for 3 or 5 parallel chains of 300 draws, which report
  only as each chain finishes; it now prints a line when a finished chain
  reaches a new quarter, and the four quarter lines of a serial run as
  before. The λ-selector comparison runs `re-im` only when `DATA_USED` is
  the combined data, as `re-im` refuses a single impedance part. The two
  figures in `docs/figures/` are written only with `WRITE_DOC_FIGURES =
  True` in the first cell; the notebook still shows them. The peak-fitting
  cell ends with `peaks.peak_table()`.
- **A unit on one impedance column only warns when it converts both**
  (assessment item 3). The rule stays: `Zreal (mOhm), Zimag` is read with
  both columns in mΩ and converted to Ω, as before. When the unit is prefixed
  or area-specific (`mOhm`, `kOhm`, `Ohm cm2`, `mOhm cm2`, …), the import now
  raises a `UserWarning` that names the column with the unit and the one
  without, says what was applied to both, and asks for the unit on both
  columns or on neither; a column in Ω whose neighbour says mΩ came in 1000
  times too small without a word. A plain Ω on one column, and a unit on
  both, stay silent. The GUI shows the warning in its import-warning box, and
  a batch item records it in the `warnings` column of `batch_summary.csv`.
- **`compare_grids` skips the grid comparison of its continued run**
  (assessment item P3-4b). That run made a comparison of its own, on a grid
  continued once more, which `compare_grids` never used: it compares the two
  runs itself. The continued run now has `grid_check=False`, so its
  `grid_sensitivity` is `None` and it carries no grid comparison note or
  warning. Its edge warning no longer carries the grid comparison sentence,
  and its `suggested_tau_extension` can differ from that of a standalone run
  with the same options, where a comparison graded "warning" flags the fast
  end. `compare_grids` makes 3 assemblies and 7 solves instead of 4 and 8
  (Boundary20 C06 at λ = 1e-3). The first run, its λ, DRT and R_inf, and
  `sensitivity` are unchanged, bit for bit.

### Added

- **`progress_callback` in `compare_grids`.** Passing it raised
  `OptionError: Unknown RidgeOptions option 'progress_callback'`. It now
  receives the events of the first run, then those of the second, whose
  counters start again; returning `False` cancels either run with
  `CancelledByCallback`, as in `run_simple`.

## 2.4.5 (unreleased)

2.4.5 is 2.4.4 tidied for release, with the fixes of a review against the
Boundary20 study and the verification report of 2.4.3. The options and the
API of the package root are those of 2.4.4, and so are the λ, DRT and R_inf
of every run that 2.4.4 completes; a Simple run with inductance that failed
under Intel MKL now completes. Messages, notes, exports, the GUI, the
Boundary20 report script and the tutorial change as listed below.

### Fixed

- **τ grid extension after `Custom range` (GUI).** Choosing `τ = 1/f
  (legacy)` after `Custom range` kept the `0; 0.8` of the default grid, so
  the runs used `1/f` continued 0.8 decade toward slow times instead of the
  legacy grid; choosing `τ = 1/(2πf)` that way after `τ = 1/f` kept `0; 0`.
  `Custom range` in between now leaves the extension to the grid chosen
  before it, which the next grid replaces as when it is chosen directly.
- **Tooltip of Extend τ grid (GUI).** A run flagged by a DRT that has not
  decayed at the fast end, with no peak there, offered the extension with
  "The DRT peaks near an end of the τ grid"; the tooltip now reads "The DRT
  peaks near an end of the τ grid or has not decayed at its fast end".
- **Simple runs with inductance under Intel MKL.** On a 152-point RC
  spectrum, with `induct_used=1` on either grid, a Simple run failed with
  "The nonnegative least-squares problem has non-finite entries": the factor
  of the penalty from LAPACK `dpstrf` held one non-finite entry under Intel
  MKL 2025 (verification report of 2.4.3). `ridge_nnls.penalty_root` reads
  only the rows of the factor that `dpstrf` defines when it stops below full
  rank, as before, and now checks them: where they are not finite, or the
  rank or the pivots are not valid, it factors the penalty by a symmetric
  eigendecomposition instead. Where the factor is valid, as with OpenBLAS,
  the result is unchanged to the bit.
- **A failed export overwrite left a mismatched pair.** Exporting again
  under the same name while the `.metadata.json` sidecar was held open by
  another program stopped with "Could not write JSON output", but the table
  already held the new fit and the sidecar the old one (verification report
  of 2.4.3). `export_drt`, `export_eis` and `export_figure`, and so the GUI
  exports, now write the table or PNG, the peak companion and the sidecar as
  one unit (`io.write_together`): all go to temporary names in the target
  folder first and only then replace their targets, each after a backup.
  When a replacement fails, the files already replaced get their backups
  back, a file new to the folder is removed again, no temporary or backup
  file is left, and the same `ExportError` is raised, with its message
  unchanged. `export_batch` writes the files of one item, and
  `batch_summary.csv` with `failures.csv` (or the removal of a stale
  `failures.csv`), the same way. The undocumented helpers `io.atomic_path`,
  `io.write_table` and `io.write_peak_companion` give way to
  `io.write_together`, `io.table_writer` and `io.peak_companion_writer`;
  the three old names still work and raise a `DeprecationWarning`, and will
  be removed in a later release. `io.write_json` stays.
- **The message for impedance columns in different units.** A header such
  as `Zreal (mOhm), Zimag (Ohm)` is still refused, but the message no
  longer proposes to "remove the units from the header": removing them only
  read Z′ 1000 times too large (verification report of 2.4.3). It now says
  that removing the units converts nothing and how to bring both columns to
  one unit, built from the units of the file: "divide the mOhm column by
  1000 and label it Ohm", "multiply the kOhm column by 1000 and label it
  Ohm", "divide the mOhm cm² column by 1000 and label it Ohm cm²". For an
  impedance against an area-specific one it names the electrode area
  instead of a factor; for a unit that is not one of impedance it asks to
  label both columns with the unit of their values.
- **Unit of Known σ_n (GUI).** After an import that converts to an
  area-specific unit the label read `Known σ_n / Ohm` while R_inf read
  `R_inf / Ohm cm²` (verification report of 2.4.3). The runs read the value
  in the unit of the spectrum after the conversion, so the label now shows
  that unit as the R_inf label does (`Known σ_n / Ohm cm²`), and the
  tooltips of the label, the field and **Externally justified** say it.
  When the import converted, they also say that the value is not converted
  and by what to multiply a value noted in the unit of the file (0.001 for
  mΩ cm²). The value is sent as typed, as before.
- **A wrong statement about MATLAB DRTtools in the 2.4.3 entry.** It said
  that DRTtools 2.1.3 converts no impedance unit and carries the unit as a
  label; 2.1.3 converts mΩ cm² to Ω cm² numerically (verification report of
  2.4.3). The sentence in the 2.4.3 entry is corrected; no page of `docs/`
  or of the manual made the claim.

### Changed

- **Version 2.4.5** in the package, `CITATION.cff`, the user manual and the
  Windows installer notes.
- **The 2.4.4 entry below is shorter.** Its Tests section now says what the
  tests cover instead of listing every test that was renamed or updated
  during development.
- **Importing a table that pyDRTtools exported.** The CSV and the TXT of
  **Export > EIS fit** were refused as a header without impedance columns
  (CSV) or a row of two columns (TXT), which did not say what the file was
  (verification report of 2.4.3). Reimport stays unsupported: the fitted
  spectrum is the model of a run, not a measurement, and the table does not
  carry its impedance unit. `load_eis_file`, the GUI's **Import**, `run_*`
  on a path and the batches now recognize a DRT export, an EIS fit export,
  a peak companion and the tables of a batch item by their metadata rows,
  and refuse them with a message that names the table and says to import
  the measured spectrum. For an EIS fit export the message also says how
  to make a spectrum of its columns `freq`, `mu_Z_re` and `mu_Z_im`, with
  the unit that its metadata records (`Zreal (Ohm cm^2)`, `Zimag (Ohm cm^2)`
  after an area-specific import). Every file that was read is read as
  before: only the message of a refused file changes.
- **A fast peak at the band limit is said to be unresolved.** On a grid that
  reaches `1/(2πf_max)`, such as the default grid, the note of the grid
  comparison now adds one sentence when the fastest peak of the run lies
  within the edge-peak reach of the fastest collocation time
  (`GridSensitivity.fast_peak_tau`) and stands for at least 0.7 % of the
  polarization resistance (`GridSensitivity.fast_peak_share`, new;
  `grid_diagnostics.BAND_LIMIT_PEAK_MIN_SHARE`): the peak lies at the
  fastest time the data constrain, so its position is set by the
  regularization and the end of the grid as much as by the data, and a
  smaller λ, or at a fixed λ also an automatic λ selection, may resolve it.
  On the Boundary20 cases C10 and C12 to C14 at λ = 10⁻³ the 0.1 Ω target at
  2.5 µs peaks at 1.64 to 1.66 µs, stands for about 1 %, and gets the
  sentence. The first-node ripples of the bundled spectra stand for at most
  0.44 % (`1ZARC.csv` 0.07 %) and get none. It stays a note.
  `grid_diagnostics.grid_sensitivity_message` takes `fixed_lambda`, and
  `band_limit_peak_sentence` is new there.
- **The warning of a fast end at the band limit says what the data do not
  determine.** Its closing sentence now reads "the fast process lies at or
  beyond it, so the data determine neither R_inf nor the position of the
  fastest peak" ("nor the fast end of the DRT" when the DRT has not decayed
  there, without a peak), before the trade against R_inf of a longer grid.
  On Boundary20 C19 (10 Ω at 1 µs, λ = 10⁻³) R_inf is 5.6 Ω for the true
  2 Ω. `grid_diagnostics.band_limit_sentence` takes `peak`.
- **`scripts/boundary20.py` scores by the study's own rule.** It counted a
  target as recovered when the counted maximum of `out_tau` nearest the true
  time lay within 0.1 decade. Its status column (`status`) now follows the
  rule of the Boundary20 protocol: the local maxima of the model, evaluated
  from its coefficients on a grid of 2000 points per decade, with a
  prominence of at least 1 % of `R_target * epsilon / sqrt(pi)` and inside
  the target's catchment (bounded by the geometric midpoints to the
  neighbouring true times), make the target `unresolved` (none), `multiple`
  (more than one), `recovered` (one within 0.1 decade) or `displaced`. New
  columns give the time of the highest of them over the true time
  (`time_ratio`) and the resistance of the model in the catchment, its
  Gaussians integrated exactly (`catchment_area`,
  `catchment_area_error_percent`); the nearest-maximum ratio stays as
  `target_peak_ratio` with `nearest_recovered`, which replaces `recovered`.
  The summary counts by the study's rule and shows the nearest-maximum
  count in brackets where it differs: of the 13 gap targets, 0, 7 and 7 (8)
  are recovered at λ = 10⁻³ on the legacy grid, the default grid and `"1/f"`
  extended by `(1.5, 1.5)`, and 0, 11 and 11 at λ = 10⁻⁵ and under mGCV.
  On the legacy and the 1.5-decade grids the statuses agree with all 80 of
  the study's case summary. The helpers are `study_status`,
  `study_candidates`, `catchment_area` and `target_catchment` of
  `tests/boundary20.py`.
- **The tutorial notebook sets its options in its cells** (tutorial
  suggestions of the 2.4.3 testing). A settings cell below the imports holds
  the basis and its width, the impedance part to fit, the inductance
  treatment, the derivative order and λ, a fixed value or a selector with
  its interval and whether the interval may widen; every example takes the
  settings that apply to its method, and the batch (piecewise-linear
  basis), the Bayesian band (λ of mGCV) and the measured spectrum (fitted
  inductance, mGCV) name the setting they change in their own cell. The
  measured-spectrum example sets the file, the sign convention of its
  imaginary column, Simple or Bayesian, the fast and slow grid extensions,
  a second grid to compare against, a custom `tau_grid` and the density of
  the plotted DRT, and prints each run's notes and warnings. Plot titles are
  built from each result's `lambda_selection` ("λ = 1e-4 (custom)", with the
  requested and the effective method after a fallback) instead of a
  hard-coded λ. The peak-fitting cell sets `N_peaks`, the mode and the
  detection thresholds and prints each fitted relaxation time next to the
  nearest ZARC time constant; the Bayesian cell sets the sampler, the draws,
  the burn-in, the chains, the seed and the credible level, which the
  summary and the legend show, and prints its progress through
  `progress_callback`. Its default run is shorter: 300 draws per chain, 100
  discarded, instead of 600 and 100. No dependency is added.

## 2.4.4 (unreleased)

2.4.4 answers the Boundary20 study (24 November 2026): 20 sums of RC
elements from 100 kHz to 1 Hz, 13 of which place a process between
`1/(2πf_max)`, the fastest time the data constrain, and `1/f_max`, the first
node of the default grid of 2.4.3, where it piled up at that node, often
without a warning.

**On the default settings** every Simple, Bayesian and peak run changes: the
default collocation grid is now `tau_mode="1/(2pi f)"` with
`tau_extension=(0, 0.8)`, nodes at `1/(2πf)` continued 0.8 decade toward
slow times. BHT runs keep the grid `1/f` and their 2.4.3 scores. On the
default grid `fallback_on_boundary="auto"` falls back where 2.4.3 fell back,
through a stopgap that makes an interior GCV, mGCV or rGCV selection
again on the legacy grid: under mGCV the bundled battery spectra
`data_1.csv`, `LIB_data.txt` and `LIB_data_2.txt` take the `blocked-kf-1se`
λ of the default grid, 4.0e-4, 1e-3 and 1e-5 (2.4.3: 1.6e-4, 2.5e-4 and
1.6e-5). Of the 13 gap targets the default grid recovers 7 at λ = 10⁻³ and
11 under mGCV, where 2.4.3 recovered none.

**On the legacy grid**, `run_simple(path, **pyDRTtools.LEGACY_GRID)`, that is
`tau_mode="1/f", tau_extension=(0, 0)` (`--tau-mode '1/f' --tau-extension 0 0`;
**τ = 1/f (legacy)** with the extension `0; 0` in the GUI), λ, DRT and R_inf
are those of 2.4.3 with the same options, bit for bit on every bundled
spectrum under the API defaults (mGCV, with inductance) and the GUI start-up
choices (λ = 10⁻³, no inductance), with two exceptions: `"auto"` refuses a
`blocked-kf-1se` λ that lies on the upper end of its widened grid or above
`lambda_interval`, and keeps the lower-end selection (Boundary20 C07 and C19
under mGCV: 1e-8 instead of 1e8); and a Simple or peak run with a basis too
broad for its grid, which 2.4.3 refused with `EISInputError`, completes with
a warning.

**More runs warn** with a `CollocationGridWarning`. Beyond the warnings of
2.4.3, on the bundled spectra under the API defaults and the GUI start-up
choices:

- on the legacy grid, a DRT that has not decayed at its fastest collocation
  time on `2ZARC0.csv` to `2ZARC5.csv` and their `_truth` copies under both
  sets of options (fast shares 5.6 % to 10.3 %) and on `2XZARCequal.csv`
  under the GUI choices (7.1 %); the grid comparison on `2XZARCequal.csv`
  under the API defaults; and the λ fallback beside a flagged fast end on the
  `_truth` copies and on `data_1.csv`, `LIB_data.txt` and `LIB_data_2.txt`
  under the API defaults. `1ZARC.csv`, `1ZARC_exact.csv`, `negami_data.txt`
  and `zarc_data.txt` warn as in 2.4.3. Of the Boundary20 fits at λ = 10⁻³,
  C10, C12 to C14 and C17 now warn;
- on the default grid, a fast end that has not decayed on `2ZARC3.csv`
  (5.3 %) and `2XZARCequal.csv` (6.7 %) under the API defaults and an edge
  peak at the fast end of `2XZARCequal.csv` under the GUI choices, each
  saying that the process lies at or beyond `1/(2πf_max)`, which the default
  grid reaches already; and an edge peak at the slow end of `LIB_data_2.txt`
  (64.7 s) under the API defaults, because its fallback λ is smaller (1e-5
  instead of 1.6e-5) and moves the peak to 0.199 decade from the slowest
  node, inside the reach of two basis FWHM (0.202 decade; 63.8 s and
  0.205 decade on the same grid at 1.6e-5, while the legacy grid flags it at
  1e-5 as well). The fast edge peak of the battery spectra
  under mGCV, which 2.4.3 flagged on `1/f`, is gone, and the grid comparison
  is a note there (`1ZARC.csv`, `2ZARC2.csv` and `2ZARC5.csv` under the API
  defaults).

Under a `warnings` filter of `"error"` such a run raises, and a batch item
fails. Most runs now carry notes, chiefly one on the peaks that move when λ
changes tenfold (28 of the 40 runs of the bundled spectra under those two
sets of options on the default grid, 37 of 40 on the legacy grid), and the
GUI status bar then keeps its summary and adds "notes in Details" (a run
with warnings keeps it too and adds "warnings in Details", or "warnings and
notes in Details"; up to 2.4.3 it showed "completed with warnings - see
Details." instead). Of the 13
legacy-grid fits of the gap targets at λ = 10⁻³, 2.4.3 ran six without a
warning or a note; one remains, C11 (0.01 Ω beside 10 Ω), below what the
diagnostics see (`scripts/boundary20.py`).

### Fixed

- **Lower-end fallback that erased the DRT.** With `fallback_on_boundary="auto"`
  (the default), a lower-end GCV, mGCV, rGCV or kf selection is no longer
  replaced by a `blocked-kf-1se` λ on the upper end of its widened grid or
  above `lambda_interval`. The held-out loss is then flat because the model
  cannot describe the data, and its one-SE rule had run up through every
  widening. The lower-end selection is kept with its boundary warning, plus
  one `RuntimeWarning`, also in `fallback_reason`, that names the unused λ
  and its grid and points to the grid diagnostics, `tau_extension` or a fixed
  λ. On the reviewer's case C07 of the Boundary20 study (a 10 Ω RC at
  1.6 µs; mGCV on the `1/f` grid), λ was 1e8 with three warnings, a DRT area
  of 1.9e-5 Ω and a relative impedance error of 15.0 %; it is now 1e-8, with
  an area of 3.3 Ω and an error of 10.9 % (C19 likewise: 10.5 % before,
  8.5 % now). `fallback_on_boundary=True` still takes the `blocked-kf-1se`
  λ; fallbacks inside the interval, as on the bundled measured spectra on
  the legacy grid (unchanged λ) and on C06, are still used.
- **A basis too broad for its grid no longer stops a Simple or peak run.**
  The slow nodes of the default grid come at the step of the frequencies, so
  a closely spaced spectrum gains many (six frequencies 0.04 decade apart get
  twenty), and a Gaussian of `shape_control="Shape Factor"`, `coeff=1.5` on
  six to ten such frequencies, which 2.4.3 fitted on `1/f`, then left
  directions of the coefficients unconstrained to working precision and the
  run raised `EISInputError`. Such a run now completes with one
  `RuntimeWarning`, "The ridge system is ill conditioned: the active data and
  the ... regularizer leave k of n directions unconstrained to working
  precision", which says that the DRT is determined, its coefficients and
  their Gaussian posterior are not, that a Bayesian run refuses the model,
  and names the remedy: the penalty of a smooth basis is positive definite,
  so such a direction adds a DRT of roundoff size, and nonnegative
  coefficients cannot grow along it without bound (reversing the rows changes
  the DRT by about 1e-15 of its peak). This holds on every grid: a Simple or
  peak run that 2.4.3 refused this way on `1/f` completes too (FWHM
  Coefficient 0.17 on 81 frequencies, ten per decade: R_inf 9.99 Ω for 10 Ω).
  Bayesian runs and `suggest_lambda_by_envelope`, which use the posterior,
  and PWL, whose penalties vanish on constant or linear DRTs, still raise.
  `ridge_core.require_proper_posterior` takes `point_estimate`, and
  `simple_run.execute_simple_run` `posterior`, which the Bayesian run sets.
- **The default grid assembles as fast as the legacy grid.** Its matrix `A`
  is Toeplitz although it has more columns than rows: `rbf_kernels` takes
  the Toeplitz path whenever `ln(1/f)` and `ln tau` are uniform with one
  step in one direction, square or not, so the default grid of a uniformly
  spaced spectrum and the refit grid of its comparison (one more decade on
  each side) are assembled from one row and one column of integrals, equal
  to the panel quadrature to 2e-15 of the largest entry on the bundled
  synthetic spectra. A Simple run of `1ZARC.csv` at fixed λ takes 0.039 s
  instead of 0.099 s (0.066 s to 0.034 s on the legacy grid, whose
  comparison grid gains the same path; 2.4.3 took 0.025 s on this machine
  with the two λ-sensitivity solves). Results change in the last bits only,
  and the goldens of the default grid are recorded again; the measured
  spectra, whose printed frequencies are not uniform to 1e-10 of the step,
  keep the quadrature. The main solution on the legacy grid is unchanged.

### Changed

- **The default collocation grid of the Simple, Bayesian and peak runs is
  `tau = 1/(2 pi f)`, continued 0.8 decade toward slow times.**
  `RidgeOptions`, `BayesianOptions` and `PeakOptions` default to
  `tau_mode="1/(2pi f)"` with `tau_extension=(0, 0.8)`
  (`options.DEFAULT_TAU_MODE` and `options.DEFAULT_TAU_EXTENSION`), and so do
  the GUI at start-up and `pyDRTtools batch`. `BHTOptions` keeps the legacy
  grid (`options.BHT_TAU_MODE`, `options.BHT_TAU_EXTENSION`, `"1/f"` and
  `(0, 0)`), and BHT runs give the scores of 2.4.3: on the nodes `1/(2 pi f)`
  BHT tells a Kramers-Kronig consistent spectrum from an inconsistent one
  much less well, and it resolves L_0 about ten times less precisely. For an
  exact ZARC against the same spectrum with `Z''` halved, `s_HD_re` is 0.77
  and 0.11 on `1/f`, 0.61 and 0.42 on the new default; the node rule, not
  the extension, causes it. The grid starts at `1/(2 pi f_max)`, the fastest time
  the data constrain, and reaches as far toward slow times as the former
  default, the legacy grid `tau_mode="1/f"`, `tau_extension=(0, 0)`, which
  stopped 0.8 decade short of it: a process between `1/(2 pi f_max)` and
  `1/f_max` piled up at its first node. On the 13 Boundary20 cases with their
  target in that gap (study options, peak within 0.1 decade), the legacy grid
  recovers none in any workflow; the new default recovers 7 at λ = 10⁻³ and
  11 under mGCV, as many as the legacy grid extended by 1.5 decades on each
  side by the study's rule (exactly one maximum near the target; 8 at
  λ = 10⁻³ counted by the nearest maximum), with 117 basis functions on 101
  frequencies instead of 161. **Default
  runs change.** On the bundled `1ZARC.csv` (81 frequencies) the grid has 89
  nodes instead of 81 and the DRT 890 output points instead of 810. At the
  GUI start-up (λ = 10⁻³, no inductance) `R_inf` stays 10.0045 Ω and the DRT
  differs by less than 10⁻⁴ of its peak. With the API defaults (mGCV, with
  inductance) mGCV selects λ = 5.44e-4 instead of 5.08e-4, `R_inf` is
  9.970 Ω instead of 10.004 Ω, the peak stays at 0.102 s, and the run raises
  no warning: the grid comparison notes that a refit one decade further
  would move 0.8 % of the polarization resistance (0.425 Ω) past
  `1/(2 pi f_max)`, beyond the measured band, and the first-node maximum by
  0.59 decade.
  On the bundled measured spectra mGCV no longer reaches the lower end of
  its interval: on `data_1.csv`, `LIB_data.txt` and `LIB_data_2.txt` it
  selects 1.8e-7, 2.2e-6 and 3.3e-7 inside it, and its DRT oscillates as at
  1e-8. The legacy-grid test of `"auto"` (below) falls back there as 2.4.3
  did: the default runs take the `blocked-kf-1se` λ 4.0e-4, 1e-3 and 1e-5 of
  the default grid, where 2.4.3 took 1.6e-4, 2.5e-4 and 1.6e-5 on `1/f`
  (largest γ 0.044, 0.019 and 0.057 Ω, against 0.050, 0.023 and 0.055 Ω).
  Their fast ends are no longer flagged; the slow end of `LIB_data_2.txt` is
  (an edge peak at 64.7 s, within two basis FWHM of the slowest node,
  102 s), and its run suggests `tau_extension=(0, 1.8)`: the smaller λ moves
  the peak 0.006 decade nearer that end, into the reach of the criterion,
  which is the same on both grids (the legacy grid flags the peak at
  λ = 1e-5 too).
  The way back is one line, `run_simple(path, tau_mode="1/f",
  tau_extension=(0, 0))`, or `**options.LEGACY_GRID`
  (`--tau-mode '1/f' --tau-extension 0 0`; in the GUI **τ = 1/f (legacy)**
  with the extension `0; 0`); MATLAB DRTtools 2.1.3 defaults to that grid
  (`'reciprocal_frequency'`). What follows the default: a `tau_grid` passed
  with the default `tau_mode` and `tau_extension` replaces them, as before,
  and they are stored as `"1/f"` and `(0, 0)`; since the default `tau_mode`
  cannot be told from one passed, `tau_mode="1/(2pi f)"` beside a `tau_grid`
  no longer raises `OptionError` and is not used; the slow-mass note, which
  exists because the default grid reaches 0.8 decade past
  `1/(2 pi f_min)`, applies on the new default and on the legacy grid, and
  the slow extrapolated fraction warns on any other grid; the `R_inf` spread
  of the λ sensitivity is judged on the new default as on the unextended
  grids, since its extension adds slow times only. `extension_fraction`
  keeps its window `[1/f_max, 1/f_min]`: on the new default its fast entry
  is the share between `1/(2 pi f_max)` and `1/f_max`, no longer zero.
  `EIS_object.tau` stays the measured grid `1/f`. In the GUI, choosing the
  other **τ grid** replaces an extension that still holds the one of the
  grid left (`0; 0.8` for `τ = 1/(2πf)`, `0; 0` for `τ = 1/f (legacy)`),
  importing a spectrum resets the extension to the one of the chosen grid,
  an empty extension field is `0; 0`, and every extension other than the
  default is sent. A Hilbert Transform run uses the BHT default `1/f` while
  **τ grid** and **τ grid extension** are as at start-up, and the grid shown
  once **τ grid** has been changed or another extension entered; its run
  details name the grid. A `tau_grid` beside the default extension of the
  options class replaces it, so `tau_extension=(0, 0.8)` beside a `tau_grid`
  raises `OptionError` for BHT. `pyDRTtools batch` refuses `--tau-grid` beside
  `--tau-mode '1/(2pi f)'` or a nonzero `--tau-extension`. The goldens under
  `tests/golden/` are recorded again on the new default; their BHT cases
  hold the numbers of 2.4.3.

- **A DRT that has not decayed at the fast end of the grid warns.** The
  edge criterion has a second part: a fast end share of at least 5 %
  (`grid_diagnostics.EDGE_LEVEL_MIN_FRACTION`) flags the fast end as an edge
  peak does, peak or not. `edge_peak` is true, `suggested_tau_extension`
  adds the fast extension of a grid short of `1/(2πf_max)`, the λ
  sensitivity solves run, and one
  `CollocationGridWarning` says that the DRT has not decayed at the fastest
  collocation time, with the share and that time, and gives the same remedy
  as the edge-peak warning; a peak and the level at the same end make one
  warning. A process cut off by the grid makes no local maximum when it
  merges with a neighbour or a large λ flattens the DRT: case C17 of the
  Boundary20 study (1 Ω at 2.5 µs next to 10 Ω at 20 µs, λ = 10⁻³ on the
  `1/f` grid) ends at 59 % of its largest coefficient, C06 under mGCV
  (fallback λ 6.3) at 69 %, and C17 under mGCV at 75 %; all three ran
  silently. The slow end share is reported, never flagged: a diffusion or
  blocking tail ends high there, as the slow-mass note already says.
  **Some spectra that ran silently now warn.** Of the bundled ones on the
  legacy grid, the tutorial two-ZARC spectra `2ZARC0.csv` to `2ZARC5.csv`
  and their `_truth` copies warn under the API defaults (mGCV,
  `induct_used=1`) and the GUI start-up choices (λ = 10⁻³, no inductance),
  with fast shares of 5.6 % to 10.3 %; `2XZARCequal.csv` warns under the GUI
  choices (7.1 %; 4.9 % under the API defaults, where the grid comparison
  warns instead), and `LIB_data.txt` under mGCV with `induct_used=0`
  (8.4 %). `1ZARC.csv`, `1ZARC_exact.csv`, `negami_data.txt`,
  `zarc_data.txt` and the battery spectra are not flagged by the level
  under either set of options. On the default grid the level flags
  `2ZARC3.csv` (5.3 %) and `2XZARCequal.csv` (6.7 %) under the API defaults.
  On the `1/(2pi f)` grid a process whose DRT is still high at the first
  node, 1/(2πf_max), warns too: C16 (8.2 %), and a ZARC with φ = 0.9 at
  three times that time (26.5 %).
- **The grid comparison warns, or notes.** At the fast end only: at least
  5 % moved (`GRID_CHECK_WARN_FRACTION`), or at least 0.5 %
  (`GRID_CHECK_NOTE_FRACTION`) with the fastest peak moved by more than 0.1
  decade (`GRID_CHECK_PEAK_SHIFT_DECADES`; maxima from a prominence of 0.2 %
  of the largest γ), raises a `CollocationGridWarning` with the Ohm and the
  share moved, the peak before and after, R_inf before and after and the
  edge-peak remedy, and sets `suggested_tau_extension`, so the GUI offers
  Extend τ grid; 0.5 % alone is a run note. When the edge warning of the fast
  end fired already, its text takes the comparison's numbers before the
  remedy instead of a second warning. **Spectra that ran silently now warn:**
  C10 and C12 to C14 under every workflow on the legacy grid, and of the
  bundled spectra `2XZARCequal.csv` under the API defaults on the legacy grid
  (0.7 % moved, the fastest peak by 0.83 decade). At λ = 10⁻³ on the legacy
  grid the edge warnings of C04 to C09, C15 to C17 and C19 now quote the
  comparison.
  On a grid that reaches `1/(2πf_max)` (the default grid, every `1/(2pi f)`
  grid, `1/f` extended by 0.8 decade or more) the comparison still runs and
  is stored, but its fast end grades at most `"note"`: what the refit moves
  there moves beyond the measured band, traded against R_inf, which does not
  show a grid that is too short. It never warns or sets
  `suggested_tau_extension` there, and its note says what the number means.
  On the default grid at λ = 10⁻³, C10, C12 and C13 (0.74 to 0.78 % moved)
  and C14 (1.5 %, fastest peak moved 0.14 decade) get one note each and no
  warning, and `1ZARC.csv` under the API defaults (0.84 %) a note.
- **A λ fallback beside a flagged fast end says so.** When the selection
  fell back or refused its fallback (`LambdaSelection.fallback` is `"used"`
  or `"refused"`; not when the fallback was `"not applicable"`, too few
  frequencies for blocked validation or no finite held-out loss, which
  leaves no other λ to select) and the fast end of the final fit is flagged (edge peak, end level or a
  comparison warning) on a grid that stops short of `1/(2πf_max)`, the run
  adds one `CollocationGridWarning`: a grid that
  stops short of a fast process also sends GCV, mGCV, rGCV and kf to the lower
  end of the λ interval, so λ should be selected again after the grid is
  extended. λ is not changed. Of the Boundary20 cases under mGCV on the 1/f
  grid, C06, C07, C09, C10, C12 and C13 get it; C01 and C11 do not. Of the
  bundled spectra, the measured ones (`data_1.csv`, `LIB_data.txt`,
  `LIB_data_2.txt`), whose fallback fits peak at the fast end, and the
  `_truth` copies of `2ZARC0.csv` to `2ZARC5.csv`, whose fast end has not
  decayed, get it under mGCV on the legacy grid; on the default grid they
  fall back without it. A grid that reaches `1/(2πf_max)` has nothing left
  to extend on the fast side, and the sentence is not added: on the default
  grid C06 to C09, C17 and C19 fall back under mGCV and are flagged, without
  it.
- **The fast end of the `1/f` grid is extended to the window, not a
  decade.** A flagged fast end of the grid `tau_mode="1/f"` whose fast
  extension is below 0.8 decades now gets `suggested_tau_extension` 0.8 on
  that side (`grid_diagnostics.ANGULAR_GAP_DECADES`, `log10(2π)` = 0.798
  rounded up, so that the whole steps of the grid reach `1/(2πf_max)` at 6,
  10, 20 and 30 points per decade), and the remedy of the warning, and the
  GUI's Extend τ grid button, propose `tau_extension=(0.8, 0)` with the
  reason: the grid then reaches the fastest time the data constrain. Faster
  basis functions trade against R_inf: on C07 at λ = 10⁻³ (true R_inf 2 Ω)
  R_inf is 8.93 Ω on the legacy grid, 2.95 Ω on `(0.8, 0)`, 2.97 Ω on the
  default grid, 1.63 Ω on the `(1, 0)` suggested before and 0.80 Ω on
  `(1.5, 1.5)`. On the Boundary20 cases at λ = 10⁻³ the
  suggestion of C04 to C10, C12 to C17 and C19 changes from `(1, 0)` to
  `(0.8, 0)`; accepted, it recovers the targets of C04 to C09, C15 and C16,
  as `(1, 0)` did, with R_inf closer to 2 Ω on C06 to C09. C19's target,
  1 µs, lies past `1/(2πf_max)`: `(0.8, 0)` does not recover it (R_inf
  5.62 Ω), and that run flags its fast end again; `(1, 0)` did (3.56 Ω).
  **A grid that reaches `1/(2πf_max)` suggests no fast extension.**
  `grid_diagnostics.reaches_band_limit` tells such a grid: its fastest
  collocation time lies at or below `1/(2πf_max)`, or slower by at most
  `BAND_LIMIT_TOLERANCE_DECADES` (0.0018 decade, the margin by which 0.8
  exceeds `log10(2π)`). The default grid, every `1/(2pi f)` grid, `1/f`
  extended by 0.8 decade or more and a custom `tau_grid` that starts there
  reach it; the legacy grid does not. There a flagged fast end still warns,
  but adds nothing to `suggested_tau_extension` (`None` when nothing else
  changes), and its warning says what is true there. It opens with the DRT
  at the band limit instead of "the collocation grid may cut off a faster
  process": "The DRT peaks at the fast limit of the measured band,
  1/(2 pi f_max) = 1.59e-06 s: at tau = ...", or "has not decayed at the
  fast limit of the measured band" with the share at the fastest
  collocation time; a flagged slow end follows in its own sentence with its
  own remedy. It closes, instead of a remedy: the grid already reaches
  `1/(2 pi f_max)`, the fastest time the data constrain; the fast process
  lies at or beyond it; a longer grid would trade its resistance against
  R_inf; measuring to higher frequencies resolves it. R_inf of the run and
  of the comparison's refit (for example 2.966 and 0.8008 Ω on C07 at
  λ = 10⁻³) is quoted once, in the comparison's numbers when they join the
  warning, else in that closing sentence. The same
  sentence replaces "Widen tau_grid on the faster side" on a custom grid
  that reaches the limit. On the default grid at λ = 10⁻³, C06 to C09, C15,
  C16, C17 and C19 warn so, where they were suggested `(1, 0.8)`, and on
  `1/f` with `(0.8, 0)` C06 to C09, C14 to C17 and C19 are no longer
  suggested `(1.8, 0)`. The GUI's Extend τ grid button then appears for a
  flagged slow end only. A flagged slow end keeps one more decade on every
  grid, and the grid comparison still continues the grid by one decade.
  `suggested_tau_extension`, `edge_peak_message` and
  `grid_sensitivity_message` of `pyDRTtools.grid_diagnostics` take a
  `tau_mode` (default `"1/f"`) and a `band_limit`; `band_limit_tau`,
  `reaches_band_limit` and `band_limit_sentence(resistance)` are new
  there, and `compare_fits` takes `band_limit`.
- **On the default grid, `"auto"` tests the lower end as 2.4.3 did (a
  stopgap).** With `fallback_on_boundary="auto"` on exactly the default grid
  (no `tau_grid`) and at least 40 frequencies, a GCV, mGCV or rGCV
  selection (`lambda_selection.LEGACY_LOWER_END_METHODS`; not kf) that is
  not on the lower end is made again, with the same
  selector and interval settings and no fallback, on the legacy grid
  `tau = 1/f` of the same spectrum and options. When that selection lies on
  the lower end, `blocked-kf-1se` is asked on the default grid as after a
  lower-end selection: its λ is used when it is larger than the selection and
  neither on the upper end of its widened grid nor above `lambda_interval`.
  The default grid hid the case the fallback was made for: its eight extra
  basis functions give mGCV a shallow interior minimum on the battery
  spectra, and no statistic of that selection (distance from the lower end,
  residual serial correlation, score flatness, the ratio of the
  `blocked-kf-1se` λ) told them from white-noise controls that must keep
  their λ. The rule uses the legacy grid as its detector and is documented as
  a stopgap ([Lambda selection](docs/methods/lambda-selection.md#the-legacy-grid-test-of-the-default-grid-a-stopgap)).
  On the bundled spectra it changes the GCV, mGCV and rGCV runs of
  `data_1.csv`, `LIB_data.txt` and `LIB_data_2.txt` on the default grid
  (4.0e-4, 1e-3 and 1e-5 for all three selectors; kf, which keeps the rule
  of the lower end alone, keeps 3.25e-8 on `LIB_data.txt`, as 2.4.3 kept
  3.21e-8 on `1/f`, and falls back from the lower end on the other two, as
  before); the λ of every other bundled spectrum is unchanged bit for bit,
  and so is every run on another grid, the legacy grid included. Of the
  Boundary20 cases under mGCV on the default grid it changes C13 only
  (5.6e-7 to 6.3e-7, target still recovered): 11 of the 13 gap targets, as
  before. On white-noise controls (288 runs on the default grid) GCV, mGCV
  and rGCV fire on 7 of 185 interior selections, all at noise SD 0.001 Ω,
  where 2.4.3 fell back too, and on none at SD 0.005 to 0.05 Ω; kf fired on
  9 of its 21, six of them at SD 0.02 and 0.05 Ω (C01's circuit at
  0.05 Ω: 1.04e-6 became 3.98e-6), and so makes no test. It costs one more
  assembly and scan on `1/f` per interior GCV, mGCV or rGCV selection, and
  about 10 s of blocked
  validation when it fires; `fallback_on_boundary=False` switches it off.
  The fallback warns with both selections ("mGCV selected lambda=1.84e-07 on
  the collocation grid of the run and lambda=1e-08, the lower end of the
  search interval [1e-08, 100], on the grid tau = 1/f; blocked-kf-1se was
  used instead."); a system on `1/f` that cannot be assembled or scored
  keeps the selection with a run note. `select_lambda` takes
  `legacy_grid_scorer`, `select_lambda_for` takes `entry`, and
  `lambda_selection.tests_legacy_lower_end` says whether a run makes the
  test.
- **Two nearly equal frequencies put a doubled node elsewhere.** Every node
  rule that follows the frequencies doubles the node of two frequencies a
  fraction of a step apart; on the default grid that node moves by
  `log10(2π)`. The reviewer's sharp single RC (`A_RC_Ohm_Ohm.csv`) has one
  frequency at `1/(2π τ0)` besides ten per decade: on `1/f` the doubled
  node lies where the DRT is zero, and HMC stalls at λ = 1e-2 between its
  two nearly parallel walls; on the default grid it lies on `τ0`, HMC mixes
  there (R-hat 1.006, ESS 1259) and at λ = 0.1 (ESS 916 instead of 253), and
  the rejection sampler of `sampler="auto"` accepts 6.5 % of its proposals
  at λ = 1e-2 instead of 71 %, still exact independent draws, without a
  warning. Without that frequency both grids accept about 64 to 71 %. The
  slow nodes do not cause it ([Bayesian](docs/methods/bayesian.md)).

### Added

- **`LambdaSelection.requested_lambda`** holds the λ that the requested
  method selected before any fallback (`lambda_` without one, and for
  `custom`). `summary()`, and so the `.metadata.json` of exports, includes
  it, and `describe()` names it when a fallback replaced it.
  **`LambdaSelection.fallback`** says what became of a triggered fallback:
  `"used"`, `"refused"` (`"auto"` kept the selection) or `"not applicable"`;
  empty when none was triggered, or when `blocked-kf-1se` found no larger λ
  (`lambda_selection.FALLBACK_USED`, `FALLBACK_REFUSED`,
  `FALLBACK_NOT_APPLICABLE`). **`LambdaSelection.fallback_trigger`** says
  what asked `blocked-kf-1se`: `"lower_end"`, `"legacy_lower_end"` (the
  legacy-grid test of the default grid) or empty
  (`FALLBACK_LOWER_END`, `FALLBACK_LEGACY_LOWER_END`), and
  **`LambdaSelection.note`** why that test could not be made. `summary()`
  includes `fallback` and `fallback_trigger`.
- **`pyDRTtools.LEGACY_GRID`.** The options of the legacy grid,
  `{"tau_mode": "1/f", "tau_extension": (0, 0)}`, are exported from the
  package root, and `LEGACY_GRID`, `DEFAULT_TAU_MODE` and
  `DEFAULT_TAU_EXTENSION` are listed in `options.__all__` and the API
  reference. `LEGACY_GRID` is a read-only mapping
  (`types.MappingProxyType`): assigning to it raises `TypeError`, so a script
  cannot change the grid of every later run that unpacks it;
  `**LEGACY_GRID` works as before.
- **A DRT of rounding noise is not diagnosed.** When the largest |γ| of a
  ridge run lies below 1e-9 of the largest |Z| of the data
  (`grid_diagnostics.ZERO_DRT_FRACTION`, `is_zero_drt`), the run skips the
  edge peak, end level, extrapolated fraction, slow-mass, grid comparison
  grade, peak stability and R_inf spread diagnostics and adds one note that
  the DRT is zero to working precision; the fit is not touched. A purely
  resistive spectrum (`Z = 2 Ω`) gave a DRT of 2e-15 Ω on the legacy grid at
  λ = 10⁻³, which raised the edge-peak and R_inf-spread warnings (in 2.4.3
  too) and a peak note; it now raises none. The weakest DRT of the tests,
  Boundary20 C11 (0.01 Ω beside 10 Ω), has a largest γ of 1.09 times its
  largest |Z| and is diagnosed as before.
- **`SimpleResult.edge_level`**, the end shares `(fast, slow)`: the DRT
  coefficient of the fastest and of the slowest collocation time over the
  largest DRT coefficient (for PWL, the DRT values at the nodes), and
  `grid_diagnostics.edge_level`, which computes them.
- **Grid comparison.** Every ridge run (Simple, and the ridge run of a
  Bayesian or peak run) solves its system once more on its grid continued by
  one decade on each side (`grid_diagnostics.GRID_CHECK_DECADES`, added to
  `tau_extension`), at the same λ, noise model and basis width, and stores
  the comparison in **`SimpleResult.grid_sensitivity`**, a frozen
  **`GridSensitivity`**: the decades added, the shares and Ohm of the refit's
  polarization resistance moved past each end, R_inf and L before and after,
  the ratio of the weighted residual sums of squares, and the fastest peak
  near the fast end with the refit peak nearest to it. A weak process cut off
  by the grid is seen this way when neither the edge peak nor the end level
  flags it: on the Boundary20 cases C10 and C12 to C14 (0.1 Ω at 2.5 µs beside
  10 Ω, 1/f grid, λ 10⁻³, 10⁻⁵ and mGCV) the refit moves 1.0 to 1.2 % of the
  resistance faster than 10 µs and the first-node peak to 1.3 to 3.2 µs.
  Targets inside the grid move nothing. The comparison is not seen below
  about 0.5 % of the polarization resistance (C11, 0.01 Ω beside 10 Ω). It
  costs one assembly and one solve per run; **`RidgeOptions.grid_check`**
  (default `True`; also on `BayesianOptions` and `PeakOptions`) and
  **`--no-grid-check`** of `pyDRTtools batch` switch it off. It does not
  apply to a custom `tau_grid`. **`api.compare_grids`** runs the options as
  given and again at that λ on the grid continued by any `tau_extension`, and
  returns both results with the `GridSensitivity` between them (a
  **`GridComparison`**); it and both classes are exported from the package
  root.
- **Peak stability over λ.** Every ridge run now solves its prepared system
  at λ/10 and 10λ (two solves, no re-assembly; before, only on an extended or
  custom grid or beside a flagged end), so **`SimpleResult.lambda_sensitivity`**
  is `None` only when one of the two solves fails (see below), and the dict gains, after its
  `"lambda"`, `"R_inf"` and `"L"`, the entries `"peaks"` (the times of the
  maxima of each γ with a prominence of at least 0.5 % of its largest value,
  `grid_diagnostics.LAMBDA_SENSITIVITY_PEAK_MIN_PROMINENCE`, an end value
  included), `"peak_neighbours"`, `"peak_shift_decades"` and
  `"unstable_peaks"`. A peak of the selected-λ fit is unstable when its nearest
  peak at λ/10 or at 10λ lies more than 0.1 decade away
  (`LAMBDA_SENSITIVITY_PEAK_SHIFT_DECADES`) or there is none within 0.5 decade
  (`LAMBDA_SENSITIVITY_PEAK_MATCH_DECADES`); peaks only at λ/10 are not judged.
  A run with unstable peaks adds one run note, not a warning, for all of
  them: how many of the peaks of the selected fit are unstable, each with
  its time and its largest shift in decades or the λ at which it vanishes
  ("vanishes at lambda / 10" or "at 10 lambda"), and that their position is
  set by the regularization as much as by the data;
  `grid_diagnostics.peak_stability` and `unstable_peak_notes` compute them.
  For example, the weak peak of Boundary20 case C02 (0.1 Ω at 100 µs beside
  10 Ω at 10 ms, λ = 10⁻³) lies at 69.8, 53.1 and 29.9 µs at λ = 10⁻⁴, 10⁻³
  and 10⁻², on the `1/f` grid and on the `1/(2pi f)` grid extended by 0.8
  decade alike, and is now noted; the first-node peak of C10 is noted as
  vanishing at 10λ. C01, C03 and C18 shift by 0.012 decade at most and get
  no note. The R_inf spread is judged on a custom grid, on a
  grid extended other than by the default `(0, 0.8)` of `"1/(2pi f)"`, and
  beside an edge peak or a fast end that has not decayed. Should one of the
  two solves fail, the run still completes, with a note and
  `lambda_sensitivity=None`. **Many runs now carry
  this note**: the small peaks that noise makes, two or three on the bundled
  `1ZARC.csv` at every setting, and the ripples of a diffusion DRT, three or
  four on `LIB_data.txt` and `data_1.csv`, move with λ. The GUI status bar
  of a run with notes keeps its summary and adds "; notes in Details."
  (for example "Simple DRT run completed. lambda = 0.001 (custom); notes in
  Details."); a run with warnings, which showed "completed with warnings -
  see Details." in its place, keeps it as well and adds "; warnings in
  Details." or "; warnings and notes in Details.", and the line stays on
  screen as before. **Details** and the exports keep one line per unstable
  peak.
- **The grid diagnostics in exports, the batch summary and the GUI.** The
  `diagnostics` of every `.metadata.json` and batch `metadata.json` of a
  ridge-based run (Simple, and the ridge run under a Bayesian or peak run)
  gain `edge_peak`, `edge_level` (`[fast, slow]`), `suggested_tau_extension`,
  `notes`, `lambda_sensitivity` (with its peaks and their stability) and
  `grid_sensitivity` (every field of `GridSensitivity`, or `null`), as
  strict JSON: pairs as lists, NaN as `null`. The λ selection block already
  named `requested_lambda` beside the requested and the effective method.
  **`io.ridge_diagnostics`** builds that block. A BHT sidecar now also
  records the BHT's own fitted R_inf and L_0 and their variances
  (`io.BHT_SERIES_KEYS`), which the window showed but no export did; its
  top-level `resistance` and `inductance` stay `null`. `batch_summary.csv`
  appends **`batch.GRID_SUMMARY_COLUMNS`**: `edge_peak`, `edge_level_fast`,
  `grid_moved_fraction_fast`, `grid_moved_resistance_fast`,
  `grid_peak_shift_decades`, `unstable_peaks` (a count), `requested_lambda`
  and `n_notes`, empty for a failed or BHT item and where the comparison did
  not run. On the Boundary20 fixtures at λ = 10⁻³ on the `1/f` grid, C01
  writes no flag and a moved fraction of 0, C06 `edge_peak` true, and C10 a
  comparison graded `"warning"` with 1.14 % moved and one unstable peak. The
  GUI run details add one line for the end levels when an end is flagged,
  one for a grid comparison graded note or warning (share and Ohm moved,
  fastest peak before and after), one per unstable peak and one with the
  requested and the effective λ when a fallback replaced the selection. The
  tooltip of **Extend τ grid**, which a comparison warning without an edge
  peak (C10) also shows, now names that reason. The DRT and impedance tables
  keep their columns and metadata rows.
- **`scripts/boundary20.py`** runs the 20 Boundary20 cases through the three
  workflows of the study (λ = 10⁻³, λ = 10⁻⁵, mGCV) on four grids, each passed
  explicitly: `legacy` (`"1/f"`, `(0, 0)`), `legacy-extended` (`"1/f"`,
  `(1.5, 1.5)`), `characteristic` (`"1/(2pi f)"`, `(0, 0)`) and
  `characteristic-slow` (`"1/(2pi f)"`, `(0, 0.8)`, marked as the default,
  which it reads from `RidgeOptions`). It prints, and with `--csv` writes, one
  row per fit (λ requested and used, selector, target peak ratio and
  recovery, R_inf, relative impedance error, `edge_peak`, fast `edge_level`,
  the comparison's moved fraction, peak shift and grade, `noted`, unstable
  peaks, warnings and notes) and a summary of the 13 targets between
  `1/(2πf_max)` and `1/f_max` (C05 to C17); `--jobs` runs it in worker
  processes. A fit is flagged when its fast end is (edge peak, end level or a
  comparison graded `"warning"`), and noted when it is not flagged and
  carries a grid-comparison note: on a grid that reaches `1/(2πf_max)` the
  comparison grades at most `"note"`, so a missed fit there may carry only
  that note. On this version (`--jobs 6`; recovered / flagged / noted /
  neither of 13, where neither counts the missed fits that are not flagged,
  noted or not, and a fit flagged and recovered counts in both; in
  parentheses the misses without a warning or a note):

  | Grid | λ = 10⁻³ | λ = 10⁻⁵ | mGCV |
  | --- | --- | --- | --- |
  | legacy | 0 / 12 / 0 / 1 (C11) | 0 / 12 / 0 / 1 (C11) | 0 / 12 / 0 / 1 (none) |
  | legacy-extended | 8 / 0 / 2 / 5 (none) | 11 / 0 / 2 / 2 (none) | 11 / 0 / 2 / 2 (none) |
  | characteristic | 7 / 7 / 4 / 5 (C11) | 11 / 6 / 2 / 2 (none) | 11 / 6 / 1 / 2 (none) |
  | characteristic-slow (default) | 7 / 7 / 4 / 5 (C11) | 11 / 6 / 2 / 2 (none) | 11 / 6 / 1 / 2 (none) |

  The three grids other than `legacy` reach `1/(2πf_max)`, so their grid
  comparison flags nothing. The noted fits are C10 and C12 to C14 on the two
  `1/(2pi f)` grids at λ = 10⁻³, C11 and C14 on every one of the three at
  λ = 10⁻⁵, and C11 and C14 on `legacy-extended`, C14 on the other two,
  under mGCV and on `legacy-extended` at λ = 10⁻³; all are missed except C14
  on `legacy-extended` at λ = 10⁻³ (recovered by the nearest maximum).

  The recovery counts are those of 2.4.3 on every grid at fixed λ and under
  mGCV, except that the script counts a target by its nearest maximum: C14 on
  `legacy-extended` at λ = 10⁻³ is recovered beside a second maximum that the
  study's rule (exactly one maximum near the target) rejects, so that cell
  reads 8 by the script's rule and 7 by the study's. Of the 13 legacy-grid fits at λ = 10⁻³, 2.4.3 ran six
  without a warning or a note (C10 to C14, C17); one remains, C11, 0.01 Ω
  beside 10 Ω, below what the diagnostics see.

### Tests

- **Boundary20 spectra.** The 20 RC spectra of the Boundary20 study are
  fixtures under `tests/fixtures/boundary20/` (the circuits, and the three
  noisy spectra as CSV), with the helper module `tests/boundary20.py`.
  `test_boundary20.py` pins the recovery counts of each grid (on the legacy
  grid none of the 13 gap targets; on the default grid 7 at λ = 10⁻³ and 11
  under mGCV), which cases warn, which get a note and which stay silent, the
  band-limit wording, `compare_grids`, and the rows and summary of
  `scripts/boundary20.py`.
- **The default grid.** Tests that are about the legacy grid (its numbers,
  one node per frequency, lower-end selections and samplers seen on given
  spectra) pass `options.LEGACY_GRID`; tests of default behaviour run on the
  default grid, with a default-grid test beside each pinned legacy one. BHT
  tests pass no grid option, since BHT keeps `1/f`.
- **New diagnostics.** `test_tau_extension.py`, `test_lambda_selection.py`,
  `test_batch_cli.py` and `test_gui.py` cover the fast-end level, the grid
  comparison and its grading at the band limit, peak stability over λ, the
  zero-DRT guard, the λ fallback guard and the legacy-grid test of `"auto"`
  (with stand-in scorers and on the bundled battery spectra), the
  diagnostics in `metadata.json` and `batch_summary.csv`, and their display
  in the GUI.
- **Timing.** The timed runs pass `grid_check=False` so that the extra solve
  does not hide the cost they guard; `test_a_simple_run_on_the_default_grid_is_fast`
  bounds a default run of `1ZARC.csv` by 2.5 times the legacy run.

## 2.4.3 (unreleased)

2.4.3 starts from the 2.4.1 release and fixes what testers reported against
it. Results are those of 2.4.1 except for BHT runs, for files whose header
gives a prefixed impedance unit, for the output grid of bases narrower than
the grid spacing (`coeff` above 2), and for Bayesian draws, whose chains start
elsewhere (the bands agree to Monte Carlo noise where 2.4.1 converged).

### Fixed

- **BHT on inductive spectra.** Every BHT run fits the series inductance L_0,
  as Liu et al. (2020) did; `induct_used` 0 and 1 give the same run, and 2
  still discards the inductive points first and now fits L_0 too. 2.4.1 fitted
  no L_0 with `induct_used` 0, the GUI default, or 2. The imaginary part then
  fitted an inductive tail with a negative DRT at short tau, whose Hilbert
  transform shifted the predicted real part. On a two-ZARC spectrum with 2 µH,
  the real-part s_1σ went from 0 % to 83 %, and Z_H'(f_min) from 61.8 Ω to
  69.35 Ω (the data: 69.24 Ω). On a spectrum without inductance the fitted L_0
  is close to 0 and the scores do not change.
- **Output grid of narrow bases.** `out_tau` holds at least 5 points per basis
  FWHM (`spectrum.MIN_POINTS_PER_FWHM`), up to 100 000 points with a warning.
  At `coeff=20`, 2.4.1 kept 10 points per frequency, stepped over the
  Gaussians and returned 23.3 of the 50.08 Ω area of an RC; the area no longer
  depends on `output_tau_density`. The default `coeff=0.5` grid is unchanged.
- **Impedance units.** A prefixed unit of impedance in the header (mΩ, kΩ, µΩ,
  ...) is converted to Ω when the file is read, and an area-specific one
  (mΩ cm², ...) to Ω cm² with its area. 2.4.1 kept the values as written and
  labelled them Ω, so 0.010 kΩ was shown as 0.010 Ω. New:
  `EIS_object.impedance_unit` and `impedance_unit_source`,
  `result.impedance_unit`, the `impedance_unit` row of the export metadata,
  plot labels in that unit, and a GUI status note when an import converts.
  A unit written as a suffix with a prefix (`z_re_mOhm`, `Zimag_kohm`) is read
  as well; 2.4.1 read only `_ohm`, so `z_im_mohm` named no imaginary column and
  `z_re_ohm` with `z_im_mohm` was refused for that reason instead of for its
  units. MATLAB DRTtools 2.1.3 also refuses Z′ and Z″ in different units
  (`DRTtools:ImpedanceUnitMismatch`) and also converts the values: it reads
  a file in mΩ cm² in Ω cm² (corrected in 2.4.5; this entry said that 2.1.3
  converts nothing and carries the unit as a label, which the verification
  report of 2.4.3 disproved).
- **An explicit NaN row of a CSV file** (`nan,nan,nan`) is refused with its
  line, as a TXT file refuses it. 2.4.1 dropped it silently with the rows of
  empty cells that Excel writes, which are still skipped.
- **Peak plots** set the y limit from every drawn curve. A fitted Gaussian
  that rose above the DRT was clipped.
- **BHT shape scores of a part without a relaxation signal** (DRT and Hilbert
  means below 1e-8 of |Z|, as on a pure resistance) are NaN, with a warning;
  the score plot marks them n/a, and the residual scores are kept. 2.4.1 gave
  s_mu = 0 for 10 Ω and 1 for 0 Ω.
- **HMC normalization.** The chains sample `x / s`, `s` the power of two
  nearest the RMS of the measured impedance (`diagnostics["sampling_scale"]`),
  so the sampler sees numbers of order one in any unit, and the starts follow
  the unit of the data. The same spectrum scaled by any power of two now gives
  the same draws, scaled, bit for bit; 2.4.1 started data scaled down by 2^10
  elsewhere. For other factors (1000 for kΩ) the inputs differ in their last
  bit and the bands agree to Monte Carlo noise, as before.
- **Bayesian sampling of sharp spectra** (Yuhao, dataset A: a noise-free
  single RC, Gaussian basis at FWHM coefficient 0.5, first order). The chains
  started at the MAP, on the walls `gamma = 0` of most coefficients, and at
  λ = 1e-3 made no move in 70 trajectories (cap 5000), or ran 4 × 750 capped
  transitions to R-hat 2.56 and a bulk ESS of 5 (cap 10 000, 2.4.1). Ported
  from MATLAB DRTtools 2.1.3:
  - The chains start strictly inside `gamma >= 0`: the first at the MAP plus
    0.1 unconstrained marginal sd, the others a further `|N(0, 1)|` sd higher,
    so that chains that do not mix disagree and R-hat shows it. The sd is
    bounded by the largest MAP coefficient (MATLAB does not bound it), since
    past the measured timescales it can be a hundred times the DRT.
  - `random_trajectory_time` draws each travel time uniformly from
    `(0, trajectory_time]`, independently of the state, so the target is
    unchanged; it about halves the reflections on such spectra. On ordinary
    spectra it costs 3 to 5 times in ESS per draw (the bundled example: bulk
    ESS 140–260 instead of about 1100, and R-hat above 1.01, for 4 × 750
    draws). So its default, `"auto"`, keeps the fixed π/2 until a warmup
    trajectory reaches the reflection cap and draws the time from then on;
    `True` always draws it, as MATLAB does.
  - Every chain is checked after its first 100 trajectories (all of a
    shorter chain): more than half at the reflection cap, or fewer than 5 in
    100 moves, stops the run with a `SolverError` ("hardly moves") that names
    λ, the basis and the cap. The stall check of 2.4.1 (chain 0, no move in
    20 rejections at the shortest warmup time) is kept.
  - `max_bounces_per_trajectory` defaults to 10 000, as in MATLAB (5000 in
    2.4.1).
  On dataset A with 4 × 1000 draws: λ = 1 unchanged (R-hat 1.005, ESS 1018,
  22 s); λ = 0.1 now mixes (R-hat 1.022, ESS 253, 140 s; 2.4.1 sampler: R-hat
  1.33, ESS 10; MATLAB: R-hat 1.022, ESS 241); λ = 1e-2 and 1e-3 stop after
  about 20 s; λ = 1e-3 at a cap of 1e5 converges (R-hat 1.020, ESS 319,
  10 minutes; MATLAB: 1.009, 399, 9 minutes). The bundled example and
  `LIB_data.txt` at the defaults reach no cap, so they sample as in 2.4.1
  (R-hat ≤ 1.01, bulk ESS about 1000), from the new starts.
- **BHT σ_λ limit:** a limit fit within 1e-9 (relative) of the best start's
  NMLL is a tie and is taken. An exact comparison flipped
  `sigma_lambda_at_limit` on a difference of 9e-11.
- Tests that pinned BHT hyperparameters to 1e-6, or compared round-off values
  without an absolute tolerance, failed on other BLAS builds. They now check θ
  to 1e-4 and use a tolerance on the scale of the matrix.

### Added

- **Orthant rejection sampler** (`pyDRTtools.orthant_rejection`), ported
  from MATLAB DRTtools 2.1.3, and `BayesianOptions.sampler` = `"auto"`
  (default), `"rejection"` or `"hmc"`. The envelope draws exact, independent
  samples of the truncated posterior: a Gaussian block for the coefficients
  positive at the MAP, exponential proposals tangent to the marginal of the
  others, and an exact acceptance test. `"auto"` tries it on 256 pilot
  proposals from a fixed stream, independent of `seed`, and uses it when at
  least 8 are accepted, else HMC; the pilot draws are discarded, so a fallback
  run draws what `sampler="hmc"` draws. A forced rejection run stops after
  65 536 consecutive misses. Diagnostics `sampler` (now `"rejection"` or
  `"hmc"`), `proposal_acceptance_rate` (NaN for HMC, also exported) and
  `pilot_accepted`. On reviewer dataset A, where HMC stops at λ ≤ 1e-2, the
  default now gives R-hat ≤ 1.002 and a bulk ESS of about 9000 for 4 × 5000
  draws at every λ from 1 to 1e-4, in under 10 s with the fit and bands
  (proposal acceptance 9 % at λ = 1, 60–73 % at 0.1 to 1e-4, as in MATLAB).
  The bundled example and `LIB_data.txt` fall back to HMC. `sampler="gibbs"`
  stays removed, with its message.
- The GUI status bar names the sampler, the chains and R-hat after a Bayesian
  run, as "Bayesian DRT run (rejection sampling, 4 chains, R-hat 1.001)
  completed.", also when the run warns; before, only **Details...** said so.
- `BayesianOptions.random_trajectory_time` (`"auto"`, `True`, `False`) and
  the diagnostics `capped_fraction` and `random_trajectory_time` (per chain).
  `hmc.generate_tmg` takes `random_time` and `mixing_check`, and raises
  `hmc.HMCMixingError`, a subclass of `HMCStuckError`.
- `SimpleResult.suggested_tau_extension`: the `tau_extension` that the
  edge-peak warning proposes (`None` without one), and
  `grid_diagnostics.suggested_tau_extension`. In the GUI, an **Extend τ grid**
  button beside Hilbert Transform appears after a Simple, Bayesian or peak run
  whose DRT peaks at an end of the grid. It fills the τ grid extension and runs
  the same method again. The grid is never extended without that click.

### Changed

- **The goldens are recorded on Windows with OpenBLAS** (Windows 11, Intel,
  Python 3.12.10, NumPy 2.5.5 with scipy-openblas, SciPy 1.18.1), not on
  macOS with Accelerate. All groups were re-recorded: the BHT goldens now hold
  the always-fitted L_0, and the Bayesian ones the draws of the new chain
  starts. Simple, peak and the exact Bayesian fields differ from the Mac
  goldens by roundoff only (at most 8e-6 relative, on a searched lambda). On
  a Mac a strict check now shows those roundoff differences; the default
  `--check` runs in cross-machine mode there. `scripts/golden.py` writes the
  goldens with LF and the dataset paths of `index.json` with forward slashes
  on every OS; on Windows it wrote CRLF and backslashes.
- The version is 2.4.3 in the package, `CITATION.cff`, the manual, the user
  guide and the Windows packaging notes.
- The tutorial notebook was run again, so its outputs come from this version.
- Docstrings: `rbf_kernels.assemble_M_0` names 2.3.9, the last published
  version with the coefficient-identity penalty, instead of 2.4.0, which was
  never published. The BHT result arrays are no longer called "legacy".

## 2.4.1 (2026-11-21)

2.4 removes the compatibility layer for 0.2 scripts and the duplicate or
unused fields and options of 2.3, and it carries the fixes of a numerical
audit of every method. Results are those of 2.3.9 except where Changed and
Fixed say otherwise: PWL runs, Bayesian bands and noise estimates, BHT scores,
peak fits and `kf` selections differ. See [Migrating from 0.2 and 2.3 to 2.4](docs/migration.md).
2.4.0 was a development version that was never published, so 2.4.1 is the
first 2.4 release and this entry lists the changes since 2.3.9.

### Removed

- `pyDRTtools.runs`, with `runs.EIS_object`, `simple_run`, `Bayesian_run`,
  `BHT_run`, `peak_analysis` and `run_on_entry`. Use `pyDRTtools.EIS_object`
  and `run_simple`, `run_bayesian`, `run_bht_consistency` and
  `run_peak_analysis`, which return the result and leave the `EIS_object`
  unchanged.
- `EIS_object.result` and `EIS_object.method`: the `run_*` functions return
  the result, and `result.method` is its label.
- The read-only result attributes of `EIS_object`, replaced by the fields of
  the result: `out_tau_vec` → `out_tau`; `R`, `L` → `resistance`,
  `inductance`; `mu_R_inf`, `cov_R_inf`, `mu_L_0`, `cov_L_0` (BHT) →
  `resistance`, `resistance_var`, `inductance`, `inductance_var`; `mu_Z_re`,
  `mu_Z_im` → `z_real_fit`, `z_imag_fit`; `res_re`, `res_im` →
  `residual_real`, `residual_imag`; `Sigma` → `Sigma_gamma`; `Xs` →
  `Xs_gamma_chains[0]`; `out_scores` → `scores`; `N_peaks`, `num_vectors` →
  `options.N_peaks`; `Gaussian`, `out_gamma_fit`, `df` → `component_curves`.
  The others (`epsilon`, `lambda_value`, `N_RL`, `x`, `gamma`, `mu`,
  `Sigma_inv`, `A_re`, `A_im`, `M`, `b_re`, `b_im`, `lower_bound`,
  `upper_bound`, `mean`, `A_H_re`, `A_H_im`, `M_temp`, the BHT branch fields
  such as `cov_Z_re`, `mu_gamma_re`, `sigma_n_re`, `mu_Z_H_re_agm`,
  `band_re_agm`, `res_H_re`, and `gamma_fit_tot`, `column_headings`) keep
  their names on the result, or on `result.simple` for a Bayesian or peak
  run.
- `EIS_object.freq_0`, `Z_prime_0`, `Z_double_prime_0` and `Z_exp_0`, copies
  of the input that no run changed: use `freq`, `Z_prime`, `Z_double_prime`
  and `Z_exp`.
- `EIS_object.plot_DRT` and `plotting.plot_DRT`: draw on an Axes with
  `plotting.plot_drt(ax, result)`.
- The GUI keeps the latest result on the window, `GUI.result`, instead of on
  the spectrum (`window.data.result`).
- `PeakAnalysisResult.Gaussian`, `df` and `out_gamma_fit` → `component_curves`,
  an `(N_peaks, out_tau.size)` array in both peak methods (the combined fit
  stays `gamma_fit_tot`). `PeakAnalysisResult.parameter_vector` →
  `component_centers_log_tau`, `component_amplitudes` and
  `component_widths_log_tau`. Exports and plots are unchanged.
- `BHTConsistencyResult.out_dict_real` and `out_dict_imag`, which repeated
  the branch fits of the named fields (`z_real_fit`, `mu_gamma_re`,
  `cov_Z_re`, `sigma_n_re`, …). The hyperparameters
  `(sigma_n, sigma_beta, sigma_lambda)` of each branch → `theta_re` and
  `theta_im` (NaN on a failed run). The full covariance matrices of the
  branch fits are no longer kept; their diagonals remain (`cov_Z_re`,
  `cov_Z_DRT_re`, `cov_Z_H_re`, `resistance_var`, …).
- The RQ, Havriliak-Negami and ZARC shapes of `peak_analysis.peak_fct`, its
  `fit` argument, `peak_analysis.FIT_OPTIONS`, `LEGACY_FIT_ALIASES` and
  `validate_fit`, without replacement: `peak_fct(p, tau_vec, N_peaks)` is the
  sum of Gaussians, the only shape the run functions fitted.
- `peak_analysis.PeakCandidate.left_ips` and `right_ips`, which nothing read,
  without replacement.
- The arguments `F`, `g`, `M`, `mu_r` and `cov` of `hmc.generate_tmg`: the
  general walls `F @ X + g >= 0` and the covariance form (`cov=True`), which
  the package never used. `generate_tmg(Q, r, initial_X, L, ...)` samples
  `exp(-X' Q X / 2 + r' X)` truncated to `X >= 0`, the former call with
  `F = I`, `g = 0`, `M = Q`, `mu_r = r` and `cov=False`; for a mean `mu` and
  covariance `Sigma` pass `Q = inv(Sigma)` and `r = Q @ mu`. The draws are
  unchanged.
- The coordinate Gibbs sampler: `BayesianOptions.sampler`,
  `options.SAMPLERS`, `pyDRTtools.gibbs` and the `--sampler` flag of
  `pyDRTtools batch`. It did not mix on the correlated DRT posterior; every
  Bayesian run uses exact HMC, the former default (its draws change for
  other reasons, see Changed and Fixed).
  Passing `sampler` raises an `OptionError` that names the removal.
  `diagnostics["sampler"]` and the `bayesian_sampler` export row stay `hmc`.
- The PWL penalty modes `"continuous"` and `"natural_cubic"`: the
  `pwl_penalty_mode` option of every options class, `options.PWL_PENALTY_MODES`,
  `rbf_kernels.assemble_natural_cubic_roughness_M`, the `pwl_penalty_mode`
  argument of `rbf_kernels.assemble_M_1`, `assemble_M_2`,
  `assemble_regularization_M` and `penalty_problem`, and the
  `--pwl-penalty-mode` flag of `pyDRTtools batch`. PWL has one discretization,
  that of a continuous piecewise-linear DRT in `ln tau`: `A` integrates each
  hat function against the Debye kernel, `M_1` is the exact integral of the
  squared slope, `M_2` the cell-weighted three-point curvature, and the DRT
  is the hat interpolant of the coefficients on the fine output grid (see
  Changed). These are not the matrices of the former default
  `"legacy_discrete"`, so PWL results change. Passing `pwl_penalty_mode`
  raises an `OptionError` that names the removal.
- The forward-integration window: the `rbf_forward_window` option of every
  options class, the `rbf_forward_window` argument of `rbf_kernels.assemble_A`,
  `assemble_A_re` and `assemble_A_im`, and the `--rbf-forward-window` flag of
  `pyDRTtools batch`. The forward integral of every RBF runs over the whole
  line, the former default, with unchanged matrices and results; the window
  `(-50, 50)` that reproduced the `Inverse Quadratic` matrix of 0.2 is gone.
  Passing `rbf_forward_window` raises an `OptionError` that names the removal.
- The BHT retry loop: the 20 optimizer attempts of `run_bht_consistency`, the
  `rng` and `bht_seed` options of `BHTOptions`,
  `BHTConsistencyResult.attempts`, `optimizer_diagnostics["bht_seed"]` and
  `["initial_conditions"]` (now `optimizer_diagnostics["theta_0"]`), the
  `bht_attempt_start` and `bht_attempt_complete` progress events, and the
  warning of scores that came from a restart. BHT now always fits once from
  the deterministic start, the first start of 2.3; each branch fit still
  keeps the best of its five fixed starts. Results equal those of 2.3 runs
  without `rng` (on every bundled spectrum the first attempt succeeded), but
  can differ from 2.3 runs that passed `rng`, whose first start was random;
  the BHT golden results are re-recorded from the deterministic start. Passing
  `rng` or `bht_seed` raises an `OptionError` that names the removal.
- `BayesianOptions.chunk_size`: the band quantiles are evaluated in fixed
  chunks of 64 output-tau rows, the former default, with unchanged results.
  Passing `chunk_size` raises an `OptionError` that names the removal.
- The space-separated form `--sigma-n 1 2` of `pyDRTtools batch`: write
  `--sigma-n 1,2`. The second number would be read as an input file, so a
  number among the inputs of a run with `--sigma-n` is a usage error that
  names the comma form; the run makes no output folder.
- Four names that no part of pyDRTtools used, only their own tests:
  `BHTNumericalError` (exported from `pyDRTtools` and `pyDRTtools.api`, but
  never raised: since `s_JSD` is always finite no BHT run raised it),
  `peak_analysis.select_peak_candidates` (the peak runs choose their peaks
  themselves; its error "Requested N peaks, but only M candidates were
  detected" is the one that, see Changed, no run raises any more),
  `linalg_utils.cholesky_solve` and `options.FALLBACK_MODE_OPTIONS`.
  `from pyDRTtools import BHTNumericalError` now raises `ImportError`; catch
  `SolverError`, its base class, instead. No result changes.

### New

- Documentation: the user guide has a section "pyDRTtools and DRTtools",
  also in the manual source, that lists what pyDRTtools and MATLAB DRTtools
  share (model, bases, penalties, fit results on `data_1.csv`, noise
  estimate, start-up settings, peak and edge-peak rules, option values) and
  where they differ by design (option names and API defaults, λ selectors
  and their lower-end fallback, penalty order under automatic selection,
  Bayesian chains, credible level, BHT penalties, plotted τ range, peak
  fits, inductive data, weights, features of one tool only). The README,
  the documentation home page and the pages on λ selection, Bayesian bands,
  BHT, peaks and τ conventions point to it. The user guide, the peak page
  and the manual now say that **Combined fit** refits the peaks together
  once all are placed, and that the output grid reaches up to 3 decades past
  the collocation grid where the basis has not decayed; GCV is no longer
  called the criterion of DRTtools.
- `rbf_type` and `der_used` accept the MATLAB DRTtools spellings of their
  values, in the options classes, the `run_*` and `run_batch` keywords and
  `pyDRTtools batch`: `"Piecewise linear"` and `"Inverse quadratic"` for
  `"PWL"` and `"Inverse Quadratic"`, and `"0th-order L2"`, `"1st-order L2"`,
  `"2nd-order L2"` (or without ` L2`) for `"0th order"`, `"1st order"`,
  `"2nd order"`. Matching is exact, and the options store the pyDRTtools
  value. The error for an unknown value says that these spellings are
  accepted.
- `tau_grid`, an option of `RidgeOptions`, `BayesianOptions`, `PeakOptions`
  and `BHTOptions` (`--tau-grid TAU_MIN TAU_MAX N` in `pyDRTtools batch`):
  a custom collocation grid of at least two finite, positive, strictly
  monotonic timescales, which may differ in length from the frequencies.
  It cannot be combined with a nonzero `tau_extension` or with
  `tau_mode="1/(2pi f)"`. The default grid stays `tau = 1/f` for every
  method; `spectrum.resolve_collocation_tau` returns the grid of a run.
- `tau_mode`, an option of `RidgeOptions`, `BayesianOptions`, `PeakOptions`
  and `BHTOptions`: the collocation times of the basis functions,
  `"1/f"` (default, the legacy grid) or `"1/(2pi f)"`, the characteristic
  relaxation times where a Debye element has its `-Z''` apex, as MATLAB
  DRTtools' `'reciprocal_frequency'` and `'characteristic_time'`, which are
  accepted as aliases, like `"1/(2πf)"`. `tau_extension` continues either
  grid; `options.TAU_MODE_OPTIONS` lists the two and
  `spectrum.collocation_tau(freq, extension, tau_mode)` builds the grid. The
  GUI has it as **τ grid** in the settings and `pyDRTtools batch` as
  `--tau-mode`. Only `"1/f"` without extension is the default grid of the
  grid diagnostics. See
  [Basis collocation grid](docs/methods/tau-convention.md#basis-collocation-grid-tau_mode).
- BHT takes `tau_mode`, `tau_extension` and `tau_grid` too.
- GUI: **Custom range**, a third entry of **τ grid**, with the fields
  **min / s**, **max / s** and **pts / decade**, editable only while it is
  selected. The grid runs log-spaced from min to max with
  `round(decades × pts) + 1` nodes, as the Custom range of MATLAB DRTtools,
  and reaches the Simple, Bayesian, peak and BHT runs, the envelope scan and
  the effective-ε display as `tau_grid` with the default `tau_mode="1/f"`;
  the exports record it as for an API run with `tau_grid`. The extension
  field is disabled and not sent meanwhile. Chosen first for a spectrum, it
  proposes `[1/f_max, 1/f_min]` rounded outward to whole decades at the
  points per decade of the data (1e-7 s, 1000 s and 10 without data); a
  typed range stays while the spectrum stays, and an import proposes the
  range of the new spectrum. An invalid range opens an error dialog, starts
  no run and restores the last valid one. See the
  [user guide](docs/user-guide.md).
- `rbf_kernels.assemble_A_re_im` assembles both discretization matrices in
  one quadrature pass.
- `fallback_on_boundary`, an option of `RidgeOptions`, `BayesianOptions` and
  `PeakOptions` (default `"auto"`), decides what a lower-end `GCV`, `mGCV`,
  `rGCV` or `kf` selection becomes: `"auto"` replaces it by the
  `blocked-kf-1se` selection when that λ is strictly larger and keeps it
  otherwise, `True` always replaces it, and `False` keeps it with its
  boundary warning. `"auto"` rescues measured spectra whose inductive end or
  diffusion tail the scores chase down to 1e-8 and keeps the lower end of
  noise-free ones that the basis represents; see Changed.
- `rbf_kernels.basis_matrix(tau_map_vec, tau_vec, epsilon, rbf_type)`: the
  basis functions on an output grid, hat functions for PWL; `x_to_gamma` is
  its product with the coefficients.
- `BHTOptions.induct_used` (default 0) and `BHTOptions.legacy_prior` (default
  `False`), see Changed.
- `pretreatment.discard_high_freq_inductive(entry)`: the spectrum that
  `induct_used=2` fits.
- Bayesian diagnostics `drift_rejection_fraction` and the per-chain
  `trajectory_time`; `SimpleResult.x_map` and `mu_numerator`, the nonnegative
  MAP vector and the linear term of the Gaussian posterior.
- `tests/test_audit_regressions.py` runs the Simple, Bayesian and BHT methods
  end to end on a noise-free two-RC spectrum, `zarc_data.txt` and
  `LIB_data.txt`, on default, extended and custom grids.
- `der_used="0th order"` (also spelled `"zeroth order"`) is the L2 penalty
  `integral gamma(u)^2 du` over `u = ln tau`, as the 0th-order penalty of
  MATLAB DRTtools: the Gram matrix of the basis, in closed form for the six
  RBFs and the exact hat mass matrix `(h/6) [[2, 1], [1, 2]]` per element for
  PWL. `rbf_kernels.assemble_M_0(tau, epsilon, rbf_type)` assembles it
  (without `epsilon` and `rbf_type` it still returns the identity), and
  `options.ZEROTH_ORDER` names it. Bayesian runs take it as their prior, and
  BHT without `legacy_prior`. See [Penalties](docs/methods/rbf.md#penalties).
- GUI: **λ used** marks a λ on an end of the search interval, as in
  `1e-08 (mGCV, boundary)`, with a tooltip that suggests another method or a
  custom λ; `LambdaSelection.describe()` names the end and the interval.
- File import reads column names with a unit and takes the sign of the
  imaginary column from the header. A unit at the end of a name (`(Ohm)`,
  `[Hz]`, `/ Hz`, `_Hz`, `_Ohm`, `_ohms`) is set aside before the name is
  compared, so `Frequency (Hz), Z' (Ohm), Z'' (Ohm)` and `freq / Hz, ...` are
  read; the frequency must be in Hz, and a column in another unit or an
  angular frequency (`omega`, `rad/s`) is refused with a message that says
  so. New names: `z_real`, `re_z`, `rez`, `re(z)`, `re z`, `z′` for the real
  part and `z_imag`, `z_imaginary`, `im_z`, `imz`, `im(z)`, `im z`, `z"`,
  `z″`, `z′′` for the imaginary part. `-`, `−`, `minus` or `negative` before
  the name of the imaginary column (`-Z''`, `-Zim`, `-Im(Z)`,
  `negative_Z_double_prime`) says that it stores `-Z''`: without
  `imaginary`, such a file is read as with `imaginary="-Zpp"`.
  `imaginary="Zpp"` with such a header raises `EISInputError`;
  `imaginary="-Zpp"` still applies to every header. TXT headers split at
  spaces take units and signs written without a space (`freq_Hz Z'[Ohm]
  -Z''[Ohm]`).
- `EIS_object.imaginary` and `EIS_object.imaginary_source` record the
  convention applied to a spectrum and where it came from (`"argument"`,
  `"header"` or `"default"`); `BatchItemResult` has both fields. The GUI
  exports and the `metadata.json` of a batch item record them under
  `run_options` in place of the requested `None`, and `batch_summary.csv`
  has an `imaginary` column.
- GUI: **Imaginary Column** has a first entry **Auto (from header)**,
  selected at start-up, which takes the convention from the header; after
  such an import the status line names the convention when the header gave
  it. `pyDRTtools batch --imaginary auto` (the default) does the same.
- A peak analysis reports the fitted peaks. The centres, heights and widths
  were kept on the result only (`component_centers_log_tau`, …): on the
  example spectrum with `custom` λ = 1e-3 and two peaks, at 0.10021 s and
  1.62221 s with heights 21.548 and 1.5453 Ω and widths 0.83215 and 0.56020
  in ln τ, neither the Run details of the window (λ and the window fractions
  only), nor the DRT export, its `_peaks` companion (curves only) or the
  metadata sidecar held a centre. Now `PeakAnalysisResult.peak_table()`
  returns the peaks by increasing τ in the columns of the peak table of
  DRTtools, `peak_number`, `peak_height_ohm`, `mu_ln_tau`, `sigma_ln_tau`,
  `tau_peak_s`, `characteristic_frequency_peak_hz`, plus `peak_area_ohm`
  (height × width × √(2π), the resistance of the peak). The `_peaks`
  companion starts with this table and an empty line before its curves, the
  sidecar lists the peaks in `diagnostics["peaks"]` with the
  `relative_l2_error` of the fit, a peak item given to `export_batch` writes
  the same companion (`drt_peaks.csv`) and entry (`batch_summary.csv` gains
  no column), the Run details list each peak (τ, height, width in decades
  and in ln τ, area) and the relative L2 error, and the status bar reads "2
  Gaussian peak(s) fitted to the DRT, at tau = 0.1, 1.62 s." See
  [Peak table](docs/methods/peaks.md#peak-table).
- CSV files may start with comment lines, and the sample file of DRTtools is
  read. A CSV file whose header followed a line such as `# measured
  2026-11-19` or `% cell 3` was refused with "Could not identify required
  impedance columns from the CSV header ... at row 1; it names none of
  frequency, real impedance and imaginary impedance", while the same `#`
  line in a TXT file was skipped; a five-row file with the header
  `frequency_hz,Z_prime_ohm,signed_Z_double_prime_ohm` of the DRTtools
  quickstart sample was refused as naming "no imaginary impedance", and
  with the `#` line above it as naming none. Now lines that start with `#`,
  `%` or `//` (after blanks) are comment lines in CSV and TXT files, above
  the header and between data rows, and these files load their 5 points;
  `signed_Z_double_prime` and `signed_ZDoublePrime` name the signed `Z''`
  (`imaginary_source` `"default"`). A line that starts with `;` is no
  comment, since the semicolon is a CSV delimiter. A title line without a
  comment mark is still refused, and the message now adds "row 1 is not a
  header of column names; start lines that are not data with #". The sign
  markers and the frequency unit are read from the header row only.

### Changed

- Peak analysis is a sequence of bounded least-squares fits with the analytic
  Jacobian, without differential evolution: a run takes a fraction of a
  second instead of up to 200 generations, and is deterministic. Component k
  is seeded at the tallest positive maximum of the residual
  `gamma - (components 1..k-1)` (the first one among the maxima passing the
  detection thresholds), or at the largest positive residual where no maximum
  is left, so a second process that is only a shoulder is fitted instead of
  raising "Requested N peaks, but only M candidates were detected"; the
  frequency-ordered policies of separate mode seed on the maxima of the DRT
  instead (see Fixed). `peak_method="separate"` is this sequential fit, each centre inside the
  half-maximum window of its seed; `peak_method="combine"` refines all
  components jointly from it. The fitted values differ from 2.3.9.
- The default of `PeakOptions.peak_method` is `"combine"` instead of
  `"separate"`, so a peak analysis refits all components jointly, as MATLAB
  DRTtools does, and the GUI starts at **Combined fit**. Pass
  `peak_method="separate"` for the previous default. `N_peaks` is at most
  `min(10, floor(N / 3))` for the N fitted frequencies (after the discard of
  `induct_used=2`), three parameters per peak; a larger count raises
  `OptionError` before the ridge run, and the GUI shows it in a dialog
  without starting the run.
- `PeakOptions.rng`, `de_popsize`, `de_mutation`, `de_recombination` and
  `de_maxiter` are accepted and unused.
- The inverse width `1 / w` of a fitted Gaussian is at most
  `max(10, 1 / min(diff(ln tau)))` (capped at 1000) instead of 10, so a peak
  may be as narrow as the grid spacing instead of `w >= 0.1`;
  `peak_analysis.parameter_bounds` takes the grid as `tau_vec`.
- `PeakAnalysisResult.selected_candidates` holds the seeds of the sequential
  fit in both modes (it was empty in combine mode), and
  `optimizer_diagnostics` has `sequential_status`, `sequential_evaluations`,
  `joint_status`, `joint_message` and `joint_evaluations` instead of the
  `global_*` and `local_*` entries. The progress phases are
  `peak_sequential_optimizer_*` and `peak_joint_optimizer_*`.
- `peak_analysis.half_maximum_window` is new;
  `gaussian_initial_parameters`, `gaussian_ordered_spacing_bounds`,
  `gaussian_encode_ordered_centers` and `gaussian_decode_ordered_centers`,
  which served the differential evolution, are removed.
- `MAX_TAU_EXTENSION_DECADES` is 10 (was 4).
- A lower-end `GCV`, `mGCV`, `rGCV` or `kf` selection falls back to
  `blocked-kf-1se` only when that selects a strictly larger λ
  (`fallback_on_boundary="auto"`), instead of always. Measured spectra still
  get the `blocked-kf-1se` λ, as in 2.3.9: with the default mGCV, 1.6e-4 on
  `tutorial/data/measured/data_1.csv`, 2.5e-4 on `LIB_data.txt` and 1.6e-5
  on `LIB_data_2.txt`, instead of the oscillating DRT of 1e-8, in Simple,
  peak and Bayesian runs alike; a Bayesian run selects in its one Simple run
  and samples there, where at 1e-8 it raised `SolverError` because the chains
  could not move. A noise-free spectrum that the basis represents keeps the
  lower end: on `tutorial/data/1ZARC_exact.csv` mGCV keeps 1e-8, where 2.3.9
  fell back to about 6e-12; noise-free two-ZARC spectra such as
  `2ZARC0_truth.csv` still fall back (2.5e-5). The golden outputs of
  `data_1.csv`, `LIB_data.txt`, `LIB_data_2.txt`, `1ZARC_exact.csv` and the
  `2ZARC*_truth.csv` spectra are re-recorded; the Bayesian cases of the
  three measured spectra sample where they raised `SolverError`. `fallback_on_boundary=True` falls back always, as 2.3.9 did,
  and `False` never, which skips the few seconds of blocked validation.
- GCV, mGCV, rGCV and LC evaluate every λ from one generalized SVD of the
  problem instead of one dense SVD per λ, and the λ scores permute the
  prepared system into ascending frequency instead of assembling it again.
  The scores agree with the per-λ SVD to 1e-11 on the measured spectra;
  GCV on `LIB_data.txt` takes 0.05 s.
- `kf` holds out interleaved frequencies (every fifth, in ascending order)
  instead of a seeded random split, and solves each training fit at
  λ · N_train / N. Its selected λ changes (8.7e-5 instead of 2.4e-4 on the
  bundled example).
- `compute_epsilon` with the FWHM Coefficient uses the mean
  `|diff(ln(grid))|` of the collocation grid the run passes (its `tau`), not
  the log spacing of the frequencies, so the basis width follows an extended
  or custom grid. On the default grid `tau = 1/f` the value is unchanged.
  The GUI's shape-value conversion uses the same grid.
- The forward A matrices are integrated by a fixed 24-point Gauss-Legendre
  rule on smooth sub-panels in `u = epsilon ln(tau/tau_m)` (split at 0 for the
  Matern kink and on a geometric ladder around the Debye centre), replacing the
  adaptive `quad_vec`. The entries agree with QUADPACK to about 1e-14
  relative, the Toeplitz and general paths agree to 1e-12, and a 51 x 91
  custom grid assembles in a few milliseconds.
- PWL forward matrices: each column of `A` is the integral of its hat
  function, continuous and piecewise linear in `ln tau`, against the Debye
  kernel, by a 16-point Gauss-Legendre rule per element (an element wider
  than 1 in `ln tau` is split), on ascending, descending and uneven grids.
  It replaces the lumped formula, the kernel at the node times half the
  distance between its neighbours, which was off by a few per cent at
  interior nodes and by more at the two end nodes.
- PWL penalties: `assemble_M_1` is the exact integral of the squared slope
  of the interpolant, `(1/h) [[1, -1], [-1, 1]]` per element of width `h`, and
  `assemble_M_2` the three-point curvature at each interior node weighted by
  its cell, without the doubled end rows. Both are integrals over `ln tau`,
  so a λ keeps its meaning on another grid; on an even grid the first-order
  matrix is `h` times the earlier one, so a PWL λ of 2.3 corresponds to
  λ / `h`.
- PWL output: `x_to_gamma` interpolates the coefficients with the hat
  functions onto `tau_map_vec`, 0 outside the collocation grid, instead of
  returning them on the collocation times. Every PWL result (Simple,
  Bayesian, peak, exports and plots) has `gamma` on the ascending fine grid
  `out_tau`, like the RBFs, and a PWL Bayesian band is the pointwise
  quantiles of the draws there.

- Bayesian runs condition the DRT on the fitted series terms exactly: the
  sampled Gaussian is the conditional given `(L_MAP, R_inf_MAP)`, with
  precision `Sigma_inv[S, S]` over the DRT columns `S` (see Fixed). The
  envelope λ suggestion uses the same conditional;
  `gamma_precision_from_joint` is removed.
- `BayesianOptions` rejects `der_used="coefficient identity"`: the prior of a
  Bayesian run is a function norm, the 0th-, first- or second-order penalty.
- `der_used="0th order"` is the L2 penalty (see New), no longer a spelling of
  `"coefficient identity"` (`M = I`), which stays available under its own
  name. `options.DERIVATIVE_OPTIONS`, the values of the GUI's list and the
  list of `pyDRTtools batch --help`, is `("0th order", "1st order", "2nd order")`;
  the options classes and `--der-used` accept `"coefficient identity"` too.
  To keep a 2.3 run with `"0th order"`, pass `"coefficient identity"`.
- The output grid `out_tau` of an RBF run reaches past half a decade beyond
  the collocation grid when the basis at its ends has not decayed there, by
  at most 3 decades per side and with proportionally more points
  (`spectrum.fine_tau_grid(..., rbf_type=, epsilon=)`; Simple, Bayesian,
  peak and BHT runs). At the default shape the Matérn bases and
  `Inverse Quadratic` get 0.52 to 1.3 decades, so their `out_tau`, `gamma`,
  bands and exports are longer and the golden outputs of those bases change;
  the default Gaussian and PWL keep half a decade and their results.
- `blocked-kf-1se` warm-starts each fold QP from the solution of the same
  fold at the nearest λ already solved, with the same losses to roundoff
  (bit for bit where the BLAS gives the same bits for the same input) and
  the same selection: a `LIB_data.txt` selection takes about 8 s
  instead of about 30 s, the bundled example about 3.5 s instead of 5 s.
- GUI: the Parameter Selection Method starts at `custom` with λ = 1e-3
  (`RidgeOptions.reg_param`), as in MATLAB DRTtools and 0.2, instead of mGCV,
  which stays the default of the API, and **τ windows** starts at
  **1/(2πf)** instead of **Off**. Importing a spectrum over another resets a
  λ applied from an envelope suggestion to `custom` at 1e-3.
- GUI: the window starts at the settings of MATLAB DRTtools, so a file gives
  the same DRT in both before anything is changed. **Inductance** starts at
  **Fitting w/o Inductance** (`induct_used=0`) instead of **Fitting with
  Inductance**, and the **Credible Level** at **99%** instead of 95%. The API
  defaults stay: `RidgeOptions.induct_used=1`, `BayesianOptions.credible_level=0.99`.
  On `data_1.csv` the fastest maximum of the DRT at start-up moves from
  1.0e-3 s to 2.1e-3 s, the value of DRTtools.
- GUI: controls that both tools have carry the words of MATLAB DRTtools:
  **Discretization** (was Method of Discretization), **Fitted Data** (Data
  Used), **Derivative Order** (Regularization Derivative), **Regularization
  (λ)** (Regularization parameter), **Shape Control** (RBF Shape Control) in
  the box **RBF Options** (Options for RBF), the box **Export** (Export
  Result), the buttons **Simple DRT**, **Bayesian DRT** and **Hilbert
  Transform** (Simple, Bayesian, BHT/KK), **Peak Count** and **Peak Fit**
  (Number of peaks, Run peaks), the views **Residual-Re**, **Residual-Im**
  and **EIS Scores** (Re Residual, Im Residual, BHT/KK quality scores), and
  the entries `Inverse quadratic`, `Piecewise linear`, `0th-order`,
  `1st-order` and `2nd-order`. **Fitted Data** lists `Re Data` before
  `Im Data`. The option values sent are unchanged (`"Inverse Quadratic"`,
  `"PWL"`, `"1st order"`, …). Status messages name the runs after their
  buttons (`Simple DRT run`, `Bayesian DRT run`, `Hilbert
  Transform run`). **Hilbert Transform** has a row of its own in the **Run**
  box.
- GUI: the window title gives the version, `pyDRTtools 2.4.1`.
- Estimated noise (`sigma_n=None`): σ̂² = RSS / ν with the residual degrees
  of freedom ν = n − 2 tr S + tr S² of the fit on the free (γ > 0)
  coefficients, S being its hat matrix, instead of n − tr K over every
  column; the residuals are not demeaned. σ̂ is the smaller of this estimate
  at the selected λ and at a low-bias reference
  λ_ref = min(λ, 1e-6 ‖A_S‖²_F / tr M_S), floored at 1e-6 times the RMS of
  the data (see Fixed). λ and the MAP are unchanged; `hat_trace` is n − ν at
  λ.
- Bayesian runs: `burn_in` defaults to `None`, half of `NMC_sample` (375 of
  the default 750; was 250). In the GUI a blank burn-in means the same.
- Exact HMC: a trajectory that roundoff carries through a wall is rejected
  as a self-transition (`diagnostics["drift_rejection_fraction"]`) instead of
  raising `HMCSamplingError`, and the samples are clipped to `>= 0`. During
  burn-in, 10 straight rejections halve `trajectory_time`, down to π/64;
  after burn-in it is frozen (`diagnostics["trajectory_time"]`, per chain).
  The stuck-chain error is raised only once the time cannot be shortened
  further. The chains start at `max(x, 1e-10 * max(1, max(x)))`, not at a
  floor relative to the median coefficient, which is 0 when most are.
- Bayesian runs warn when the band outside
  `[1/(2 pi f_max), 1/(2 pi f_min)]` is more than 1.5 times as wide as the
  widest band inside it.

- BHT: R_inf and L_0 have a flat prior and are projected out of the
  evidence by QR (REML), so the hyperparameters no longer depend on the size
  of the series terms (with R_inf = 500 Ω and a 5 Ω arc, σ_β of the real part
  was about 500, now 1.6). `BHTOptions` gains `induct_used` (default 0: no
  L_0; 1 fits L_0; 2 drops the inductive points above the fastest point with
  Z'' < 0) and `legacy_prior` (the 2020 Gaussian prior on R_inf and L_0, with
  L_0 always fitted). `der_used="coefficient identity"` needs
  `legacy_prior=True`. The noise floor is 10^-4 times the RMS of the
  projected part. The hyperparameters are optimized in a unit-free tanh
  coordinate from `u = 0` and four Halton starts, with equilibrated Cholesky
  log determinants; `optimizer_diagnostics["theta_0"]` moved to each part
  (`["real"]["theta_0"]`, `["imag"]["theta_0"]`), and `HT_single_est` takes
  `(Z_exp, A_nuis, A_DRT, A_H, M_DRT)`. BHT scores and the BHT golden
  outputs change.
- BHT residual bands: `band_re_agm` adds σ_n of the real part and
  `band_im_agm` that of the imaginary part (see Fixed); `hilbert_fit` and
  `EIS_score` take `legacy_prior`. `s_res` changes.
- BHT kernels scale the frequencies and the collocation times by one factor,
  the geometric mean of the frequencies, so every product f·τ of an extended
  or custom grid is kept.
- BHT `s_JSD`: `compute_JSD` is a deterministic Monte Carlo average of the
  log density ratio over 2 × 4096 seeded, stratified, antithetic standard
  normal draws (within 1e-4 of the exact integral), replacing the adaptive
  `quad_vec`. It is always finite, so a run no longer reports a NaN `s_JSD`
  with a `BHTNumericalError` message.
- BHT σ_λ where the data do not bound it. On many spectra the negative log
  marginal likelihood keeps falling, flat to 1e-6, as σ_λ grows, and each of
  the five starts stopped somewhere on that plateau, often where it began, so
  round-off chose the reported σ_λ: one 5 Ω arc with the same noise gave
  σ_λ = 1842 of the real part behind R_inf = 0, 500 or 5e4 Ω and 5115 behind
  5 Ω, and σ_λ = 1589 of the imaginary part, none of them an optimum. Each part
  now fits σ_n and σ_β again from the best start with σ_λ at the upper end of
  the search (six decades above the centre); if that fit is not worse, it is
  the result and `optimizer_diagnostics[part]["sigma_lambda_at_limit"]` is
  True: the data do not bound σ_λ, and the identity prior alone regularizes.
  The arc now gives σ_λ = 3.87e6 (real) and 3.34e6 (imaginary) behind every
  R_inf, σ_n and σ_β within 6e-6, and `s_HD_re` 0.658573. DRTtools applies
  the same rule under the same name. Of the BHT golden datasets
  `eisdata__data_1`, `eisdata__LIB_data` and `eisdata__LIB_data_2` move (σ_λ
  of both parts from between 15 and 365 to between 3.1e4 and 4.3e4; largest
  score change 4.8e-6, `s_JSD_im` of `LIB_data_2`, measured on Windows with
  Intel MKL); the ZARC spectra, whose σ_λ the data bound, are unchanged. The
  goldens were recorded on macOS, where a restricted update is allowed, and
  their BHT group is to be re-recorded there
  (`scripts/golden.py --update --group bht`); elsewhere `--check` does not
  gate BHT floats.
- File import (`load_eis_file`, `EIS_object.from_file`, the GUI and the CLI):
  a file whose rows are in no monotonic frequency order, such as several
  sweeps of a potentiostat, is sorted by descending frequency in memory
  instead of raising `EISInputError`. The file is never modified, ascending or
  descending files keep their order, and duplicate frequencies are still
  rejected. `EIS_object(freq, Z_prime, Z_double_prime)` still requires
  monotonic arrays.
- The peak companion of `io.export_drt` is `<stem>_peaks<suffix>` beside the
  table (`fit.csv` → `fit_peaks.csv`, `fit.txt` → `fit_peaks.txt`) instead of
  `<path>_peaks.csv` (`fit.csv_peaks.csv`), and has the delimiter and the
  encoding of its table.
- GUI labels as in MATLAB DRTtools: **Import Data** is **Data File**,
  **Imaginary column convention** is **Imaginary Column** and **τ basis
  grid** is **τ grid**; the sign warning at import names **Imaginary Column**.
  The GUI starts at **Auto (from header)** instead of **Z'' (signed)**, which
  reads every file without a sign in its header as before.
- GUI and plots: the ordinate of the DRT read `γ(τ) / Ω`, a density in τ
  that pyDRTtools does not plot; MATLAB DRTtools labels the same curve
  `γ(ln τ) / Ω` and offers g_τ = γ/τ in Ω/s as another quantity. The DRT
  view of the window, its exported figures and `plotting.plot_drt` now read
  `γ(ln τ) / Ω` (`plotting.GAMMA_LABEL`); the plotted values are unchanged.
  Seven error dialogs carry the titles of DRTtools: **Import Error** (was
  Import error), **Invalid Relaxation-Time Grid** (Invalid relaxation-time
  grid), **Export Error** (Export error), **DRT Fit Failed** (Simple DRT run
  error), **Bayesian Sampling Failed** (Bayesian DRT run error), **BHT Fit
  Failed** (Hilbert Transform run error) and **Peak Fit Failed** (Peak
  analysis error); the titles without a counterpart in DRTtools, the texts
  of the dialogs and the status messages are unchanged. The Import button
  reads **Import** instead of "Import " with a trailing blank; it keeps its
  width in the form (263 px in a 1200 × 850 window).
- Repository: 38 tracked files had mode 100755 (29 figures of the manual,
  its TeX source, the two scripts of the manual, `scripts/cli_smoke.sh`,
  `compare_legacy.py`, `golden.py`, `gui_smoke.py` and `verify.sh`, and
  `tutorial/generate_artificial_eis_data.py`), so on Windows with
  `core.filemode = true` git listed all 38 as modified and `git status` was
  never clean. No tracked file is executable any more; the scripts are run
  through bash and python as the documents already say.

### Fixed

- Seeded Bayesian runs that did not repeat with Intel MKL (the NumPy of
  Anaconda): MKL chooses its kernels by the memory alignment of the arrays,
  so the last bits of the linear algebra differed from process to process
  and the HMC trajectories amplified them. With MKL 2026.2 on Windows, four
  processes running the bundled spectrum (every third point) with `seed=3`,
  40 samples and 2 chains gave four different sets of draws (the first draw
  0.0394787374 to 0.0394787386, R-hat 1.126 to 1.175), also with
  `MKL_NUM_THREADS=1`, and once a Simple run differed in its last bits too.
  Importing pyDRTtools now sets the environment variable `MKL_CBWR=AUTO`
  (Intel's conditional numerical reproducibility) when NumPy is not yet
  loaded and the variable is not set; a value the user set is kept, and
  without MKL the variable does nothing. The command line, the GUI and the
  Windows application import pyDRTtools first and get it. The run records
  `diagnostics["blas_repeatable"]` and `diagnostics["blas"]` (the BLAS and
  its mode) and warns when MKL runs without reproducibility, as after
  `import numpy` before `import pyDRTtools`. The draws do not change where
  `MKL_CBWR` was set or where the BLAS is not MKL; the goldens are unchanged.
- Nonnegative ridge solve failing with `SolverError: The nonnegative
  least-squares solution violates its optimality conditions beyond
  roundoff` at long τ grid extensions: where SciPy's `nnls` stops at a
  passive set that is not the optimal one, `ridge_nnls.solve_nnls` now
  continues the Lawson-Hanson iteration from that set until the optimality
  conditions hold, before it tries the bounded-variable solver. Results
  that passed the check before are unchanged. On
  `tutorial/data/1ZARC_exact.csv` with a C2 Matern basis, 2nd-order
  penalty, λ = 100 and `tau_extension=(10, 10)` the run failed; it now
  reaches the minimum.
- Nonnegative ridge solve failing with `SolverError: The nonnegative
  least-squares solve did not converge in 620 iterations (Maximum number of
  iterations reached.)` on noise-free spectra at a very small λ:
  `ridge_nnls.solve_nnls` gave SciPy's `nnls` 10 iterations per coefficient
  and reported its `RuntimeError` at once, before the continued active-set
  iteration and the bounded-variable solver were tried; inside the `kf` and
  `re-im` scores the failure became an infinite score without a message. On
  a 61-frequency spectrum that the default basis represents exactly (R = 10 Ω
  and a log-normal DRT centred at τ = 1e-2 s, no inductance), `run_simple`
  with `cv_type="custom"` failed at λ = 1e-14 and 1e-16, and so did `GCV`
  with `adaptive_lambda_interval=True` and `mGCV` with
  `fallback_on_boundary=True`; λ = 1e-13 still worked. An iteration that runs
  out of its limit is now run again with 100 iterations per coefficient
  (6200 here, which converge in 0.01 s), and one that runs out of those too
  is replaced by the bounded-variable solver; each result is polished and
  checked like any other, and `SolverError`, which now names the steps
  tried, is raised only when none passes. The runs above now return with
  residuals of 6.4e-14 Ω and 5.7e-14 Ω. Solves that converged within the
  first limit are unchanged bit for bit; the goldens are unchanged.
- Peak fit failing with `SolverError: SVD did not converge`: when the exact
  trust-region step of a Gaussian least-squares fit raises a `LinAlgError`,
  which the LAPACK of Apple Accelerate does on some well-conditioned
  Jacobians, the fit is run again from the same start with LSMR steps.
  Fits that converged before are unchanged. On
  `tutorial/data/measured/data_1.csv` with λ = 1e-3 the Combined fit of 10
  peaks, the largest allowed number, failed on macOS; it now has a relative
  L2 error of 0.027.
- Peak fits that depended on the impedance unit: the Gaussians were fitted
  to the DRT in Ω, with the default gradient tolerance of SciPy's
  `least_squares`, an absolute bound in Ω², and a start amplitude of at least
  1e-12 Ω, so for a DRT whose values are small in Ω the fits stopped at or
  near their start. Spectra of batteries and stacks have |Z| of 1e-3 Ω and
  below. On three ZARCs (45 Ω at 1 ms, 37 Ω at 30 ms, 20 Ω at 2 s, φ = 0.9,
  behind 10 Ω) with λ = 1e-3 and 5 combined peaks, the second and third
  centres were 7.944e-4 s and 1.600e-3 s with areas 29.00 and 14.91 Ω; with
  Z × 1e-5 (areas divided by the scale) 7.972e-4 s and 1.606e-3 s with
  29.23 and 14.69 Ω, and with Z × 1e-6 1.016e-3 s and 1.966e-3 s with 44.55
  and 0.47 Ω, and a relative L2 error of 0.0498 instead of 0.0374. With 3
  peaks the third centre moved by 2.4 % at 1e-6. Every least-squares fit of
  the peak analysis (the sequential fits, the joint refit, the LSMR retry)
  now works on the DRT divided by its maximum, with amplitude bounds and
  floor relative to 1, as DRTtools does, and the amplitudes, the component
  curves and `gamma_fit_tot` are scaled back to Ω. Centres, widths,
  amplitudes divided by the scale and the relative L2 error now agree within
  1e-9 for Z scaled by 2⁻²⁰ to 2²⁷. At the unit of the example and of
  `tutorial/data/measured/LIB_data.txt` the peaks change by at most 1.7e-15
  relative (1 to 5 peaks, both methods). On
  `tutorial/data/measured/data_1.csv` the separate fit of 6 peaks moves
  most, by 1.6e-9 in a centre, 5.7e-6 in a width, 2.8e-6 in an amplitude and
  1.1e-8 in the relative L2 error (0.10220127146 → 0.10220127258); the
  combined fit of 6 peaks by at most 6.4e-8. The peak goldens stay within
  their tolerance and are not re-recorded.
- Envelope suggestion of λ with **Discard Inductive Data** (`induct_used=2`):
  `suggest_lambda_by_envelope` now drops the inductive high-frequency points
  first, as every run does, so the scan and the check of a supplied
  `sigma_n` use the points that the run fits. With too few points left it
  raises the same `EISInputError` as a run. Before, a call from a script
  fitted all points: on `tutorial/data/measured/data_1.csv` (107 points, 99
  kept) it suggested λ = 0.825 instead of 0.0178. The GUI, which hands the
  scan the spectrum it shows, already scanned the kept points.
- Documentation: the manual source describes the window as it is. The
  **Burn-in per chain** field is blank, which discards half of the samples
  (375 of 750); at least 6 draws must remain after it, not 100. The
  **Derivative Order** menu lists `0th-order`, `1st-order` and `2nd-order`;
  `"coefficient identity"` is named as a script option, and the Bayesian
  prior takes the three orders. The PWL penalties are the exact 0th- and
  1st-order integrals and a cell-weighted second difference, the matrices of
  DRTtools, not plain finite differences. A PWL DRT is reported on the full
  output grid, not on the collocation times only. The manual describes **τ
  grid** with **Custom range** and **τ grid extension**, the peak seeds of
  **Separate peaks** with **High freq. first** and **Low freq. first**, the
  limit of **Peak Count**, and the start-up at `custom` λ = 1e-3, and it
  prints the apostrophes of `Z''` in column names as typed. The user guide
  and the manual have a subsection "Reading a file header" on how
  pyDRTtools and DRTtools read the sign of `Z''`, the frequency unit, an
  explicit `-Z''` choice, the column order and `.mat` files; they no longer
  say that the two tools read every header of the user guide alike, since
  DRTtools takes the first three columns in order. The migration guide's
  Bayesian table no longer joins two rows, and its GUI-defaults table lists
  **Fitting objective**.
- Manual: the window screenshots show the current window, and the captions
  of the Simple and Bayesian DRT figures give the λ of the PWL run (2.7e-4)
  and the burn-in (375) with which the figures were made.
- Bayesian band on the fast side of the grid: the sampler integrated an
  unconstrained R_inf and L out of the joint Gaussian, so R_inf could go
  negative and trade against the fastest basis functions, which gave a
  plateau of about 10 Ω at small τ on extended grids. With the exact
  conditioning on `(L_MAP, R_inf_MAP)` the 99 % upper bound of a two-RC
  spectrum on `tau_grid=np.logspace(-7, 2, 91)` stays below 0.35 Ω for
  τ < 1e-4 s.
- Bayesian band at a large λ: the noise estimate took the smoothing bias of
  the fit for noise and widened the band many times. With the free-set
  degrees of freedom and the low-bias reference, σ̂ of the noise-free two-RC
  spectrum at λ = 1e-2 is below 0.065 Ω and the upper bound past the slowest
  data (τ > 10 s) below 1.5 Ω.
- Exact HMC no longer raises `HMCSamplingError` when roundoff carries a
  trajectory through a wall, nor returns slightly negative samples; a chain
  that starts stuck shortens its trajectory during warmup before the run
  gives up.
- A PWL Bayesian band was reported on the collocation times only; it is on
  the ascending fine grid, with pointwise quantiles of the interpolated
  draws.
- `induct_used=2` ("Discard Inductive Data") drops the same points in the
  API, the CLI and the GUI: from the highest frequency downward, every point
  until the first with Z'' < 0
  (`pretreatment.discard_high_freq_inductive`). `run_simple`,
  `run_bayesian`, `run_peak_analysis` and `batch` accepted the option but
  dropped nothing, and the GUI dropped every point with Z'' ≥ 0, also the
  noisy points of a capacitive arc (12 rows of the bundled example, where 2
  are inductive). `EISInputError` if fewer than five frequencies remain,
  the fewest a spectrum takes.
  `LIB_data.txt` keeps 100 of its 107 points.
- BHT residual bands swapped the two noise levels: the band of the real
  residual used σ_n of the imaginary part and the reverse, as in the 2020
  code. Each band now uses the part its residual compares with
  (`legacy_prior=True` keeps the swap).
- BHT with a series resistance much larger than the arc shrank R_inf
  towards 0 and inflated σ_β of the real part to its size (see Changed).
- A lower-end `GCV` selection on `LIB_data.txt` took about 30 s in the
  `blocked-kf-1se` fallback; with the warm starts it takes about 7 s, and
  0.05 s with `fallback_on_boundary=False`.
- Peak fits held every width at `w >= 0.1` in `ln tau`, wider than a sharp
  peak on a fine grid, and a second process that is only a shoulder raised
  `SolverError` (see Changed).
- Separate peak fits with `selection_policy="high_frequency_first"` or
  `"low_frequency_first"` seeded only the first component on a maximum of
  the DRT and the later ones on the residual, where the next maximum in tau
  order was a side lobe of the peak just fitted: on `data_1.csv` at
  λ = 1e-3, four high-frequency-first components sat at 1 to 9 ms with a
  relative L2 error of 0.99. They now take one seed per maximum of the DRT
  passing the thresholds (`result.candidates`), in increasing or decreasing
  tau, skip a maximum where no positive residual is left, and seed further
  components on the largest positive residual with a warning such as "7
  peaks requested: 6 seeded on DRT maxima, 1 on the largest positive
  residual." (four components at 1.1 ms, 8.7 ms, 81 ms and 2.0 s, error
  0.88; low-frequency-first 0.245 → 0.18). `"most_prominent"` and
  `peak_method="combine"` keep seeding on the largest positive residual and
  their results are unchanged.
- A peak fit whose thresholds reject every maximum of the DRT warns that
  all components were seeded on the residual; it reported an ordinary fit.
- GUI: importing a spectrum over another resets what was entered for the
  old one: the τ grid extension, the known σ_n and its check box, a custom λ
  applied from an envelope suggestion (a λ typed by hand stays) and an FWHM
  value converted on the old grid. Entries made before the first import are
  kept.
- GUI: a BHT run takes the inductance choice and the τ grid extension of the
  window; it ignored both.
- GUI: changing **Imaginary Column** after an import imports the file again
  with the new choice and clears the result, as **Import** does; if that
  import fails, its error is shown and the menu returns to the previous
  choice with the data and result unchanged. The menu was read only at
  import, so a run after a change used the old convention while the menu
  showed the new one, a combination the import refuses.
- GUI: a decimal comma in **Known σ_n** or **τ grid extension / decades**,
  the two fields that took a pair separated by a comma, was read as that
  separator without a message: `1,5e-3` in **Known σ_n** ran with the pair
  σ_n = (1, 0.005) Ω, `1,5` with (1, 5) Ω, and `0,5` in **τ grid extension**
  extended the grid by 0 decades on the fast side and 5 on the slow side
  instead of half a decade (only the sidecar of an export showed the pair),
  while every other number field, such as **Regularization (λ)**, refused
  `1,5e-3` with an error dialog. In the window the two numbers of a pair are
  now separated by a semicolon (`0.05; 0.02`, `0.5; 0.5`, and `0; 0` at
  start-up), and a text with a comma in either field opens an error dialog
  ("Known sigma_n takes one number, or two separated by a semicolon,
  written with a decimal point; got '1,5e-3'.") and starts no run. The
  command line keeps `--sigma-n 1,2`.
- GUI: switching **Shape Control** rewrote the value with 15 significant
  digits, which do not reproduce the double: FWHM coefficient 0.5 on the
  bundled spectrum became the Shape Factor `3.61573873508897` and, switched
  back, `0.499999999999999` (0.3: `2.16944324105339`, `0.300000000000001`).
  The field now shows the text typed for a mode again when it still converts
  to the value shown in the other mode, and writes a converted value with
  `repr` (`3.615738735088975`, which converts back to exactly 0.5).
- Units of the impedance columns: the unit at the end of the name of the
  real and the imaginary column was set aside without a look, so the first
  five rows of the bundled spectrum loaded under the headers
  `Frequency (Hz),Z' (Ohm),Z'' (mOhm)`, `freq / Hz,Z' / kOhm,Z'' / Ohm` and
  `freq [Hz],Z' [V],Z'' [Hz]`, with Z' and Z'' in units a factor 1000 apart
  or in no unit of impedance. The two units are now compared, without case,
  with Ω, the ohm sign, `ohm` and `ohms` taken alike, an SI prefix (m and M
  apart), an area (`Ohm cm²`) and blanks: when both columns carry a unit and
  the units differ, or a unit is not one of impedance, the file is refused
  with an error that names both columns and units ("... gives the real and
  the imaginary impedance as "Z' (Ohm)" (column 2) in 'Ohm' and "Z''
  (mOhm)" (column 3) in 'mOhm': the two columns are in different units.").
  Two equal units (`Z' (mOhm), Z'' (mOhm)`, `Z' (Ω), Z'' (Ω)`) and a unit on
  one column only (`Z' (Ohm), Z''`) load as before; the values are not
  converted, so the results stay in the unit of the file.
- Header diagnosis with an ohm sign: the lower case of Ω is the Greek ω, which
  the diagnosis of a header without a frequency column took for an angular
  frequency, so `Frequenz (Hz),Z' (Ω),Z'' (Ω)` was told that `"Z' (Ω)"`
  (column 2) and `"Z'' (Ω)"` (column 3) gave the frequency "in another unit
  or as an angular frequency (rad/s)". The words of an angular frequency are
  now looked for only in the names of columns that are neither the real nor
  the imaginary part, and in the name before its unit; that header gets the
  plain message that no frequency column is named.
- `Frequency (Hertz),Z',Z''` was refused as a frequency "in another unit or
  as an angular frequency"; `hertz` is now read as Hz, also as the suffix
  `freq_hertz`.
- CSV errors of semicolon files: when no delimiter reads a CSV file, the
  error is that of a reading that split the header into three or more cells,
  and a diagnosis of the header comes before other errors. A semicolon file
  with the header `Frequency (kHz);Z';Z''` is now told that the frequency
  must be in Hz, as the comma file is; it was told that its data were not
  numeric or that its header named none of the three columns. A file that
  starts with a blank line no longer fails with `Could not determine
  delimiter`.
- CSV rows that are not numbers: a row of a CSV file with text, or with an
  empty cell in one of the three columns read, is named by its line in the
  file and quoted, as in a TXT file: `Could not parse 'x.csv' as numeric data
  at line 8: invalid numeric row 'total,,'; expected numeric columns freq,
  Z', Z''.` The error named no row, or for an empty cell said only that
  `Z_prime` must contain only finite values. Rows of empty cells are still
  skipped.
- `LambdaSelection.describe()`, which the GUI, the CLI and the exports call,
  no longer raises `OverflowError` for a λ on the end of a search interval
  above about 1e154; the text is unchanged for every other λ.
- A custom `tau_grid` of two timescales with `rbf_type="PWL"` and
  `der_used="2nd order"` raises `OptionError` (it needs at least 3) when the
  options are built, instead of `SolverError` from the run;
  `suggest_lambda_by_envelope` raises `OptionError`, a subclass of
  `ValueError` as before, for a bad `credible_level` or `lambda_grid`, as
  for its other options, instead of a plain `ValueError`.
- The `metadata.json` of a failed batch item records the run options of the
  batch under `run_options` beside the error; it held only `imaginary`.
  `BatchResult` keeps these options as `options`.
- Batch warnings outside Bayesian runs: `batch_summary.csv` listed only the
  warnings of Bayesian items (`bayesian_warnings`), and `pyDRTtools batch`
  printed the λ lines and the failures only. The warning of a Simple item,
  such as that its imaginary column has the wrong sign, reached the console
  once per file as `<frozen runpy>:88: UserWarning: ...`, without the file
  name, and was otherwise only in the item's `metadata.json`. A batch of the
  bundled `1ZARC.csv` and a copy without header and with Z'' negated printed
  `processed 2 files: 2 succeeded, 0 failed` with exit code 0, and no cell of
  the summary held the warning, although the copy was fitted with an RMS
  residual of 5.1 Ω (real) and 11.7 Ω (imaginary), against 0.045 and
  0.052 Ω with the right sign. `batch_summary.csv` now has a `warnings`
  column for every method, the warnings of loading the file and of the run
  joined with ` | ` (`bayesian_warnings` is unchanged), and the command line
  prints `WARNING <input file>: <text>` after the lines of that file and
  counts the items with warnings in its last line: `processed 2 files: 2
  succeeded (1 with warnings), 0 failed`; the convergence warnings of a
  Bayesian item are these lines, after its summary line, instead of
  `Warning: ...` lines under it. It no longer shows these warnings as
  Python warnings as well; `run_batch` called from a script still does.
  Exit codes are unchanged.
- Bayesian runs: the source comment of the HMC start now says what the code
  does: coefficients are raised to at least 1e-10 times the largest one, and
  at least to 1e-10. Results are unchanged.
- BHT with `legacy_prior=True` on spectra that reach high frequencies: every
  score was 0 with status `"ok"` and no warning. The legacy prior keeps the
  nuisance column in the evidence, and in the imaginary part that column is
  2πf in Hz, so the centre of the six-decade search of σ_β and σ_λ, taken
  from the trace of AᵀA of the whole design, lay many decades below the DRT
  scale; the fit then explained nothing (σ_n of the imaginary part the RMS of
  the data, a zero DRT). The bundled `1ZARC.csv`, `negami_data.txt`,
  `zarc_data.txt` and `2ZARC3.csv`, which all reach 1e6 Hz, scored 0
  throughout (θ of the imaginary part of `1ZARC.csv` = [7.04, 3.4e-10,
  13.0]); one ZARC spectrum gave `s_mu_im` 0.9967 and `s_HD_im` 0.6024 on a
  window that ends at 1 Hz or 1e5 Hz and 0 on windows that end at 3e5, 1e6
  or 1e9 Hz. The centre now comes from the DRT columns and the DRT penalty
  only, as without the legacy prior; the prior, the likelihood and the
  posterior are unchanged. `1ZARC.csv` now scores `s_mu` 0.9993/0.9981,
  `s_HD` 0.6506/0.6294 and `s_JSD` 0.8348/0.7824 (θ of the imaginary part
  [0.053, 11.6, 6.19]), the other three files `s_mu` above 0.98 and `s_HD`
  above 0.37, and the ZARC spectrum gives the same scores (within 1e-3) on
  every window. Runs without `legacy_prior` are bit-identical. No golden
  case changes: the BHT goldens run the default prior. DRTtools applies the
  same rule.
- Custom range and `--tau-grid` without an upper limit: the window built the
  grid of the **min / s**, **max / s** and **pts / decade** fields for any
  count, on every keystroke. 1e-6 s to 100 s at 1e12 pts / decade stopped
  with `MemoryError` (58.2 TiB for 8000000000001 nodes) and at 1e300 with
  `ValueError: Maximum allowed size exceeded`; each escaped the field as an
  "Unexpected error" box per key typed, and a run then showed the raw NumPy
  text without restoring the fields. 1000 pts / decade gave 8001 nodes,
  which a Simple run did not finish in 240 s (801 nodes 3 s, 1601 nodes
  20 s, 3201 nodes 170 s), with Cancel heard only between its phases.
  `--tau-grid 1e-6 1e2 nan` and `... inf` ended with exit code 1 and a
  traceback (`ValueError: cannot convert float NaN to integer`,
  `OverflowError: cannot convert float infinity to integer`), and
  `--tau-grid 1e-6 1e2 2001` ran. The Custom range now takes at least 1
  point per decade and at most 2000 nodes, counted before the grid is
  built: a larger one is refused with "Custom τ range would have 8001
  nodes; at most 2000 are allowed. Narrow the range or lower pts /
  decade.", which keeps the last valid grid while the fields are typed (the
  effective ε does not move and nothing escapes) and, at a run, opens the
  error dialog, starts no run and restores the fields. `--tau-grid TAU_MIN
  TAU_MAX N` needs three finite numbers and N a whole number from 2 to 2000;
  otherwise it is a usage error (exit code 2) and no output folder is made.
  A `tau_grid` array passed to the functions is not limited. DRTtools has
  the same two limits.
- `plotting.plot_peaks` failing for what its docstring allows, and the
  window restyling the figures of the process that opened it.
  `plot_peaks(ax, entry)` with an `EIS_object` stopped with
  `AttributeError: 'NoneType' object has no attribute 'simple'` and with a
  `SimpleResult` with `AttributeError: 'SimpleResult' object has no
  attribute 'simple'`, where `plot_drt` draws nothing for an input without
  its result; `plot_bode(ax, result, part="bogus")` and `plot_residuals`
  with an unknown part stopped with `KeyError: 'bogus'`. Creating the window
  called `plotting.apply_plot_style(12, gui=True)`, which changed 27 entries
  of `matplotlib.rcParams` for the whole process and never restored them
  (`font.size` 10 → 12, `axes.grid` False → True, `axes.spines.top` True →
  False, `legend.frameon` True → False, ...): a script that called
  `launch_gui()`, or a program that embedded the window, had its own
  figures restyled. `plot_peaks` now draws nothing and returns for anything
  but a peak analysis, and `plot_bode` and `plot_residuals` raise
  `ValueError` naming the allowed parts. The window applies its style with
  `matplotlib.rc_context` only while it builds, redraws and saves its
  figure, so `matplotlib.rcParams` are unchanged after the window is created,
  a Simple run is drawn in every view and a figure is exported. Its views and
  exported PNGs are pixel for pixel those of before. The new
  `plotting.plot_style` returns the rcParams of the style;
  `apply_plot_style` still sets them for the process.
- `induct_used=2` telling a user who supplied enough points to measure more.
  The discard required 3 remaining points, a spectrum 5, so on 9 points of
  which the fastest were inductive, 4 or 3 remaining points gave "What
  happened: a spectrum needs at least 5 frequencies; got 4. Next step:
  measure or load more frequencies.", and only 2 remaining points gave the
  error of the discard. The discard now requires the 5 points of a spectrum
  (`spectrum.MIN_SPECTRUM_FREQUENCIES`), so 4 and 3 remaining points give
  "induct_used=2 discards the 5 highest frequencies, the inductive points
  (Z'' >= 0), and leaves 4; at least 5 must remain. Use another inductance
  option." Which spectra run and their results are unchanged.
- Texts that described code of 2.3: the `PyDRTtoolsError` docstring named
  the removed `runs.Bayesian_run`; the `progress` module said a cancelled
  entry "keeps its previous result" (an `EIS_object` holds no result); a
  comment of `io.json_safe` named an `rng` of `BHTOptions`, which refuses
  it (`PeakOptions.rng` is the one written as "provided"); and
  `suggest_lambda_by_envelope` gave the degrees of freedom of its noise
  check as n - tr K, where the code uses those of the ridge fit on its free
  coefficients, n - 2 tr S + tr S'S, as docs/methods/lambda-selection.md
  says.
- `scripts/gui_smoke.py` printed "method=None" for each of its four runs: it
  read the method from the spectrum (`window.data`), which holds no result
  since 2.4. It reads `window.result.method` now, prints `simple`,
  `bayesian`, `bht_consistency` and `peak_analysis`, and fails when the
  window holds the result of another method than the button pressed.
- Documentation: five statements that the code or another document
  contradicted. The migration guide said that 2.4 computes the same numbers
  as 2.3, except a BHT run that passed `rng`; it now says, as this entry
  does, that PWL runs, Bayesian bands and noise estimates, BHT scores, peak
  fits and `kf` selections differ, each with a link to its section, and
  gains the sections "`kf` selection" and "Peak fits". It said that the BHT
  computes the JSD score by deterministic quadrature; it is a deterministic,
  seeded Monte Carlo average (stratified draws). The DRTtools column of the
  R_inf table in "pyDRTtools and DRTtools" (user guide and manual) gave
  0.1113779914, 0.1113754358, 0.1113764118, 0.1109998938 and 0.1113764971 Ω
  for five of the seven runs on `data_1.csv`; DRTtools 2.1.1 gives
  0.1113779918, 0.1113754359, 0.1113764122, 0.1109998939 and 0.1113765029 Ω,
  the numbers of pyDRTtools, so R_inf agrees to 1e-9 Ω or better in all
  seven cases (the table said that γ agrees within 0.15 % of its maximum),
  and the noise estimate with L is 1.16e-4 Ω in both (DRTtools 1.164e-4, not
  1.17e-4). A new test compares the pyDRTtools column with `run_simple`
  (to 5e-10 Ω). "What differs by design" did not list `legacy_prior`: here
  `legacy_prior=True` is the 2020 model as a whole (the prior on R_inf and
  L_0, an L_0 fitted whatever `induct_used` is, and the noise level of the
  other part in the bands), where DRTtools takes three options,
  `legacy_prior`, `inductance` and `published_noise_assignment`. On a ZARC
  spectrum with an inductance (41 points) `legacy_prior=True` gives
  `s_res_re` = [0.8537 1 1], `s_HD` 0.7034 and 0.6203 and L = 6.475e-6 H
  whatever `induct_used` is, DRTtools the same with its three options true
  and other scores (`s_HD` 0.5842 and 0.5867) with `legacy_prior` alone; at
  their defaults the two give the same scores. `docs/methods/bht.md` and
  `BHTOptions` now say that `induct_used` 0 and 1 give the same run with
  `legacy_prior=True`, and a test checks it. On `2ZARC2.csv` the noise check
  of the envelope suggestion gives the ratios 52.59 (σ_n = 0.001) and 1.052
  (σ_n = 0.05), where `docs/methods/lambda-selection.md` said 54 and 1.08.
  No result changes.
- `suggest_lambda_by_envelope` took its envelope at the 95 % level by
  default, while the GUI button, `BayesianOptions` and the documentation use
  99 %: on the bundled spectrum the API suggested λ = 0.00681 and the button
  0.0178. Its arguments were converted without a check: a `threshold` of
  `"a"`, `None` or `[0.3]` raised `TypeError` from inside the scan, a
  `threshold` of NaN or -1 was accepted and suggested nothing
  (`lambda_ = None`), and a `credible_level` of `"abc"` or `None` or a
  `lambda_grid` of `"abc"` raised a plain `ValueError` or `TypeError`. The
  default is now `credible_level=0.99`, that of `BayesianOptions`, so the
  bundled spectrum gives 0.0178 by either route; the GUI button, which
  passes the level of the window, suggests what it did. Before anything is
  computed, `credible_level` must lie strictly between 0 and 1, `threshold`
  must be a finite number above 0 and a `lambda_grid` a one-dimensional
  sequence of at least two finite, positive numbers; anything else raises
  `OptionError` naming the argument and the value. A one-value
  `lambda_grid`, accepted before, is refused. No golden case changes.
- Tests: five tests of the default lane failed on Windows with Anaconda
  (NumPy 2.5.4 with Intel MKL 2026.2, PyQt5 5.15.11, `MKL_CBWR=AUTO`),
  because they assumed the machine the suite was written on.
  `test_every_button_shows_its_whole_label` (start-up and minimum size)
  failed with `135 >= 156` for **Simple DRT**: Qt's offscreen platform finds
  no fonts on Windows, so its labels have no real size. `tests/conftest.py`,
  `scripts/gui_smoke.py` and `scripts/verify.sh` now point it at the Fonts
  folder of Windows (`QT_QPA_FONTDIR`, unless set), where it finds 191
  families and the buttons use Segoe UI 9 pt as on the native platform; the
  test skips itself when Qt still finds no font.
  `test_run_simple_on_a_custom_grid_is_fast_and_recovers_the_two_rc_circuit`
  failed with `0.0553 < 0.05`: on an idle 44-core workstation four runs gave
  a minimum of 0.050 to 0.053 s. That test, the 51 × 91 assembly test (limit
  0.03 s, 0.019 to 0.021 s measured) and the two GCV timing tests of
  `test_lambda_selection.py` (0.25 s and 0.1 s) now compare with a reference
  timed in the same loop: the custom-grid run at most 10 times the same run on
  the default grid (about 6 measured), the assembly at most 100 times the
  Toeplitz assembly of the default grid (about 35; the adaptive quadrature it
  replaced, about 450), a GCV selection at most 3 times the fixed-λ run of the
  same spectrum (1.0 on `LIB_data.txt` and 1.4 on `zarc_data.txt`; an SVD per
  λ gave about 6 and 7). `test_blocked_kf_1se_solves_one_fold_qp_from_scratch_per_spectrum`
  (both cases) required the warm-started fold losses to equal the cold ones
  bit for bit; 806 of 810 differed, by at most 8.1e-14 (7.7e-12 relative).
  It, and `test_blocked_kf_1se_warm_started_fold_solves_are_the_cold_solves_to_roundoff`
  (renamed from `..._bit_for_bit`), now compare them with the roundoff budget
  of the suite, and require the λ selected from the cold losses to be exactly
  the λ selected from the warm ones. No result changes.
- `prepare_eis_arrays(..., flag_outliers=True)` flagging the good neighbour
  of an outlier in the first or last row and keeping the outlier: an end row
  has no residual of its own, so its deviation showed only in the residual of
  the row next to it, which was flagged and, with `filter_outliers=True`,
  removed. On a 60-point R + RQ spectrum (1e5 to 0.1 Hz, 0.01 Ω noise), +3 Ω,
  −3 Ω or +3j Ω on row 0 gave `outliers == (1,)` and on row 59 `(58,)`; of
  200 seeded spectra with an outlier of 0.5 to 5 Ω in row 0 (row 59), 171
  (170) flagged the good row and none the outlier. A flag on the second row
  from an end now moves to the end row when the third row, whose residual an
  outlier in the second row raises to (1 − f) times its own (f the
  interpolation fraction of the third row, about 1/2), stays below half of
  that. The same spectra now flag the outlier in 171 (170) of 200 and a good
  row in none; outliers in rows 1, 2, 30, 57 and 58 and clean spectra
  (0 flagged rows in 200) are flagged as before, and the goldens are
  unchanged.

### Kept

Considered for removal in 2.4 and kept unchanged:

- The supplied-σ_n check of the envelope λ suggestion (`sigma_ratio`,
  `sigma_ratio_bounds`, `sigma_mismatch`), next to its scan and the GUI
  button.
- `BayesianResult.Sigma_gamma`, still computed in every Bayesian run: it
  costs well under 0.01 % of the run time on the bundled example.
- `pyDRTtools.pretreatment`, with its documentation page and tests.

## 2.3.9 (2026-11-16)

### New

- `SimpleResult.extension_fraction`: the fractions `(fast, slow)` of the
  polarization resistance carried by basis functions centred outside
  `[1/f_max, 1/f_min]`, the measured grid `tau = 1/f`. It is the share that
  `tau_extension` added, `(0, 0)` on the default grid, and raises no warning.
  `extrapolated_fraction`, the shares outside
  `[1/(2 pi f_max), 1/(2 pi f_min)]`, is unchanged and still drives the
  warnings. Both are shown, labelled `1/(2πf)` and `1/f`, in the
  `window_fractions` diagnostics of `metadata.json`, in four new columns of
  `batch_summary.csv` and in the GUI run details;
  `SimpleResult.window_fractions()` returns them under the same keys. Results
  and the golden outputs are unchanged. See
  [Tau and sign conventions](docs/methods/tau-convention.md#grid-diagnostics).
- `window_markers=None | "1/f" | "1/(2pi f)" | "both"` of `plotting.plot_drt`
  and `plotting.plot_peaks`: thin vertical lines at both
  ends of `[1/f_max, 1/f_min]` (dashed) and of
  `[1/(2 pi f_max), 1/(2 pi f_min)]` (dotted), with legend entries; the x
  range widens to show a marker outside it. The default `None` leaves the
  figures as before. The GUI offers the choice as **τ windows** in the bar of
  plot views, off by default. See
  [Tau and sign conventions](docs/methods/tau-convention.md#window-markers-on-drt-plots).
- `SimpleResult.lambda_sensitivity`: when `tau_extension` is nonzero or the
  run has an edge peak, the prepared ridge system is solved again at
  `lambda / 10` and `10 lambda` (no re-assembly), and
  `{"lambda": (...), "R_inf": (...), "L": (...)}` records the three
  solutions; `None` otherwise. A `CollocationGridWarning` reports an `R_inf`
  spread above 5 % of the polarization resistance
  (`grid_diagnostics.LAMBDA_SENSITIVITY_R_INF_FRACTION`). Runs on the default
  grid without an edge peak are unchanged, and so are the golden outputs; runs
  with an edge peak can now carry this second warning. See
  [Tau and sign conventions](docs/methods/tau-convention.md#grid-diagnostics).

### Fixed

- Edge peaks on sparse grids: the reach within which a DRT peak counts as an
  edge peak, two basis FWHM, is now capped at a quarter of the grid span in
  `ln tau` (`grid_diagnostics.EDGE_PEAK_MAX_SPAN_FRACTION`), and a peak counts
  only at the nearer end. Before, on a grid of a few frequencies two FWHM
  could exceed half the span, and a peak in the middle of the grid was
  reported at both ends, with `tau_extension=(1, 1)` suggested. Results and
  the golden outputs are unchanged; such runs no longer carry the edge-peak
  warning or the lambda sensitivity check it triggered. See
  [Tau and sign conventions](docs/methods/tau-convention.md#grid-diagnostics).

### Changed

- Slow-side mass on the default grid is a note, not a warning. With
  `tau_extension=(0, 0)`, a slow `extrapolated_fraction` above 5 % no longer
  raises a `CollocationGridWarning`; it goes to the new
  `SimpleResult.notes` (a tuple of strings, empty by default), is logged at
  INFO and is listed after `Note:` in the GUI run details. The note quotes
  both slow fractions (outside `1/(2πf)` and `1/f`) and points to a diffusion
  or blocking element, such as a Warburg element or a CPE, rather than to the
  grid. The bundled battery spectra (`LIB_data.txt`, `LIB_data_2.txt`) thus
  no longer warn about slow-side mass on the default grid; they keep their
  other warnings, the lambda fallback and the fast-end edge peak. With a
  nonzero `tau_extension` the slow side still warns. Both fractions are still
  stored and exported, and results and the golden outputs are unchanged. See
  [Tau and sign conventions](docs/methods/tau-convention.md#run-notes).
- `tau_extension` is capped at `MAX_TAU_EXTENSION_DECADES` (4) decades on
  each side: a larger fast or slow entry raises `OptionError` from the API
  (`run_simple`, `run_bayesian`, `run_peak_analysis`, `run_batch`,
  `build_options`), from `pyDRTtools batch --tau-extension` (a usage error,
  before the output folder is made) and from the GUI **τ grid extension /
  decades** field. The edge-peak warning's suggested `tau_extension` stops at
  the cap, and a flagged side already at 4 decades is reported as such.
  Results within the cap and the golden outputs are unchanged. See
  [Tau and sign conventions](docs/methods/tau-convention.md#extending-the-collocation-grid).
- Internal cleanup of the numerical core (results unchanged):
  - `rbf_kernels.penalty_problem` replaces `SecondOrderCapability`,
    `second_order_capability` and `require_second_order` as the one place
    that defines which basis and penalty pairs exist.
  - `ridge_core.require_proper_posterior`,
    `lambda_selection.select_lambda_for` and `lambda_selection.scorer_for` no
    longer take a `noise` argument; they derive the noise model from
    `options.sigma_n`.
  - The TXT reader moved from `spectrum.py` to `io.py`, next to the CSV
    reader.

## 2.3.8

### New

- `tau_extension=(fast, slow)`, an option of the Simple, Bayesian and peak
  runs: the collocation grid `tau = 1/f` continues by that many decades past
  `1/f_max` and `1/f_min`, at the mean log spacing of the measured grid.
  `run_simple`, `run_bayesian`, `run_peak_analysis`, `run_batch`,
  `build_options`, the 0.2 functions of `pyDRTtools.runs` and the envelope
  scan take it; `pyDRTtools batch` has `--tau-extension FAST SLOW`, and the
  GUI a **τ grid extension / decades** field. The default `(0, 0)` gives the
  results of 2.3.7. With an extension `SimpleResult.tau`, `x`, `mu`, the
  columns of `A_re`, `A_im`, `M` and the Bayesian draws have more entries than
  there are frequencies. BHT keeps `tau = 1/f` and rejects the option.
- Grid diagnostics of every ridge run, raised as
  `grid_diagnostics.CollocationGridWarning` (a subclass of `Warning`, so
  filters on `RuntimeWarning` do not catch it) and kept in `result.warnings`:
  - `SimpleResult.edge_peak`: a DRT peak within two basis FWHM of the first
    or last collocation time; the warning names the `tau_extension` to try.
  - `SimpleResult.extrapolated_fraction`: the fractions `(fast, slow)` of the
    polarization resistance carried by basis functions centred faster than
    `1/(2 pi f_max)` and slower than `1/(2 pi f_min)`. Above 5 % the run
    warns that `R_inf` and `L` (fast side) or the low-frequency resistance
    (slow side) are weakly determined there.

  A Bayesian or peak result reads them from `result.ridge`. Spectra with a
  large low-frequency contribution, such as the bundled battery spectra, warn
  on the default grid, which already reaches 0.8 decades past
  `1/(2 pi f_min)`. See [Tau and sign conventions](docs/methods/tau-convention.md).

### Changed

- `output_tau_density` counts output points per collocation time; on the
  default grid that is per input frequency, as before.

## 2.3.7

The first release since 0.2: an improvement and robustification of the same
science, for correctness, reproducibility and scripting. Scripts using
`runs.EIS_object`, `simple_run`, `Bayesian_run`, `BHT_run` and `peak_analysis`
keep working with the same positional arguments; the helper modules of 0.2
(`basics`, `HMC`, `nearest_PD`, `parameter_selection`) have moved. See
[migrating from 0.2](docs/migration.md). The version numbers between 0.2 and
2.3.7 were development versions that were never published, so this entry
lists the changes since 0.2.

### New

- A headless API (`load_eis_file`, `run_simple`, `run_bayesian`,
  `run_bht_consistency`, `run_peak_analysis`, `run_batch`, `export_batch`):
  validated options, frozen results, typed exceptions, progress callbacks and
  cancellation. `build_options(method, options, **overrides)` returns the
  validated options of a run, and every run result has `ridge`, the Simple
  result it was built on (`None` for BHT).
- `pyDRTtools batch` runs and exports many files from the command line; it
  expands patterns such as `data\*.csv` itself, also in cmd.exe and PowerShell.
  Its Bayesian flags need `--method bayesian`. A batch stopped by Ctrl-C or
  an unexpected error keeps the files it finished; in Python the exception
  carries them as `partial_result`.
- λ selector `blocked-kf-1se`; `coefficient identity` penalty; PWL penalty
  modes; known noise levels (`sigma_n`).
- Bayesian bands from several seeded chains, with R-hat, bulk and tail ESS
  and Monte Carlo errors. The GUI and `pyDRTtools batch` run one process per
  chain; in Python `parallel=True` does, and the chains run one after the
  other by default, with the same draws.
- An optional Gibbs sampler (`sampler="gibbs"`). Its draws stay non-negative
  and vary also for a coefficient whose conditional mean lies far below 0
  (about 1e8 standard deviations), where the sum of the bound and the draw
  loses the draw to rounding.
- A standalone Windows application and per-user installer, built by
  `packaging/windows/build.bat` (PyInstaller and Inno Setup) or the `Windows app`
  workflow; the build self-tests the executable, including a Bayesian run with
  chains in parallel processes. Its shortcuts carry the application's
  AppUserModelID, so the running window groups with its pinned shortcut in
  the taskbar. Adapted from the installer of Adeleke Maradesa.
- GUI: runs in the background with **Cancel run** (on a thread with 16 MiB of
  stack, which a NumPy built on OpenBLAS needs on macOS), a Details dialog
  with the run's warnings, an envelope-based λ suggestion, a burn-in entry and
  metadata sidecars for every export. It has an application icon, also in the Windows
  taskbar when started from Python, and Help > About names the authors, the
  licence, the project and issue pages and how to cite pyDRTtools.
- GUI layout: HiDPI support; the window opens within the screen and fits a
  full-HD display up to 175 % scaling; the Run, Peak and Export boxes stay
  visible. The window keeps its light colours on a desktop in dark mode, and
  on macOS its text has the size it has on Windows (12 points there are the
  12 pixels of 9 points on Windows).
- GUI messages: a warning when the imaginary column looks like -Z''; after a
  BHT run the fields read `R_inf (BHT)` and λ `n/a (BHT)`; closing asks first.
- A leading `~` in the path of an input or an export is the home folder.
- Error messages show a file path as typed and the reason as a sentence; on
  Windows they suggest closing a file that Excel or another program has open.
- TXT and CSV files are read the same way on every platform and locale:
  UTF-8 with or without a BOM, UTF-16 with a BOM, or Windows-1252. CSV files
  separated by semicolons with decimal commas, as Excel writes them in German
  and many other locales, are read, and rows of empty cells (`,,` or `;;`)
  are skipped.
- A header that names the columns is read, in CSV and in TXT files. A TXT
  header is read like a CSV header: split at tabs if it has any, else at
  spaces, quotes removed, one name per column, freq, Z' and Z'' each named
  once (in any order: `freq imag real`, `"freq" "Zim" "Zre"`,
  `freq Zmod Phase Zre Zim`), other names for extra columns; any other
  header, also a title line or `col1 col2 col3`, is rejected with the reason.
  0.2 read files without a header only: it passed a TXT file to
  `numpy.loadtxt`, which fails on every header.
- Warnings: a run keeps its warnings (an ill-conditioned ridge system, a λ
  on the edge of the search interval, a fallback, chains that did not
  converge, a poor peak fit) in `result.warnings`, and exports write them and
  `noise_diagnostics` to the `diagnostics` of the `.metadata.json`. They are
  Python warnings that point at the line that called pyDRTtools; each run
  collects its own, also in threads, and leaves the warning filters alone.
  0.2 printed its messages.
- Plots: one typeface for text and math, axis labels as "quantity / unit"
  (Z′ / Ω, f / Hz), a square Nyquist plot, red and black BHT/KK score bars.
- `pyDRTtools.pretreatment`: explicit sorting, outlier flags and inductive-tail
  correction (`prepare_eis_arrays`, `estimate_high_frequency_inductance`,
  `correct_inductive_tail`, also in `pyDRTtools.api`); `pyDRTtools.plotting`
  without Qt.
- The envelope λ suggestion says when its λ is only the smallest value of the
  scan (`at_grid_minimum`) and flags a supplied σ_n far from the estimated
  noise (`sigma_ratio`, `sigma_ratio_bounds`, `sigma_mismatch`).

### Fixed

- The ridge problem is solved exactly: as a nonnegative least-squares problem
  on `[A; sqrt(λ) L]` with `L'L = M`, by the Lawson-Hanson method, checked
  against its optimality conditions (with SciPy's bounded-variable solver as
  the fallback where that check fails). 0.2 took CVXOPT's interior-point
  solution, which stops at the solver's own tolerances (by default a relative
  gap of 1e-6) without a check of the result. That gap is relative to an
  objective without the constant |Z|^2: at a fixed λ the DRT of 0.2 was off
  by 0.1 % to 6 % of its largest value on `negami_data.txt` and
  `LIB_data.txt` (Gaussian and C2 Matern, both penalty orders), and with
  CVXOPT's tolerances at 1e-12 it agrees with 2.3.7 to 1e-5 on the first.
- The penalty matrices of `C4 Matern` and `C6 Matern` were 9 and 225 times
  too large: 0.2 left out the squares of the factors 1/3 and 1/15 of these
  two bases. The same DRT now needs a λ that is 9 (C4) or 225 (C6) times the
  λ of 0.2, as a `reg_param` and as a selected value.
- Frequencies whose logarithmic spacing varied by less than 1 % (standard
  deviation over mean) were treated as evenly spaced, and each matrix was
  built from its first row. On `tutorial/data/measured/LIB_data.txt` (0.98 %)
  that changed the DRT by up to 19 % of its largest value (Gaussian, 2nd
  order). The shortcut is now taken only where the spacings agree to 1e-10.
- Re-only and Im-only fits reported 0 for the series element their part
  cannot determine: R_inf of an `Im Data` fit, and L of a `Re Data` fit with
  `induct_used=1`. Such a value is now NaN (`nan` in CSV files, `null` in
  JSON), and so are the fit and residual of the other part, which contain
  it: the real residual of an `Im Data` fit was the data minus a fit without
  R_inf, 10 Ω on the bundled example.
- Ascending-frequency files gave a negative shape factor, which flipped the
  sign of the penalty matrix: 2nd-order runs failed, 1st-order runs gave
  DRTs about 10 % different (`tutorial/data/2ZARC3.csv`) and a wrong R_inf.
  The result no longer depends on the order of the rows, and neither does the
  selected λ: λ selection scores the spectrum sorted by ascending frequency
  (the default run on `tutorial/data/measured/LIB_data.txt` selects 2.5e-4
  as given and reversed).
- GCV usually stayed at its starting value `reg_param`: the search was a
  local optimizer started there.
- The GCV, mGCV, rGCV and L-curve scores, and the trace of the hat matrix in
  the noise estimate, come from the singular vectors of the stacked system
  `[A; sqrt(λ) L]`, `L'L = M`. 0.2 inverted the Gram matrix `A'A + λM`, whose
  condition number is the square of that system's: with a broad basis (a
  Gaussian `FWHM Coefficient` of 0.3) scores computed from the Gram can be
  wrong in their second digit.
- Credible bands were quantiles of the coefficients mapped through the
  basis, two to three times too wide on the bundled example; they are now
  quantiles of the sampled DRT.
- BHT failed on current SciPy (2-D starting point).
- On Windows an export to a path of 260 characters or more now succeeds also
  where long paths are not enabled.

### Changed

- The default λ selector is mGCV instead of GCV, which often under-smooths
  noisy multi-arc spectra; `cv_type="GCV"` keeps the 0.2 criterion, with the
  global search below.
- Input data need at least 5 frequencies, positive, unique and strictly
  monotonic; bad data raise `EISInputError` instead of giving NaN results.
- λ selection scans the whole interval on a log grid and refines every
  valley of the score, instead of a local search from `reg_param`. The default interval is
  `(1e-8, 1e2)` (was `(1e-7, 1)`), and a λ on its edge raises a warning.
  When GCV, mGCV, rGCV or kf select the lower end, the run falls back to the
  slower `blocked-kf-1se` and records the requested and effective method and
  why; a λ it returns outside `lambda_interval` raises a warning.
- For `Re Data` and `Im Data`, GCV, mGCV and rGCV score the fitted part; 0.2
  scored both parts whatever the choice. mGCV is infinite where
  `n - rho tr K` is not positive (0.2 squared the negative value). `LC` is the
  curvature of the L-curve for the penalty matrix M; 0.2 used the formula of
  the identity penalty.
- Bayesian runs: 4 chains of `NMC_sample=750` draws with `burn_in=250` (was
  one chain of 2000), with at least 6 retained draws per chain; R and L are
  held at their MAP values and the DRT is sampled from the exact Gaussian
  conditional given them (integrating an unconstrained R_inf out let it go
  negative and fill a spurious fast-tau plateau on extended grids); the noise
  level is sqrt(RSS / (n - tr K)) when not given; convergence problems are
  warnings. `der_used="coefficient identity"` raises an `OptionError` in a
  Bayesian run: the prior is a derivative penalty only.
- A Bayesian run whose HMC chains cannot move (a tiny λ on near-noiseless
  data, or a broad basis) fails within seconds with a `SolverError` that names
  λ and the basis and suggests what moves the chains; 0.2 returned a band
  from such a chain. The GUI keeps the MAP. Rows of the output grid where the
  basis is negligible are left out of R-hat and ESS and counted in
  `diagnostics["negligible_rows"]`.
- Numerical failures inside the ridge QP, the lambda selectors, the BHT
  optimizer and the HMC trajectories raise `SolverError`, which is a
  `RuntimeError`. The `run_*` functions report every numerical failure as
  `SolverError`; the 0.2 functions let other numerical exceptions, such as a
  `LinAlgError` of a sampler factorization, through unchanged. A failed
  forward-matrix quadrature has its reason code in `details["reason_code"]`,
  as BHT failures do.
- Exact HMC fixes: feasibility checks, both wall-crossing roots, and a
  per-trajectory reflection cap that rejects the move.
- BHT: a bounded, seeded L-BFGS-B fit with the best of five starts, a
  deterministic JSD score, a noise floor of 10^-4 times the median |Z|; a run
  whose every fit fails returns `status="failed"` with NaN scores and warns,
  as does a run whose scores come from a restart after a failed start. When the
  Jensen-Shannon integral of one part does not converge, only its `s_JSD_re`
  or `s_JSD_im` is NaN and the run keeps its fits and other scores.
- Peaks: refinement is bounded least squares; `peak_method="separate"` keeps
  each centre between the valleys around its maximum. `peak_analysis` raises
  `ValueError` when fewer than `N_peaks` peaks are detected (0.2 lowered
  `N_peaks`), and `entry.df` starts with a `tau_s` column before the
  `Gaussian_k` columns. `peak_analysis.peak_fct` returns the DRT of a ZARC
  for `fit="ZARC"`, 1/π times the value of 0.2, and that of a
  Havriliak-Negami element for `fit="HN"` (0.2 had `1 + cos(πφ) x + x²`
  where the DRT has `1 + 2 cos(πφ) x + x²`, and an angle kept in the first
  quadrant); an unknown `fit` raises `ValueError`. The Gaussian is unchanged.
- After `Bayesian_run`, `entry.mu` and `entry.Sigma_inv` include R and L (DRT
  parts: `entry.result.mu_gamma`, `Sigma_inv_gamma`); `entry.Xs` is chain 1.
- Unknown options and invalid option values raise `OptionError`, a
  `ValueError`, with the valid ones named; so does an `imaginary` that is not
  `None`, `"Zpp"` or `"-Zpp"`, wherever it is passed.
- Forward matrices use one adaptive quadrature that resolves narrow and wide
  bases. The integral runs over the whole line; 0.2 cut it at
  `ln(tau/tau_m)` = ±50. Only `Inverse Quadratic` decays slowly enough to
  notice: R_inf of the bundled example is 9.57 Ω where the window gives
  9.65 Ω (10 Ω is exact), and `rbf_forward_window=(-50, 50)` gives the matrix
  of 0.2.
- `PWL` with `2nd order`: the difference operator uses the spacing on both
  sides of a node; 0.2 used the left one for all three coefficients. The two
  agree for evenly spaced frequencies.
- `C0 Matern` with `2nd order` raises `OptionError`: the second derivative
  of this basis is not square-integrable.
- GUI: the window opens with mGCV, **Fitting with Inductance**, 4 chains of
  750 samples and a 95% band; the 0.2 window opened with a fixed λ of 0.001,
  **Fitting w/o Inductance**, 1000 samples and a 99% band.
- Python 3.12 or newer, tested up to 3.14; SciPy 1.16.2 or newer, the first
  release whose nonnegative least-squares solver is the compiled
  Lawson-Hanson method without a memory leak; pandas 2.2.2 to 3; the GUI is
  the `gui` extra; CVXOPT, scikit-learn and requests are no longer needed.
- `launch.py` is gone; use `python -m pyDRTtools`.

### Removed

- The bases `Cauchy` and `Inverse Quadric`; selecting one raises
  `OptionError` with the reason. Their slowly decaying tails took the series
  resistance into the DRT: on `tutorial/data/2ZARC1.csv` (R_inf = 10 Ω, noise
  0.05 Ω) both returned R_inf = 0, as in 0.2, with residuals of 2.4 and 4.3 Ω
  and a DRT 44 % and 52 % away from the exact one.
- `requirements.txt` and `setup.py`; install from `pyproject.toml`.
- The modules `pyDRTtools.basics`, `HMC`, `nearest_PD` and
  `parameter_selection`. Their functions moved or were replaced; the table in
  [migrating from 0.2](docs/migration.md#where-the-02-modules-went) gives the
  new home of each.
- `pyDRTtools.fGP`, a finite-Gaussian-process module nothing used.
- Writable result attributes on `EIS_object`: they are read-only views of
  `entry.result`. `entry.method` is `"bayesian"` instead of `"credit"`. The
  intermediate matrices `A_re_temp`, `A_im_temp` and, after a Simple run,
  `M_temp` are no longer kept.
