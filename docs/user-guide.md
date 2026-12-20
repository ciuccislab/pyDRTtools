# User guide

## Input files

A spectrum has three columns: frequency in Hz, the real part `Z'` and the
imaginary part `Z''` in Ω. pyDRTtools reads

- CSV files, separated by commas or semicolons, with or without a header. A
  semicolon file may use decimal commas, as Excel writes it in many locales.
  With a header, the columns are found by name (for example `Freq`, `Real`, `Imag`);
- TXT files with whitespace-separated columns and an optional text header. The
  header is split at tabs if it has any, else at spaces, and needs one name per
  column (an empty first name, as pandas writes for its index, is allowed).
  It is read by name like a CSV header, so freq, `Z'` and `Z''` must each be
  named once (`freq imag real`, `"freq" "Zim" "Zre"`, `freq Zmod Phase Zre Zim`)
  and other names mark extra columns; any other header, also a title line or
  `col1 col2 col3`, is rejected;
- `.z` files (suffix `.z` or `.Z`), as Scribner's ZPlot writes them, or with
  three plain columns ([ZPlot .z files](#zplot-z-files)).

Text files may be UTF-8 (with or without a BOM), UTF-16 with a BOM, or
Windows-1252.

In CSV and TXT files, lines that start with `#`, `%` or `//` (after blanks)
are comment lines and are skipped, above the header and between data rows;
in a TXT file the text after a `#` is a comment too. A line that starts with
`;` is no comment, since the semicolon is a CSV delimiter. A title line
without a comment mark is not a header, and the error says to start it with
`#`.

A header name is compared exactly, without case, with these names:

| Column | Names |
| --- | --- |
| frequency | `freq`, `frequency`, `f` |
| real part | `real`, `zreal`, `z_real`, `z'`, `z′`, `z_re`, `zre`, `re_z`, `rez`, `re(z)`, `re z`, `z_prime`, `zprime` |
| imaginary part | `imag`, `imaginary`, `zimag`, `z_imag`, `z_imaginary`, `z''`, `z"`, `z″`, `z′′`, `z_im`, `zim`, `im_z`, `imz`, `im(z)`, `im z`, `z_double_prime`, `zdoubleprime`, `signed_z_double_prime`, `signed_zdoubleprime` |

`signed_Z_double_prime`, the name that DRTtools writes in its sample files,
names the signed `Z''`; its `signed` is no sign marker.

Before the comparison a unit at the end of the name is set aside: `(Ohm)`,
`[Hz]`, `/ Hz` and the suffixes `_Hz`, `_hertz`, `_Ohm` and `_ohms`, so that
`Frequency (Hz)`, `Frequency (Hertz)`, `freq_Hz`, `Z' / Ohm` and `Z'' (Ohm)`
are read. The frequency must be in Hz: a frequency in another unit
(`Frequency (kHz)`) or an angular frequency (`omega`, `rad/s`) is not read,
and the error says so. The impedance may be in any unit of impedance, one
for both columns. A prefixed unit (`mOhm`, `kOhm`, `µΩ`, ...) is converted
to Ω when the file is read, and an area-specific one (`Ohm cm²`, `mOhm cm²`)
to Ω cm² with the same area; `EIS_object.impedance_unit` (`"Ω"` or
`"Ω cm²"`) is then the unit of the values, the results, the plot labels,
the resistances that the grid warnings and notes quote (`Ohm` or `Ohm cm²`)
and the `impedance_unit` row of the exports, and `impedance_unit_source` the
unit of the file. The GUI status line says when it converted. When both impedance
columns carry a unit, the units must agree:
they are compared without case and blanks, with `Ω`, `ohm` and `ohms` taken
alike, so `Z' (Ω), Z'' (ohm)` and `Z' (mOhm), Z'' (mOhm)` are read, and a
unit on one column only (`Z' (Ohm), Z''`) is taken for both; when that
unit converts or relabels the values (`Zreal (mOhm), Zimag` or
`Z' (Ohm cm2), Z''`), a warning names the two columns and says so. Different
units (`Z' (Ohm), Z'' (mOhm)`) or a unit that is not one of impedance
(`Z' [V]`) are refused with an error that names both columns. For two
units of impedance it says how to bring the columns to one unit, built
from the units of the file: for `Zreal (mOhm), Zimag (Ohm)`, "divide the
mOhm column by 1000 and label it Ohm". Removing the units from the header
converts nothing: both columns are then read in Ω as written, and the
mΩ column comes in 1000 times too large. A header that names a quantity
twice is rejected.

In a TXT header split at spaces a name cannot contain a space, so a unit or a
sign is written without one there: `freq_Hz Z'[Ohm] -Z''[Ohm]`,
`Freq(Hz) Re(Z) -Im(Z)`, `f/Hz Z_real/Ohm minus_Z_imag/Ohm`. A header split
at tabs takes every form of a CSV header, `Frequency (Hz)` and `Re Z` included.

The imaginary column is the signed `Z''` by default (negative for a capacitive
arc, see [sign conventions](methods/tau-convention.md#imaginary-part)). A
column that stores the positive `-Z''` is recognized by its name: `-`, `−`,
`minus` or `negative` before the name of the imaginary column (`-Z''`,
`-Zim`, `- Zim`, `minus_Z_imag`, `-Im(Z)`, `negative_Z_double_prime`) says
that it stores `-Z''`, and the loaders read it as with `imaginary="-Zpp"`.
A sign before the frequency or the real part is no convention, and such a
header is rejected. Without such a name, a file with the positive `-Z''` is
loaded with `imaginary="-Zpp"` (GUI: **Imaginary Column**, command line:
`--imaginary minus-Zpp`), which applies to any header. `imaginary="Zpp"`
keeps the values, and for a column that the header marks as `-Z''` it raises
`EISInputError`, since the two contradict each other. Without `imaginary`
(the default; `auto` on the command line, **Auto (from header)** in the GUI)
the header decides, and a column without a sign is kept. A mostly positive
column then triggers a warning, because it usually means the sign is wrong.

The loaded `EIS_object` records the convention applied in `imaginary`
(`"Zpp"` when the values were kept) and its origin in `imaginary_source`:
`"argument"`, `"header"` or `"default"`. The exports record both under
`run_options`.

pyDRTtools does not import the tables it exports ([Export](#the-gui)): the
DRT export (also `drt.csv` of a batch and the `_peaks` companion of a peak
analysis) holds no spectrum, and the spectrum of an **EIS fit** export
(`eis_fit.csv` of a batch) is the model of a run, not a measurement, so a
DRT of it would be the DRT of that model. Import the measured spectrum
instead. Such a table is recognized by its metadata rows and refused with
`EISInputError` (**Import Error** in the GUI), which names the type of
the table. For an EIS fit export it also says how to make a spectrum of
its fitted columns `freq`, `mu_Z_re` and `mu_Z_im` (`mu_Z_im` is the signed
`Z''`): delete the rows above the header and rename the two impedance
columns with the unit of the run, which the table does not carry but its
metadata records under `impedance_unit` (`<table>.metadata.json`, or, for
`drt.csv`, `eis_fit.csv` and `drt_peaks.csv` of a batch item, the
`metadata.json` of its folder; a `metadata.json` beside any other table is
not read), as in `Zreal (Ohm cm^2)` and `Zimag (Ohm cm^2)`. The other
columns are then ignored. Both tools read such a file, with the header
`freq (Hz), Zreal (Ohm cm^2), Zimag (Ohm cm^2)`, with every value and its
unit. The fit export of MATLAB DRTtools (`#` comment lines, then the
header `observation_frequency_hz, mu_Z_re_ohm, mu_Z_im_ohm, …`) is refused
the same way, with the same renaming advice; as DRTtools writes `_ohm` in
these names even for Ω cm² data, the message takes the unit from its
`# impedance_unit:` comment.

Invalid data raise `EISInputError`; the rules are on [Input checks](methods/pretreatment.md).

### ZPlot .z files

A `.z` file is read by its content. pyDRTtools takes it for ZPlot output when
it has a line `End Comments`, a column header that names `Freq(Hz)` and
another ZPlot column (`Ampl`, `Z'(a)`, ...), or a first line that starts with `ZPlot`. These
layouts are read:

- the comment block of settings that ends at `End Comments`, with the column
  header as its last line, then the rows (ZPlot 2 and 3, `ZPLOT2 ASCII` in the
  first line; tab-separated, shown here with spaces):

  ```text
  ZPLOT2 ASCII
    Measured Data, ZPlot:       3.2c
    ...
    Freq(Hz)  Ampl  Bias  Time(Sec)  Z'(a)  Z''(b)  GD  Err  Range
  End Comments
  3.000000E+05  1.0000E-02  0.0000E+00  2.670000E+00  1.4777E+02  -1.1335E+01  0.0000E+00  0  3
  ```

- quoted title lines with the quoted column header just above the rows, with
  no `End Comments` (ZPlotW, values separated by `, `).

The values of a row are separated by tabs, by commas or by blanks; blank lines
and comment lines among the rows are skipped. The columns are found by the
names of the column header: `Freq(Hz)`, `Z'(a)` (the real part) and `Z''(b)`
(the signed `Z''`, negative for a capacitive arc), in Ω. The names of a CSV
header (above) are read too, and `Ampl`, `Bias`, `Time(Sec)` and the other
columns are not read. A ZPlot file whose comment block has no column header
is read at the positions of the ZPlot layout
`Freq(Hz) Ampl Bias Time(Sec) Z'(a) Z''(b) GD Err Range`, so each of its rows
must have these nine values. `Z'(a)` and `Z''(b)` are the fifth and the sixth
column, never the second and the third, which hold the amplitude and the bias
of the measurement.

A `.z` file that is not ZPlot output is read as a TXT file, with everything
above: whitespace-separated columns, an optional header that names them.
Without a header it must have exactly three columns: frequency, `Z'` and
`Z''`.

These `.z` files are refused with `EISInputError`:

- more than three columns without a header and without the ZPlot comment
  block or column header, since pyDRTtools cannot tell which columns hold the
  impedance (the first three of a ZPlot file are the frequency, the amplitude
  and the bias);
- a ZPlot column header that names no real or no imaginary part, since the
  columns of a header are read by name only;
- a file that starts with `ZPlot` but has neither `End Comments` nor a column
  header, since its data cannot be told from its settings;
- rows that are not numbers, rows with another number of values than the
  column header (or than the nine of the layout), and a file with no rows
  after its header.

The sign convention, `imaginary=`, the sorting of rows in no monotonic order
and the validation of the values are those of CSV and TXT files. A ZPlot
export saved with the suffix `.txt` is not recognized as one: give it the
suffix `.z`.

## The GUI

Start the GUI with `pyDRTtools`, or with its alias `launchGUI`. `python -m pyDRTtools` also starts it from a source checkout, and
`!pyDRTtools` from a Jupyter notebook. The window title gives the version,
for example `pyDRTtools 2.5.6`.

1. **Import.** Choose the **Imaginary Column** (see
   [Input files](#input-files)), then click **Import** in the **Data File**
   row. The Nyquist plot of the data appears. The window starts at **Auto
   (from header)**, which takes the convention from the header of the file;
   when the header marks the column as `-Z''`, the status line says so
   (`Imaginary Column from the header: -Z'' (positive Nyquist convention)`).
   **Z'' (signed)** keeps the values and refuses a file whose header marks
   `-Z''`; **-Z'' (positive Nyquist convention)** changes the sign of any
   imaginary column. Changing the **Imaginary Column** after an import
   imports the same file again, as **Import** does; if that import fails,
   the menu returns to the previous choice and the data and result stay.
2. **Settings.** The scrollable upper part of the left panel sets the options
   shared by all runs:
   - **Discretization**: the basis (`rbf_type`), see
     [Bases and shape control](methods/rbf.md). The list shows
     `Inverse quadratic` and `Piecewise linear` for the options
     `"Inverse Quadratic"` and `"PWL"`;
   - **Fitted Data**: combined, real-only or imaginary-only fit
     (`Combined Re-Im Data`, `Re Data`, `Im Data`). The imaginary
     part does not determine R_inf, nor the real part a fitted inductance:
     such a value is NaN in the result (`nan` in the CSV exports, `null` in
     the JSON sidecars), and so are the fit and residual of the other part,
     which contain it. The R_inf field then shows `n/a (Im Data)`, and a plot
     that needs the undetermined part shows the data with a note in place of
     the fitted curve;
   - **Inductance**: fit without (the GUI starts at **Fitting w/o
     Inductance**, as MATLAB DRTtools does; the API default is
     `induct_used=1`) or with a series inductance, or
     **Discard Inductive Data**, which drops the inductive points at the
     high-frequency end, every point above the fastest one with `Z'' < 0`,
     and fits without inductance. A point with `Z'' >= 0` at a lower
     frequency is kept. `induct_used=2` does the same in the API, the
     envelope suggestion `suggest_lambda_by_envelope` included, and the
     CLI. The sidecars of a GUI export record
     `discarded_inductive_points` and `points_kept` under `run_options`.
     A spectrum with an inductive tail (`Z'' > 0` at high frequency) needs
     **Fitting with Inductance** or **Discard Inductive Data**. Without
     either, the run warns and the summary shows a large relative residual
     ([Series inductance and inductive tails](#series-inductance-and-inductive-tails));
   - **Derivative Order**: the penalty, `0th-order` (the L2 norm of
     the DRT), `1st-order` or `2nd-order` (of its first or second
     derivative; `der_used="0th order"`, `"1st order"`, `"2nd order"`), see
     [Penalties](methods/rbf.md#penalties);
   - **Parameter Selection Method**: the λ selector, or `custom` to use the
     **Regularization (λ)** field, see [Lambda selection](methods/lambda-selection.md).
     The GUI starts at `custom` with λ = 1e-3 (`RidgeOptions.reg_param`), as
     MATLAB DRTtools does, rather than at the mGCV default
     of the API: an automatic selector can end on its search interval
     instead of at an interior optimum. Importing a spectrum over another
     resets a λ applied from an envelope suggestion to this default; a
     method or λ chosen by hand stays;
     **Suggest λ from envelope (exploratory)** proposes a λ, see
     [Envelope suggestion](methods/lambda-selection.md#envelope-suggestion-gui);
   - **τ grid**: the collocation times of the basis functions,
     `τ = 1/(2πf)`, the default, the characteristic relaxation times, where a
     Debye element with time τ has its `-Z''` apex at `f`, `τ = 1/f (legacy)`,
     the default of MATLAB DRTtools (`tau_mode="1/(2pi f)"`
     or `"1/f"`), or `Custom range`. Simple
     DRT, Bayesian DRT and Peak Fit runs and the envelope scan use it. A
     Hilbert Transform run uses its own default, `τ = 1/f` with the extension
     `0; 0`, while **τ grid** and **τ grid extension** are as at start-up, and
     the grid shown once **τ grid** has been changed or another extension
     entered (an extension that reads `0; 0.8` again, typed or restored by an
     import, is the start-up state again); its run details name the grid it
     used. BHT uses `1/f` because on `1/(2πf)` it scores Kramers-Kronig
     consistency much less sharply ([BHT](methods/bht.md#collocation-grid)). See
     [Basis collocation grid](methods/tau-convention.md#basis-collocation-grid-tau_mode);
   - **min / s**, **max / s** and **pts / decade**: the grid of `Custom
     range`, editable only while it is selected. The grid runs log-spaced
     from min to max with `round(decades × pts) + 1` nodes, so 1e-4 to 1e3 s
     at 10 pts / decade gives 71 nodes; the runs send it as `tau_grid`, which
     replaces `tau_mode` and `tau_extension`, and the exports record it under
     `run_options`, as for an API run with `tau_grid`. When `Custom range`
     is first chosen for a spectrum, the fields propose `[1/f_max, 1/f_min]`
     rounded outward to whole decades at the points per decade of the data,
     at most as many as keep the range within 2000 nodes
     (1e-7 s, 1000 s and 10 without data). A range you type stays while the
     spectrum stays; importing a spectrum proposes the range for it again. A
     field that is not a positive number, min ≥ max, fewer than one point per
     decade or a grid of fewer than two or more than 2000 nodes opens an error
     dialog, starts no run and restores the last valid range; the count is
     checked before the grid is built, and while you type the fields the
     effective ε keeps the last valid range;
   - **τ grid extension / decades**: `fast; slow` decades by which the
     collocation grid of **τ grid** continues past the measured window
     (`tau_extension`; `0; 0` keeps the measured nodes, and an empty field is
     `0; 0`). It starts at `0; 0.8`, the default grid. Choosing `τ = 1/f
     (legacy)` while it holds `0; 0.8` sets it to `0; 0`, the legacy grid, and
     choosing `τ = 1/(2πf)` while it holds `0; 0` sets it back to `0; 0.8`;
     any other extension stays. A `Custom range` chosen in between does not
     count: the grid chosen before it keeps the extension. Importing a
     spectrum resets it to the one of the chosen **τ grid** (with
     `Custom range`, of the grid chosen before it). Simple DRT, Bayesian
     DRT and Peak Fit runs and the envelope scan use it, and Hilbert Transform
     runs as **τ grid** describes. It
     is disabled, and not sent, while `Custom range` is selected. A grid of
     more than 2000 nodes, which an extension of closely spaced frequencies
     gives, is refused: the **Effective epsilon ε** field and its tooltip show
     the message of the refusal, and a run shows it in an error dialog. See
     [Extending the collocation grid](methods/tau-convention.md#extending-the-collocation-grid)
     and [Grid size limit](methods/tau-convention.md#grid-size-limit);
   - **Known σ_n / Ohm**: tick **Externally justified** to supply a known noise
     level (one value, or `sigma_re; sigma_im`). The runs read it in the
     unit of the imported spectrum, which the label shows as **R_inf**
     does: after an import that converted `mOhm cm²` to Ω cm² it reads
     **Known σ_n / Ohm cm²**, and the value is not converted, so a noise
     level noted in mΩ cm² is entered multiplied by 0.001 (the tooltip
     says so). The two numbers of a pair,
     here and in **τ grid extension**, are separated by a semicolon
     (`0.05; 0.02`), because a comma in a number field is most often a
     decimal comma: a text with a comma in either field opens an error
     dialog and starts no run, as `1,5e-3` does in every number field of the
     window. The command line keeps the comma form `--sigma-n 1,2`, read
     in the same unit and not converted either;
   - **Shape Control** (box **RBF Options**): `FWHM Coefficient` or
     `Shape Factor` with its value, see
     [Shape control](methods/rbf.md#shape-control). Changing the mode
     relabels the field and converts the value so that the effective shape
     factor ε, shown below it, stays the same. A converted value is written
     with all the digits of the number (FWHM coefficient 0.5 on the bundled
     spectrum is the Shape Factor `3.615738735088975`), and switching back
     shows the value typed for that mode again (`0.5`) as long as it still
     converts to the value shown in the other mode;
   - **Bayesian Sampling**: the [samples per chain](methods/bayesian.md#chains-seeds-and-convergence)
     (burn-in included), the **Burn-in per chain**, the **Credible Level** (99%
     by default, as in the API and MATLAB DRTtools, or 95%), the number of
     chains and an optional seed; a blank seed draws one and reports it. The
     same seed repeats the run on the same machine with the same libraries
     ([Chains, seeds and convergence](methods/bayesian.md#chains-seeds-and-convergence)).
     On the example spectrum the default four chains of 750 draws gave R-hat
     1.004 to 1.010 over 60 seeds on Windows, close to the 1.01 at which a run warns; more
     samples per chain lengthen the run;
3. **Run.** The boxes at the bottom of the left panel always stay visible:
   - **Run**: **Simple DRT** (the ridge DRT), **Bayesian DRT** (the DRT with a
     credible band) or **Hilbert Transform** (the BHT Kramers-Kronig
     consistency scores). **λ
     used** shows the λ and the method that selected it, for example
     `0.0005443 (mGCV)`; its tooltip gives the fallback reason, if any. A λ on
     an end of the search interval, which is no interior optimum of the
     selector, reads `1e-08 (mGCV, boundary)`, and its tooltip suggests another
     method or a custom λ. When `GCV`, `mGCV`, `rGCV` or `kf` end on the
     lower end and blocked validation finds a λ that is not smaller inside the search
     interval, the run uses that λ instead and the field reads, for example, `0.0003981 (blocked-kf-1se)`
     (mGCV on `data_1.csv`, which on the default grid falls back through the
     [legacy-grid test](methods/lambda-selection.md#the-legacy-grid-test-of-the-default-grid)),
     with the fallback reason in its tooltip; Simple DRT, Bayesian DRT and
     Peak Fit runs alike (`fallback_on_boundary="auto"`, see
     [Lower-end fallback](methods/lambda-selection.md#lower-end-fallback)).
     After a Hilbert Transform run it reads `n/a (BHT)` and the
     R_inf field is labelled `R_inf (BHT)`, the series resistance of the BHT
     fit.
   - **Peak Analysis**: Gaussian peaks, with the fitting objective
     (**Combined fit**, the default, which fits the peaks one after the
     other and then refits all of them together, or **Separate peaks**), the
     peak selection and the **Peak Count**; **Peak Fit** starts the run. The
     number of peaks is at most
     min(10, floor(N/3)) for the N frequencies of the shown spectrum (three
     parameters per peak); a larger number is reported in a dialog and no
     run starts. With **Separate peaks**, **High freq. first** and
     **Low freq. first** put one peak on each maximum of the DRT, from the
     fastest or the slowest one on; peaks beyond the number of maxima start
     at the largest positive residual, and the run says how many. **Most
     prominent**, and **Combined fit** with any selection, start each peak
     after the first at the largest positive residual
     ([Seeds](methods/peaks.md#seeds)). After the run the status bar names
     the peaks, for example "2 Gaussian peak(s) fitted to the DRT, at
     tau = 0.1, 1.62 s.", and **Details** lists each one (tau, height,
     width in decades and in ln tau, area, and whether it was seeded on a
     maximum of the DRT or on the residual) and the relative L2 error of the
     fit against the ridge DRT, which says how closely the Gaussians follow
     that curve, not whether they are separate processes
     ([Accuracy](methods/peaks.md#accuracy)). **Low freq. first** and
     **High freq. first** fit one peak after the other and can leave a large
     residual, which only that error reports: on 50 Ω at 1 ms and 30 Ω at 1 s
     (λ = 0.001, three peaks) it is 80 % and 52 %, against 5.6 % with **Most
     prominent**, and above 25 % the run warns.

     The components describe the regularized DRT curve, not the processes of
     the cell. Their number is your choice, and the peak-fit error is
     measured against that curve, not against the true distribution, so a
     small error does not show that the components are processes. On a broad
     feature they can be badly wrong: two ZARCs with φ = 0.4 (30 Ω at 1 ms,
     15 Ω at 1 s) give a DRT with a single resolvable maximum, and a
     two-component fit (λ = 0.001) returns 6.59 Ω at 0.544 ms and 38.50 Ω at
     17.95 ms with an error of 4.87 %: the resistances are the wrong way
     round, and the slower component lies 1.75 decades faster than the slow
     process. The exported peak table (the `_peaks` companion and
     `drt_peaks.csv`) carries no note of this, since its first line must stay
     its column header; read its components with this limit in mind.

   Runs execute in the background on a copy of the data; **Cancel run** stops
   at the next checkpoint and the window shows the data without a result. The
   status bar shows a one-line summary of the run: λ and the selector (after
   a [lower-end fallback](methods/lambda-selection.md#which-selector-ran)
   both selectors and that the fallback ran, as in "lambda = 0.001
   (blocked-kf-1se, by fallback from the requested mGCV, which selected
   2.19727e-06)", followed by the fallback reason), the
   series terms (whether L was fitted, left out or its inductive points
   discarded, and how many; the fitted L; R_inf) and, for a ridge-based run,
   the relative residual ‖fit − data‖ / ‖data‖. A BHT run gives the L_0 and
   R_inf of its own fit. When the run warned or
   carries [run notes](methods/tau-convention.md#run-notes), which most runs
   do (the peaks that move with λ), the summary stays and ends with
   "; warnings in Details.", "; notes in Details." or "; warnings and notes
   in Details.", for example "Simple DRT run completed. lambda = 0.001
   (custom). Series terms: L not fitted (Fitting w/o Inductance), R_inf =
   10.00448 Ohm. Relative residual 0.22 %; notes in Details." for the
   bundled example, and it stays
   on screen until the next message. **Details** opens with the same
   summary (a Bayesian run adds the λ sentence below its sampling summary),
   followed by the peak sensitivity: the number of DRT peaks at λ/10, λ and
   10λ, and each peak that moves by more than 0.1 decades or vanishes, with
   its match at λ/10 and 10λ
   ([Peak stability](methods/tau-convention.md#peak-stability)), so that
   the selector, λ and the peaks that depend on λ are read together. A run
   without warnings can still miss a weak process
   ([What a quiet run does not show](methods/lambda-selection.md#what-a-quiet-run-does-not-show)).
   **Details** then lists every warning and note of the run, and one line each
   for the grid state: the end levels when an end is flagged and the
   [grid comparison](methods/tau-convention.md#grid-comparison) when it
   noted or warned (the share and Ohm moved past the fast end, the fastest
   peak before and after). **Extend τ grid** appears beside the run buttons when the run proposes
   a `suggested_tau_extension`: for a peak at an end of the grid, a DRT that
   has not decayed at its fastest collocation time, or a grid comparison that
   warns. A grid that reaches `1/(2 pi f_max)`, the fastest time the data
   constrain, proposes nothing for its fast end: the default grid does, so
   there the button appears only for a flagged slow end. The warning of a
   flagged fast end there reports what the grid comparison measured (how far
   the fastest peak and R_inf moved when the grid was continued), says that
   the data fix neither R_inf nor the position of the fastest peak, and
   lists possible causes without choosing one: a broad relaxation tail,
   truncation of the measured band with resistance moved into R_inf, or a
   fast process at or beyond the limit that the data do not resolve. Only a
   measurement to higher frequencies tells them apart
   ([Grid diagnostics](methods/tau-convention.md#grid-diagnostics)).
   Errors are shown in a dialog and never close the
   window; a failed run is titled **DRT Fit Failed**, **Bayesian Sampling
   Failed**, **BHT Fit Failed** or **Peak Fit Failed**. Closing the window during a run asks first; **No** keeps the run
   going.
4. **Views.** The buttons above the plot show the Nyquist plot, Bode
   magnitude and phase, the real and imaginary parts, their residuals
   (**Residual-Re**, **Residual-Im**), the DRT, γ(ln τ) in Ω against τ, and
   the BHT scores (**EIS Scores**). **τ windows** marks the ends of the relaxation-time
   windows on the DRT view: `1/(2πf)` by default, the times the data
   constrain, or `1/f`, `Both` or `Off`, see
   [Window markers](methods/tau-convention.md#window-markers-on-drt-plots).
   The window applies its plot style only while it draws and saves its own
   figure: the Matplotlib settings of the process (`matplotlib.rcParams`)
   stay as they are, so a script that calls `launch_gui()`, or a program
   that embeds the window, keeps the look of its own figures.
5. **Export.** The **Export** box writes the DRT or the impedance fit of the
   latest run (CSV or TXT) and saves the current figure as PNG, as
   `pyDRTtools.io` does in [scripts](quickstart.md#plot-and-export). These
   tables are results, not spectra: **Import** refuses them (see
   [Input files](#input-files)). Every
   exported file gets a `.metadata.json` sidecar with the package version and
   the options of the run (from the GUI also the imaginary convention applied
   at the import, `imaginary`, and its origin, `imaginary_source`), the
   fitted λ, R_inf (`resistance`) and L (`inductance`), the unit of the
   impedance values (`impedance_unit`: that of the run, or, for a figure
   saved before any run, `method` `"none"`, that of the imported spectrum),
   and the diagnostics of the run. The diagnostics of every run hold its
   `inductance_mode` (`"fitted"`, `"excluded"` or `"discarded"`), its
   `discarded_inductive_points` and the `relative_residual` of a ridge fit
   (`null` for BHT), as the summary shows them. Those of a Simple run, and of the ridge run under a Bayesian
   or peak run, are the λ selection (with `requested_lambda`, the λ of the
   requested selector before any fallback, and `fallback` and
   `fallback_trigger`, what became of a fallback and what asked it), `noise_diagnostics`
   (its `sigma_re` and `sigma_im` are, with `source` `"estimated"`, a residual scale:
   noise plus model misfit),
   `window_fractions`, `warnings`, `notes` and the grid state of the result:
   `edge_peak`, `edge_level` (`[fast, slow]`), `suggested_tau_extension`,
   `lambda_sensitivity` (with its peaks and their stability) and
   `grid_sensitivity` (every field of `GridSensitivity`, or `null`); pairs
   are lists and NaN is `null`. A BHT sidecar holds the status, the scores
   and the BHT's own R_inf and L with their variances. The DRT table keeps
   its columns; its metadata rows give L, R, the shape factor, both λ
   selectors and λ. The third cell of the `L` row says how L was treated
   (`fitted`, `excluded` or `discarded`, the `inductance_mode` of the
   sidecar) and that of the `R` row gives the unit of the table (`Ω`,
   `Ω cm²`, ...), so the table states them without its sidecar, as in
   `L,7.390662495205714e-07,fitted,` and `R,0.1117649137293277,Ω cm²,`; these
   cells were empty before 2.5.3, and the rows, their order and the header are
   unchanged. The EIS fit table gives the two selectors and λ; its unit, L and
   R_inf are in the sidecar. CSV cells that a spreadsheet would read as a formula are prefixed
   with `'`. A `.csv` table is comma-separated UTF-8 with a byte-order mark,
   so that Excel decodes it; a `.txt` table is tab-separated UTF-8 without
   one. Every table ends its lines with CRLF on every platform, also the
   `<stem>_peaks<suffix>` companion of a peak analysis (`fit_peaks.csv` beside
   `fit.csv`), which has the format of its table. The companion starts with
   the table of the fitted peaks (centre, height, width, characteristic
   frequency and area of each, see
   [Peak table](methods/peaks.md#peak-table)) and an empty line, followed by
   the component curves; the sidecar of a peak analysis lists the same peaks
   under `diagnostics["peaks"]`. The sidecars are UTF-8 JSON.

   The files of one export (the table or the PNG, the peak companion and the
   sidecar) are written as one unit: each goes to a temporary name in the
   target folder first, and only when all are written do they replace the
   files of the same name, each after a backup of the file it replaces. When
   one cannot be written or replaced, for example a sidecar that another
   program holds open on Windows, the files already replaced get their
   backups back, a file that did not exist before is removed, and no
   temporary or backup file is left (unless a backup cannot be put back,
   below): the folder holds the earlier export,
   table and sidecar alike, never the new table beside the old sidecar. The
   export then stops with **Export Error**, "Could not write JSON output
   `<name>.metadata.json`: ..." for the sidecar and "Could not write `<name>`:
   ..." for the other files (`ExportError` in scripts). The message names the
   file that failed, also the `_peaks` companion, and on Windows says whether
   it is read-only or held open; a backup that cannot be put back stays beside
   its file, and the message names it ("The previous `<name>` is kept as
   `<backup>`; rename it back.").

**Help > About** lists the package and dependency versions (including
Matplotlib, PyQt5 and Qt) for bug reports.

## Scripting

`pyDRTtools` exposes one function per method. Each accepts an `EIS_object` or
a file path, an optional options object and keyword overrides, and returns a
frozen result. The input is copied and never modified.

| Function | Options | Result |
| --- | --- | --- |
| `run_simple` | `RidgeOptions` | `SimpleResult` |
| `run_bayesian` | `BayesianOptions` | `BayesianResult` |
| `run_bht_consistency` | `BHTOptions` | `BHTConsistencyResult` |
| `run_peak_analysis` | `PeakOptions` | `PeakAnalysisResult` |
| `run_batch` | any of the first three | `BatchResult` |

`build_options(method, options, **overrides)` returns the validated options
that a run of `method` would use, so options can be checked before a run.

With Intel MKL (the NumPy of Anaconda) a seeded Bayesian run repeats in
another process only if MKL runs in its reproducibility mode, which it reads
from `MKL_CBWR` when NumPy loads it. Import pyDRTtools before NumPy, which
then sets `MKL_CBWR=AUTO`, or set `MKL_CBWR=AUTO` before Python starts;
otherwise the run warns and records `diagnostics["blas_repeatable"]` False.

```python
from pyDRTtools import BayesianOptions, example_eis_path, run_bayesian, run_bht_consistency

options = BayesianOptions(rbf_type="PWL", NMC_sample=600, burn_in=100, seed=7)
bayes = run_bayesian(example_eis_path(), options)
print(bayes.simple.lambda_value, bayes.diagnostics["rhat_max"], bayes.warnings)

bht = run_bht_consistency(example_eis_path())
print(bht.status, bht.scores["s_JSD_re"], bht.scores["s_JSD_im"])
```

The ridge-based runs take `tau_mode`, the collocation times of the basis,
`"1/(2pi f)"` (default) or `"1/f"`, and `tau_extension=(fast, slow)`, the
decades by which that grid continues past its fast and slow ends (default
`(0, 0.8)`); `run_simple(path, tau_extension=(1, 0.8))` adds one decade of
faster relaxation times to the default grid, past `1/(2 pi f_max)`, where
they trade against `R_inf`, and
`run_simple(path, tau_mode="1/f", tau_extension=(0, 0))` runs on the legacy
grid `1/f` of MATLAB DRTtools
([The default collocation grid](methods/tau-convention.md#the-default-collocation-grid)).
`run_bht_consistency` takes the same options but uses the legacy grid `1/f`
as its default, on which it scores Kramers-Kronig consistency more sharply
([BHT](methods/bht.md#collocation-grid)).
With an extension the result has more relaxation times than frequencies
(`result.ridge.tau`). Every ridge result also records `edge_peak`,
`edge_level`, `extrapolated_fraction`, `extension_fraction` and
`grid_sensitivity`, the
[grid diagnostics](methods/tau-convention.md#grid-diagnostics).
`grid_sensitivity` compares the run with a refit at the same λ and basis
width on its grid continued by one decade on each side; it costs one more
assembly and one more solve, and `grid_check=False` skips it. `compare_grids(path, options)`
returns both runs and the comparison, for any `tau_extension` added; the
continued run skips its own comparison (its `grid_sensitivity` is `None`).

No collocation grid may have more than `MAX_COLLOCATION_NODES` (2000) nodes
([Grid size limit](methods/tau-convention.md#grid-size-limit)). A run
whose grid would have more, as an extension of closely spaced frequencies gives,
raises `EISInputError` before anything is built, with the node count, the mean
spacing, the size of one dense matrix and a bounded `tau_grid` to use instead;
a longer `tau_grid` raises `OptionError`. A grid comparison whose continued grid
would exceed the limit is skipped: the run returns its fit, with
`grid_sensitivity=None` and the reason among its notes.

`fallback_on_boundary` (default `"auto"`) decides what a lower-end `GCV`,
`mGCV`, `rGCV` or `kf` selection becomes: `"auto"` uses `blocked-kf-1se` when
it selects a larger λ (as on `data_1.csv` and `LIB_data.txt`) and keeps the
lower end otherwise (as on the noise-free `1ZARC_exact.csv`, and, with a
warning, when that λ runs to the upper end of its widened grid), `True` always uses
`blocked-kf-1se`, and `False` keeps the lower end, a run of 0.2 s instead of
about 9 s; see [Lower-end fallback](methods/lambda-selection.md#lower-end-fallback).
On the default grid, and on every other `tau_extension` of `tau = 1/(2 pi f)`, `"auto"` also asks `blocked-kf-1se` when a `GCV`, `mGCV`
or `rGCV` selection (not `kf`) is inside the interval but the same selector
selects the lower end on the legacy grid `1/f`, as mGCV does on `data_1.csv`, `LIB_data.txt` and `LIB_data_2.txt`
(4.0e-4, 1e-3 and 1e-5 instead of 1.8e-7, 2.2e-6 and 3.3e-7): it
falls back where a run on the legacy grid falls back (to the `blocked-kf-1se` λ of the grid of the run), at about 10 s of blocked validation when it
fires; `False` switches it off ([The legacy-grid test](methods/lambda-selection.md#the-legacy-grid-test-of-the-default-grid)).

Options are validated when the object is built; an invalid value raises
`OptionError` with the reason. A run result has read-only arrays, its
`options`, a `status`, a `message` and the `warnings` raised during the run
(a λ on the edge of the search interval, for example). The options classes and
every result field are listed in the [API reference](api-reference.md).

`reg_param` is the λ of `cv_type="custom"`. The `run_*` functions,
`run_batch` and `build_options` raise `OptionError` when `reg_param` is passed
as a keyword override with another selector, because that selector would
ignore it. An options object built directly, such as
`RidgeOptions(cv_type="mGCV", reg_param=1e-4)`, accepts the value and
ignores it unless `cv_type="custom"`.

### The `EIS_object` workflow

An `EIS_object` holds a validated spectrum: `freq`, `Z_prime`,
`Z_double_prime`, `Z_exp = Z_prime + 1j * Z_double_prime`, the measured grid
`tau = 1/f` (not the collocation grid of a run, which is `result.tau`) and the
output grid `tau_fine`. It holds no result: every `run_*`
function takes it, or a file path, and returns the result:

```python
from pyDRTtools import EIS_object, example_eis_path, run_peak_analysis, run_simple

entry = EIS_object.from_file(example_eis_path())
simple = run_simple(entry, rbf_type="Gaussian")
print(simple.method, simple.lambda_value, simple.resistance, simple.inductance)
print(simple.out_tau.shape, simple.gamma.shape, simple.z_real_fit.shape, simple.residual_real.shape)

peaks = run_peak_analysis(entry, N_peaks=1, peak_method="separate")
print(peaks.component_centers_log_tau, peaks.relative_l2_error)
```

A run works on a copy of `entry` and never modifies it.

### Series inductance and inductive tails

The DRT is nonnegative, so a ridge model gives `Z'' <= 0` at every
frequency. Cable or winding inductance makes `Z''` positive at high
frequency, and a model without a series inductance cannot fit those points.
The GUI and the API start from different inductance settings:

| | Inductance at start | Option |
| --- | --- | --- |
| GUI | **Fitting w/o Inductance**, as MATLAB DRTtools | `induct_used=0` |
| API (`run_simple`, `run_bayesian`, `run_peak_analysis`, `run_batch`) and command line | with inductance | `induct_used=1` |
| Hilbert transform (`run_bht_consistency`, **Hilbert Transform**) | L_0 is always fitted | default `induct_used=0`; `2` discards the inductive points first |

The same spectrum therefore fits well from a script and can fit badly from
the GUI. A ZARC with 20 µH of cable inductance:

```python
import warnings

import numpy as np

from pyDRTtools import EIS_object, io, run_simple

# A ZARC (3 Ohm at 20 ms) with R_inf = 0.8 Ohm and 20 uH of cable inductance: 26 of 65 points have Z'' > 0.
freq = np.logspace(6, -2, 65)
z = 0.8 + 3 / (1 + (2j * np.pi * freq * 0.02) ** 0.8) + 2j * np.pi * freq * 20e-6
entry = EIS_object(freq, z.real, z.imag)

for induct_used in (0, 1, 2):  # 0: the GUI's start; 1: the API default
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # result.warnings keeps them
        result = run_simple(entry, induct_used=induct_used, cv_type="custom", reg_param=1e-3)
    terms = io.series_terms(result)
    print(
        f"induct_used={induct_used}: {terms['inductance_mode']}, {terms['discarded_inductive_points']} points discarded,"
        f" L = {terms['inductance']:.3g} H, R_inf = {terms['resistance']:.4g} Ohm,"
        f" relative residual {100 * terms['relative_residual']:.3g} %, {len(result.warnings)} warning(s)"
    )
```

```text
induct_used=0: excluded, 0 points discarded, L = 0 H, R_inf = 0.8252 Ohm, relative residual 99.5 %, 1 warning(s)
induct_used=1: fitted, 0 points discarded, L = 2e-05 H, R_inf = 0.8 Ohm, relative residual 0.00545 %, 0 warning(s)
induct_used=2: discarded, 26 points discarded, L = 0 H, R_inf = 0.8523 Ohm, relative residual 0.38 %, 0 warning(s)
```

Without inductance, the run warns (a `UserWarning`, kept in
`result.warnings`) when the spectrum has an inductive tail: at least 4
points with `Z'' >= 0` at the high-frequency end (the points that
`induct_used=2` would drop), with `Z''` rising strictly with frequency over
the 6 highest frequencies, as `omega L` does. The warning gives the number
of points and suggests fitting the inductance (`induct_used=1`,
**Fitting with Inductance**). It also offers to discard the points
(`induct_used=2`, **Discard Inductive Data**) if at least five would
remain. One, two or three noisy points of a capacitive arc
above zero do not trigger it. Neither does a fit of the real part only
(`data_used="Re Data"`), which an inductance does not change. The warning
fires in Simple, Bayesian and peak runs, and a batch lists it with the item's
other warnings.

That rule needs a run of strictly rising values, so one value that breaks
the ordering silences it. A second warning, computed from the data alone,
does not depend on the order of the points (since 2.5.4). When the run rule is
silent, a fit without inductance of the imaginary part still warns if the
positive `Z''` values alone bound its relative residual from below by 4 % or
more: no model with `Z'' <= 0` everywhere can leave less than
b = ‖max(`Z''`, 0)‖ / ‖Z‖ over the fitted points. The warning quotes b
and names the causes that the data cannot tell apart: an inductive tail, an
instrument artefact at high frequency, an imaginary column of the opposite
sign convention, or noise of about 5 % of |Z| or more. Check the sign on
import even if neither rule warns. The message appears in the warnings
column of `batch_summary.csv`. The fit, status, exit code and success counts
stay the same. The Hilbert transform always fits L_0 and gives neither
warning.

The warning is meant to catch every tail whose noise-free bound is at least
5 %. Noise can move b in either direction; at 3 % noise it lowered b by up
to 0.43 points, so the threshold is 4 %. It was checked on one circuit (a
ZARC with a series inductance), with 400 draws per combination of
inductance, frequency grid (10 or 20 points per decade to 100 kHz or 1 MHz)
and white multiplicative noise (0.1, 1 or 3 %), on draws not used to choose
it:

- The two checks together flagged all 40,800 tails in the 102 cells
  with noise-free b of at least 5 %.
- With no inductance the bound stayed below 4 % throughout (at most
  2.45 % on three seeds). The run rule alone flagged up to 3 of 400
  spectra (0.75 %).
- Small tails can pass both checks. At 0.2 µH and 20 points per decade
  to 100 kHz, b was about 0.9 % before noise. The checks missed 252 of
  400 tails at 1 % noise and 389 of 400 at 3 % noise.
- Noise alone reaches the threshold. Without any inductance, on four
  circuits with 20,000 draws each, the bound reached 4 % in no spectrum at
  3 % noise, in at most 0.01 % of them at 4 %, in up to 5.6 % at 5 % and
  in up to 50 % at 6 %.

These rates describe this simulation only: one circuit family, one noise
model, 400 draws per cell. The bundled measured spectra
with an inductive tail have b below 0.5 %, and the run rule warns on them.

`io.series_terms(result)` gathers how the run treated the inductance
(`inductance_mode`: `"fitted"`, `"excluded"` or `"discarded"`), the
`discarded_inductive_points`, the fitted `inductance` and `resistance`, the
`lambda` used and the `relative_residual`. The GUI summary and **Details**, the
`batch_summary.csv` columns and the `.metadata.json` sidecars show the same
values. `relative_residual` (`SimpleResult.relative_residual`) is
‖fit − data‖ / ‖data‖ over the parts that `data_used` fits, and over the
points kept after a discard. pyDRTtools shows it but does not judge it: noise
sets its floor, and a small residual does not show that the model is right.
An automatic λ selection can pick a different λ for each inductance option:
the summaries name the λ of each run.

### Plotting functions

`pyDRTtools.plotting` draws the views of the window on a Matplotlib Axes that
you give it: `plot_nyquist`, `plot_bode`, `plot_residuals`, `plot_drt`,
`plot_peaks` and `plot_bht_scores`. Each accepts an `EIS_object` or a run
result (see [Plot and export](quickstart.md#plot-and-export)). A view that
needs a result it is not given draws nothing and returns: `plot_residuals`
and `plot_drt` for the data alone, `plot_bht_scores` for anything but a BHT
result and `plot_peaks` for anything but a peak analysis. `plot_bode` takes
`part="magnitude"`, `"phase"`, `"real"` or `"imag"` and `plot_residuals`
`part="real"` or `"imag"`; another part raises `ValueError` naming the
allowed ones.

The functions leave the Matplotlib settings alone. `plotting.plot_style(12,
gui=True)` returns the rcParams of the window's look (the sans-serif labels
and, with `gui=True`, the light grid without top and right spines), to use as
`with matplotlib.rc_context(plotting.plot_style(12, gui=True)):` around the
figures it should style; `plotting.apply_plot_style(...)` sets the same
values in `matplotlib.rcParams` for every later figure of the process. The
window uses the first form only.

### Progress and cancellation

Every run accepts `progress_callback`, which receives
`pyDRTtools.ProgressEvent` objects (`phase`, `current`, `total`, `message`).
Returning `False` cancels the run with `CancelledByCallback`. `compare_grids`
passes it the events of its first run, then those of its second, whose
counters start again:

```python
from pyDRTtools import CancelledByCallback, example_eis_path, run_bayesian

def stop_after_100_draws(event):
    if event.phase == "sampler_progress" and event.current == 100:
        print(f"{event.current} of {event.total} draws, stopping")
        return False
    return True

try:
    run_bayesian(example_eis_path(), seed=1, progress_callback=stop_after_100_draws)
except CancelledByCallback:
    print("cancelled")
```

### Errors

All errors derive from `PyDRTtoolsError`: `EISInputError` (bad data),
`OptionError` (a bad option or argument), `SolverError` (a numerical
failure), `ExportError`, `CancelledByCallback` and `ProgressCallbackError`.
Each carries a `details` dict. `EISInputError` and `OptionError` are also
`ValueError`s, `SolverError` is a `RuntimeError` and `ExportError` an
`OSError`. The [pretreatment helpers](methods/pretreatment.md#explicit-pretreatment)
follow the same rule: a bad argument raises `OptionError`, bad data
`EISInputError`.

A BHT run does not raise for a failed fit. An optimizer failure gives a
result with `status="failed"` ([BHT](methods/bht.md#status)).

### Warnings

Warnings are Python warnings that point at the line of your script that called
pyDRTtools, as NumPy and SciPy warnings do. So `filterwarnings(module=...)`
matches your module, not `pyDRTtools`. To silence or escalate them, filter by
category and message, for example
`warnings.filterwarnings("ignore", message="The ridge system is ill conditioned")`,
or read them from `result.warnings`, which keeps them whatever the filters.
Four of them check the collocation grid of every ridge run: a DRT peak at an
end of the grid or a DRT that has not decayed at its fastest collocation time;
a large share of the polarization resistance outside the measured window; a
refit on the grid continued past both ends that moves resistance past the
fast end (the grid comparison, which on a grid that reaches
`1/(2 pi f_max)`, such as the default one, is a note); and an `R_inf` that
changes with λ by more than 5 % of the polarization resistance, judged on a
custom `tau_grid`, on a grid extended other than by the default `(0, 0.8)`
of `tau_mode="1/(2pi f)"`, or when the run has an edge peak or a fast end
that has not decayed. A fifth says, beside a flagged
fast end of a grid short of `1/(2 pi f_max)`, that a λ fallback may come
from the grid as well
([Lower-end fallback](methods/lambda-selection.md#lower-end-fallback)). All
are `CollocationGridWarning`s, which filters on `RuntimeWarning` or
`UserWarning` do not match; see [Grid diagnostics](methods/tau-convention.md#grid-diagnostics).
A DRT peak that moves by more than 0.1 decade, or vanishes, when λ changes
tenfold is not a warning but a note in `result.ridge.notes`
([Peak stability](methods/tau-convention.md#peak-stability)).
`run_batch` applies your filters to each item; under `"error"`, an item stops at
its first warning and is recorded as failed.

## Batches and the command line

`run_batch` runs one method over several inputs and `export_batch` writes the
results:

```python
from pyDRTtools import example_eis_path, export_batch, run_batch

files = [example_eis_path(), example_eis_path()]  # your own paths go here
batch = run_batch(files, method="simple", cv_type="mGCV")
print(batch.total, batch.succeeded, batch.failed)
rows = export_batch(batch, "batch_results")
print(rows[0]["status"], rows[0]["lambda"])
```

Input and solver errors are recorded as failed items (`stop_on_error=True`
raises the first one instead); option errors are raised before any item runs.
The output folder holds `batch_summary.csv` (one row per input with its status,
its warnings (those of reading the file and of the run, joined with ` | `, for every method),
the imaginary convention applied to it, λ, the series resistance and inductance and, for Bayesian runs, the chains,
seed, R-hat, ESS and the warnings of the band, and last the scalar grid state of a ridge-based item:
`edge_peak`, `edge_level_fast`, `grid_moved_fraction_fast`, `grid_moved_resistance_fast`,
`grid_peak_shift_decades` (empty without a peak near the fast end), `unstable_peaks` (how many peaks move with λ),
`requested_lambda` and `n_notes`; these cells are empty for a failed or a BHT item, and the grid columns when the
grid comparison did not run; after them comes `impedance_unit`, the unit of the resistance and inductance, `Ω` or an
area-specific unit such as `Ω cm²`, empty for a file that could not be read, and last `inductance_mode`,
`discarded_inductive_points` and `relative_residual`, as in `metadata.json`; a BHT item fills `resistance`,
`inductance` and the first two with the R_inf and L_0 of its own fit and leaves `lambda` and `relative_residual`
empty), a `failures.csv` with the same columns
when an item failed, and one
folder per input with `metadata.json`, which also records a failure with its
error and, under `run_options`, the options of the batch (those of a failed
item are the ones asked for), the convention applied (`imaginary`) and its origin
(`imaginary_source`), and the `impedance_unit` of the file, also for an item
that failed after the file was read. A
successful Simple or Bayesian item adds `drt.csv` and `eis_fit.csv`; a BHT
item has only `metadata.json`. Existing folders are never overwritten, and a
repeated input name gets a suffix (`1ZARC`, `1ZARC_2`); the
`batch_summary.csv` and `failures.csv` of a folder describe the latest batch
exported there. The files of one item, and `batch_summary.csv` with
`failures.csv` (or the removal of the `failures.csv` of an earlier batch when
none failed), are written as one unit, as the single exports are: when one
of them cannot be written, the export stops and the folder keeps the summary
and failure list of the earlier batch together. Each table follows its key/value metadata rows (the two
selector names and the selected λ); the full λ selection record, including any fallback reason, is in `metadata.json`,
with R_inf, L and the diagnostics of the run as in the single exports ([Export](#the-gui)).
The CSV files of a batch are UTF-8 with a byte-order mark and CRLF line
endings, like the single exports ([Export](#the-gui)).

Simple and Bayesian batches also run from the shell (a BHT batch runs from
Python only); a Bayesian batch samples one process per chain:

```bash
pyDRTtools batch spectrum1.csv spectrum2.txt --output-dir results --cv-type mGCV
pyDRTtools batch spectrum1.csv --output-dir bands --method bayesian --seed 123 --nmc-sample 600 --burn-in 100
pyDRTtools batch --help
```

The command prints the λ summary of each file, `lambda_summary()`: λ, the
selector that set it (both selectors after a fallback) and the peak sensitivity
(and, for a Bayesian batch, its convergence summary), a line `WARNING <input file>: <text>` for each warning of
that file, and a last line that counts the files, such as
`processed 2 files: 2 succeeded (1 with warnings), 0 failed`; the errors of
failed files go to standard error as `FAILED <input file>: <error>`. The
warnings of the files are not shown a second time as Python warnings, which
would not name the file; `run_batch` called from a script shows them as a
single run does ([Warnings](#warnings)).

A pattern such as `data\*.csv` is expanded by pyDRTtools itself, so it also
works in cmd.exe and PowerShell. It stands for files only. Results belong in
another folder than the inputs: there a second run with `*.csv` would also
take `batch_summary.csv` for an input.

Each option flag sets the corresponding option field (`--rbf-type`,
`--data-used`, `--induct-used`, `--der-used`, `--cv-type`, `--reg-param`,
`--shape-control`, `--coeff`, `--sigma-n`, `--tau-mode`, `--tau-extension FAST SLOW`, …); `--imaginary minus-Zpp` reads
positive `-Z''` columns, and the default `--imaginary auto` takes the sign from
the header of each file ([Input files](#input-files)). The default grid is
`--tau-mode '1/(2pi f)' --tau-extension 0 0.8`; `--tau-mode '1/f' --tau-extension 0 0`
collocates the basis on the legacy grid `tau = 1/f` (the aliases `'1/(2πf)'`,
`reciprocal_frequency` and `characteristic_time` are accepted). `--tau-mode`
combines with `--tau-extension`; `--tau-grid` replaces both, and a
`--tau-mode '1/(2pi f)'` or a nonzero `--tau-extension` given beside it is a
usage error. `--tau-grid TAU_MIN TAU_MAX N`
collocates on N log-spaced timescales from TAU_MIN to TAU_MAX seconds: the
three numbers must be finite, the timescales positive and distinct, and N a
whole number from 2 to 2000, else the command stops with a usage error.
`--no-grid-check` skips the grid comparison of each run (`grid_check=False`). `--rbf-type` and
`--der-used` also take the MATLAB DRTtools spellings, such as
`--rbf-type 'Piecewise linear'` and `--der-used '1st-order L2'`
([API reference](api-reference.md#options) lists them). The command line has no
flag for `fallback_on_boundary`: a batch uses the default `"auto"`. The Bayesian flags `--nmc-sample`, `--burn-in`,
`--chains` (`n_chains`), `--seed` and `--credible-level` need
`--method bayesian`, and `--reg-param` needs `--cv-type custom`; otherwise the
command stops with a usage error, as it does for an invalid value (the rule
for `reg_param` in Python is under [Scripting](#scripting)). Options may
come before, between or after the input files. The exit code is 0 on success,
2 for a usage error, 4 when an item failed (0 with `--allow-failures`), 5
when the output could not be written and 130 after Ctrl-C. A batch that is
interrupted, or stopped by an unexpected error, still writes the files it
finished and says how many; in Python the exception that stopped `run_batch`
carries them as `exc.partial_result`, which `export_batch` writes like a
complete result.

## pyDRTtools and DRTtools

DRTtools is the MATLAB program for the same analysis. This section lists
what the two tools share and where they differ by design. Option names are
those of pyDRTtools, with the DRTtools name in parentheses where it differs.
The numbers are for `tutorial/data/measured/data_1.csv`, Gaussian basis, FWHM
coefficient 0.5, τ = 1/f (`tau_mode="1/f", tau_extension=(0, 0)` in
pyDRTtools) and λ = 1e-3 unless stated otherwise.

The two programs start on different grids. The Simple,
Bayesian and peak runs of pyDRTtools collocate by default on
`tau = 1/(2 pi f)` continued 0.8 decade toward slow times (its BHT uses
`tau = 1/f`) ([The default collocation
grid](methods/tau-convention.md#the-default-collocation-grid)); MATLAB
DRTtools defaults to `'reciprocal_frequency'`, `tau = 1/f`. To make
them agree, give pyDRTtools the legacy grid, `tau_mode="1/f",
tau_extension=(0, 0)` (**τ = 1/f (legacy)** with the extension `0; 0` in the
GUI, `--tau-mode '1/f' --tau-extension 0 0` in `pyDRTtools batch`). DRTtools
has no extension: its `'characteristic_time'` grid is the pyDRTtools
`tau_mode="1/(2pi f)", tau_extension=(0, 0)`, and the pyDRTtools default
corresponds to a DRTtools custom range only approximately, since that range
has its own end points and spacing.

### What is the same

- The model, the bases (Gaussian, C0, C2, C4 and C6 Matérn, inverse
  quadratic, piecewise linear), the 0th-, 1st- and 2nd-order L2 penalties
  (`der_used`; `penalty_type`), the FWHM shape control (`coeff`;
  `coeff_value`) and the three τ grids (`tau_mode="1/f"`,
  `tau_mode="1/(2pi f)"` and a custom `tau_grid`; `tau_grid`
  `'reciprocal_frequency'`, `'characteristic_time'` and a custom range).
- Custom range: at least 1 point per decade and at most 2000 nodes in both
  tools (`--tau-grid` takes N from 2 to 2000; in pyDRTtools every
  collocation grid has at most 2000 nodes, a `tau_grid` array passed to the
  functions included).
- The fit. With the same settings the two tools return the same result:

  | Basis, penalty, inductance | R_inf pyDRTtools / Ω | R_inf DRTtools / Ω |
  | --- | --- | --- |
  | Gaussian, 0th, without L | 0.1113779918 | 0.1113779918 |
  | Gaussian, 1st, without L | 0.1113760435 | 0.1113760435 |
  | Gaussian, 2nd, without L | 0.1113754359 | 0.1113754359 |
  | Gaussian, 1st, with L (L = 6.3574e-7 H in both) | 0.1105044695 | 0.1105044695 |
  | C2 Matérn, 1st, without L | 0.1113764122 | 0.1113764122 |
  | Inverse quadratic, 1st, without L | 0.1109998939 | 0.1109998939 |
  | Piecewise linear, 1st, without L | 0.1113765029 | 0.1113765029 |

  R_inf agrees to 1e-9 Ω or better in all seven cases.
- The residual scale (noise plus model misfit) that a run without σ_n
  estimates: 5.71e-4 Ω without inductance and 1.16e-4 Ω with it, in both.
- The BHT hyperparameters: where the data do not bound σ_λ, both tools report
  it at the upper end of the search, with `sigma_lambda_at_limit` True in the
  optimizer diagnostics of that part ([BHT](methods/bht.md#hyperparameters-and-reproducibility)).
- The settings of the two windows at start-up: Gaussian, FWHM coefficient
  0.5, 1st-order penalty, `custom` λ = 1e-3 (DRTtools: Manual), **Fitting
  w/o Inductance**, 99 % credible level. Not the τ grid: see
  [What differs by design](#what-differs-by-design).
- The peak fit at its default (**Combined fit**, `peak_method="combine"`):
  the first peak starts on the largest maximum of the DRT and each further
  one where the positive residual is largest; the peaks are refitted
  together; the fits work on the DRT divided by its maximum, so the peaks do
  not depend on the impedance unit; at most min(10, floor(N/3)) peaks for N
  frequencies
  ([Peak analysis](methods/peaks.md)).
- The peak table: both tools export the fitted peaks with the same column
  names, `peak_number`, `peak_height_ohm`, `mu_ln_tau`, `sigma_ln_tau`,
  `tau_peak_s` and `characteristic_frequency_peak_hz`; pyDRTtools adds
  `peak_area_ohm` and `seed_origin` ([Peak table](methods/peaks.md#peak-table)).
- The edge-peak warning: a maximum with a prominence of at least 5 % of
  max γ within 2 FWHM of the basis of a grid end, at most a quarter of the
  grid span in ln τ. pyDRTtools also flags the fast end when the DRT
  coefficient of the fastest collocation time is at least 5 % of the largest,
  a peak there or not
  ([Grid diagnostics](methods/tau-convention.md#grid-diagnostics)).
- The DRT axis: both windows plot γ(ln τ), the DRT per unit of ln τ in Ω,
  against τ, and label it `γ(ln τ) / Ω`.
- The titles of the error dialogs: **Import Error**, **Invalid
  Relaxation-Time Grid**, **Export Error**, **DRT Fit Failed**, **Bayesian
  Sampling Failed**, **BHT Fit Failed** and **Peak Fit Failed**.
- Number fields: both windows read numbers written with a decimal point
  and refuse a decimal comma (`1,5e-3`) with an error dialog. The two
  pyDRTtools fields that take a pair, **Known σ_n** and **τ grid
  extension**, separate its numbers with a semicolon.
- Option values: each tool accepts the other's spelling (`"PWL"` and
  `"Piecewise linear"`, `"1st order"` and `"1st-order L2"`, `"1/f"` and
  `"reciprocal_frequency"`; [API reference](api-reference.md#options)).
- The header of an imported file: column names may carry a unit
  (`Frequency (Hz)`, `freq_Hz`, `Z' / Ohm`), and a minus sign before the
  name of the imaginary column (`-Z''`, `-Zim`, `-Im(Z)`, `minus_Z_imag`,
  `negative_Z_double_prime`) says that it stores `-Z''`. With the
  automatic convention (**Auto (from header)** in both windows) such a column
  is read as `-Z''` and any other is kept as signed `Z''`; a signed
  convention chosen against a `-Z''` header is refused. The two tools read
  the same values from `freq, Z', Z''`, `freq, Re(Z), Im(Z)`,
  `freq_Hz, Z', -Z''` and `Frequency (Hz), Z' (Ohm), -Z'' (Ohm)`;
  [Reading a file header](#reading-a-file-header) lists where they differ.

### What differs by design

| Topic | pyDRTtools | DRTtools |
| --- | --- | --- |
| Option names | `reg_param`, `coeff`, `induct_used` (0, 1, 2), `der_used`, `tau_mode` and `tau_grid` | `lambda`, `coeff_value`, `inductance` (`true`/`false`), `penalty_type`, `tau_grid` |
| API defaults | `induct_used=1` (0 for the BHT), `cv_type="mGCV"`; `reg_param=1e-3` is used only with `cv_type="custom"` | `inductance = false`, `lambda = 1e-3` |
| Default τ grid (API and window) | `tau_mode="1/(2pi f)"` with `tau_extension=(0, 0.8)`: `1/(2 pi f)` continued 0.8 decade toward slow times; `tau_mode="1/f", tau_extension=(0, 0)` for the grid of DRTtools | `tau_grid = 'reciprocal_frequency'`, `1/f` |
| Choosing λ | `custom`, `GCV`, `mGCV`, `rGCV`, `LC`, `re-im`, `kf`, `blocked-kf-1se`, over λ from 1e-8 to 1e2 ([Lambda selection](methods/lambda-selection.md)) | Manual, Automatic: min CV, Automatic: one-SE CV; 5 interleaved folds over ρ = λ/λ_ref from 1e-4 to 1e2 |
| Nearest pairs | `kf`: also 5 interleaved folds, on a λ grid refined around the minimum | Automatic: min CV (`rule = 'minimum_mean'`) |
| | `blocked-kf-1se`: contiguous frequency blocks with guard gaps, standard error std/√F over the F blocks of a layout, averaged over 10 layouts, at least 40 frequencies. Not the same rule: on `data_1.csv` at 1st order pyDRTtools gives λ = 2.5e-3 without L and 1.6e-4 with L, DRTtools 1.1e-2 and 3.5e-5 | Automatic: one-SE CV (`rule = 'one_standard_error'`): the 5 interleaved folds, standard error std/√K over the K = 5 folds |
| A choice at the lower end of the search | a `GCV`, `mGCV`, `rGCV` or `kf` choice is replaced by the `blocked-kf-1se` choice when that is not smaller (`fallback_on_boundary="auto"`) | a min CV choice is replaced by the one-SE choice when that is larger (`fallback_on_boundary = 'auto'`) |
| Penalty order under automatic selection | never changed by a selector | chosen together with λ among the 1st and 2nd orders the basis allows; both controls are locked |
| Bayesian sampling | four chains of 750 draws by default (`n_chains`, `NMC_sample`), half discarded (`burn_in`), with R-hat | one chain, 20000 transitions by default, half discarded |
| Credible level | 95 % or 99 % in the GUI; any `credible_level` in the API (default 0.99) | 99 % in the GUI; any `interval_probability` in the API (default 0.99) |
| Hilbert transform (BHT) penalties | 0th, 1st and 2nd order | 1st and 2nd order |
| BHT model of 2020 | `legacy_prior=True` is the 2020 model as a whole: the Gaussian prior on R_inf and L_0, an L_0 fitted whatever `induct_used` is, and the noise level of the other part in the residual bands ([BHT](methods/bht.md#series-resistance-inductance-and-prior)) | three options, `legacy_prior`, `inductance` and `published_noise_assignment`; with all three true it gives the scores of `legacy_prior=True`, with `legacy_prior` alone others. At their defaults the two tools give the same scores |
| Range of the plotted and exported DRT | the basis range plus the distance at which the outermost basis function has decayed, at least half a decade and at most 3 decades per side (Gaussian on `data_1.csv`: 3.2e-4 to 632 s) | the same without the half-decade minimum (6.6e-4 to 303 s) |
| Peak fit | **Combined fit** (default) fits the peaks one after the other, each seeded on the largest maximum of the residual, and refits them together once all are placed; **Separate peaks** (`peak_method="separate"`) fits each on its own and can take the maxima of the DRT in order of frequency | the peaks are refitted together after each added peak |
| Inductive data | **Discard Inductive Data** in the GUI, `induct_used=2` in the API (the run of Z″ ≥ 0 at the high-frequency end) | "Discard Inductive Data" in the GUI, `discard_inductive_rows` in the API (the run of Z″ > 0) |
| Weights | a known noise level `sigma_n`: a scalar, or a (real, imaginary) pair that weights the two parts | `weights`: none, `'relative'`, a scalar, or one standard deviation per frequency |
| Only in pyDRTtools | the **τ windows** markers on the DRT plot; the **Known σ_n** field; the envelope suggestion for λ; the **τ grid extension** field; the command line (`pyDRTtools batch`) and `run_batch` | |
| Only in DRTtools | | the DRT Type menu: γ(ln τ) or g against τ, f or 1/τ |

### Reading a file header

- **Comment lines.** Both tools skip comment lines that start with `#`, `%`
  or `//`; DRTtools also `;`. pyDRTtools reads the sample files of DRTtools,
  whose imaginary column is named `signed_Z_double_prime`.
- **-Z'' from a minus sign.** Both tools read the imaginary column as `-Z''`
  when its name in the header starts with a minus sign: `-Z''`, `-Im(Z)`,
  `-Z_imag`, `-Zimag`, `-Z_im`, `-Zim`, `- Zim`, `-imag`, `minus_Z_imag`
  and `negative_Z_double_prime`, also with a unit (`-Z'' (Ohm)`) and next to
  a real part named `Z'`. pyDRTtools also takes the minus sign − (U+2212)
  and `negative` before any of its names of the imaginary column (`−Z''`,
  `negative_Z_imag`); DRTtools reads these two as signed `Z''`. pyDRTtools
  looks for the sign only in the names of the header row, DRTtools in any
  header or comment line before the data (`# columns: freq, Z', -Z''`).
  Without a sign (`Z''`, `Z_imag`, `Zim`, `imag`) both read signed `Z''`.
- **Frequency unit.** pyDRTtools reads Hz only: a frequency column named
  `omega` or given in another unit (`freq (kHz)`, `freq (rad/s)`) is refused
  with a message that says so; `Hz` and `hertz` are read as Hz. DRTtools
  reads Hz or rad/s from the header ("Hz", "hertz", "rad/s", "omega",
  "angular frequency") and converts rad/s to Hz; it knows no other unit, so
  it reads `freq (kHz)` as Hz.
- **Impedance units.** pyDRTtools converts a prefixed unit of the header
  to Ω (an area-specific one to Ω cm² with its area) and labels every result
  in that unit; both impedance columns must carry the same unit when they
  carry one (`Z' (Ohm), Z'' (Ohm)`; `Ω`, `ohm` and `ohms` are
  alike); `Z' (Ohm), Z'' (mOhm)` or a unit that is not one of impedance is
  refused with an error that names both columns. An ohm sign in a unit is
  not taken for the ω of an angular frequency.
- **An explicit -Z'' against a plain `Z''` header.** pyDRTtools applies
  `imaginary="-Zpp"` (**-Z'' (positive Nyquist convention)**) whatever the
  column is named. DRTtools takes `Z''`, and also `Zimag`, `Im(Z)` and
  `Z_double_prime`, as naming signed `Z''` and refuses
  `imaginary_convention = 'negative_Z_double_prime'` (in its window the same
  entry of **Imaginary Column**) with `DRTtools:ImportConventionConflict`.
  Against a `-Z''` header both refuse the signed choice, and with `Z_imag`,
  `Zim` or `imag` both apply either choice.
- **Column order.** pyDRTtools finds the three columns by name, in any order
  and among other columns (`freq, imag, real`, `freq, Zmod, Phase, Zre, Zim`).
  DRTtools reads the first three columns as frequency, `Z'` and `Z''`
  whatever the header names them, so these two headers give other values
  there.
- **MAT files.** Only DRTtools reads `.mat` files; pyDRTtools reads `.csv`,
  `.txt` and `.z`.
- **Exported tables.** pyDRTtools refuses its own DRT and EIS fit exports
  with a message that names the table and says what to import instead
  ([Input files](#input-files)). DRTtools reads the fitted spectrum
  of a pyDRTtools EIS fit export, and reads the first three columns of a
  pyDRTtools DRT export (`L`, `R`, `tau`) as frequency, `Z'` and `Z''`,
  which its checks then refuse for their repeated frequency.
