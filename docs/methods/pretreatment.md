# Input checks and pretreatment

Every spectrum is validated when it enters the package (`EIS_object`, the
loaders and every run): it needs at least 5 frequencies, which must be
positive, finite, unique and strictly monotonic (ascending or descending), and
every impedance value must be finite. Invalid data raise `EISInputError` (a
`ValueError`) with the reason. The file loaders alone accept rows in no
monotonic order, such as several sweeps in one file: they sort them by
descending frequency in memory, without changing the file, and still reject
duplicate frequencies.

pyDRTtools never smooths, interpolates or averages the data, never removes a
measured point on its own, and never subtracts inductive or diffusive
contributions automatically. The fit and the result keep the order of the
rows in a file sorted by frequency. Three things happen without being asked
for, and none of them changes a measured value:

- the readers skip lines without data: blank lines, comment lines that start
  with `#`, `%` or `//`, a CSV row whose cells are all empty, and the text
  after a `#` in a TXT file;
- the readers sort the rows of a file in no monotonic frequency order by
  descending frequency;
- [λ selection](lambda-selection.md) scores the spectrum in ascending
  frequency order, so that the selected λ does not depend on the order of the
  rows.

Points are removed only on request: by `filter_outliers=True` below, or by
`induct_used=2` (**Discard Inductive Data** in the GUI), which drops the
inductive points at the high-frequency end: from the highest frequency
downward, every point until the first with `Z'' < 0`. A point with
`Z'' >= 0` at a lower frequency, such as a noisy one of a capacitive arc, is
kept, and the result's `frequency` holds the points that were fitted. The
API, the command line and the GUI drop the same points, in Simple, Bayesian,
peak and BHT runs: 7 of the 107 points of
`tutorial/data/measured/LIB_data.txt`, and none of `zarc_data.txt`.
`pretreatment.discard_high_freq_inductive(entry)` returns that spectrum; it
raises `EISInputError` when fewer than five frequencies would remain, the
fewest a spectrum takes; the message names the discard.

The same run of points drives a warning. A Simple, Bayesian or peak run
with `induct_used=0` that fits the imaginary part warns when that run has at
least 4 points and `Z''` rises strictly with frequency over the 6 highest
frequencies, as `omega L` does. Such a fit cannot follow the tail, because
its nonnegative DRT gives `Z'' <= 0`. The warning suggests `induct_used=1`
and, if at least five points would remain, `induct_used=2`.
It fires on `LIB_data.txt`, `LIB_data_2.txt` and
`data_1.csv` (7 or 8 points), not on the two noisy positive points of the
bundled example. A few noise-driven points of a capacitive arc above zero
rarely meet both conditions. In the ZARC validation without inductance
(white multiplicative noise of 0.1 % to 3 %), the rule flagged at most 3 of
the 400 draws of one cell (0.75 %, the worst of 12 cells); over 200,000
draws per cell it flagged 0 % to 0.049 % of them.

When that rule is silent, the same runs still warn if the positive `Z''`
values alone bound the relative residual of the fit from below by 4 % or
more, ‖max(`Z''`, 0)‖ / ‖Z‖ ≥ 0.04 (`pretreatment.INDUCTIVE_BOUND_THRESHOLD`,
since 2.5.4). That warning does not depend on the order of the points and
does not name one cause: an inductive tail, an instrument artefact, the
opposite sign convention and noise of about 5 % of |Z| or more all reach it.
See
[Series inductance and inductive tails](../user-guide.md#series-inductance-and-inductive-tails).

The ridge problem is also checked: a basis and penalty that leave a direction
of the coefficients undetermined raise `EISInputError` (see
[Bases and shape control](rbf.md)).

## Explicit pretreatment

`pyDRTtools.pretreatment` offers opt-in tools for arrays you load yourself.
They check the input as `EIS_object` does, except that the inductance helpers
and a sorting `prepare_eis_arrays` accept any frequency order, and return
copies; nothing changes your arrays in place.

```python
import numpy as np

from pyDRTtools import EIS_object, pretreatment

freq = np.logspace(-2, 5, 60)                         # ascending
z = 10 + 50 / (1 + (2j * np.pi * freq * 0.1) ** 0.8) + 2j * np.pi * freq * 1e-7
z[20] += 3.0                                          # one outlier

flagged = pretreatment.prepare_eis_arrays(freq, z.real, z.imag, flag_outliers=True)
print(flagged.outliers)                               # (20,)

prepared = pretreatment.prepare_eis_arrays(freq, z.real, z.imag, sort="descending")
estimate = pretreatment.estimate_high_frequency_inductance(
    prepared.freq, prepared.Z_prime, prepared.Z_double_prime
)
corrected = pretreatment.correct_inductive_tail(
    prepared.freq, prepared.Z_prime, prepared.Z_double_prime, estimate
)
print(f"L = {estimate.inductance_h:.3g} H")
entry = EIS_object(corrected.freq, corrected.Z_prime, corrected.Z_double_prime)
```

- `prepare_eis_arrays` returns checked copies, optionally sorted
  (`sort="ascending"` or `"descending"`; without sorting the input order must
  be monotonic). With `flag_outliers=True` it lists in `outliers` the points
  whose robust local residual is large; they are removed only with
  `filter_outliers=True`. `indices` gives the original row of each returned
  point. The residual of a point is its distance from the line, in log
  frequency, through its two neighbours, so the first and last points have
  none: an outlier there shows only in the residual of the point next to it,
  as an outlier in that point would. The third point tells the two apart: an
  outlier in the second point raises its residual to about half the
  second's, an outlier in the end point leaves it at the noise. When the
  second point is flagged and the third point's residual is below half of
  what an outlier in the second would give it, the end point is flagged
  instead.
- `estimate_high_frequency_inductance` fits `omega * L` to the
  highest-frequency points, and `correct_inductive_tail` subtracts it.
  Alternatively, keep the data and fit the inductance with `induct_used=1`.

The helpers raise `EISInputError` for bad data (frequencies or impedance
values that fail the checks above) and `OptionError` for a bad argument:
`sort`, `n_points`, `indices`, `outlier_threshold`, `outlier_min_points`,
`filter_outliers=True` without `flag_outliers=True`, or `inductance_h`. Both
are `ValueError`s, so `except ValueError` catches either.

Record any correction you apply, and check that the conclusions drawn from the
DRT do not depend on reasonable pretreatment choices.

## Battery spectra: inductive and diffusive tails

The spectrum of a Li-ion cell often has two tails that no DRT represents
well: an inductive tail at high frequency (`Z'' > 0`, from the cables and
the cell's winding) and a diffusion tail at low frequency (`-Z''` rising
again toward low frequency, close to 45° for a Warburg element). pyDRTtools
removes neither on its own. The comparison below fits one synthetic spectrum
with both tails three ways at the same fixed λ = 1e-3, so that only the data
choice changes between the fits, and prints for each the relative residual,
the fitted series terms and the [grid comparison](tau-convention.md#grid-comparison):
the share of the polarization resistance that moves past the slow end of
the grid when the grid is continued by one decade, and `R_inf` of that
refit.

```python
import warnings

import numpy as np

from pyDRTtools import EIS_object, run_bht_consistency, run_simple

# A synthetic Li-ion-like spectrum, 100 kHz to 10 mHz, 8 points per decade, 0.2 % noise: R_inf = 1 Ohm,
# L = 2 uH, an SEI arc (2 Ohm at 20 us), a charge-transfer arc (5 Ohm at 5 ms) and a semi-infinite
# Warburg tail (2 Ohm s^-1/2). It obeys the Kramers-Kronig relations by construction.
freq = np.logspace(5, -2, 57)
w = 2 * np.pi * freq
z = (
    1.0
    + 1j * w * 2e-6
    + 2.0 / (1 + (1j * w * 2e-5) ** 0.9)
    + 5.0 / (1 + (1j * w * 5e-3) ** 0.85)
    + 2.0 * (1 - 1j) / np.sqrt(w)
)
rng = np.random.default_rng(0)
z += 0.002 * np.abs(z) * (rng.standard_normal(freq.size) + 1j * rng.standard_normal(freq.size))

original = EIS_object(freq, z.real, z.imag)
window = (freq >= 1.0) & (freq <= 3e4)  # chosen by hand: drops the 4 inductive points and the tail below 1 Hz
windowed = EIS_object(freq[window], z.real[window], z.imag[window])

for label, entry, induct_used in [
    ("original, no L", original, 0),
    ("original, L fitted", original, 1),
    ("1 Hz to 30 kHz, L fitted", windowed, 1),
]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # result.warnings keeps them
        result = run_simple(entry, induct_used=induct_used, cv_type="custom", reg_param=1e-3)
    grid = result.ridge.grid_sensitivity  # the refit on the grid continued by one decade at each end
    print(
        f"{label}: residual {100 * result.relative_residual:.2g} %, L = {result.inductance:.2g} H,"
        f" R_inf = {result.resistance:.3g} Ohm ({grid.resistance[1]:.3g} Ohm in the refit),"
        f" {100 * grid.moved_fraction[1]:.0f} % moved past the slow end, {len(result.warnings)} warning(s)"
    )

for label, entry in [("original", original), ("1 Hz to 30 kHz", windowed)]:
    scores = run_bht_consistency(entry).scores
    print(f"BHT, {label}: s_HD {scores['s_HD_re']:.2f} (real part), {scores['s_HD_im']:.2f} (imaginary part)")
```

```text
original, no L: residual 3 %, L = 0 H, R_inf = 1.27 Ohm (1.27 Ohm in the refit), 38 % moved past the slow end, 2 warning(s)
original, L fitted: residual 0.75 %, L = 2e-06 H, R_inf = 1.02 Ohm (0.955 Ohm in the refit), 37 % moved past the slow end, 1 warning(s)
1 Hz to 30 kHz, L fitted: residual 0.3 %, L = 2.1e-06 H, R_inf = 1.01 Ohm (1.01 Ohm in the refit), 18 % moved past the slow end, 1 warning(s)
BHT, original: s_HD 0.53 (real part), 0.50 (imaginary part)
BHT, 1 Hz to 30 kHz: s_HD 0.09 (real part), 0.47 (imaginary part)
```

What each choice assumes, and what it gives here:

- **Original data, no inductance** (`induct_used=0`, **Fitting w/o
  Inductance**, the GUI's start-up setting) assumes that the cell has no
  series inductance. A nonnegative DRT cannot follow the 4 points with
  `Z'' > 0`, so the fit misses them and the error goes into `R_inf`:
  1.27 Ω for the true 1 Ω, with a 3 % residual. The run warns about the
  inductive tail ([Series inductance and inductive
  tails](../user-guide.md#series-inductance-and-inductive-tails)).
- **Original data, inductance fitted** (`induct_used=1`, **Fitting with
  Inductance**, the API default) assumes that the positive `Z''` comes from
  one ideal inductance in series with the rest. It recovers L = 2.0 µH and
  `R_inf` = 1.02 Ω and lowers the residual to 0.75 %. It also assumes that
  the diffusion tail is part of the DRT, which it is not in any finite way:
  the DRT of a semi-infinite Warburg element grows without limit toward
  slow times. The DRT therefore does not decay at the slow end of the grid.
  The run warns about a peak near the slowest collocation time, and its run
  note says that 65 % of the polarization resistance sits slower than
  `1/(2 pi f_min)`, a property of the data, not of the grid. The refit on the
  longer grid moves 37 % of that resistance past the old slow end. The slow
  part of this DRT, and the low-frequency resistance, are set by the grid
  and by λ, not by the data. Interpret the arcs inside the measured band,
  not the slow end.
- **An explicitly chosen window** (here 1 Hz to 30 kHz, inductance still
  fitted) assumes that what lies outside the window does not matter for the
  processes you interpret inside it. It drops the inductive points, but not
  the inductance: at 30 kHz `omega L` still adds 0.38 Ω to `Z''`, and the
  same window fitted without inductance gives `R_inf` = 1.31 Ω with a
  0.77 % residual. It does not remove the diffusion either: at 1 Hz the
  Warburg term still adds 0.8 Ω to both `Z'` and `-Z''`, and 18 % of the resistance moves past the
  window's slow end in the refit. The window also moves both band limits
  into the spectrum. Its upper end puts the SEI arc (20 µs) close to the
  fastest time the window constrains, and the run warns about a peak there.
  The DRT near both ends of a window is set by the regularization. The
  lower residual, 0.3 %, comes from fitting fewer and easier points. It does
  not show that the model is better. The GUI has no window control: import a
  copy of the file that holds only the chosen rows, and report the window
  with the results.

Two points follow for every battery spectrum. First, the arcs worth
interpreting are those that keep their position and size under the choices
that fit the data (here the second and the third), and under λ/10 and 10λ
(the run notes list the peaks that move with λ). Second,
a slow-end DRT that grows with the grid is how a diffusion tail looks to a
DRT. It shows where the DRT stops describing the data, not a further
process.

**BHT scores.** A low BHT score by itself neither identifies diffusion nor
justifies subtracting anything from the spectrum. This spectrum obeys the
Kramers-Kronig relations by construction and scores 0.53 and 0.50 (`s_HD`);
without the Warburg term the same spectrum with the same noise scores 0.58
and 0.62. Cutting the band lowers the real-part score instead of raising
it: 0.09 on the window above, and 0.07 on the same window without the
Warburg term. The scores are relative ([BHT](bht.md)): compare them between
spectra measured under similar conditions and over the same band. To remove
a diffusion element before the fit, you must choose its form and its
parameters. That is an equivalent-circuit assumption, and a BHT score does
not support it. State it with the results, and check that the arcs you
interpret do not depend on it.
