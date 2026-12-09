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
