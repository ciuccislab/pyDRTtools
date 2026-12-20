# Tau and sign conventions

## τ = 1/f or 1/(2πf)?

Two different times are involved, and the choice between `1/f` and
`1/(2πf)` concerns only the second.

- **The time constant of a physical process.** An RC element (a resistance
  R parallel to a capacitance C) has the time constant `tau_0 = R C`. Its
  DRT peak lies at `tau_0`, and the apex of its `-Z''` lies at
  `f = 1/(2 pi tau_0)`. A time read off the DRT plot is this time constant;
  do not multiply or divide it by 2π. A time estimated from the apex
  frequency of an arc is `1/(2 pi f_apex)`. This holds on every grid
  ([Relaxation times](#relaxation-times)).
- **The centres of the basis functions.** A run builds the DRT from basis
  functions centred at its collocation times, `SimpleResult.tau`. A centre is
  a building block of the fit, not a process: a peak can lie between two
  centres, and the grid of centres only has to cover the times the data
  constrain, about `1/(2 pi f_max)` to `1/(2 pi f_min)`. `tau_mode` chooses
  the centres: `1/(2πf)`, the characteristic time of each measured
  frequency, or `1/f`, which lies 0.8 decade (`log10(2 pi)`) slower.

The defaults:

- **Simple, Bayesian and peak runs** (and the GUI's DRT runs, and
  `pyDRTtools batch`) centre the basis functions at the characteristic times
  `1/(2 pi f)` and continue the grid by 0.8 decade toward slow times:
  `tau_mode="1/(2pi f)"`, `tau_extension=(0, 0.8)`. The grid starts at the
  fastest time the data constrain and still reaches `1/f_min`, as the
  legacy grid does ([The default collocation grid](#the-default-collocation-grid)).
- **BHT** keeps the legacy grid `1/f` without extension, the default of
  MATLAB DRTtools. On the `1/(2πf)` nodes it tells a Kramers-Kronig
  consistent spectrum from an inconsistent one much less well, and it
  determines the series inductance about ten times less precisely
  ([BHT: Collocation grid](bht.md#collocation-grid)).

For processes well inside the measured band, both grids give nearly the same
DRT. They differ at the fast end, where the `1/f` grid stops 0.8 decade
short of `1/(2 pi f_max)`. `EIS_object.tau` holds `1/f` for every measured
frequency. It labels the data and is neither the collocation grid nor the
time axis of a peak.

## Relaxation times

The DRT, the output grid `out_tau` and every plot are functions of the
relaxation time `tau` in seconds, and the measured frequencies, in Hz, map to
the measured grid `EIS_object.tau = 1/f`. Neither is the collocation grid on
which a run places its basis functions, `SimpleResult.tau`, which by default
starts at `1/(2 pi f_max)` ([below](#the-default-collocation-grid)). The
angular frequency `omega = 2 pi f` appears only inside the impedance kernel,
where the physics requires it:

```text
Z(f) = R_inf + i 2 pi f L + integral gamma(ln tau) / (1 + i 2 pi f tau) d ln tau
```

A Debye element with time constant `tau_0` therefore produces a DRT peak at
`tau_0`, and its imaginary-part extremum lies at `f = 1/(2 pi tau_0)`.

The data constrain relaxation times between about `1/(2 pi f_max)` and
`1/(2 pi f_min)`. The measured grid `1/f` is offset from that window by
`log10(2 pi)`, about 0.8 decades, toward slow times: it stops 0.8 decades
short of `1/(2 pi f_max)` and runs 0.8 decades past `1/(2 pi f_min)`.

## The default collocation grid

The basis functions of a run sit at its collocation times,
`SimpleResult.tau`. The default grid of the Simple, Bayesian and
peak runs is `tau_mode="1/(2pi f)"` with `tau_extension=(0, 0.8)`: one node at each characteristic time
`1/(2 pi f)`, so the grid starts at `1/(2 pi f_max)`, the fastest time the
data constrain, and continued by 0.8 decade toward slow times, so it still
reaches as far as `1/f_min`, the slow end of the measured grid. On a spectrum
of 101 frequencies over 5 decades it has 117 nodes from `1/(2 pi f_max)` to
just past `1/f_min` (the 16 steps of 0.05 decade that cover 0.8 decade end
0.002 decade past it).

The legacy grid, `tau_mode="1/f"` with `tau_extension=(0, 0)`, places one
node at each `1/f`, as the default of MATLAB DRTtools
(`'reciprocal_frequency'`) does. It stops 0.8 decade short of the
window the data constrain. A process with its time in that gap, between
`1/(2 pi f_max)` and `1/f_max`, cannot have its peak where it belongs: a
DRT with nonnegative coefficients has no maximum before its first basis
centre, so the process piles up at the first node, and `R_inf` takes up what
the grid cannot hold. On the Boundary20 study (20 sums of RC elements from
100 kHz to 1 Hz, Gaussian basis, FWHM coefficient 0.5, first-order penalty,
combined data, no inductance), 13 cases have their target in that gap. A
target counts as recovered by the study's rule: the fitted model, evaluated
from its coefficients on a grid of 2000 points per decade, has exactly one
local maximum in the target's catchment (bounded by the geometric midpoints
to the neighbouring true times), with a prominence of at least 1 % of
`R_target * epsilon / sqrt(pi)`, and that maximum lies within 0.1 decade of
the true time. No such maximum is *unresolved*, more than one *multiple*,
and one farther away *displaced*. In parentheses where counting by the
counted maximum of `out_tau` nearest the true time differs:

| Grid | Nodes (101 frequencies) | Recovered at λ = 1e-3 | Recovered with mGCV |
| --- | --- | --- | --- |
| legacy, `"1/f"`, `(0, 0)` | 101 | 0 of 13 | 0 of 13 |
| `"1/(2pi f)"`, `(0, 0)` | 101 | 7 of 13 | 11 of 13 |
| default, `"1/(2pi f)"`, `(0, 0.8)` | 117 | 7 of 13 | 11 of 13 |
| `"1/f"`, `(1.5, 1.5)` | 161 | 7 of 13 (8 by the nearest maximum) | 11 of 13 |

`tau_mode="1/(2pi f)"` covers the gap of the legacy grid with the same
number of basis functions: it moves each of them by 0.8 decade toward fast
times, so that the grid spans the window the data constrain, and recovers as
many gap targets as the legacy grid extended by 1.5 decades on each side with
161. The default extension `(0, 0.8)` adds slow nodes only, so that the
default grid also reaches as far toward slow times as the legacy grid does;
it changes no count. The targets the default grid misses at λ = 1e-3 are the
weak ones beside a 10 Ω process (0.1 Ω and 0.01 Ω at 2.5 µs) and one merged
with a neighbour 0.9 decade away; mGCV misses only the 0.01 Ω target and the
noisiest spectrum. (Counted by the maximum nearest its true time, the
noisiest spectrum, C14, is recovered on `"1/f"`, `(1.5, 1.5)` at λ = 1e-3
too, 8 of 13, beside a second maximum that the study's rule rejects; every
other count is the same under both rules.)
`scripts/boundary20.py` runs the 20 cases through the three workflows of the
study on these four grids. It prints one row per fit: the status by the
study's rule, the time of the highest maximum in the catchment over the true
time, the resistance of the model in the catchment (the exact integral of its
Gaussians) and its error against the target's, and the nearest-maximum ratio.
On the legacy grid and on `"1/f"`, `(1.5, 1.5)` its statuses agree with all
80 of the study's own (its case summary); the times agree within one step of
the dense grid and the catchment resistances within 1e-9 Ω. Of the study's
120 fits only C07 and C19 under mGCV on the legacy grid differ, as
pyDRTtools refuses their fallback to λ = 1e8
([Lower-end fallback](lambda-selection.md#lower-end-fallback)).
It then prints these counts, by the study's rule (by the nearest maximum in
parentheses where that differs), with the fits whose fast end is flagged (an
edge peak, the end level or a grid comparison graded `"warning"`), the fits
that are not flagged and carry a [grid comparison](#grid-comparison) note
(noted: on a grid that reaches `1/(2 pi f_max)` the comparison grades at most
`"note"`), and the missed fits that are not flagged (recovered / flagged /
noted / neither, of the 13 gap targets):

| Grid | λ = 1e-3 | λ = 1e-5 | mGCV |
| --- | --- | --- | --- |
| legacy, `"1/f"`, `(0, 0)` | 0 / 12 / 0 / 1 | 0 / 12 / 0 / 1 | 0 / 12 / 0 / 1 |
| `"1/f"`, `(1.5, 1.5)` | 7 (8) / 0 / 2 / 6 | 11 / 0 / 2 / 2 | 11 / 0 / 2 / 2 |
| `"1/(2pi f)"`, `(0, 0)` | 7 / 7 / 4 / 5 | 11 / 6 / 2 / 2 | 11 / 6 / 1 / 2 |
| default, `"1/(2pi f)"`, `(0, 0.8)` | 7 / 7 / 4 / 5 | 11 / 6 / 2 / 2 | 11 / 6 / 1 / 2 |

On the default grid at λ = 1e-3 the four weak targets beside 10 Ω, C10 and
C12 to C14, are missed and noted, not flagged; C11 (0.01 Ω) carries neither
a warning nor a note at λ = 1e-3 on the legacy grid and the two
`1/(2pi f)` grids, and at λ = 1e-5 on the legacy grid. The legacy grid stays
available:

```python
from pyDRTtools import example_eis_path, run_simple
from pyDRTtools.options import LEGACY_GRID  # {"tau_mode": "1/f", "tau_extension": (0.0, 0.0)}

legacy = run_simple(example_eis_path(), tau_mode="1/f", tau_extension=(0, 0))
same = run_simple(example_eis_path(), **LEGACY_GRID)
print(legacy.tau.size, same.tau.size, run_simple(example_eis_path()).tau.size)  # 81 81 89
```

(`--tau-mode '1/f' --tau-extension 0 0` in `pyDRTtools batch`, **τ = 1/f
(legacy)** with the extension `0; 0` in the GUI). The call above runs the API
defaults, mGCV with an inductance; the numbers of MATLAB DRTtools at its
defaults come from its start-up choices, which are those of the GUI:
`run_simple(path, cv_type="custom", reg_param=1e-3, induct_used=0,
**LEGACY_GRID)` ([pyDRTtools and DRTtools](../user-guide.md#pydrttools-and-drttools)).
On a spectrum whose processes
lie well inside the measured window the two grids give nearly the same DRT:
on the bundled `1ZARC.csv` at a fixed λ = 1e-3 without inductance, `R_inf`
is 10.0045 Ω on both and the DRT differs by less than 1e-4 of its peak. A
selected λ can differ, and `R_inf` with it, since the default grid reaches
the fast end of the window where basis functions trade against `R_inf` (see
[Grid diagnostics](#grid-diagnostics)).

The Bayesian Hilbert transform uses the legacy grid as its default: on the
nodes `1/(2 pi f)` it tells a Kramers-Kronig consistent spectrum from an
inconsistent one much less well (`s_HD` of the real part 0.61 against 0.42
instead of 0.77 against 0.11 for an exact ZARC and the same spectrum with
`Z''` halved; [BHT](bht.md#collocation-grid)).

## Basis collocation grid (`tau_mode`)

`tau_mode`, an option of the Simple, Bayesian, peak and BHT runs (GUI combo
box **τ grid** in the settings, `--tau-mode` in `pyDRTtools batch`),
chooses the measured nodes of the collocation grid:

| `tau_mode` | Collocation times | MATLAB DRTtools |
| --- | --- | --- |
| `"1/(2pi f)"` (default, except for BHT; aliases `"1/(2πf)"`, `"characteristic_time"`) | `tau_m = 1/(2 pi f_m)`, the characteristic relaxation times: a Debye element with time `tau_m` has its `-Z''` apex at `f_m` | `'characteristic_time'` |
| `"1/f"` (alias `"reciprocal_frequency"`; the BHT default) | `tau_m = 1/f_m`, the legacy grid, offset by 0.8 decades toward slow times from the window the data constrain | `'reciprocal_frequency'` (its default) |

Both place one node at each measured frequency, at the same log spacing, so
the FWHM Coefficient gives the same epsilon (`tau_extension` adds nodes at
that spacing, the default 0.8 decade of slow ones included); `"1/(2pi f)"` shifts every node by
`log10(2 pi)`, about 0.8 decades, toward fast times, so the grid covers the
window `[1/(2 pi f_max), 1/(2 pi f_min)]` the data constrain. The DRT, the
output grid `out_tau` and every plot stay on the time scale `tau`, so a
process inside both grids keeps its peak position up to the regularization;
λ, `R_inf` and the DRT near the ends can differ.

The three grid options combine as follows:

- `tau_extension=(fast, slow)` continues the grid of `tau_mode` past its
  fast and slow ends ([below](#extending-the-collocation-grid)). Its default,
  `(0, 0.8)`, carries the `1/(2pi f)` grid at least as far toward slow times
  as the `1/f` grid reaches; `(0, 0)` keeps the measured nodes, and
  `tau_mode="1/f", tau_extension=(0, 0)` is the legacy grid. The extension
  does not follow `tau_mode`: `tau_mode="1/f"` alone gives the `1/f` grid
  continued by the default 0.8 decade toward slow times. In the GUI,
  choosing the other **τ grid** replaces an extension that still holds the
  one of the grid left, `0; 0.8` for `τ = 1/(2πf)` and `0; 0` for
  `τ = 1/f (legacy)`, by the one of the grid chosen; `Custom range` in
  between leaves the extension to the grid chosen before it.
- `tau_grid` replaces the grid altogether: the nodes of `tau_mode` and the
  default `tau_extension`, which are then stored as `"1/f"` and `(0, 0)`.
  The default `tau_mode` cannot be told from one passed, so a `tau_mode`
  beside a `tau_grid` is not used; a nonzero `tau_extension` other than the
  default raises `OptionError`. The command line knows which flags were
  given: `--tau-grid` beside `--tau-mode '1/(2pi f)'` or a nonzero
  `--tau-extension` is a usage error.

The default and the legacy grid both reach about 0.8 decade past
`1/(2 pi f_min)`, and both count as such for the
[grid diagnostics](#grid-diagnostics): there a slow extrapolated fraction
is a [run note](#run-notes); on any other grid it warns.
`extension_fraction` reports the share carried outside `[1/f_max, 1/f_min]`
on every grid. `spectrum.collocation_tau(freq, extension, tau_mode)` returns
the grid, and `result.tau` (or `result.ridge.tau`) holds it.

## Extending the collocation grid

`tau_extension=(fast, slow)`, an option of the Simple, Bayesian, peak and BHT runs
(GUI field "τ grid extension / decades", written `fast; slow`, `--tau-extension FAST SLOW` in
`pyDRTtools batch`), continues the grid of `tau_mode` past both ends by that
many decades, at the mean log spacing of the measured grid. Each side gets
the smallest whole number of steps that covers its amount, and the measured
nodes stay exactly `1/f` or `1/(2 pi f)`. The default is `(0, 0.8)`, and
`(0, 0)` for BHT. Each entry is a number of decades from 0 to
`MAX_TAU_EXTENSION_DECADES` (10, in `pyDRTtools.options`); a larger entry on
either side raises `OptionError` from the API, from `pyDRTtools batch` (a
usage error, before any output folder is made) and from the GUI field. The
edge-peak warning never suggests more than 10 decades: once a flagged side is
at the cap, it says so instead. `SimpleResult.tau` then holds more relaxation times than there
are frequencies, and so do `x`, `mu`, the columns of `A_re`, `A_im` and `M`,
and the Bayesian draws; pair them with `result.ridge.tau`, not with
`EIS_object.tau`. The output grid `out_tau` keeps `output_tau_density` points
per collocation time, from half a decade below the smallest to half a decade
above the largest collocation time, in ascending order, on every grid. A basis whose tail has not decayed
half a decade past an end of the grid widens both sides until it has, by at
most 3 decades, with proportionally more points: at the default shape the
Matérn bases and `Inverse Quadratic` reach 0.5 to 1.3 decades past the
collocation grid, while the default Gaussian keeps half a decade
([Bases](rbf.md#bases)). BHT uses the same output grid. A PWL basis reports
its hat interpolant there, which is zero outside the collocation grid, and
keeps half a decade. The grids and the plotted range of MATLAB DRTtools are
compared under [pyDRTtools and DRTtools](../user-guide.md#pydrttools-and-drttools).

BHT collocates on the legacy grid `1/f` by default, and takes `tau_mode`,
`tau_extension` and `tau_grid` like the ridge runs ([BHT](bht.md#collocation-grid)).
`spectrum.resolve_collocation_tau(entry, options)` returns the grid of a run.

`tau_grid`, an option of every run (`--tau-grid MIN MAX N` in
`pyDRTtools batch`, log-spaced; **Custom range** of the GUI's **τ
grid**, with the fields min / s, max / s and pts / decade, log-spaced with
`round(decades × pts) + 1` nodes as in MATLAB DRTtools; the Custom range takes at least 1 point per decade,
and both it and `--tau-grid` at most 2000 nodes, as DRTtools, checked before the grid is built; an array
passed as `tau_grid` too, see [Grid size limit](#grid-size-limit)), replaces the grid by a custom one: at least
two finite, positive, strictly monotonic timescales, which may be more or
fewer than the frequencies; the piecewise-linear basis with the 2nd-order
penalty (`rbf_type="PWL"`, `der_used="2nd order"`) needs at least three
(`OptionError`). It replaces `tau_mode` and `tau_extension` (see
[above](#basis-collocation-grid-tau_mode)). The FWHM Coefficient converts to epsilon through the mean log
spacing of the collocation grid, so the basis width follows `tau_grid`. On a
custom grid the edge-peak warning below says to widen `tau_grid` on the
flagged side instead of naming a `tau_extension`, except on a fast side that
reaches `1/(2 pi f_max)` already, where it says why no wider grid helps, as on
the default grid.

For example, `tau_grid=np.logspace(-7, 2, 91)` on 51 frequencies from 10 kHz
to 0.1 Hz keeps the ten points per decade of the data and reaches three
decades past `1/f_max` and one past `1/f_min`.

## Grid size limit

An extension adds nodes at the mean log spacing of the measured grid, so a
band of closely spaced frequencies turns a fixed number of decades into a
very large grid. Five frequencies `100 + h * [0, 1, 2, 3, 4]` Hz on the
default grid:

| h / Hz | Nodes | One dense matrix, `8 (N + 2)²` bytes |
| --- | --- | --- |
| 1 | 193 | 0.29 MiB |
| 0.1 | 1,851 | 26 MiB |
| 0.01 | 18,430 | 2.5 GiB |
| 0.001 | 184,216 | 253 GiB |

A run holds several such matrices, factorizes them in a time that grows with
the cube of the node count, and maps the coefficients to `output_tau_density`
output times per node. No collocation grid may therefore have more than
`MAX_COLLOCATION_NODES` (2000, in `pyDRTtools.options`) nodes: the grid of
`tau_mode` and `tau_extension`, the measured grid (one node per frequency), a
`tau_grid` array, a Custom range of the GUI and `--tau-grid`. A Simple run with
automatic λ takes about 30 s at 2000 nodes and 100 s at 3000; the bundled
spectra have at most 163 nodes, their grid comparison included.

The count comes first, `spectrum.collocation_node_count(freq, extension, tau_mode)`,
and builds no grid:

```python
import numpy as np
from pyDRTtools.spectrum import collocation_node_count

freq = 100 + 0.001 * np.arange(5)
print(collocation_node_count(freq, (0, 0.8), "1/(2pi f)"))  # 184216
```

- A **requested fit** above the limit (Simple, Bayesian, peak and BHT runs, a
  batch item, `compare_grids` and the envelope scan) raises `EISInputError`
  before any grid or matrix is built, within milliseconds. The message gives
  the node count, the mean spacing in decades, the size of one dense matrix
  and a bounded grid to use instead, `tau_grid=np.logspace(...)` with 10
  points per decade over the same span, and `tau_extension=(0, 0)` where the
  measured nodes alone are within the limit. For a band narrower than one
  decade it adds that a smaller grid makes the fit feasible but that the band
  still limits what the DRT can resolve. A batch records the error for that
  item and goes on. A `tau_grid` of more than 2000 timescales raises
  `OptionError` when the options are built. `compare_grids` counts both grids
  before its first run.
- An **optional comparison** above the limit, the grid comparison of a
  Simple run (`grid_check=True`), is skipped: the run returns its fit with
  `grid_sensitivity=None`, and a note, logged and exported with the other
  notes, gives the node count of the continued grid. With `tau_extension=(0, 0)`
  the five frequencies of the last row fit on their 5 nodes, while the
  comparison would need 460,533.
- No grid is ever coarsened to fit the limit: that would change the fit
  that was asked for.

The GUI shows the message of the refusal in the **Effective epsilon ε**
field and its tooltip as soon as the grid of the τ grid controls exceeds the
limit, and its proposed Custom range never has more than 2000 nodes.

## What an extension does not solve

A grid that covers the window the data constrain lets a process inside it
peak where it belongs. It does not decide where the regularization puts a
peak, nor what the data do not contain. Measured on the Boundary20 cases with
the study options (Gaussian basis, FWHM coefficient 0.5, first-order
penalty, combined data, no inductance):

- **A weak interior peak moved by λ.** In C02, 0.1 Ω at 100 µs beside 10 Ω
  at 10 ms, the weak peak lies at 53 µs at λ = 1e-3 on the legacy grid, on
  the default grid and on `"1/f"`, `(1.5, 1.5)` alike: no grid option moves
  it. λ does: at λ/10, λ and 10λ it lies at 69.8, 53.1 and 29.9 µs, and the
  [peak stability](#peak-stability) note of the run says that its position
  is set by the regularization as much as by the data. Read that note as an
  uncertainty of the peak position; a smaller λ moves this peak toward its
  true time and puts noise peaks into other spectra, so no single λ is a cure.
- **`R_inf` on an over-extended grid.** Basis functions faster than
  `1/(2 pi f_max)` trade against `R_inf`
  ([Extrapolated mass](#grid-diagnostics)). In C07, 10 Ω at 1.6 µs with a
  true `R_inf` of 2 Ω, at λ = 1e-3, `"1/f"`, `(1.5, 1.5)` recovers the peak
  and returns `R_inf` = 0.80 Ω, with 65.7 % of the polarization resistance
  faster than `1/(2 pi f_max)` and an `R_inf` spread over λ of 13 % of it;
  both warn. The default grid returns 2.97 Ω, the legacy grid 8.93 Ω. Extend
  the fast side as far as the data constrain, `1/(2 pi f_max)`, which the
  default grid and the 0.8 decade suggested for the `1/f` grid do, and treat
  a fast extension beyond it as a choice of the regularization. A grid that
  reaches `1/(2 pi f_max)` therefore suggests no fast extension
  ([Edge peak](#grid-diagnostics)): on the default grid C07 is flagged, and
  its warning reports that `R_inf` changes from 2.97 Ω in the run to
  0.80 Ω in the refit of the grid comparison.
- **Processes outside the measured band.** C19 (1 µs, apex at 159 kHz above
  `f_max` = 100 kHz) and C20 (3 s, apex at 0.053 Hz below `f_min` = 1 Hz)
  leave only a tail in the data. On the default grid neither is recovered,
  and both runs flag their end (C19 at `R_inf` = 5.6 Ω for the true 2 Ω, with
  a warning that names a process at or beyond the limit of the measured band
  as one possible cause, not as a finding); on `"1/f"`, `(1.5, 1.5)` at λ = 1e-3 both
  peaks fall within 0.1 decade, C19 at an `R_inf` of 0.26 Ω for the true
  2 Ω, while under mGCV the C20 peak lies 0.23 decade off. Where a peak beyond the band lands is
  set by the regularization and the grid, not by the data: measure the band
  that contains the process.

## Grid diagnostics

Every ridge run (Simple, and the ridge run under a Bayesian or peak run)
checks its grid and warns with a `CollocationGridWarning`
(`pyDRTtools.grid_diagnostics`, a subclass of `Warning`, not of
`RuntimeWarning`), kept in `result.warnings`, in three cases, and runs the
[grid comparison](#grid-comparison):

- **Edge peak.** The criterion has two parts, a peak at either end and the
  level of the fast end. A local maximum of `gamma`, with a prominence of at least
  5 % of its largest value (`EDGE_PEAK_MIN_PROMINENCE`), lies within two basis
  FWHM (`EDGE_PEAK_FWHM_MULTIPLE`, in `ln tau`) of the first or last collocation
  time, or beyond it. The process may continue past the grid; the warning
  names the `tau_extension` to try (`result.ridge.suggested_tau_extension`):
  one decade more at a flagged slow end, and at a flagged fast end as far as
  the data constrain, `1/(2 pi f_max)`. The `1/f` grid stops
  `log10(2 pi)` = 0.798 decades short of that time, so while its fast
  extension is below 0.8 decades (`ANGULAR_GAP_DECADES`), a flagged fast end
  is extended to 0.8, and the warning adds that the grid then reaches
  `1/(2 pi f_max)`, the fastest time the data constrain. 0.8 is that gap
  rounded up to one decimal, so the whole steps that `collocation_tau` adds
  reach it at any point density (5 steps of 0.167 decades at 6 points per
  decade, 8, 16 and 24 steps at 10, 20 and 30). Basis functions faster than
  `1/(2 pi f_max)` trade against `R_inf` (see the extrapolated mass below):
  on case C07 of the Boundary20 study (10 Ohm at 1.6 µs, true `R_inf`
  2 Ohm, `lambda = 1e-3`), `R_inf` is 8.93 Ohm on the legacy grid, 2.95 Ohm
  on `tau_mode="1/f", tau_extension=(0.8, 0)`, 2.97 Ohm on the default grid
  and on the unextended `1/(2pi f)` grid, 1.63 Ohm on `tau_mode="1/f",
  tau_extension=(1, 0)` and 0.80 Ohm on `tau_mode="1/f",
  tau_extension=(1.5, 1.5)`.

  A grid that reaches `1/(2 pi f_max)` has no fast extension left to
  suggest. `grid_diagnostics.reaches_band_limit` says whether a grid does:
  its fastest collocation time lies at or below `1/(2 pi f_max)`, or slower
  by at most 0.0018 decades (`BAND_LIMIT_TOLERANCE_DECADES`, the margin by
  which 0.8 exceeds `log10(2 pi)`, far more than roundoff and far less than
  a grid step). The default grid, every `1/(2pi f)` grid, the `1/f` grid
  extended by 0.8 decades or more and a custom `tau_grid` that starts there
  do; the legacy grid does not. A flagged fast end of such a grid still
  warns, since a process at the edge of the band is worth knowing about, but
  its warning says what is true there. It opens with the DRT at the band
  limit, not with a grid that may cut off a faster process: "The DRT peaks
  at the fast limit of the measured band, 1/(2 pi f_max) = 1.59e-06 s: at
  tau = ..." (or "has not decayed at the fast limit of the measured band",
  with the share at the fastest collocation time). Then it reports what was
  measured, without naming a cause: the sentence of the
  [grid comparison](#grid-comparison), how far the fastest peak and `R_inf`
  moved when the grid was continued (without a comparison, `R_inf` of the
  run). It closes with what follows and what does not: the grid already
  reaches `1/(2 pi f_max)`, the fastest time the data constrain, so the data
  fix neither `R_inf` nor the position of the fastest peak (nor the fast end
  of a DRT that has not decayed there). Possible causes are a broad
  relaxation tail, truncation of the measured band at `f_max` with
  resistance moved into `R_inf`, or a fast process at or beyond
  `1/(2 pi f_max)` that the data do not resolve; measuring to higher
  frequencies tells them apart. The data alone cannot. Two noiseless ZARCs
  with φ = 0.4 (30 Ω at 1 ms and 15 Ω at 1 s, 1 MHz to 0.1 mHz, Gaussian
  basis, `lambda = 1e-3`) have a DRT with one maximum, near 1 ms, and no
  process near 0.1 µs; yet the run peaks at 0.167 µs, and the refit moves
  that maximum 3.90 decades to 1.32 ms and `R_inf` from 0.46 to 0.25 Ω. On
  C19 (10 Ohm at 1 µs, `lambda = 1e-3`) a process does lie there: the peak
  at 1.61 µs moves 0.27 decade, and `R_inf`, 5.64 Ohm for the true 2 Ohm,
  drops to 0. Both warnings close with the same sentences. `R_inf` of the
  run and of the refit is quoted once: in the comparison's sentence whenever
  the comparison ran, else in the closing sentences. A flagged slow end keeps its own sentence ("It also peaks at
  ...: the collocation grid may cut off a slower process.") and its
  remedy. Nothing is added to the fast entry of
  `suggested_tau_extension`; a flagged slow end still gets its decade, and
  the suggestion is `None` when nothing changes. On C06 (10 Ohm at 2.5 µs)
  the legacy grid suggests `(0.8, 0)`, and on that grid the target peaks at
  2.37 µs, recovered; it lies 0.2 decades from the new first node, 1.58 µs,
  so that run still flags its fast end, now without a suggestion. On the
  default grid the same target peaks at 2.32 µs, 0.16 decade from the first
  node, 1.59 µs: it is recovered and flagged, and nothing is suggested; the
  warning quotes `R_inf` = 1.685 Ohm, and 1.439 Ohm in the refit. The flag is
  `result.ridge.edge_peak`. The FWHM is that of the basis at the run's
  epsilon, or one grid step for PWL. On a sparse grid two FWHM can span most
  of the grid, so the reach is capped at a quarter of the grid span in
  `ln tau` (`EDGE_PEAK_MAX_SPAN_FRACTION`), and a peak counts only at the
  nearer end. For example, `Z = 10 + 100 / (1 + i 2 pi f 10**-1.5)` on 8
  frequencies from 1 kHz to 1 Hz, with the basis, penalty and lambda of the
  example below, peaks mid-grid at 0.038 s; two FWHM exceed half the 3-decade
  span, and without the cap that peak would count at both ends. At the slow end the regularization
  tends to pull a cut-off peak about 0.2 decades inside the grid, which can be
  more than two FWHM, so a missing warning there is not proof.

  The second part is the level of the fast end. A process cut off by the
  grid does not always make a local maximum: merged with a neighbour, or
  flattened by a large lambda, `gamma` is simply still high at the fastest
  collocation time. `result.ridge.edge_level` is the pair `(fast, slow)` of
  end shares, the DRT coefficient of the fastest and of the slowest
  collocation time over the largest DRT coefficient (for PWL, the DRT values
  at the nodes); `(0, 0)` when no coefficient is positive. A fast share of
  at least 5 % (`EDGE_LEVEL_MIN_FRACTION`) flags the fast end as an edge peak
  does: `edge_peak` is true, the warning says that the DRT has not decayed
  at the fastest collocation time, with the share and that time, and names
  the same remedy, and the `R_inf` spread of the lambda sensitivity below is
  judged. A peak and
  the level at the same end make one warning. For example, case C17 of the
  Boundary20 study, `Z = 2 + 1 / (1 + i 2 pi f 2.5e-6) + 10 / (1 + i 2 pi f
  2e-5)` on 101 frequencies from 100 kHz to 1 Hz (Gaussian basis, FWHM
  coefficient 0.5, first-order penalty, combined data, no inductance,
  `lambda = 1e-3`, legacy grid), has no local maximum near the first node,
  10 µs: the 2.5 µs relaxation merges with the 20 µs one. The coefficient
  there is 59 % of the largest, so the run warns and suggests
  `tau_extension=(0.8, 0)`. The slow share is reported only: on the default
  and the legacy grid a diffusion or blocking tail legitimately ends high
  there (40 % on `LIB_data.txt` on the legacy grid under mGCV with
  `induct_used=0`, whose fast share, 8.4 %, is flagged), which the slow-mass note and the extrapolated mass below
  cover. Noise does not raise the fast end of an interior DRT: the 100 µs
  relaxation of case C01 with Gaussian noise of standard deviation 0.02 Ohm
  on both parts has a fast share of 0 at `lambda` 1e-3 and 1e-5 and under
  mGCV. A weak process cut off by the grid can stay below the threshold:
  2 % for a 0.1 Ohm relaxation at 2.5 µs next to a 10 Ohm one at 10 ms.
  The grid comparison below catches it.
- **Extrapolated mass.** `result.ridge.extrapolated_fraction` is the pair
  `(fast, slow)` of the fractions of the polarization resistance carried by
  basis functions centred faster than `1/(2 pi f_max)` and slower than
  `1/(2 pi f_min)`. When either exceeds 5 %
  (`EXTRAPOLATED_FRACTION_THRESHOLD`) the run warns. On the fast side, `R_inf`
  and `L` are weakly determined, because there `a / (1 + i omega tau)` is about
  `a - i omega a tau`: fast mass `a` at time `tau` trades against a resistance
  `a` and an inductance `a tau`. On the slow side the low-frequency resistance
  is weakly determined, because there `a / (1 + i omega tau)` is about
  `a / (i omega tau)`, a series capacitance `tau / a` whose resistance the data
  do not fix. On the default and on the legacy grid the slow side is a note,
  not a warning (see [Run notes](#run-notes)); on any other grid it warns.
- **Lambda sensitivity.** Every ridge run solves its prepared system again
  at `lambda / 10` and `10 lambda`, without re-assembly: two more solves.
  `result.ridge.lambda_sensitivity` is
  `{"lambda": (lambda / 10, lambda, 10 lambda), "R_inf": (...), "L": (...), "peaks": (...), ...}`;
  the peak entries are described under [Peak stability](#peak-stability)
  below. It is `None` only when one of the two solves fails, which a run note
  says. On a custom grid, on a grid extended other than by the default
  `(0, 0.8)` of `tau_mode="1/(2pi f)"`, or when the run has an edge peak (by
  a peak or by the fast level), and only then, the spread of `R_inf` is
  judged: when `max(R_inf) - min(R_inf)` exceeds 5 %
  (`LAMBDA_SENSITIVITY_R_INF_FRACTION`) of the polarization resistance, the
  integral of `gamma` over `ln tau` at the selected lambda, the run warns: a
  basis function at the fast end of the grid trades against `R_inf` (see
  above), and the regularization, not the data, decides the split. A NaN
  `R_inf` (an `Im Data` fit) raises no warning. For example, the single
  relaxation `Z = 10 + 100 / (1 + i 2 pi f 1e-7)` from 5 MHz to 20 Hz, with
  a Gaussian basis (FWHM coefficient 0.5), first-order penalty, combined data
  and an inductance, fitted at `lambda = 1e-3` on `tau_extension=(1, 0)`,
  gives `R_inf` = 7.68, 5.18 and 0.00 Ohm at `lambda` = 1e-4, 1e-3 and 1e-2,
  a spread of 7 % of the polarization resistance, against the true 10 Ohm.
  On the unextended `1/(2pi f)` grid the same spectrum at the same lambda has
  no edge peak: its `R_inf` spreads by 7.3 % of the polarization resistance,
  and the run does not warn. The default grid, whose extension adds slow
  times only, is judged like the unextended grids.

`result.ridge.extension_fraction` is the same pair `(fast, slow)` for the
window `[1/f_max, 1/f_min]`, the measured grid `1/f`: the share of the
polarization resistance carried by the basis functions outside the measured
grid. It raises no warning. On the legacy grid it is `(0, 0)`, and on an
extended `1/f` grid it is the share that `tau_extension` added. Its
definition does not follow the grid: on the default grid its fast entry is
the share between `1/(2 pi f_max)` and `1/f_max`, and its
slow entry the share of the nodes that end just past `1/f_min`. The two
windows are 0.8 decades apart, so the two fractions can differ widely: a
relaxation between `1/(2 pi f_max)` and `1/f_max`, recovered on the default
grid, is almost all extension mass yet no extrapolated mass. The warnings
use `extrapolated_fraction` only.

Result summaries show both fractions, labelled with their windows `1/(2πf)`
and `1/f`: the `window_fractions` entry of the diagnostics in every
`metadata.json` (GUI exports and `pyDRTtools batch`), the columns
`extrapolated_fraction_1/(2πf)_fast`, `extrapolated_fraction_1/(2πf)_slow`,
`extension_fraction_1/f_fast` and `extension_fraction_1/f_slow` of
`batch_summary.csv`, and the run details of the GUI. The same keys come from
`SimpleResult.window_fractions()`.

The other grid diagnostics travel with them. Every `metadata.json` of a
ridge-based run holds `edge_peak`, `edge_level`, `suggested_tau_extension`,
`notes`, `lambda_sensitivity` and `grid_sensitivity` (every field of
`GridSensitivity`, or `null`), and the λ selection names `requested_lambda`
beside the requested and the effective method. `batch_summary.csv` appends
their scalars: `edge_peak`, `edge_level_fast`, `grid_moved_fraction_fast`,
`grid_moved_resistance_fast`, `grid_peak_shift_decades`, `unstable_peaks`
(a count), `requested_lambda` and `n_notes`, followed by `impedance_unit` and the series terms
`inductance_mode`, `discarded_inductive_points` and `relative_residual`. The GUI run details add one line
for the end levels when an end is flagged, one for a
[grid comparison](#grid-comparison) graded note or warning (share moved,
fastest peak before and after), one per unstable peak and, after a
fallback, one with the requested and the effective λ. On the Boundary20
fixtures at λ = 10⁻³ on the `1/f` grid, C01 writes no flag and a moved
fraction of 0, C06 `edge_peak: true`, and C10, with no edge flag, a
comparison graded `"warning"` with `moved_fraction[0]` = 0.0114 and one
unstable peak.

### Peak stability

Not every displaced peak is a grid problem. The regularization moves peaks
too, and the three fits of the lambda sensitivity show by how much. For each
of them, `lambda_sensitivity["peaks"]` holds the times of the local maxima of
`gamma` with a prominence of at least 0.5 % of that curve's largest value
(`LAMBDA_SENSITIVITY_PEAK_MIN_PROMINENCE`), an end value included, ordered
`lambda / 10`, `lambda`, `10 lambda`. Each peak of the selected-lambda fit is
matched with the nearest peak, in `log tau`, at `lambda / 10` and at
`10 lambda`. It is unstable when either match lies farther than 0.1 decade
(`LAMBDA_SENSITIVITY_PEAK_SHIFT_DECADES`) or there is none within 0.5 decade
(`LAMBDA_SENSITIVITY_PEAK_MATCH_DECADES`). Peaks that exist only at
`lambda / 10` are not judged: less smoothing always shows more of them. The
verdicts are in the dict, one entry per peak of the selected-lambda fit:

| Key | Content |
| --- | --- |
| `"peak_neighbours"` | `(tau at lambda / 10, tau, tau at 10 lambda)`, `None` where there is no match |
| `"peak_shift_decades"` | the distances of the two matches in decades, `None` where there is none |
| `"unstable_peaks"` | the times at `lambda` of the unstable peaks |

A run with unstable peaks adds one [run note](#run-notes) for all of them:
how many of the peaks of the selected-lambda fit are unstable, each with its
time and either its largest shift in decades ("moves 0.25 decades") or the
lambda at which it vanishes ("vanishes at lambda / 10", "at 10 lambda"), and
that their position is set by the regularization as much as by the data. For
C02 below it reads "Lambda sensitivity: 1 of the 2 DRT peaks at lambda =
0.001 moves by more than 0.1 decades or vanishes (no peak within 0.5
decades) at lambda = 0.0001 or 0.01: 5.31e-05 s (moves 0.25 decades). Its
position is set by the regularization as much as by the data." It is a note,
not a warning: on noisy data it is common (two or three peaks of the bundled
`1ZARC.csv` at every setting, three or four ripples of `LIB_data.txt` and
`data_1.csv`), and it describes the estimate, not a fault. The dict and the
exports keep one entry per peak. The peak sensitivity line of the GUI
**Details** and of `result.ridge.lambda_summary()`
([Which selector ran](lambda-selection.md#which-selector-ran)) gives the
number of peaks at `lambda / 10`, `lambda` and `10 lambda` and each unstable
peak with its match at the two other lambdas, as "0.0022 s (0.00356 s,
0.00614 s)" or "1.8 s (1.92 s, absent)". A DRT that has no peak
has nothing to judge, and one that is zero to working precision is not
judged ([Run notes](#run-notes)).

Measured with the study options of the Boundary20 cases (Gaussian basis, FWHM
coefficient 0.5, first-order penalty, combined data, no inductance) on the
legacy grid at `lambda = 1e-3`:

| Case | Peak at `lambda / 10`, `lambda`, `10 lambda` | Shifts / decades | Note |
| --- | --- | --- | --- |
| C02, 0.1 Ohm at 100 µs beside 10 Ohm at 10 ms | 69.8, 53.1, 29.9 µs; 10.1 ms unchanged | 0.12, 0.25; 0, 0 | the weak peak |
| C10, 0.1 Ohm at 2.5 µs beside 10 Ohm at 10 ms | 9.99 µs, 9.99 µs, absent; 10.1 ms unchanged | 0, none; 0, 0 | the first-node peak |
| C01, 100 µs | 99.7 µs unchanged | 0, 0 | none |
| C03, 20 µs | 20.1, 19.8, 19.5 µs | 0.006, 0.006 | none |
| C18, 100 ms | 0.102, 0.103, 0.106 s | 0.006, 0.012 | none |

C02 is an interior case: the weak peak sits at 53 µs on every grid at this
lambda, so a grid extension does not move it; only the regularization does.

### Grid comparison

A weak process cut off by the grid leaves a pile-up at the first node too
small for any threshold on the DRT itself. For a 0.1 Ohm relaxation at
2.5 µs beside a 10 Ohm one at 10 ms (cases C10 and C12 to C14 of the
Boundary20 study) the first-node peak has a prominence of 0.5 to 1 % of the
largest `gamma`, the size of a ripple, while it sits four times too slow.
Every ridge run therefore solves its system once more on its grid continued
by one decade on each side (`GRID_CHECK_DECADES`, added to `tau_extension`
and capped at its 10 decades), at the same lambda, noise model and basis
width (epsilon). A DRT that has decayed at both ends gives back the same fit:
the added coefficients stay at 0. `result.ridge.grid_sensitivity`, a
`GridSensitivity`, holds the decades added, `moved_fraction` (the shares
`(fast, slow)` of the refit's polarization resistance carried by basis
functions centred outside the run's grid) and `moved_resistance` (the same
in the unit of the data, which the warnings and notes quote: Ohm, or Ohm cm²
for area-specific data), `R_inf` and `L` of the run and of the refit, the ratio of their
weighted residual sums of squares, and for the fast end the fastest maximum
of the run within the edge-peak reach, the refit maximum nearest to it and
their distance in decades. Maxima count from a prominence of 0.2 % of the
largest `gamma` (`GRID_CHECK_PEAK_MIN_PROMINENCE`), an end value included:
the first-node peak of C10 under mGCV has 0.5 %. The moved fraction, not
the prominence, keeps ripples from warning.

The fast end is graded (`GridSensitivity.level`):

| Grade | Condition |
| --- | --- |
| `"warning"` | `moved_fraction[0]` at least 5 % (`GRID_CHECK_WARN_FRACTION`), or at least 0.5 % (`GRID_CHECK_NOTE_FRACTION`) with the fastest peak moved by more than 0.1 decade (`GRID_CHECK_PEAK_SHIFT_DECADES`) |
| `"note"` | `moved_fraction[0]` at least 0.5 % otherwise |
| `None` | below 0.5 % |

A warning is a `CollocationGridWarning` that gives how many Ohm and what
share moved faster than the fastest collocation time, where the fastest peak
was and where the refit puts it, and `R_inf` before and after, then the
remedy of the edge-peak warning. It sets `suggested_tau_extension` for the
fast side, so the GUI offers its Extend τ grid button. The suggestion follows
the edge-peak rule, 0.8 decades for the fast end of the `1/f` grid
(`(0.8, 0)` for C10 below); the comparison itself still continues the grid by
one decade. When the edge-peak
warning of the fast end fired already, the comparison's numbers go into that
warning, before its remedy, and no second warning is raised. A note goes to
the [run notes](#run-notes). The slow end is reported, never graded: on
the slow side noise alone moves up to 2.3 % in interior control spectra.

On a grid that reaches `1/(2 pi f_max)` (`reaches_band_limit`, see
[Edge peak](#grid-diagnostics)), such as the default grid, the comparison
still runs and is stored, but its fast end grades at most `"note"`. All that
the refit moves past the fastest collocation time lies beyond the measured
band, where a basis function trades its resistance against `R_inf`: the
number measures that trade, not a grid that is too short. Such a comparison
never warns, never sets `suggested_tau_extension` and never flags the fast
end by itself; its note says what the number means there. When the
edge-peak warning of the fast end fired, the comparison's numbers go into
that warning whatever their grade, even below the 0.5 % of a note: what
moved is what that warning reports. Measured on the default grid: the bundled `1ZARC.csv` at
the API defaults moves 0.84 % (0.425 Ohm) and its first-node peak by 0.59
decade, which warns on a grid short of the limit; here it is one note, and
the run raises no warning. With the study options at `lambda = 1e-3`, C10,
C12 and C13 move 0.74 to 0.78 %, and C14 1.5 % with its fastest peak moved
by 0.14 decade: one note each. C06, C07 and C08 move 12, 57 and 6.2 %, which
their edge-peak warnings quote.

When the comparison finds a fastest peak of the run within the edge-peak
reach of the fast end (`GridSensitivity.fast_peak_tau`, with the
comparison's peak rule above) that stands for at least
`BAND_LIMIT_PEAK_MIN_SHARE` (0.7 %) of the polarization resistance
(`GridSensitivity.fast_peak_share`: the DRT from the fast end to the first
valley after the peak), its note at the band limit adds one sentence
(`band_limit_peak_sentence`): the peak lies at this limit, so its position
is set by the regularization and the end of the grid as much as by the
data, and a smaller lambda, or for a run at a fixed lambda
(`cv_type="custom"`) also an automatic lambda selection, may resolve it.
With the study options at `lambda = 1e-3` the four weak targets C10 and C12
to C14 peak at 1.64 to 1.66 µs, 0.66 times their true 2.5 µs and 0.012 to
0.018 decade from the first node, 1.59 µs; they stand for 0.98 to 1.01 % of
the polarization resistance and get the sentence. At `lambda = 1e-5` and
under mGCV C10, C12 and C13 are recovered within 0.1 decade and get no
note; C14 keeps a maximum at the first node beside one 0.11 decade from its
target, its 0.1 Ohm split between them, so the first-node maximum stands
for 0.50 % and is not named. The share keeps the sentence off first-node
ripples, which the 0.2 % prominence of the comparison counts as peaks: on
the bundled spectra at the API defaults they stand for at most 0.44 %
(`1ZARC.csv` 0.07 %, `2ZARC2.csv` 0.17 %, `2ZARC5.csv` 0.23 %). The
sentence stays in the note. It is measured on no bundled spectrum at the
API defaults or at the GUI start-up choices, and on none of C01, C03 and
C18 at `lambda = 1e-3`.

Measured with the study options (Gaussian basis, FWHM coefficient 0.5,
first-order penalty, combined data, no inductance) on the legacy grid, at
`lambda` 1e-3 and 1e-5 and under mGCV:

| Fits | Moved, fast | Fastest peak, run to refit | Grade |
| --- | --- | --- | --- |
| Targets inside the grid (C01, C02, C03, C18); C01 with noise of SD 0.02 or 0.05 Ohm | 0 | unchanged | none |
| 0.1 Ohm at 2.5 µs beside 10 Ohm (C10; C12 to C14 with noise) | 0.010 to 0.012 | 10 µs to 1.3 to 3.2 µs | warning |
| 1 Ohm at 2.5 µs beside 10 Ohm (C09, C15, C16), C17 | 0.066 to 0.096 | 10 µs to about 2.3 µs | warning, with the edge warning |
| 0.01 Ohm at 2.5 µs beside 10 Ohm (C11) | 0 to 0.0013 | | none: not seen |

The comparison costs one more assembly and one more solve per run. It is
switched off with `grid_check=False` (`--no-grid-check` in
`pyDRTtools batch`), and then `grid_sensitivity` is `None`; the run is
otherwise the same. It does not apply to a custom `tau_grid`, nor when
`tau_extension` is at its limit on both sides (a note says so), nor when
the continued grid would have more than `MAX_COLLOCATION_NODES` nodes (a
note gives the count; see [Grid size limit](#grid-size-limit)). The FWHM
Coefficient keeps epsilon on a continued grid, whose steps are the mean step
of the measured grid; should the shape control give the refit another
epsilon, there is no comparison, and a note says why.
`pyDRTtools.api.compare_grids` runs the same comparison for any extension
and returns both runs; it grades a first grid that reaches `1/(2 pi f_max)`
the same way. Its continued run makes no comparison of its own
(`grid_check=False`).

The limit: a weak process below about 0.5 % of the polarization resistance
is not seen. In C11 (0.01 Ohm beside 10 Ohm, 0.1 %) the refit moves at most
0.13 % past the first node, and neither the edge peak, the end level nor the
comparison flags it. On the default grid at `lambda = 1e-3` the refit moves
0.32 %, and no maximum of the run lies near the first node: C11 is below
what the diagnostics detect on either grid, and its run carries neither a
warning nor a note.

### Run notes

`result.ridge.notes` holds observations about the spectrum that are not
warnings: a tuple of strings, empty by default. They are logged at INFO (the
`pyDRTtools.simple_run` logger) and listed, each after `Note:`, in the GUI
run details; they raise no Python warning.

The default grid (`tau_mode="1/(2pi f)"`, `tau_extension=(0, 0.8)`) and the
legacy grid (`"1/f"`, `(0, 0)`) both reach 0.8 decades past
`1/(2 pi f_min)`. When the slow `extrapolated_fraction` of a run on either
exceeds 5 %, the
mass there says that the impedance has not reached its low-frequency limit
at `f_min`, as with a diffusion or blocking element such as a Warburg
element or a CPE, or a relaxation slower than the band. That is a property of the data, not a grid that is too
short, so the run reports it as a note, quoting both slow fractions: the
share slower than `1/(2 pi f_min)` and the share slower than `1/f_min`
(0 % on the legacy grid, the last nodes on the default grid). The DRT there stands in for what lies below `f_min`, and
the low-frequency resistance is still not determined by the data. A grid
comparison graded `"note"`, the reason for a comparison not made, and the
peaks that the [peak stability](#peak-stability) finds unstable (one note
for all of them) are run notes too. The
bundled battery spectra are an example: with the default options,
`tutorial/data/measured/LIB_data.txt` carries 42.7 % of its polarization
resistance slower than `1/(2 pi f_min)` = 31.8 s (1.8 % slower than
`1/f_min`), and `LIB_data_2.txt` 66.3 % (7.2 %), at the `blocked-kf-1se` λ
that the [legacy-grid test](lambda-selection.md#the-legacy-grid-test-of-the-default-grid)
of `fallback_on_boundary="auto"` takes; at the interior λ that mGCV selects
with `fallback_on_boundary=False` the shares are 46.5 % (8.8 %) and 65.5 %
(16.9 %). On the legacy grid mGCV ends on the lower end of its interval
there, and the shares are 45.1 % and 67.2 % at the `blocked-kf-1se` λ of the
default `fallback_on_boundary="auto"` (50.4 % and 66.2 % at the lower-end λ
1e-8 of `fallback_on_boundary=False`).

On any other grid the user has asked for basis functions past the data, or
for a grid that stops at `1/(2 pi f_min)`, so the same condition remains a
`CollocationGridWarning`. Both fractions
are stored and exported in either case.

A DRT that is zero to working precision has nothing to diagnose. When the
largest `|gamma|` of a run lies below 1e-9 (`ZERO_DRT_FRACTION`) of the
largest `|Z|` of the data (`is_zero_drt`), the run skips the edge peaks, the
end level, the extrapolated fractions and the slow-mass note, the grade of
the grid comparison (its numbers are stored, its `level` is `None`), the
peak stability (`lambda_sensitivity` keeps `R_inf` and `L` at the three
lambdas, without peaks) and the `R_inf` spread, and adds one note that the
DRT is zero to working precision, so that `R_inf` and `L` describe the
spectrum. The fit itself is not touched. A purely resistive spectrum,
`Z = 2 Ohm` at every frequency, gives a DRT of rounding noise, about 2e-15 Ohm
(1e-15 of `|Z|`) on the legacy grid at `lambda = 1e-3`, and 0 on the default
grid; without the guard the noise would raise an edge-peak and an
`R_inf`-spread warning and a peak note. The weakest DRT of the test suite, Boundary20 C11
(0.01 Ohm beside 10 Ohm), has a largest `gamma` of 1.09 times its largest
`|Z|`, nine decades above the guard.

The constants live in `pyDRTtools.grid_diagnostics`.

## Window markers on DRT plots

`plotting.plot_drt` and `plotting.plot_peaks` take
`window_markers`: `None` (the default, no markers), `"1/f"`, `"1/(2pi f)"`
or `"both"`. Each chosen window gets thin vertical lines at both ends, listed
once in the legend: dashed at `1/f_max` and `1/f_min`, the ends of the
measured grid, and dotted at `1/(2 pi f_max)` and `1/(2 pi f_min)`, the
times the data constrain. When a marker lies outside the plotted range, the
x range widens to show it; on the legacy grid this happens for
`1/(2 pi f_max)`, 0.8 decades faster than the first collocation time. On the
default grid `1/(2 pi f_max)` is the first collocation time. A
BHT result has no DRT and gets no markers. The GUI has the same choice as
**τ windows** in the bar of plot views. It starts at **1/(2πf)**, so a DRT
or a peak fit shows from the first run where the data stop constraining it;
**Off** removes the markers. It redraws the DRT view, also of a peak fit, and
the exported figure. The plot functions keep `window_markers=None` as their
default.

## Imaginary part

The package stores the signed imaginary part `Z''`, negative for a capacitive
arc; Nyquist plots show `-Z''`. The argument `imaginary="-Zpp"` for columns
that store `-Z''` ([Input files](../user-guide.md#input-files); a file header
that names the column `-Z''` sets it without the argument) applies only
where raw values enter the package: the loaders, the `EIS_object` constructor
and the run functions when they receive a file path. Passing `imaginary`
together with an `EIS_object` raises `OptionError`, because its convention is
already fixed.

## Forward matrices

Each entry of the discretization matrices `A_re` and `A_im` is the integral,
over `x = ln(tau/tau_m)`, of a basis function times the Debye kernel. The two
factors can have very different widths, so each entry is integrated on panels
whose edges lie at fixed multiples of both widths, with a 24-point
Gauss-Legendre rule on every panel and all entries at once. The panels split
at the centre of a Matérn basis, where it has a kink, and the slowly decaying
tails of `Inverse Quadratic` are integrated after a change of variable. The
entries agree with adaptive quadrature to about 1e-14 relative, and a matrix
of 51 frequencies by 91 times takes a few milliseconds. When the frequencies
and the times share one even log spacing, only the first row and column are
integrated and the matrix is filled from them. A non-finite entry raises
`SolverError` instead of returning an inaccurate matrix.
`rbf_kernels.assemble_A_re_im` returns both matrices from one pass. A PWL
basis has its own rule ([Bases](rbf.md#bases)).
