# Lambda selection

The ridge DRT minimizes `||A x - Z||^2 + lambda * x.T @ M @ x` with `x >= 0`
for the DRT coefficients. `cv_type` chooses how λ is selected. Each method
does exactly what its name says; the only exception is the lower-end
fallback below, which warns and records the method it used. With the default
mGCV that fallback often sets λ
([Which selector ran](#which-selector-ran)). The API default
is `mGCV`; the GUI starts at `custom` with
λ = 1e-3 (`RidgeOptions.reg_param`), see [User guide](../user-guide.md).

| `cv_type` | Criterion | Search |
| --- | --- | --- |
| `GCV`, `mGCV` (default), `rGCV` | generalized, modified and robust generalized cross-validation of the unconstrained ridge fit (Maradesa et al., 2023) | 201-point log-λ scan, then a bounded Brent refinement of every valley |
| `LC` | largest curvature of the L-curve `(log ||A x - Z||^2, log x.T M x)`, for any penalty matrix | as GCV |
| `re-im` | fit one impedance part and score the prediction of the other (combined data only) | 41-point scan, then refinement as GCV; each score is two QP solves |
| `kf` | interleaved 5-fold cross-validation of the nonnegative fit | as `re-im`; a failed fold scores `inf` |
| `blocked-kf-1se` | prediction error on contiguous guarded blocks of frequencies, averaged over ten fold layouts; the largest λ within one standard error of the minimum (see below) | 5 points per decade, widened while the rule touches an end |
| `custom` | `reg_param` is used as given | none |

Every selector uses only the data selected by `data_used`, and the branch
weights of a known `sigma_n=(sigma_re, sigma_im)` pair. λ selection works on
the spectrum sorted by ascending frequency, so the order of the rows in the
file changes the selected λ by roundoff only. MATLAB DRTtools has other
selectors, its own lower-end fallback and a selection that also chooses the
penalty order; [pyDRTtools and DRTtools](../user-guide.md#pydrttools-and-drttools)
lists how they correspond.

GCV, mGCV, rGCV and LC decompose the problem once: the unpenalized series R
and L columns are split off by a QR factorization, and one generalized SVD of
the remaining design and penalty matrices gives the hat matrix, its trace and
the L-curve at every λ in O(N) operations, for a positive-definite (RBF) and
a rank-deficient (PWL) penalty alike.

With n the number of fitted rows (2N for combined data, N for one part), K
the hat matrix of the unconstrained ridge fit and RSS its residual sum of
squares, the three GCV scores are

- GCV = (RSS / n) / (1 − tr K / n)²;
- mGCV = (RSS / n) / (1 − ρ tr K / n)², with ρ = 1.3 for n < 50 and ρ = 2
  otherwise; the score is infinite where n − ρ tr K ≤ 0;
- rGCV = (ξ + (1 − ξ) tr(K²) / n) · GCV, with ξ = 0.2 for n < 100 and ξ = 0.3
  otherwise.

mGCV is the default. It charges each effective degree of freedom ρ times, so
it tends to select a larger λ than GCV and smooths more: 5.4e-4 against
2.2e-4 on the bundled example (5.1e-4 and 2.1e-4 on the legacy grid). GCV
is available as `cv_type="GCV"`. A Monte Carlo comparison on synthetic
spectra, in which GCV under-smoothed noisy spectra with several arcs,
motivates this default.

`blocked-kf-1se` takes the largest λ within one standard error of its
minimum, so it smooths more again (1e-3 on the bundled example, 6.3e-4 on
the legacy grid), and it is much slower: about 4 s there where mGCV takes less than half a second. The L-curve of noise-free data can have no corner: on
`tutorial/data/1ZARC_exact.csv` `LC` selects λ ≈ 97, where the default run
keeps the lower end 1e-8, and warns that the largest curvature (0.017) is below
0.1, so the data do not determine this λ; on `tutorial/data/2ZARC0_truth.csv` and
`2ZARC3_truth.csv` it ends on the upper end of the interval, 1e2, with its
boundary warning (on the legacy grid it selects 1.2e-6 and 5.2e-7). Fold k of `kf` holds out
every fifth frequency from the k-th in ascending order, so every fold spans
the spectrum, and a fold that trains on N_train of the N frequencies is solved
at λ · N_train / N, as in `blocked-kf-1se`. Its score is scanned on 41 points
only, so `kf` is there for comparison, not as the default. Its interleaved
folds assume errors independent from one frequency to the next, so on a
measured spectrum with correlated errors it can under-regularize inside its
interval, where no fallback rule sees it: on
`tutorial/data/measured/LIB_data.txt` it selects 3.25e-8 on the default grid
(3.21e-8 on the legacy grid), with a largest γ of 0.111 Ω against 0.019 Ω
under `blocked-kf-1se`. Blocked validation exists for such spectra: use
`cv_type="blocked-kf-1se"` there.

## Interval and boundary

`lambda_interval` (default `(1e-8, 1e2)`) bounds the search. A λ on either end
of the interval means the criterion has no interior minimum there. For `GCV`,
`mGCV`, `rGCV` and `kf` the end is decided by the scan: when the smallest
score lies on the first (last) grid point, the selection is on the lower
(upper) end when the refinement settles inside the first (last) grid cell;
a lower score refined in another valley is an interior selection. `LC` and
`re-im` are on an end when the selected λ equals it (`LC` also searches the
whole interval at once), and `blocked-kf-1se` when it equals an end of its
widened grid. The run
emits a `RuntimeWarning`, lists it in `result.warnings` and sets
`result.lambda_selection.at_boundary`; `lambda_selection.describe()` names
the end and the interval (`on the lower end of the search interval [1e-08, 100]`),
and the **λ used** field of the GUI adds `boundary`, as in
`1e-08 (mGCV, boundary)`. With `adaptive_lambda_interval=True`
the touched end is widened by `lambda_expansion_factor` (default 100) and the
search is repeated, at most `lambda_max_expansions` (default 3) times.
`blocked-kf-1se` widens its own grid with the same two settings, with or
without `adaptive_lambda_interval` ([below](#blocked-cross-validation-blocked-kf-1se)).
The warning gives the number of expansions made.

## Lower-end fallback

When `GCV`, `mGCV`, `rGCV` or `kf` select the lower end of the interval
(after any expansion), the criterion keeps improving as the fit approaches
the noise. This happens on noise-free spectra, and on measured spectra with
an end the model does not describe, such as an inductive high-frequency end
or a diffusion tail. `fallback_on_boundary` of `RidgeOptions`,
`BayesianOptions` and `PeakOptions` decides what such a selection becomes:

| `fallback_on_boundary` | A lower-end `GCV`, `mGCV`, `rGCV` or `kf` selection |
| --- | --- |
| `"auto"` (default) | is replaced by the `blocked-kf-1se` selection with the same interval settings when that λ is not smaller (larger, or the lower end itself) and neither on the upper end of its widened grid nor above `lambda_interval`, and kept otherwise, as on a noise-free spectrum that the basis represents; on the default grid, and on every other `tau_extension` of `tau = 1/(2 pi f)`, an interior `GCV`, `mGCV` or `rGCV` selection is tested this way too when the same selector selects the lower end on the legacy grid ([below](#the-legacy-grid-test-of-the-default-grid)) |
| `True` | is always replaced by the `blocked-kf-1se` selection, which widens its grid beyond the interval where its rule touches an end |
| `False` | is kept, with the boundary warning above |

The replacement issues a `RuntimeWarning` and records `requested_method`,
`effective_method` (`blocked-kf-1se`) and a one-line `fallback_reason` in
`result.lambda_selection` (and in the `.metadata.json` of exports, the batch
summary, the GUI and the CLI); `requested_lambda` keeps the λ that the
requested method selected (in the `.metadata.json`, and in `describe()`, which
says in words that the fallback ran, as in `lambda = 0.001 (blocked-kf-1se, by
fallback from the requested mGCV, which selected 2.19727e-06)` for
`LIB_data.txt`; a run that did not fall back names one method, as in
`lambda = 0.000544267 (mGCV)`).
`result.options` keep the requested `cv_type` and `fallback_on_boundary`.
`result.lambda_selection.fallback` says what became of the fallback that
`fallback_reason` explains: `"used"`, `"refused"` (by `"auto"`, below) or
`"not applicable"` (too few frequencies for blocked validation, or no finite
held-out loss); it is empty when none was triggered, and when `"auto"`
kept the selection because `blocked-kf-1se` found a smaller λ.
`result.lambda_selection.fallback_trigger` says what asked `blocked-kf-1se`:
`"lower_end"` (the selection lies on the lower end), `"legacy_lower_end"`
(the [legacy-grid test](#the-legacy-grid-test-of-the-default-grid)
of the default grid and its extensions), or empty when it was not asked. `summary()`, and so the
`.metadata.json` of exports, holds both.

### Which selector ran

With the default `cv_type="mGCV"` and `fallback_on_boundary="auto"`, the λ
of a run is often the λ of `blocked-kf-1se`, not of mGCV: mGCV is replaced
by blocked K-fold validation with the one-standard-error rule whenever it
stops at the lower end of its search, on the run's grid or, on the default
grid, on the legacy grid. In the Boundary20 study of the 2.5.1 test report
(20 sums of RC elements, four grids, mGCV requested;
`scripts/boundary20.py`), this happened in 61 of 80 runs, 17 of the 20 on
the default grid, and 10 of the 11 fast targets recovered on the default
grid were recovered at the `blocked-kf-1se` λ; the study gives the same
counts with this release. The bundled measured battery spectra fall back
too (below). So a run "with mGCV" has often not been regularized by mGCV.

The result always names both selectors: `requested_method` and
`effective_method` of `result.lambda_selection`, the `.metadata.json` of
exports, the `lambda_selection_requested_method` and
`lambda_selection_effective_method` rows of the exported tables and the
columns of `batch_summary.csv`. The summaries say it in words:
`describe()` (above), the first line of the GUI summary and **Details**, and
`result.ridge.lambda_summary()`, which the batch command line prints for
every file and which adds the [peak sensitivity](#what-a-quiet-run-does-not-show):

```python
from pyDRTtools import example_eis_path, run_simple

result = run_simple(example_eis_path())
print(result.lambda_summary())
# lambda = 0.000544267 (mGCV). Peak sensitivity: 5, 4 and 3 DRT peaks at lambda/10 = 5.44e-05, ...
kept = run_simple("tutorial/data/measured/LIB_data.txt", fallback_on_boundary=False)
print(kept.lambda_selection.describe())  # mGCV's own lambda, 2.2e-06: the fallback is off
```

`fallback_on_boundary=False` turns the fallback off and keeps the selection
of the requested method, with its boundary warning when it lies on an end of
the interval. It is an option of the API (`RidgeOptions`, `BayesianOptions`,
`PeakOptions`); the GUI and the command line always use `"auto"`. No setting
changes how mGCV itself scores λ.

`"auto"` does not use a `blocked-kf-1se` λ on the upper end of its widened
grid or above the upper bound of `lambda_interval`. There the held-out loss
of blocked validation is flat: the model cannot describe the data, for
example because the collocation grid stops short of a process or the
spectrum has an inductive or diffusion end, so the one-SE rule runs upward
through every widening of its grid and returns a λ that erases the DRT. The
lower-end selection is kept with its boundary warning, and a second
`RuntimeWarning`, also stored in `fallback_reason`, names the unused λ and
its grid and asks to check the grid diagnostics, extend the grid
(`tau_extension`) or fix λ. On the Boundary20 spectrum C07 (a 10 Ω RC at
1.6 µs, faster than the first node 10 µs of the `1/f` grid; study options),
mGCV selects 1e-8 and `blocked-kf-1se` 1e8 on its grid [1e-14, 1e8]:
`"auto"` keeps 1e-8, with a DRT area of 3.3 Ω and a relative impedance error
of 10.9 %; `True` takes 1e8, with an area of 1.9e-5 Ω and an error of
15.0 %. A `blocked-kf-1se` λ inside the
interval is used whatever its size: no rule on the size of λ tells a model
mismatch at the fast end of the grid (6.3 on C06, a 2.5 µs target) from the
measured spectra below, and the grid diagnostics flag such fits instead.

A collocation grid that stops short of a fast process also sends `GCV`,
`mGCV`, `rGCV` and `kf` to the lower end of the interval. So when the
selection fell back or `"auto"` refused its fallback (`fallback` is
`"used"` or `"refused"`; a fallback that was not applicable leaves no other
λ to select) and the fast end of the final fit is flagged by a
[grid diagnostic](tau-convention.md#grid-diagnostics) (an edge peak, the
fast end level, or a grid comparison graded `"warning"`) on a grid that stops
short of `1/(2 pi f_max)`, such as the legacy grid, the run adds a
`CollocationGridWarning` saying so: λ should be selected again after the
grid is extended. A grid that reaches `1/(2 pi f_max)`, the default grid
included, has nothing left to extend on the fast side, and the sentence is
not added: C06 under mGCV on the default grid falls back to
`blocked-kf-1se`, which selects the lower end 1e-8 itself, and is flagged by
its edge peak, without it. (Such a tie counts as the `blocked-kf-1se`
selection. Before 2.5.5 the two values were compared as floats, and the
scanned lower end is `exp(log(1e-8))`, a few units in the last place below
or above 1e-8: the run fell back on Windows and on Linux with NumPy 2.5.5,
and kept mGCV on Linux with NumPy 1.26.0.) λ itself is
not changed. Only the final fit decides: on the
bundled battery spectra on the legacy grid the lower-end mGCV solution is
edge-flagged as well, and there the fallback is right. Their final fits, and
that of `data_1.csv`, still peak at the fast end of the legacy grid, so they
carry the sentence too; on the default grid, which reaches `1/(2 pi f_max)`,
they fall back through the legacy-grid test below and do not. On C06 (a 10 Ω RC at 2.5 µs, legacy grid) mGCV falls
back to `blocked-kf-1se` (6.3), whose DRT has not decayed at the first node,
and the sentence is added; on C01 (100 µs) mGCV falls back as well, nothing
flags the fast end, and nothing is added.

With the default `"auto"`, measured spectra with such an end get the
interior λ of blocked validation, the λ of `True`: with the default mGCV on
the legacy grid, λ = 1.6e-4 on `tutorial/data/measured/data_1.csv`, 2.5e-4
on `LIB_data.txt` and 1.6e-5 on `LIB_data_2.txt`, instead of 1e-8, whose DRT
oscillates. On the default grid mGCV itself selects inside its interval
there (1.8e-7, 2.2e-6 and 3.3e-7), and the legacy-grid test below asks
`blocked-kf-1se`, which gives 4.0e-4, 1e-3 and 1e-5. This
holds for Simple, peak and Bayesian runs alike; a Bayesian run selects λ in
its one Simple run and samples there, where at 1e-8 the chains could not move
([Lower-end fallback in Bayesian runs](bayesian.md#lower-end-fallback-in-bayesian-runs)).
On a noise-free spectrum that the basis represents, the one-SE rule of
`blocked-kf-1se` follows its widened grid below the interval (2.5e-14 on
`tutorial/data/1ZARC_exact.csv` with the default Gaussian basis on the
default grid, 6.3e-12 on the legacy grid): no larger λ is found, so `"auto"`
keeps the lower end 1e-8 with its boundary warning, while `True` takes that
λ. A noise-free spectrum that is no sum of the basis
functions is not fitted to roundoff, and blocked validation of that mismatch
selects a larger λ, which `"auto"` takes: 2.5e-8 on
`tutorial/data/2ZARC0_truth.csv` (2.5e-5 on the legacy grid), and on a
spectrum of two Debye elements.

Interior selections (except through the legacy-grid test of the default
grid and its extensions below), `LC`, `re-im`, `blocked-kf-1se` itself and a λ fixed with
`custom` never fall back. A spectrum with fewer than 40 frequencies is
too short for blocked validation: it keeps the boundary selection; with
`True` the warning and `fallback_reason` say why.

The fallback costs far more than the scan it replaces: `blocked-kf-1se`
solves one nonnegative QP per fold, layout and grid point, so on
`tutorial/data/measured/LIB_data.txt` an mGCV run that falls back takes about
9 s on the default grid (8.5 s on the legacy grid) where mGCV alone, with
`fallback_on_boundary=False`, takes 0.2 s.
`"auto"` pays this cost also when it then keeps the lower end, as on
`1ZARC_exact.csv`; an interior selection costs nothing extra, except on the
default grid and its extensions (below). Pass `fallback_on_boundary=False` for the fast scan
alone.

A λ this small still gives a stable DRT. On
`tutorial/data/1ZARC_exact.csv` (λ = 2.5e-14 with `fallback_on_boundary=True`
on the default grid, peak 24.5 Ω) a change of every impedance value in its
last digit moves γ by less than 2e-8 Ω and R_inf by less than 1e-14 Ω, and
leaves the selected λ unchanged (6.3e-12, 2e-9 Ω and 2e-15 Ω on the legacy
grid). With noise, where the selection is interior, the same change moves γ
by less than 1e-9 Ω on the default grid of `1ZARC.csv` (6e-8 Ω on the legacy
grid).

### The legacy-grid test of the default grid

On the default grid (`tau_mode="1/(2pi f)"` with `tau_extension=(0, 0.8)`,
no `tau_grid`), and on every other `tau_extension` of
`tau_mode="1/(2pi f)"` (below), `fallback_on_boundary="auto"` also tests a `GCV`, `mGCV` or
`rGCV` selection that is not on the lower end
(`lambda_selection.LEGACY_LOWER_END_METHODS`; not `kf`, below): the same selector,
with the same interval settings and no fallback, selects again on the legacy
grid `tau = 1/f` of the same spectrum and options. When that selection lies
on the lower end, `blocked-kf-1se` is asked exactly as after a lower-end
selection, on the grid of the run: its λ is used when it is not smaller
than the selection and neither on the upper end of its widened grid nor
above `lambda_interval`; otherwise the selection is kept, as above. The
selection and the fit stay on the grid of the run; the legacy grid only
decides whether to ask. Default runs fall back where a run on the legacy
grid falls back, to the `blocked-kf-1se` λ of the default grid.

It exists because the default grid hides the case the fallback is made
for. On the legacy grid mGCV runs to the lower end of the bundled battery
spectra, whose inductive end and diffusion tail the model does not
describe, and falls back. On the default grid its score has a shallow
interior minimum there instead, and the DRT oscillates as at 1e-8. No
statistic of the default-grid selection itself tells these spectra from
spectra that must keep their λ (mGCV on the default grid; residual
correlation is the lag-one autocorrelation of the whitened residuals along
frequency):

| Spectra | λ | Decades above 1e-8 | Residual correlation | `blocked-kf-1se` λ / λ | Lower end on `1/f` |
| --- | --- | --- | --- | --- | --- |
| `data_1.csv`, `LIB_data.txt`, `LIB_data_2.txt` | 1.8e-7 to 2.2e-6 | 1.3 to 2.3 | +0.19 to +0.40 | 31 to 2170 | yes |
| `1ZARC.csv`, `zarc_data.txt`, `negami_data.txt`, `2ZARC0.csv` to `2ZARC5.csv` | 2.1e-4 to 2.8e-2 | 4.3 to 6.5 | −0.21 to +0.006 | 0.9 to 21 | no |
| Sums of RC elements with white noise of SD 0.001 to 0.05 Ω (Boundary20 C01, C03, C18), every selector | | 0.04 to 4.6 | −0.09 to +0.95 | up to 38 | for GCV, mGCV and rGCV at SD 0.001 Ω only; for `kf` also at more noise, so `kf` is not tested |

A threshold on the distance, the correlation or the ratio that catches the
batteries also catches low-noise controls. Whether the selector touches the lower end
on `1/f` is the one test that separates them. The rule uses the legacy
grid as its detector, and only for the selectors it separates cleanly. On
the controls above (288 runs on the default grid) GCV, mGCV and rGCV fire on
7 of their 185 interior selections, all at SD 0.001 Ω, where a run on the
legacy grid falls back too (C01 and C03 then take 6.3e-7, C18 keeps its λ),
and on none at SD 0.005, 0.02 or 0.05 Ω. `kf`, whose 41-point scan reaches
the lower end of `1/f` often, would fire on 9 of its 21, six of them at SD
0.02 and 0.05 Ω (the circuit of C01 at SD 0.05 Ω: 1.04e-6 would become
3.98e-6), so `kf` makes no legacy-grid test and keeps the rule of the lower
end alone. On
the Boundary20 study under mGCV (study options) the test changes C13 only, from
5.6e-7 to the `blocked-kf-1se` λ 6.3e-7, whose target is still recovered:
11 of the 13 gap targets, as without the test.

On the battery spectra every selector of the GCV family fires and takes the
`blocked-kf-1se` λ of the default grid, 4.0e-4 on `data_1.csv`, 1e-3 on
`LIB_data.txt` and 1e-5 on `LIB_data_2.txt` (largest γ 0.044, 0.019 and
0.057 Ω; 0.050, 0.023 and 0.055 Ω on the legacy grid). `kf`, which the
test does not cover, selects the lower end of the default grid on
`data_1.csv` and `LIB_data_2.txt`, which falls back by the rule of the lower
end, and 3.25e-8 inside the interval on `LIB_data.txt`, which is kept, as
the legacy grid keeps its 3.21e-8 ([above](#lambda-selection)). On the
other bundled spectra, `1ZARC.csv`, `zarc_data.txt`, `negami_data.txt` and
`2ZARC0.csv` to `2ZARC5.csv`, no selector fires and λ is unchanged.

The test costs one more assembly and scan on `1/f` for every interior
GCV, mGCV or rGCV selection: 0.009 s with mGCV on `1ZARC.csv` (a run of
0.045 s), 0.06 s on `data_1.csv`. When it
fires, the blocked validation costs about 9 to 11 s on the battery spectra: the
default run of `data_1.csv` takes 10.6 s, where mGCV alone takes 0.2 s. A spectrum with fewer than 40 frequencies, too short for blocked
validation, is not tested. `fallback_on_boundary=False` switches the test
off, together with the lower-end fallback, and keeps the selection of the
default grid (1.8e-7 for mGCV on `data_1.csv`); `True` does not make the
test either, and always falls back from the lower end only. Grids of
`tau = 1/f`, the legacy grid included, and a custom `tau_grid` keep the
rule of the lower end alone.

Every extension of the grid `tau = 1/(2 pi f)` makes the test, not the
default extension alone. Whether a selector touches the lower end on `1/f`
depends on the spectrum and the selector only, so an extension that the grid
diagnostics suggest does not switch the test off. Without the test, mGCV on
`LIB_data.txt` would keep 1.7e-5 with `tau_extension=(0, 1.8)` (the
extension suggested on `LIB_data_2.txt`), 59 times below the 1e-3 of the
default grid, with 9 DRT peaks instead of 6, and 2.4e-6 with `(1, 0.8)`;
`data_1.csv` would keep 2.4e-6 with `(0, 1.8)` instead of 4.0e-4. These runs
fall back to the `blocked-kf-1se` λ of their own grid: 2.5e-3 and 1e-3 on
`LIB_data.txt`, 1.6e-3 on `data_1.csv` and 4.0e-5 on `LIB_data_2.txt` with
`(0, 1.8)`. On the white-noise controls above (144 runs per grid, GCV,
mGCV and rGCV) the test fires at SD 0.001 Ω only on `(0, 0)`, `(0, 0.8)` and
`(0, 1.8)` alike; on the Boundary20 study under mGCV it changes C13 only on
`(0, 0)` and `(0, 1.8)` as well (3.7e-7 and 5.8e-7 to 6.3e-7, still
recovered), and 11 of the 13 gap targets are recovered on each grid.

The fallback warns with both facts, as in `mGCV selected lambda=1.84e-07 on
the collocation grid of the run and lambda=1e-08, the lower end of the search
interval [1e-08, 100], on the grid tau = 1/f; blocked-kf-1se was used
instead.`, and records `fallback_trigger="legacy_lower_end"` and the
`requested_lambda` of the default grid. A `blocked-kf-1se` λ that `"auto"`
does not use is reported as after a lower-end selection: one that is not
larger is kept silently, one on the upper end of its widened grid or above
the interval with the warning above. When the system on `1/f` cannot be
assembled or scored, the selection is kept and a run note says why; the run
never fails for this test.

## What a quiet run does not show

A run without warnings or notes does not show that the spectrum holds no
other process. Two Boundary20 cases (study options: Gaussian basis, FWHM
coefficient 0.5, first-order penalty, combined data, no inductance; default
grid; 101 frequencies from 100 kHz to 1 Hz, R_inf = 2 Ω) show the two ways a
weak process beside a large one goes wrong:

- **C11, missed without a message.** A noise-free 0.01 Ω RC at 2.5 µs beside a
  10 Ω RC at 10 ms. At the fixed λ = 1e-3 of the GUI the DRT has no maximum
  in the region of the weak process, and the run ends with no warning and
  no note: its one peak, at 10 ms, is the same at λ/10, λ and 10λ. Under
  mGCV the run falls back to `blocked-kf-1se` (λ = 6.3e-7), whose maximum
  lies 0.2 decades from 2.5 µs, and its only warning is that of the
  fallback.
- **C14, several candidates.** The same circuit with 0.1 Ω and noise of SD
  0.02 Ω. mGCV keeps its own λ (7.7e-6), and the DRT has two maxima in the
  region of the weak process, at 1.59 µs and 3.2 µs. The second moves by
  0.30 decades at λ/10 and 10λ, so the run reports it as unstable.

Comparing the DRT at λ/10, λ and 10λ is the check for such peaks, and every
ridge run already makes it (`result.lambda_sensitivity`,
[Peak stability](tau-convention.md#peak-stability)). Its result is a run note
and the peak sensitivity line of `lambda_summary()` and of the GUI
**Details**, as for C14: "Peak sensitivity: 2, 3 and 2 DRT peaks at
lambda/10 = 7.69e-07, lambda = 7.69e-06 and 10 lambda = 7.69e-05; 1 of the 3
at lambda moves by more than 0.1 decades or vanishes (at lambda/10,
10 lambda): 3.2e-06 s (1.59e-06 s, 1.64e-06 s)." It cannot see what no fit
shows: C11's 0.01 Ω never reaches the 0.5 % prominence that counts as a peak,
at any of the three λ. Treat a quiet run as "nothing found at this λ and in
this band", not as proof that no further process exists, and measure to
higher frequencies where a fast process matters.

Smoothing more is no remedy. On the noisy two-ZARC example of the 2.5.1 test
report, mGCV had the smallest DRT error (16.1 %, against 23.0 % for
`blocked-kf-1se` and 20.8 % for a fixed λ = 1e-3), while recording its three
small unstable peaks in its notes. A larger λ across the board would remove
those peaks and bias the large ones.

## Blocked cross-validation (`blocked-kf-1se`)

The N frequencies, sorted by log-frequency, are cut into F = ⌈N / b⌉
contiguous validation blocks of about b = min(8, max(4, ⌊N/10⌋)) frequencies.
Each fold fits the nonnegative ridge problem without its block and without a
guard of g = ⌊3b/8⌋ neighbours on each side (3 for 8-frequency blocks), then
predicts the block. Short blocks keep the held-out part an interpolation gap
rather than an extrapolated end of the spectrum; every training set keeps at
least N − 1.5 b − 2 g frequencies. The misfit term of the objective is a sum
over the fitted frequencies while the penalty is not, so a fold that trains
on N_train of the N frequencies is solved at λ · N_train / N; this keeps the
balance between misfit and penalty that the full fit has at λ. At least 40
frequencies are required; a shorter spectrum raises `EISInputError`.

There are K = 10 fold layouts. In each, every inner cut is shifted by up to a
quarter of the mean block (at least one frequency); the shifts are drawn from
`np.random.SeedSequence(34054)`, so the selection is reproducible. For layout
k, with ℓ_i = w_re (Z'_i − Ẑ'_i)² + w_im (Z''_i − Ẑ''_i)² the weighted squared
error of the held-out prediction Ẑ_i at frequency i (each weight is zero for a
part excluded by `data_used`),

- CV_k(λ) = Σ_i ℓ_i / (N (w_re + w_im)), over all N frequencies;
- SE_k(λ) = sd(L_k1, …, L_kF) / √F, with L_kf the weighted mean loss of fold f.

The criterion is CV(λ) = mean_k CV_k(λ) and its standard error is
SE(λ) = mean_k SE_k(λ). The layouts reuse the same data, so they are not
independent and SE is not divided by √K. With λ_min the grid minimum of CV,
the selection is the largest grid λ with CV(λ) ≤ CV(λ_min) + SE(λ_min).

The fold QPs are solved in descending λ, each warm-started from the solution
of the same fold at the nearest λ already solved: the Lawson-Hanson
active-set iteration continues from that feasible point instead of from 0,
and ends, like a cold solve, with the Householder least-squares solution on
its passive set and the same optimality check. The losses are those of cold
solves to roundoff (bit for bit where the BLAS gives the same bits for the
same input; the test suite checks this on `LIB_data.txt`, down to
λ = 1e-8, and on a PWL `Im Data` fit), and the selection is unchanged
(λ = 10^-3.6 ≈ 2.5e-4 on `LIB_data.txt` on the legacy grid, from 81 grid points). On the
bundled example only the first of more than 1000 fold QPs is solved from
scratch. A warm start that fails the optimality
check, or takes as many steps as a cold solve, is solved cold. A cold solve
whose SciPy `nnls` result fails the check continues the active-set
iteration from that result's passive set, and falls back to SciPy's
bounded-variable solver only when that does not reach the minimum either.
SciPy's `nnls` runs with at most 10 iterations per coefficient; one that runs
out of them (noise-free spectra at λ near 1e-14 need more) is run again with
100 per coefficient, and one that runs out of those too is replaced by the
bounded-variable solver from scratch. Every result passes the same check; a
solve fails with `SolverError`, naming the steps it tried, only when none
does.

The grid has 5 points per decade over `lambda_interval`. When the minimum or
the admissible set touches an end, the grid is extended by
`lambda_expansion_factor` at the same spacing on that side, at most
`lambda_max_expansions` times; `lambda_max_expansions=0` turns this off. A λ
selected outside `lambda_interval` this way (typically on noise-free spectra)
comes with a `RuntimeWarning`. The test suite checks that three different layout seeds
select λ within a factor 10 of each other on a noisy 40-frequency spectrum.

```python
from pyDRTtools import example_eis_path, run_simple

result = run_simple(example_eis_path(), cv_type="mGCV", adaptive_lambda_interval=True)
selection = result.lambda_selection
print(selection.requested_method, selection.effective_method, selection.lambda_, selection.at_boundary)
print(selection.grid.shape, selection.scores.shape)
```

`lambda_selection` records the selected `lambda_`, the `requested_method` and
`effective_method`, the `requested_lambda` that the requested method selected
(`lambda_` unless a fallback replaced it), the `fallback_reason`, `fallback`
and `fallback_trigger`, a `note` when the legacy-grid test could not be made, the scanned `grid` and its
`scores` (empty for `custom`), `at_boundary` and `n_local_minima`.
Several local minima mean that the criterion is ambiguous; compare the DRTs
at the competing values.

## Envelope suggestion (GUI)

**Suggest λ from envelope (exploratory)** scans 25 values of λ and proposes
the smallest one whose pointwise credible envelope of the unconstrained
Gaussian posterior has at most 0.3 times the area of the DRT. The envelope is
taken at the credible level of the window (99 % at start-up); in the API
`suggest_lambda_by_envelope` uses `credible_level=0.99` by default, as
`BayesianOptions`, and `threshold=0.3`. A `credible_level` outside (0, 1), a
`threshold` that is not a finite number above 0, or a `lambda_grid` that is
not a one-dimensional sequence of at least two finite, positive numbers raises
`OptionError`. It is a heuristic, not a sampled credible band, and it is
applied only when you accept it.

The review dialog says when every scanned λ passed: the proposal is then the
smallest λ of the scan (1e-8), not a threshold crossing, and you should fix λ
yourself or scan lower (`at_grid_minimum` in the API).

With a known σ_n the scan also compares it with the residual scale σ̂ of a
default run without σ_n ([Noise level](bayesian.md#noise-level)). σ̂ holds the
misfit of the model as well as the noise, so it is a residual scale (noise plus
model misfit), not an estimate of the noise alone.
`sigma_ratio` holds σ̂ / σ_n, one value per supplied component. If σ_n is
right, ν σ̂² / σ_n² follows a χ² distribution with the ν residual degrees of
freedom of that fit, so a ratio outside `sqrt(χ²_ν quantile / ν)` at 1e-6 and 1 − 1e-6
(`sigma_ratio_bounds`, about [0.73, 1.29] for the bundled spectra) has
probability below 2e-6. A `(sigma_re, sigma_im)` pair on combined data gives
one ratio per part, each estimated from half of the rows with ν/2 degrees of
freedom, so its band is wider. For a ratio outside its band
`sigma_mismatch` is set and the dialog gives σ̂ as the residual scale, in the unit of the
**Known σ_n** field (`Ohm`, or `Ohm cm²` for an area-specific spectrum), and says
whether the supplied noise looks too small or too large. A ratio above 1 can
also come from misfit, and on a sharp spectrum a ratio far above 1 indicates
misfit: on an ideal RC (0.3 Ω in series with 1 Ω and τ = 0.1 s, 41
frequencies from 10 kHz to 10 mHz) with 0.001 Ω of noise (0.000978 Ω
realised), σ̂ is 0.00638 Ω, and the noise-free spectrum already gives
0.00652 Ω. The number, and the band built from it, are those of earlier
versions; only their name changed. On
`tutorial/data/2ZARC2.csv` (σ = 0.05 Ω) σ_n = 0.001 gives a ratio of 52.59 and
σ_n = 0.05 gives 1.052. A ratio inside the band only means that σ_n is
consistent with the residuals. The residuals at the proposed λ are no
reference: the scan over-smooths until they match a σ_n that is too large.

## Reference

A. Maradesa, B. Py, T. H. Wan, M. B. Effat, F. Ciucci, Selecting the
regularization parameter in the distribution of relaxation times,
*J. Electrochem. Soc.* 170 (2023) 030502.
