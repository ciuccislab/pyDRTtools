# Peak analysis

`run_peak_analysis` recovers the DRT with a Simple run and fits `N_peaks`
Gaussian components in `ln tau`, one after the other, each seeded on the
positive residual left by the previous ones or, in a separate fit with a
frequency-ordered `selection_policy`, on the next maximum of the DRT:

```text
gamma(tau) ≈ sum_k sigma_f,k^2 * exp(-(ln tau - c_k)^2 / (2 w_k^2))
```

```python
import numpy as np

from pyDRTtools import run_peak_analysis

# in a source checkout
result = run_peak_analysis("tutorial/data/2ZARC3.csv", rbf_type="Gaussian", peak_method="combine", N_peaks=2)
table = result.peak_table()  # the fitted peaks, by increasing tau
print(table["tau_peak_s"], table["peak_height_ohm"], result.relative_l2_error)
print(table["peak_area_ohm"])  # the circuit has 50 Ohm at 1e-4 s and 35 Ohm at 0.1 s
print(result.component_curves.shape)  # (N_peaks, out_tau.size), summing to result.gamma_fit_tot
```

## Fitting objectives

- `peak_method="combine"` (default) fits the components one after the other
  as below, then refines all `N_peaks` components jointly on the whole DRT,
  with every centre free over the whole `ln tau` range. It can follow
  overlapping processes, which the sequential fit cannot, but a close fit
  does not show that it has separated them ([Accuracy](#accuracy)).
- `peak_method="separate"` stops after the sequential fit: component k is
  fitted to the positive part of the residual `gamma - (components 1..k-1)`
  and keeps its centre inside the half-maximum window of its seed.

Both modes return the components in increasing-tau order. How the two
objectives compare with the peak fit of MATLAB DRTtools is under
[pyDRTtools and DRTtools](../user-guide.md#pydrttools-and-drttools).

## Peak table

`result.peak_table()` returns the fitted peaks as a mapping of columns, one
row per peak, numbered by increasing tau. The column names are those of the
peak table of DRTtools, plus the area and the origin of the seed:

| Column | Meaning |
| --- | --- |
| `peak_number` | 1, 2, … by increasing tau |
| `peak_height_ohm` | height `sigma_f,k^2` of the Gaussian, in Ω |
| `mu_ln_tau` | centre `c_k` of the Gaussian in ln(tau / 1 s) |
| `sigma_ln_tau` | standard deviation `w_k` of the Gaussian in ln(tau / 1 s) |
| `tau_peak_s` | `exp(mu_ln_tau)`, in s |
| `characteristic_frequency_peak_hz` | `1 / (2 pi tau_peak_s)`, in Hz |
| `peak_area_ohm` | `peak_height_ohm * sigma_ln_tau * sqrt(2 pi)`, the resistance of the peak, in Ω |
| `seed_origin` | `"drt_maximum"` when the fit of the peak started on a maximum of the ridge DRT, `"residual"` when it started on the residual of the earlier peaks ([Seeds](#seeds)) |

On the example spectrum (`api.load_eis_file(example_eis_path())`,
`cv_type="custom"`, `reg_param=1e-3`, `N_peaks=2`) the two peaks are at
0.1002 s and 1.622 s, with heights 21.55 and 1.545 Ω and `sigma_ln_tau` 0.832
and 0.560; the first started on the tallest maximum of the DRT, the second
on the residual. `seed_origin` says where a fit started, not where the peak
ended: a joint fit moves the centres.

## Number of peaks

Each Gaussian has three parameters, so `N_peaks` is at most
`min(10, floor(N / 3))`, where N is the number of frequencies of the fitted
spectrum, after the inductive points are discarded with `induct_used=2`.
A larger count raises `OptionError` before the ridge run, for example
"N_peaks=12 exceeds the 9 peaks that 29 frequencies support (three
parameters per peak, at most 10)."

## Seeds

The maxima of the DRT that pass the detection thresholds are the candidates,
`result.candidates`: `height_threshold_factor` (minimum height as a multiple
of the mean DRT, default 0.05), `peak_distance`, `peak_prominence` and
`peak_width`. `result.selected_candidates` are the seeds. Which seeds are
used depends on the method and on `selection_policy`:

- `selection_policy="most_prominent"` (default), and `peak_method="combine"`
  with any policy: the first seed is the tallest candidate. Each later seed is
  the tallest positive maximum of the residual. Where the residual has no
  maximum left (a second process that is only a shoulder of the first one, or
  a DRT that rises to the end of the grid), the seed is the largest positive
  residual. This is the better start for a least-squares fit: it puts the next
  component where the most is left unexplained, so a broad region with
  several overlapping processes gets several components. Seeding every
  component on a maximum of the DRT instead spends them on small sharp maxima;
  on `tutorial/data/measured/data_1.csv` (λ = 1e-3) the four-peak combined
  fit then leaves a relative L2 error of 0.157 instead of 0.124.
- `peak_method="separate"` with `selection_policy="high_frequency_first"` or
  `"low_frequency_first"`: one seed per candidate, in increasing or
  decreasing tau, so the components go to the fastest or slowest maxima of
  the DRT. A candidate where the residual is no longer positive (an earlier,
  wider component already covers it) is skipped. Seeding on the residual
  would put the next component on a side lobe of the peak just fitted, since a
  DRT peak is not exactly Gaussian. When the candidates are used up, the
  further components are seeded on the largest positive residual as above,
  and the run warns, for example "7 peaks requested: 6 seeded on DRT maxima,
  1 on the largest positive residual." With fewer peaks than maxima, the
  other end of the DRT has no component: the relative L2 error says how
  much is left unfitted.

The peak table records the origin of each seed (`seed_origin`). A seed is
`"drt_maximum"` when it lies on one of `result.candidates` that no earlier
seed took, whichever rule chose it: the first seed of `"most_prominent"`
when a candidate passed the thresholds, a later residual maximum that falls
on a candidate, and each seed that a frequency-ordered policy takes from the
candidates. Any other seed is `"residual"`, so a table read later still
shows which peaks the DRT itself suggested; under a frequency-ordered policy
the `"residual"` rows are the components that the warning above counts.

When the thresholds reject every maximum (`result.candidates` is empty), every
policy seeds all components on the residual, the first one on the largest
value of the DRT, and the run warns that no maximum of the DRT passed the
thresholds. The seeds are found on the ascending output grid `out_tau`, for a
PWL basis as for the others.

A seed starts a Gaussian of the residual height and of the half-maximum width
of the residual around it. Asking for more peaks than there is positive residual (above 1e-12
of the DRT maximum) raises `SolverError`; a DRT without a positive value
raises `SolverError` as well.

## Optimization and quality

Every fit is a bounded least-squares fit with the analytic Jacobian, so a run
is deterministic and takes a fraction of a second; `rng` and the `de_*`
options of a differential evolution are accepted and unused. The fits work on
the DRT divided by its maximum, and the amplitudes
are scaled back afterwards, so that the peaks do not depend on the impedance
unit. The amplitudes are nonnegative, the centres stay on the `ln tau` grid
and a width is between about one grid spacing (`1 / w` is at most
`max(10, 1 / min(diff(ln tau)))`, capped at 1000) and the grid range. A fit
that fails raises `SolverError`. `optimizer_diagnostics` holds the status and
the number of evaluations of the sequential fit (`sequential_*`) and, in
combine mode, of the joint one (`joint_*`). The relative L2 error of the fit,
`‖gamma_fit_tot − gamma‖ / ‖gamma‖` against the ridge DRT
`result.simple.gamma`, is always reported; above 0.25 the run warns. It
measures how closely the Gaussians follow that curve, not whether they are
the processes of the cell ([Accuracy](#accuracy)). Set `separate_max_relative_l2_error` or
`combine_max_relative_l2_error` to raise `SolverError` instead when a limit is
exceeded.

## Export

`io.export_drt` writes the DRT table and, for a peak result, a companion
file `<stem>_peaks<suffix>` beside it (`fit.csv` → `fit_peaks.csv`,
`fit.txt` → `fit_peaks.txt`), with the delimiter and the encoding of the
table. The companion starts with the [peak table](#peak-table): a line of
column names, one line per peak, then an empty line; the component curves
follow, under `tau_s, Gaussian_1, …`. The metadata sidecar lists the peaks in
`diagnostics["peaks"]`, one mapping per peak with the same keys,
`seed_origin` included, and the `relative_l2_error` of the fit against the
ridge DRT. A peak item given to `export_batch` writes
the same companion as `drt_peaks.csv` in its folder and the same entry in its
`metadata.json`.

The companion has no line of explanation above its table: its first line is
the column header, by which `io.load_eis_file` recognizes the file and refuses
it as a spectrum. What its rows mean is stated here instead. The components
describe the regularized DRT, not the processes of the cell; their number is
the user's choice; and `relative_l2_error` is measured against that curve,
not against the true distribution ([Accuracy](#accuracy)).

## Accuracy

A Gaussian has lighter tails than the DRT of a ZARC element, so the area of a
fitted component systematically underestimates the resistance of its arc:
the example above gives areas about 10 % below 50 and 35 Ω. The centres are
accurate when both arcs are resolved as separate maxima; a small arc beside a
much larger one (5 Ω at 0.1 s next to 50 Ω at 1e-4 s in
`tutorial/data/2ZARC0.csv`) is fitted at 0.092 s with an area of 5.2 Ω.
Two processes closer than the width of their DRT peaks (20 Ω at 2 ms and
10 Ω at 5 ms) are fitted without an error, but the split of the total area
between the two components is not reliable.

A good fit of Gaussians to the DRT does not establish that overlapping
processes were separated. The relative L2 error is measured against the
ridge DRT, so it says how well the Gaussians reproduce that curve and nothing
about which process they stand for. Two ZARCs of 30 Ω at 1 ms and 15 Ω at
1 s with φ = 0.4 (noiseless, 1 MHz to 0.1 mHz, λ = 1e-3) have a DRT with a
single maximum. Two combined Gaussians reproduce the ridge DRT to 4.87 %,
closer than for φ = 0.9, 0.8 or 0.6 (6.14, 9.32 and 6.97 %), yet put
6.59 Ω at 0.544 ms and 38.50 Ω at 17.95 ms; for φ = 0.8 and 0.9 the
centres are within 1 % of 1 ms and 1 s. Only one of the two φ = 0.4
components started on a maximum of the DRT:

```python
import numpy as np

from pyDRTtools import EIS_object, run_peak_analysis

freq = np.logspace(6, -4, 101)
Z = sum(R / (1 + (2j * np.pi * freq * tau) ** 0.4) for R, tau in ((30.0, 1e-3), (15.0, 1.0)))
result = run_peak_analysis(EIS_object(freq, Z.real, Z.imag), cv_type="custom", reg_param=1e-3, N_peaks=2)
table = result.peak_table()
print(result.relative_l2_error)  # 0.0487
print(table["tau_peak_s"], table["peak_area_ohm"])  # 0.544 ms and 17.95 ms; 6.59 and 38.50 Ohm
print(table["seed_origin"])  # ['residual' 'drt_maximum']
```

The run also warns that its DRT peaks at the fast limit of the measured band
([Grid diagnostics](tau-convention.md#grid-diagnostics)). Check a split of
overlapping processes against the measured band, against `seed_origin`, and
against other physical evidence such as a second temperature or state of
charge before you assign resistances to processes.
