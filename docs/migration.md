# Migrating from 0.2 and 2.3 to 2.4

2.4 removes the compatibility layer that 2.3 kept for 0.2 scripts: the module
`pyDRTtools.runs`, the result attributes of `EIS_object`, and duplicate or
unused fields and options of the results, the peak functions and the HMC
sampler. An `EIS_object` holds the validated input only; `run_simple`,
`run_bayesian`, `run_bht_consistency` and `run_peak_analysis` take it, or a
file path, and return the result
([the `EIS_object` workflow](user-guide.md#the-eis_object-workflow)).

A script that ran on 2.3 needs the names below. Its results are those of
2.3.9 except for PWL runs ([PWL penalty options](#pwl-penalty-options)),
Bayesian bands and noise estimates ([Bayesian options](#bayesian-options)),
BHT scores ([BHT options](#bht-options)), peak fits
([Peak fits](#peak-fits)) and `kf` selections
([`kf` selection](#kf-selection)). A script written for 0.2 needs these
changes and those of [Migrating from 0.2](#migrating-from-02); its numbers
can differ, for the reasons listed [below](#why-your-numbers-changed).
A script written for 2.4 (2.4.1 to 2.4.3) needs no change of names on
2.4.4; one written for 2.3 or 0.2 needs those listed below first. Its Simple,
Bayesian and peak runs then run on another default grid, with other numbers
and more grid warnings, and its BHT runs keep the grid of 2.4.3
([2.4.4: the default collocation grid](#244-the-default-collocation-grid)).

## 2.4.4: the default collocation grid

The default collocation grid of the Simple, Bayesian and peak runs (in the
API, the GUI and `pyDRTtools batch`) is now `tau_mode="1/(2pi f)"`
with `tau_extension=(0, 0.8)`: nodes at the characteristic times
`1/(2 pi f)`, continued 0.8 decade toward slow times. It covers the window
`[1/(2 pi f_max), 1/(2 pi f_min)]` that the data constrain and reaches as
far toward slow times as the former default, the legacy grid `1/f`, which
stopped 0.8 decade short of `1/(2 pi f_max)` and could not place a peak in
that gap ([The default collocation
grid](methods/tau-convention.md#the-default-collocation-grid)).

The BHT runs (`run_bht_consistency`, `run_batch(method="bht")`, the GUI's
Hilbert Transform) did not change their default: they still collocate on
`1/f`, not extended, and give the scores of 2.4.3. On the nodes `1/(2 pi f)`
BHT tells a consistent spectrum from an inconsistent one much less well
([BHT](methods/bht.md#collocation-grid)). In the GUI a Hilbert Transform run
uses `1/f` while **τ grid** and **τ grid extension** are as at start-up, and
the grid shown once either has been changed.

To get the numbers of 2.4.3 back, pass the legacy grid with the options of
the 2.4.3 run:

```python
from pyDRTtools import example_eis_path, run_simple

result = run_simple(example_eis_path(), tau_mode="1/f", tau_extension=(0, 0))
```

`pyDRTtools.LEGACY_GRID` (also `pyDRTtools.options.LEGACY_GRID`), a read-only
mapping, holds the same two options (`run_simple(path, **LEGACY_GRID)`). On the command line it is
`--tau-mode '1/f' --tau-extension 0 0`; in the GUI, **τ grid** `τ = 1/f
(legacy)` with **τ grid extension** `0; 0` (choosing `τ = 1/f (legacy)` while
the extension holds its start value `0; 0.8` sets it to `0; 0`).
The call above runs the API defaults (mGCV, with an inductance); the GUI
start-up choices, which are those of MATLAB DRTtools, are `cv_type="custom",
reg_param=1e-3, induct_used=0`. On the legacy grid every λ, DRT and `R_inf` is
that of 2.4.3 with the same options, with two exceptions: a
`fallback_on_boundary="auto"` fallback whose `blocked-kf-1se` λ lies on the
upper end of its widened grid or above `lambda_interval` is refused, and the
lower-end selection kept with a warning (Boundary20 C07 and C19 under mGCV:
1e-8 instead of 1e8; [Lower-end
fallback](methods/lambda-selection.md#lower-end-fallback)), and a basis too
broad for its grid, which 2.4.3 refused, completes with a warning (below).
The legacy-grid test of `"auto"` described below applies to the grids
`tau = 1/(2 pi f)` only (the default grid and, since 2.4.6, every other
`tau_extension` of it), never to the legacy grid.

| 2.4.3 | 2.4.4 |
| --- | --- |
| `tau_mode="1/f"`, `tau_extension=(0, 0)` by default | `tau_mode="1/(2pi f)"`, `tau_extension=(0, 0.8)` by default; `SimpleResult.tau` has more nodes than frequencies (117 for 101 frequencies over 5 decades) |
| `tau_mode="1/f"` alone: the legacy grid | `tau_mode="1/f"` alone keeps the default extension, `1/f` continued 0.8 decade toward slow times; add `tau_extension=(0, 0)` |
| `tau_mode="1/(2pi f)"` alone: not extended | continued 0.8 decade toward slow times; add `tau_extension=(0, 0)` for the unextended grid |
| BHT on `1/f` | unchanged: BHT keeps `1/f`, `(0, 0)` as its default |
| `tau_grid` with the defaults | unchanged: a `tau_grid` replaces the default `tau_mode` and `tau_extension` of the run, which are stored as `"1/f"` and `(0, 0)` |
| `tau_grid` with `tau_mode="1/(2pi f)"`: `OptionError` | `tau_mode` beside a `tau_grid` is not used, since the default cannot be told from one passed (still a usage error on the command line) |
| `extension_fraction` `(0, 0)` by default | its fast entry is the share between `1/(2 pi f_max)` and `1/f_max` |
| slow-mass note on the default grid only | on the default and on the legacy grid |

Spectra whose processes lie well inside the measured window keep nearly the
same DRT: on the bundled `1ZARC.csv` at λ = 1e-3 without inductance (the GUI
start-up), `R_inf` is 10.0045 Ω on both grids and the DRT differs by less
than 1e-4 of its peak. A selected λ can move, and with it `R_inf`: with the
API defaults (mGCV, with inductance) mGCV selects 5.44e-4 instead of
5.08e-4 and `R_inf` is 9.970 Ω instead of 10.004 Ω, because basis functions
at the fast end of the window trade against `R_inf`; the grid comparison
then notes that a refit one decade further would move 0.8 % of the
polarization resistance past `1/(2 pi f_max)`, beyond the measured band, and
the run raises no warning. A process faster than `1/f_max` now has its
peak where it belongs instead of at the first node.

λ selection on the default grid: with `fallback_on_boundary="auto"` (the
default) a GCV, mGCV or rGCV selection (not `kf`) inside the interval is made
again on the legacy grid, and when it lies on the lower end there, `blocked-kf-1se`
is asked as after a lower-end selection (a stopgap; [The legacy-grid
test](methods/lambda-selection.md#the-legacy-grid-test-of-the-default-grid-a-stopgap)).
The bundled battery spectra fall back as in 2.4.3, to the `blocked-kf-1se` λ
of the default grid: 4.0e-4, 1e-3 and 1e-5 under mGCV on `data_1.csv`,
`LIB_data.txt` and `LIB_data_2.txt`, where 2.4.3 took 1.6e-4, 2.5e-4 and
1.6e-5. `fallback_on_boundary=False` keeps the selection of the default grid.

More runs warn, on both grids. Every ridge run checks its collocation grid
([Grid diagnostics](methods/tau-convention.md#grid-diagnostics)) and raises a
`CollocationGridWarning` for a DRT that has not decayed at the fastest
collocation time, for a weak process that the grid comparison finds cut off,
and beside a λ fallback on a flagged fast end. On the bundled spectra, with
the API defaults or the GUI start-up choices, the default grid warns on
`2ZARC3.csv`, `2XZARCequal.csv` and `LIB_data_2.txt`, and the legacy grid on
every tutorial two-ZARC spectrum (`2ZARC0.csv` to `2ZARC5.csv`, their
`_truth` copies and `2XZARCequal.csv`) and, beside the fallback, on the three
battery spectra (the full list is in the [changelog](https://github.com/ciuccislab/pyDRTtools/blob/master/CHANGELOG.md)).
`LIB_data_2.txt` warns of an edge peak at its slow end (64.7 s, 0.199 decade
from the slowest node, 102 s, within two basis FWHM, 0.202 decade) because
the default grid falls back to a smaller λ, 1e-5 instead of the 1.6e-5 of
2.4.3, which moves the peak toward that end: on the same grid at 1.6e-5 it
lies at 63.8 s, 0.205 decade away, and the legacy grid at 1e-5 flags it too.
Most runs also carry [run notes](methods/tau-convention.md#run-notes), which
are no warnings. A script that turns warnings into errors fails on these
runs: under `warnings.simplefilter("error")` the run raises the
`CollocationGridWarning`, and `run_batch` records such an item as failed. Filter the category instead,
`warnings.filterwarnings("ignore", category=CollocationGridWarning)` with
`from pyDRTtools.grid_diagnostics import CollocationGridWarning`, or read the
warnings from `result.warnings`.

The slow nodes come at the step of the frequencies, so a closely spaced
spectrum gains many: six frequencies 0.04 decade apart get twenty. With a
Gaussian too broad for such a grid (`shape_control="Shape Factor"`,
`coeff=1.5`) the data and the penalty leave directions of the coefficients
unconstrained to working precision. A Simple or peak run now completes
there, on either grid, with one `RuntimeWarning` ("The ridge system is ill
conditioned: ... directions unconstrained ...") that names the remedy; 2.4.3
raised `EISInputError` on the same model where it was unconstrained, and
the first round of 2.4.4 refused such runs on the default grid that 2.4.3
completed on `1/f`. A Bayesian run, which samples the posterior, and a PWL
basis still raise `EISInputError`
([Shape control](methods/rbf.md#shape-control)).

## Migrating from 2.3

### Run functions

`pyDRTtools.runs` is gone; `import pyDRTtools.runs` raises
`ModuleNotFoundError`.

| 2.3 | 2.4 |
| --- | --- |
| `runs.EIS_object` | `pyDRTtools.EIS_object` (also in `pyDRTtools.api`) |
| `runs.simple_run(entry, ...)` | `result = run_simple(entry, ...)` |
| `runs.Bayesian_run(entry, ...)` | `result = run_bayesian(entry, ...)` |
| `runs.BHT_run(entry, ...)` | `result = run_bht_consistency(entry, ...)` |
| `runs.peak_analysis(entry, ...)` | `result = run_peak_analysis(entry, ...)` |
| `runs.run_on_entry` | no replacement; the `run_*` functions |

The `run_*` functions take the options as keywords (or an options object as
the second argument), not in the positional order of the 2.3 functions. They
leave the `EIS_object` unchanged and raise the
[typed exceptions](user-guide.md#errors): a peak analysis that
finds too few peaks raises `SolverError` where `runs.peak_analysis` raised a
plain `ValueError`, and `reg_param` together with a selector other than
`cv_type="custom"` raises `OptionError`, where the 2.3 functions ignored it.
`BHTNumericalError` is removed: no run raised it, since the JSD score is
always finite. Catch `SolverError`, its base class, instead;
`from pyDRTtools import BHTNumericalError` raises `ImportError`.

The default peak objective changed: `peak_method="combine"` (**Combined fit** in the GUI); pass `peak_method="separate"` for the previous default.

### `EIS_object`

| 2.3 | 2.4 |
| --- | --- |
| `entry.result` | the value returned by the `run_*` function |
| `entry.method` (`"none"`, `"simple"`, `"bayesian"`, `"BHT"`, `"peak"`) | `result.method` (`"simple"`, `"bayesian"`, `"bht_consistency"`, `"peak_analysis"`) |
| `entry.freq_0`, `Z_prime_0`, `Z_double_prime_0`, `Z_exp_0` | `entry.freq`, `Z_prime`, `Z_double_prime`, `Z_exp`; a run no longer changes them |
| `entry.plot_DRT()`, `plotting.plot_DRT(entry)` | `plotting.plot_drt(ax, result)` on a Matplotlib Axes |
| the GUI's `window.data.result` | `window.result` |

The read-only result attributes of an `EIS_object` are fields of the result:

| 2.3 `entry.` | 2.4 `result.` |
| --- | --- |
| `epsilon`, `lambda_value`, `N_RL`, `x`, `gamma`, `mu`, `Sigma_inv`, `A_re`, `A_im`, `M`, `b_re`, `b_im` | the same names; on a Bayesian or peak result in `result.simple` |
| `lower_bound`, `upper_bound`, `mean` | the same names (Bayesian) |
| `out_tau_vec` | `out_tau` |
| `R`, `L` | `resistance`, `inductance` |
| `mu_Z_re`, `mu_Z_im` | `z_real_fit`, `z_imag_fit` |
| `res_re`, `res_im` | `residual_real`, `residual_imag` |
| `Sigma` | `Sigma_gamma` (Bayesian) |
| `Xs` | `Xs_gamma_chains[0]`; all chains are in `Xs_gamma_chains` |
| `out_scores` | `scores` (BHT) |
| `mu_R_inf`, `cov_R_inf`, `mu_L_0`, `cov_L_0` | `resistance`, `resistance_var`, `inductance`, `inductance_var` (BHT) |
| `A_H_re`, `A_H_im`, `M_temp`, `cov_Z_re`, `mu_Z_DRT_re`, `mu_Z_H_re`, `sigma_n_re`, `mu_gamma_re`, `mu_gamma_fine_re`, `mu_Z_H_re_agm`, `band_re_agm`, `res_H_re`, … and their `_im` partners | the same names (BHT) |
| `gamma_fit_tot`, `column_headings` | the same names (peaks) |
| `Gaussian`, `out_gamma_fit`, `df` | `component_curves` (peaks; see below) |
| `N_peaks`, `num_vectors` | `options.N_peaks` |

```python
import matplotlib.pyplot as plt
import pandas as pd

from pyDRTtools import EIS_object, example_eis_path, plotting, run_peak_analysis, run_simple

entry = EIS_object.from_file(example_eis_path())
result = run_simple(entry, rbf_type="Gaussian", cv_type="GCV")  # 2.3: runs.simple_run(entry, "Gaussian", cv_type="GCV")
print(result.method, result.lambda_value, result.resistance, result.gamma.shape)

fig, ax = plt.subplots()  # 2.3: entry.plot_DRT()
plotting.plot_drt(ax, result)

peaks = run_peak_analysis(entry, N_peaks=2, peak_method="separate")  # 2.3: runs.peak_analysis(entry, N_peaks=2)
table = pd.DataFrame(peaks.component_curves.T, columns=peaks.column_headings)  # 2.3: entry.df
table.insert(0, "tau_s", peaks.simple.out_tau)
print(table.shape, peaks.component_centers_log_tau)
```

### Result fields

| 2.3 | 2.4 |
| --- | --- |
| `PeakAnalysisResult.Gaussian`, `out_gamma_fit`, `df` | `component_curves`, an `(N_peaks, out_tau.size)` array in both peak methods, one row per component on `result.simple.out_tau`, named by `column_headings`; the combined fit stays `gamma_fit_tot` |
| `PeakAnalysisResult.parameter_vector` (triplets `(sigma_f, center, inverse_width)`) | `component_centers_log_tau` (`center`), `component_amplitudes` (`sigma_f**2`) and `component_widths_log_tau` (`1 / inverse_width`) |
| `BHTConsistencyResult.out_dict_real`, `out_dict_imag` | the named fields (`z_real_fit`, `mu_gamma_re`, `cov_Z_re`, `sigma_n_re`, …); the fitted hyperparameters `(sigma_n, sigma_beta, sigma_lambda)` are `theta_re` and `theta_im` (NaN on a failed run). The full covariance matrices of the branch fits are not kept; their diagonals are (`cov_Z_re`, `cov_Z_DRT_re`, `cov_Z_H_re`, `resistance_var`, …) |

### Bayesian options

| 2.3 | 2.4 |
| --- | --- |
| `sampler="hmc"` (the default) | omit `sampler`; exact HMC is the only sampler. Its draws differ from 2.3 (conditioning on the fitted R_inf and L, noise estimate, warmup: see [Bayesian credible bands](methods/bayesian.md)). Passing `sampler` raises an `OptionError` |
| `sampler="gibbs"`, `options.SAMPLERS`, `pyDRTtools.gibbs`, `pyDRTtools batch --sampler` | no replacement; coordinate Gibbs did not mix on the correlated DRT posterior |
| `chunk_size` | omit it; the band quantiles are evaluated in fixed chunks of 64 output-tau rows, the 2.3 default, with the same results. Passing `chunk_size` raises an `OptionError` |

### PWL penalty options

| 2.3 | 2.4 |
| --- | --- |
| `pwl_penalty_mode="legacy_discrete"` (the default) | omit `pwl_penalty_mode`. The PWL matrices are not those of 2.3: `A` integrates the hat functions and the penalties are integrals over `ln tau` ([Bases](methods/rbf.md#bases), [Penalties](methods/rbf.md#penalties)), so PWL results change. Passing `pwl_penalty_mode` to any options class or run function raises an `OptionError` |
| `pwl_penalty_mode="continuous"` or `"natural_cubic"`, `options.PWL_PENALTY_MODES`, `rbf_kernels.assemble_natural_cubic_roughness_M`, the `pwl_penalty_mode` argument of `rbf_kernels.assemble_M_1`, `assemble_M_2`, `assemble_regularization_M` and `penalty_problem`, `pyDRTtools batch --pwl-penalty-mode` | no replacement |

### Penalty choice

| 2.3 | 2.4 |
| --- | --- |
| `der_used="0th order"` or `"zeroth order"`, a spelling of the coefficient identity `M = I` | `der_used="coefficient identity"` keeps `M = I`. `"0th order"` is now the L2 penalty `integral gamma(u)^2 du` over `u = ln tau`, the Gram matrix of the basis, as in MATLAB DRTtools ([Penalties](methods/rbf.md#penalties)), so its results differ. A Bayesian run takes `"0th order"` and still rejects the identity |

### Lower-end λ fallback

| 2.3 | 2.4 |
| --- | --- |
| A lower-end `GCV`, `mGCV`, `rGCV` or `kf` selection always fell back to `blocked-kf-1se` | `fallback_on_boundary="auto"` (the default of `RidgeOptions`, `BayesianOptions` and `PeakOptions`) falls back only when `blocked-kf-1se` selects a strictly larger λ, as on `data_1.csv` (1.6e-4) and `LIB_data.txt` (2.5e-4) on the legacy grid, as in 2.3 (on the default grid of 2.4.4 mGCV selects inside its interval there, and a stopgap asks `blocked-kf-1se` because mGCV selects the lower end on the legacy grid: 4.0e-4 and 1e-3); a noise-free spectrum that the basis represents keeps the lower end (1e-8 on `1ZARC_exact.csv`, where 2.3 took about 6e-12). `fallback_on_boundary=True` falls back always, as 2.3 did; `False` never does ([Lower-end fallback](methods/lambda-selection.md#lower-end-fallback)) |

### `kf` selection

| 2.3 | 2.4 |
| --- | --- |
| `cv_type="kf"` held out a seeded random split | `kf` holds out interleaved frequencies (every fifth, in ascending order) and solves each training fit at λ · N_train / N, so its λ changes: 8.7e-5 instead of 2.4e-4 on the bundled example ([Lambda selection](methods/lambda-selection.md)) |

### Peak fits

| 2.3 | 2.4 |
| --- | --- |
| `peak_method="separate"` (the default) | `peak_method="combine"` is the default ([Run functions](#run-functions)); pass `peak_method="separate"` for the previous one. Both are bounded least-squares fits, the separate one fitting each component to the positive residual of the previous ones with its centre inside the half-maximum window of its seed, so the fitted peaks change ([Peak analysis](methods/peaks.md#fitting-objectives)) |

### GUI defaults

| 2.3 | 2.4 |
| --- | --- |
| Parameter Selection Method `mGCV` | `custom` with λ = 1e-3; choose `mGCV` for the former default, which the API keeps |
| **τ windows** `Off` | `1/(2πf)`; choose **Off** for the former plots |
| **Inductance** `Fitting with Inductance` | **Fitting w/o Inductance**, as MATLAB DRTtools; the API keeps `induct_used=1` |
| **Credible Level** 95% | 99%, the level of `BayesianOptions` and MATLAB DRTtools |
| **Fitting objective** `Separate peaks` | **Combined fit**, the default of `PeakOptions` |

### Forward-integration window

| 2.3 | 2.4 |
| --- | --- |
| `rbf_forward_window=None` (the default) | omit `rbf_forward_window`; the forward integral runs over the whole line and gives the same matrices. Passing `rbf_forward_window` to any options class or run function raises an `OptionError` |
| `rbf_forward_window=(lower, upper)`, the `rbf_forward_window` argument of `rbf_kernels.assemble_A`, `assemble_A_re` and `assemble_A_im`, `pyDRTtools batch --rbf-forward-window` | no replacement |

### BHT options

| 2.3 | 2.4 |
| --- | --- |
| `bht_seed`, `rng=None` (the defaults) | omit both; a run fits once, from fixed starts. The scores differ from 2.3, which shrank R_inf and L_0 towards 0 and always fitted L_0: `legacy_prior=True` keeps that prior, and `induct_used` (default 0) sets the inductance ([BHT](methods/bht.md#series-resistance-inductance-and-prior)). Passing `rng` or `bht_seed` to `BHTOptions` or `run_bht_consistency` raises an `OptionError` |
| `rng=<Generator>` | no replacement; the run uses the deterministic start, and its results can differ |
| `BHTConsistencyResult.attempts`, `optimizer_diagnostics["bht_seed"]` and `["initial_conditions"]` | `optimizer_diagnostics["real"]["theta_0"]` and `["imag"]["theta_0"]`, the unit-free start of each part |

### Command line

| 2.3 | 2.4 |
| --- | --- |
| `pyDRTtools batch --sigma-n 1 2` (two sigmas separated by a space) | `--sigma-n 1,2`. The space-separated form is a usage error that names the comma form |

### Internal modules

| 2.3 | 2.4 |
| --- | --- |
| `peak_analysis.peak_fct(p, tau_vec, N_peaks, fit)` | `peak_analysis.peak_fct(p, tau_vec, N_peaks)`, the sum of Gaussians; the RQ, HN (`"Havriliak-Negami"`) and ZARC shapes are removed. The run functions fitted Gaussians only, in 2.3 as now |
| `peak_analysis.FIT_OPTIONS`, `LEGACY_FIT_ALIASES`, `validate_fit` | no replacement; there is one shape |
| `peak_analysis.PeakCandidate.left_ips`, `right_ips` | no replacement; nothing read them |
| `peak_analysis.select_peak_candidates` | no replacement; the peak runs choose their peaks by `selection_policy` themselves |
| `linalg_utils.cholesky_solve(L, rhs)` | no replacement; `scipy.linalg.cho_solve((L, True), rhs)` |
| `options.FALLBACK_MODE_OPTIONS` | no replacement; `fallback_on_boundary` takes `"auto"`, `True` or `False` (the type `options.FallbackMode`) |
| `hmc.generate_tmg(F, g, M, mu_r, initial_X, cov, L)` | `hmc.generate_tmg(Q, r, initial_X, L)` samples `exp(-X' Q X / 2 + r' X)` truncated to `X >= 0`: the 2.3 call with `F = I`, `g = 0`, `M = Q`, `mu_r = r` and `cov=False`. For a mean `mu` and covariance `Sigma` (`cov=True`) pass `Q = inv(Sigma)` and `r = Q @ mu`. General walls `F @ X + g >= 0` are removed |

## Migrating from 0.2

In 0.2, `simple_run`, `Bayesian_run`, `BHT_run` and `peak_analysis` stored
their results as attributes of the `EIS_object`. Replace them as in
[Migrating from 2.3](#migrating-from-23), which also maps the 0.2 attributes
to result fields. In addition:

- the default λ selector is mGCV, where 0.2 used GCV; pass `cv_type="GCV"`
  for the 0.2 criterion;
- the numbers can differ, for the reasons listed [below](#why-your-numbers-changed);
- intermediate matrices such as `A_re_temp`, `A_im_temp` and `M_temp` are
  not returned (BHT keeps `M_temp`).

Scripts that import the helper modules of 0.2 (`basics`, `HMC`, `nearest_PD`,
`parameter_selection`, `fGP`), as the 0.2 tutorial notebook does, need the
changes of the next section. New code should use the
[headless API](user-guide.md#scripting).

### Where the 0.2 modules went

`import pyDRTtools.basics`, `pyDRTtools.HMC`, `pyDRTtools.nearest_PD`,
`pyDRTtools.parameter_selection` and `pyDRTtools.fGP` raise
`ModuleNotFoundError`. `import pyDRTtools` no longer imports the GUI and
prints nothing. The modules in the right column are internal: only the
`pyDRTtools` API, the GUI and the command line are kept stable between
releases.

| 0.2 | 2.4 |
| --- | --- |
| `basics.compute_epsilon`, `assemble_A_re`, `assemble_A_im`, `assemble_M_1`, `assemble_M_2`, `x_to_gamma` | the same names in `pyDRTtools.rbf_kernels`, with the same positional arguments |
| `basics.g_i`, `g_ii`, `inner_prod_rbf_1`, `inner_prod_rbf_2` (one matrix entry) | no replacement; `rbf_kernels.assemble_A_re`, `assemble_A_im`, `assemble_M_1` and `assemble_M_2` return the whole matrices |
| `basics.gamma_to_x` | no replacement; solve `B @ x = gamma` with `B = rbf_kernels.rbf_eval(rbf_type, np.log(tau)[:, None] - np.log(tau)[None, :], epsilon)` |
| `basics.quad_format_separate`, `quad_format_combined` followed by `cvxopt.solvers.qp`, and `basics.solve_gamma` | `ridge_nnls.solve_ridge(A, b, ridge_nnls.penalty_root(M), lambda_value)` returns the nonnegative solution; for combined data `A = np.vstack((A_re, A_im))` and `b = np.concatenate((Z_re, Z_im))`. CVXOPT is no longer used |
| `basics.optimal_lambda(A_re, A_im, Z_re, Z_im, M, data_used, induct_used, log_lambda_0, cv_type)` | `lambda_selection.select_lambda(cv_type, scorer, interval).lambda_` with `scorer = lambda_scores.LambdaScorer(A_re, A_im, Z_re, Z_im, M, data_used)`; there is no starting value (`blocked-kf-1se` also needs `frequencies=freq` in the scorer) |
| `parameter_selection.compute_GCV`, `compute_mGCV`, `compute_rGCV`, `compute_LC`, `compute_re_im_cv`, `compute_kf_cv` | the methods `gcv`, `mgcv`, `rgcv`, `lc`, `re_im` and `kfold` of that `LambdaScorer`; each takes `log_lambda` |
| `basics.pretty_plot` | no replacement; use Matplotlib, or the functions of `pyDRTtools.plotting` |
| `HMC.generate_tmg(F, g, M, mu_r, initial_X, cov, L)` | `pyDRTtools.hmc.generate_tmg(Q, r, initial_X, L)` (lower-case module) samples the positive orthant only: the 0.2 call with `F = I`, `g = 0`, `M = Q`, `mu_r = r` and `cov=False`. It returns `(Xs, stats)` where 0.2 returned `Xs`, and takes `rng`. General walls and the covariance form are removed ([above](#internal-modules)) |
| `nearest_PD.is_PD`, `nearest_PD.nearest_PD` | the same names in `pyDRTtools.linalg_utils` |
| `fGP` | removed without a replacement; nothing in the package used it |
| `BHT.HT_single_est`, `NMLL_fct`, `compute_JSD`, `EIS_score` | still in `pyDRTtools.BHT`, with fewer arguments: `HT_single_est(Z_exp, A_nuis, A_DRT, A_H, M_DRT)` (no start: it is unit-free), `NMLL_fct(theta, Z, A, M)`, `compute_JSD(mu_P, Sigma_P, mu_Q, Sigma_Q)` and `EIS_score(freq_vec, Z_exp, out_dict_real, out_dict_imag)` |
| `peak_analysis.peak_fct(p, tau_vec, N_peaks, fit)` | `peak_analysis.peak_fct(p, tau_vec, N_peaks)`, the unchanged Gaussian; the RQ, HN and ZARC shapes are removed |
| `GUI.launch_gui`, `cli.main` | unchanged |

The steps of the 0.2 tutorial (assemble `A_re`, `A_im` and `M`, select λ,
solve) become:

```python
import numpy as np
import pandas as pd

from pyDRTtools import example_eis_path, rbf_kernels, ridge_nnls
from pyDRTtools.lambda_scores import LambdaScorer
from pyDRTtools.lambda_selection import select_lambda

data = pd.read_csv(example_eis_path())
freq, Z = data["Freq"].values, data["Real"].values + 1j * data["Imag"].values
N, tau = freq.size, np.logspace(-6, 2, 81)

epsilon = rbf_kernels.compute_epsilon(freq, 0.5, "Gaussian", "FWHM Coefficient")
# leading columns: R_inf, then L_0
A_re = np.hstack((np.ones((N, 1)), np.zeros((N, 1)), rbf_kernels.assemble_A_re(freq, tau, epsilon, "Gaussian")))
A_im = np.hstack((np.zeros((N, 1)), 2 * np.pi * freq[:, None], rbf_kernels.assemble_A_im(freq, tau, epsilon, "Gaussian")))
M = np.zeros((tau.size + 2, tau.size + 2))
M[2:, 2:] = rbf_kernels.assemble_M_2(tau, epsilon, "Gaussian")

scorer = LambdaScorer(A_re, A_im, Z.real, Z.imag, M, "Combined Re-Im Data")
lambda_value = select_lambda("GCV", scorer, (1e-7, 1.0)).lambda_
x = ridge_nnls.solve_ridge(
    np.vstack((A_re, A_im)), np.concatenate((Z.real, Z.imag)), ridge_nnls.penalty_root(M), lambda_value
)
R_inf, L_0, gamma = x[0], x[1], x[2:]
print(lambda_value, R_inf, gamma.max())
```

`run_simple` does all of this in one call, on the collocation times
`tau = 1/f` of 0.2 with `tau_mode="1/f", tau_extension=(0, 0)`, on the
default grid `tau = 1/(2 pi f)` continued 0.8 decade toward slow times, or
on a grid continued past both ends with `tau_extension=(fast, slow)` (see
[Extending the collocation grid](methods/tau-convention.md#extending-the-collocation-grid)).
With an extension, `x`, `A_re`, `A_im` and `M` have more columns than there
are frequencies; pair them with `result.tau`, as 0.2 code paired them with
`entry.tau`.

### Why your numbers changed

Most differences from 0.2 come from defects of 0.2 that are now fixed:

- For files with ascending frequencies 0.2 computed a negative shape factor,
  which flipped the sign of the penalty matrix M: 2nd-order runs failed in
  cvxopt, and 1st-order runs gave DRTs about 10 % different from the same
  file sorted descending (`tutorial/data/2ZARC3.csv`), with a wrong R_inf. The
  result no longer depends on the order.
- The default λ selector is mGCV (0.2 used GCV); `cv_type="GCV"` uses the 0.2
  criterion. The search is new: 0.2 ran a local optimiser from `reg_param`
  that usually stopped at its starting value, so the "selected" λ was often
  just `reg_param` (see [below](#simple-runs-and-selection)).
- The ridge problem is solved exactly, as a nonnegative least-squares
  problem. 0.2 took CVXOPT's interior-point solution, which meets the
  solver's own tolerances only (by default a relative gap of 1e-6). The gap
  is relative to an objective without the constant |Z|^2, so the effect is
  larger than the number suggests: at a fixed λ the DRT of 0.2 differs from
  the exact one by 0.1 % to 6 % of its largest value on the measured spectra
  `negami_data.txt` and `LIB_data.txt`. With
  `cvxopt.solvers.options.update(abstol=1e-12, reltol=1e-12, feastol=1e-12)`
  0.2 agrees with 2.3.7 to 1e-5 on the first; on the second the next item
  remains.
- 0.2 treated frequencies as evenly spaced when the standard deviation of
  their logarithmic spacing was below 1 % of its mean, and built each matrix
  from its first row. For `LIB_data.txt` (0.98 %) this alone moves the DRT by
  up to 19 % of its largest value (Gaussian, 2nd order). The shortcut now
  needs spacings equal to 1e-10.
- The penalty matrices of `C4 Matern` and `C6 Matern` were 9 and 225 times
  too large in 0.2, which left out the squares of the factors 1/3 and 1/15 of
  these bases. To repeat a 0.2 run, multiply its λ by 9 (C4) or 225 (C6).
- The forward integral of `Inverse Quadratic` runs over the whole line; 0.2
  cut it at `ln(tau/tau_m)` = ±50, which changes R_inf by about 0.08 Ω on the
  bundled example. The `rbf_forward_window=(-50, 50)` of 2.3 that gave the
  matrix of 0.2 is removed in 2.4.
- `Cauchy` and `Inverse Quadric` are gone, and `rbf_type` set to one of them
  raises `OptionError`: with them R_inf came out as 0 and the fit missed the
  data by far more than its noise ([bases](methods/rbf.md#bases)). Use
  `Gaussian` or a Matérn basis.
- For `Re Data` and `Im Data`, GCV, mGCV and rGCV score the fitted part,
  where 0.2 scored both parts; `LC` is the curvature of the L-curve for the
  penalty matrix M, where 0.2 used the formula of the identity penalty.
- `PWL` with `2nd order` uses the spacing on both sides of a node; 0.2 used
  the left one. The results agree for evenly spaced frequencies.
- An `Im Data` fit reports R_inf as NaN, and a `Re Data` fit with
  `induct_used=1` reports L as NaN, since that part of the impedance does not
  determine them; 0.2 reported 0. The fit and residual of the other part are
  NaN too: 0.2 reported that part's fit without the series element.
- On noiseless or nearly noiseless spectra the selector can pick a λ so small
  that the HMC chains cannot move. 0.2 returned a band from such a chain; a
  Bayesian run now stops early with a `SolverError` and suggests a fixed λ
  (`cv_type="custom"`), see
  [near-noiseless spectra](methods/bayesian.md#near-noiseless-spectra).
- 0.2 took quantiles of each coefficient and mapped them through the basis,
  which made its credible bands two to three times too wide on the bundled
  example. The band is now the quantile of the sampled DRT at each output time.
- 0.2 BHT does not run on current SciPy (it passes a 2-D starting point to
  `scipy.optimize.minimize`). The BHT fit is now a bounded L-BFGS-B search in
  log space with the best of five starts, the random starts of 0.2 are replaced
  by one deterministic start, and the JSD score is computed by deterministic, seeded Monte
  Carlo (stratified draws) instead of unseeded Monte Carlo, so repeated runs agree. A
  [noise floor](methods/bht.md#noise-floor) changes the fit of noise-free
  spectra only.
- The peak fit is a bounded least-squares fit instead of L-BFGS-B on the
  summed squares, and `peak_method="separate"` fits the components one after
  the other, each to the positive residual of the previous ones and with its
  centre inside the half-maximum window of its seed, instead of fitting all
  centres over the whole range.
- After a Bayesian run, `result.simple.mu` and `result.simple.Sigma_inv` are
  the full vectors including R and L (0.2 cut them to the DRT part); the
  DRT-only arrays are `result.mu_gamma` and `result.Sigma_inv_gamma`.
  `result.Xs_gamma_chains` holds the draws of all chains (0.2 `entry.Xs`: one
  chain).

### Installation

See [Installation](installation.md). Compared with 0.2:

- Python 3.12 or newer is required, and the GUI is the optional `gui` extra;
  a plain `pip install pyDRTtools` gives the headless package.
- scikit-learn and requests are no longer needed, and the dependency pins of
  0.2 are replaced by version ranges. `requirements.txt` and `setup.py` are
  gone; install from `pyproject.toml`.
- `pyDRTtools` starts the GUI and runs batches (`pyDRTtools batch ...`);
  `launchGUI` still works.

### Data input

- `EIS_object` validates its input ([Input checks](methods/pretreatment.md)).
  Invalid data raise `EISInputError` (a `ValueError`, so `except ValueError`
  still works) instead of producing NaN results later.
- `EIS_object.from_file` reads the [input files](user-guide.md#input-files)
  of the user guide. 0.2 rejected every TXT header; since 2.3.7 a header that
  names the columns is read. Pass `imaginary="-Zpp"` when your file stores
  `-Z''`.
- An `EIS_object` holds no results; the copies `freq_0`, `Z_prime_0`,
  `Z_double_prime_0` and `Z_exp_0` of 0.2 are gone too.
- The lambda value is no longer printed; read `result.lambda_value`.

### Simple runs and λ selection

| | 0.2 | 2.4 |
| --- | --- | --- |
| Search | local SLSQP started at `reg_param` | 201-point log-grid scan of the whole interval, then a bounded refinement of every valley |
| Interval | `(1e-7, 1)` | `lambda_interval=(1e-8, 1e2)` |
| λ on the interval edge | silent | `RuntimeWarning`, `lambda_selection.at_boundary`; optional expansion with `adaptive_lambda_interval=True` |
| `reg_param` | starting guess, and the value for `custom` | used only by `custom` |

Because the scan is global, the selected λ can differ from the local optimum
0.2 found, particularly when the criterion has several minima. To reproduce a
0.2 result exactly, pass its λ with `cv_type="custom"`. When `GCV`, `mGCV`,
`rGCV` or `kf` select the lower end of the interval, the run warns and, with
the default `fallback_on_boundary="auto"`, falls back to `blocked-kf-1se`
when that selects a larger λ; `True` always falls back and `False` never
([lower-end fallback](methods/lambda-selection.md#lower-end-fallback)).

New choices: the selector `blocked-kf-1se`, the basis collocation grid
`tau_mode="1/(2pi f)"` ([Basis collocation grid](methods/tau-convention.md#basis-collocation-grid-tau_mode)),
the penalties
`der_used="0th order"`, the L2 norm of the DRT, and
`der_used="coefficient identity"` (Simple and peak runs; a Bayesian run
takes the 0th-, 1st- or 2nd-order penalty only), a
known `sigma_n`, `output_tau_density`, and the explicit
[pretreatment tools](methods/pretreatment.md#explicit-pretreatment)
(`prepare_eis_arrays`, `estimate_high_frequency_inductance`,
`correct_inductive_tail`, exported from `pyDRTtools.api`). See
[Lambda selection](methods/lambda-selection.md) and
[Bases and shape control](methods/rbf.md).

### Bayesian runs

| | 0.2 | 2.4 |
| --- | --- | --- |
| Sampler | exact HMC, one chain | exact HMC with feasibility and reflection fixes, `n_chains=4` |
| Draws | `NMC_sample=2000`, first 501 dropped | `NMC_sample=750` per chain, the first half (`burn_in=None`, 375) dropped |
| Seed | NumPy global state | `seed`; drawn and recorded when `None` |
| Series R and L | conditioned on their MAP values | conditioned on their MAP values (exact Gaussian conditioning) |
| Noise level | standard deviation of the residuals | `sigma_n=None` estimates it from the residuals and their degrees of freedom ([Noise level](methods/bayesian.md#noise-level)) and records it; a known value can be given |
| Diagnostics | none | R-hat, bulk and tail ESS, Monte Carlo error of the band edges, warnings |

The credible level is still 99% by default (`credible_level`), in the GUI
too. The GUI has a **Burn-in per chain** entry next to the number of samples. See
[Bayesian credible bands](methods/bayesian.md).

### BHT and peaks

- A BHT result has `status` `"ok"` or `"failed"` with the reason
  in `message`; a run whose optimizer fails returns NaN scores instead of
  raising.
- `run_peak_analysis` raises `SolverError` when no positive residual is left
  for one of the `N_peaks` components; 0.2 silently lowered `N_peaks`. The
  fit is deterministic and the fitted centres are always in increasing order.
  The fit quality is reported as `result.relative_l2_error`.
- `peak_analysis.peak_fct` evaluates Gaussians only and takes no `fit`
  argument; the 0.2 RQ, HN and ZARC shapes were removed. The run functions
  fit Gaussians only, as in 0.2.
  The 0.2 `df` and `Gaussian` component tables and `out_gamma_fit` are one
  array, `result.component_curves` (one row per component on
  `result.simple.out_tau`, named by `result.column_headings`), set in both
  modes; the combined fit is `result.gamma_fit_tot`. The fitted parameters are
  `component_centers_log_tau`, `component_amplitudes` and
  `component_widths_log_tau`.
