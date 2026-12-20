# API reference

The package root and `pyDRTtools.api` export the loaders, the pretreatment
helpers, the run functions, the options and result classes and the
exceptions; the root also exports `ProgressEvent`, `example_eis_path`,
`about` and `LEGACY_GRID`. Importing them never loads Qt or Matplotlib.
Plotting and file export are in `pyDRTtools.plotting` and `pyDRTtools.io`.

## Loading and running

::: pyDRTtools.api
    options:
      members:
        - load_eis_file
        - run_simple
        - compare_grids
        - run_bayesian
        - run_bht_consistency
        - run_peak_analysis
        - run_batch
        - build_options

::: pyDRTtools.batch.export_batch

`batch.SUMMARY_COLUMNS` lists the columns of `batch_summary.csv`; it ends with
`batch.GRID_SUMMARY_COLUMNS`, the scalar grid state of a ridge-based item
(`edge_peak`, `edge_level_fast`, `grid_moved_fraction_fast`,
`grid_moved_resistance_fast`, `grid_peak_shift_decades`, `unstable_peaks`,
`requested_lambda`, `n_notes`), followed by `impedance_unit`, the unit of the
item's impedance values, and `io.SERIES_DIAGNOSTIC_KEYS` (`inductance_mode`,
`discarded_inductive_points`, `relative_residual`) of `io.series_terms`. The
`metadata.json` of each item holds the full state (`io.ridge_diagnostics`).

::: pyDRTtools.io.example_eis_path

## Options

The option values may also be spelled as MATLAB DRTtools spells them. The
options object stores the pyDRTtools value, so results and exports are the
same. Matching is exact.

| Option | DRTtools spelling | pyDRTtools value |
| --- | --- | --- |
| `rbf_type` | `"Piecewise linear"` | `"PWL"` |
| `rbf_type` | `"Inverse quadratic"` | `"Inverse Quadratic"` |
| `der_used` | `"0th-order L2"`, `"0th-order"` | `"0th order"` |
| `der_used` | `"1st-order L2"`, `"1st-order"` | `"1st order"` |
| `der_used` | `"2nd-order L2"`, `"2nd-order"` | `"2nd order"` |
| `tau_mode` | `"reciprocal_frequency"` | `"1/f"` |
| `tau_mode` | `"characteristic_time"` | `"1/(2pi f)"` |

`RidgeOptions`, `BayesianOptions` and `PeakOptions` default to the collocation
grid `options.DEFAULT_TAU_MODE`, `options.DEFAULT_TAU_EXTENSION`
(`"1/(2pi f)"`, `(0, 0.8)`); `BHTOptions` uses the legacy grid
`options.LEGACY_GRID` (`"1/f"`, `(0, 0)`), also named
`options.BHT_TAU_MODE`, `options.BHT_TAU_EXTENSION`
([BHT](methods/bht.md#collocation-grid)).

| Name | Value | Use |
| --- | --- | --- |
| `options.DEFAULT_TAU_MODE` | `"1/(2pi f)"` | the `tau_mode` of the default grid |
| `options.DEFAULT_TAU_EXTENSION` | `(0.0, 0.8)` | its `tau_extension`, 0.8 decade toward slow times |
| `options.LEGACY_GRID` | `{"tau_mode": "1/f", "tau_extension": (0.0, 0.0)}`, read-only | the `1/f` grid of MATLAB DRTtools: `run_simple(path, **LEGACY_GRID)` runs on it |
| `options.MAX_COLLOCATION_NODES` | `2000` | the most nodes of any collocation grid ([Grid size limit](methods/tau-convention.md#grid-size-limit)) |

`LEGACY_GRID` is also importable from the package root,
`pyDRTtools.LEGACY_GRID` ([The default collocation grid](methods/tau-convention.md#the-default-collocation-grid)). It is a read-only
mapping (`types.MappingProxyType`): assigning to it raises `TypeError`, so no
script can change the grid of later runs that unpack it; `dict(LEGACY_GRID)`
gives a copy to edit.

::: pyDRTtools.options
    options:
      members:
        - RidgeOptions
        - BayesianOptions
        - BHTOptions
        - PeakOptions

## Results

`PeakAnalysisResult.peak_table()` returns the fitted peaks as columns named
as in DRTtools (`PEAK_TABLE_COLUMNS`: `peak_number`, `peak_height_ohm`,
`mu_ln_tau`, `sigma_ln_tau`, `tau_peak_s`,
`characteristic_frequency_peak_hz`) plus `peak_area_ohm` and `seed_origin`
(`"drt_maximum"` or `"residual"`); `io.export_drt`
writes it at the top of the `_peaks` companion and in the metadata sidecar
([Peak table](methods/peaks.md#peak-table)).

::: pyDRTtools.results
    options:
      members:
        - SimpleResult
        - BayesianResult
        - BHTConsistencyResult
        - PeakAnalysisResult
        - GridSensitivity
        - GridComparison
        - PEAK_TABLE_COLUMNS
        - BatchItemResult
        - BatchResult

::: pyDRTtools.lambda_selection.LambdaSelection

`SimpleResult.lambda_summary()` (for a Bayesian or peak result
`result.ridge.lambda_summary()`) joins `LambdaSelection.describe()`, which names
both selectors after a fallback, and the peak sensitivity of `lambda_sensitivity`:

::: pyDRTtools.grid_diagnostics.lambda_sensitivity_summary

## Spectrum

::: pyDRTtools.spectrum.EIS_object

::: pyDRTtools.spectrum.resolve_collocation_tau

::: pyDRTtools.spectrum.collocation_node_count

::: pyDRTtools.spectrum.require_collocation_size

## Basis and discretization

::: pyDRTtools.rbf_kernels
    options:
      members:
        - compute_epsilon
        - basis_matrix
        - x_to_gamma
        - assemble_A_re_im
        - assemble_M_1
        - assemble_M_2

## Progress and errors

::: pyDRTtools.progress.ProgressEvent

::: pyDRTtools.exceptions

## Plotting and export

::: pyDRTtools.plotting
    options:
      members:
        - plot_nyquist
        - plot_bode
        - plot_residuals
        - plot_drt
        - plot_peaks
        - plot_bht_scores
        - plot_style
        - apply_plot_style

::: pyDRTtools.io
    options:
      members:
        - export_drt
        - export_eis
        - export_figure
        - export_metadata
        - ridge_diagnostics
        - series_terms

## Pretreatment

::: pyDRTtools.pretreatment
    options:
      members:
        - prepare_eis_arrays
        - estimate_high_frequency_inductance
        - correct_inductive_tail
        - discard_high_freq_inductive
        - PretreatmentResult
        - InductanceEstimate

## Version information

::: pyDRTtools.about.about
