# BHT: Kramers-Kronig consistency

The Bayesian Hilbert transform (Liu, Wan and Ciucci, 2020) fits the real and
the imaginary part of a spectrum separately with a DRT model, predicts each
part from the other through the Hilbert transform, and scores how well the
two agree. Every score lies between 0 and 1 and is higher for data that obey
the Kramers-Kronig relations, but consistent data do not score 1: the bundled
example, a consistent spectrum with noise, gives `s_mu` 0.999 and 0.998,
`s_JSD` 0.84 and 0.78 and `s_HD` 0.65 and 0.63, and a drift growing linearly
to 2 Ω over the sweep, added to its real part, lowers `s_HD` and `s_JSD`
below 0.06 (a constant 2 Ω offset goes into R_inf and leaves the scores
unchanged). The scores are relative:
compare them between spectra. BHT does not estimate a DRT: use a Simple or
Bayesian run for that.

```python
from pyDRTtools import example_eis_path, run_bht_consistency

result = run_bht_consistency(example_eis_path())
print(result.status, result.message)
for name, value in result.scores.items():
    print(name, value)
```

The GUI shows the scores in the **EIS Scores** view.

## Scores

`scores` holds, for the real (`_re`) and imaginary (`_im`) part:

- `s_res`: the fractions of residuals inside the 1, 2 and 3 σ bands. Each
  residual compares a Hilbert prediction with a measured part, so its band adds
  the noise level fitted on that part: σ_n of the real part for the real
  residual, σ_n of the imaginary part for the imaginary one. With
  `legacy_prior=True` the bands swap the two noise levels, as in the BHT of
  Liu et al. (2020);
- `s_mu`: the similarity of the means;
- `s_HD`: one minus the mean Hellinger distance between the DRT fit and the
  Hilbert prediction;
- `s_JSD`: one minus the mean Jensen-Shannon divergence, divided by `ln 2`.
  Each divergence is a deterministic Monte Carlo average over 2 × 4096
  seeded, stratified, antithetic standard normal draws. It works with the
  logarithm of the density ratio, not with the densities, so variances many
  decades apart neither underflow nor give NaN; it is within 1e-4 of the
  exact integral and always lies between 0 and `ln 2`.

Higher means more consistent. There is no universal pass threshold; compare
spectra measured under similar conditions.

## Status

Every run sets `status` and `message`:

- `"ok"`: both parts were fitted and scored; `message` is empty;
- `"failed"`: the fit of a part failed. `message` gives the reason, the
  scores are NaN, and the run issues a `RuntimeWarning` with the same text;
  the error is also in `result.errors`.

A failed run is a result, not an exception; `run_batch` records it as a failed
item.

## Series resistance, inductance and prior

R_inf (real part) and L_0 (imaginary part) have a
flat prior: their columns are projected out of each part by a QR
factorization before the marginal likelihood is formed (REML), and their
posterior mean and variance are recovered from the DRT fit afterwards. The
hyperparameters therefore do not depend on how large R_inf or L_0 is: a
500 Ω series resistance in front of a 5 Ω arc gives the same σ_n, σ_β and
σ_λ as a 5 Ω one.

Every BHT run fits L_0, as Liu et al. (2020) did. `induct_used` 0 and 1
give the same run; 2 first drops every point above the fastest one with
Z'' < 0 (`optimizer_diagnostics["discarded_inductive_points"]`; the result's
`frequency` holds the points that were kept) and still fits L_0, since the
kept points carry part of ωL. Without L_0 an inductive tail can only be fitted
by a negative DRT at short τ, whose Hilbert transform shifts the predicted
real part by ohms: on a two-ZARC spectrum with 2 µH, a fit without L_0
gives a real-part s_1σ of 0 % and misses Z'(f_min) by 7 Ω; with L_0 the
score is 83 %. On a spectrum without inductance the fitted L_0 is
close to 0 and the scores do not change.

`legacy_prior=True` uses the prior of Liu et al. (2020): R_inf and L_0
share the Gaussian prior `W = I/σ_β² + M/σ_λ²` of the DRT coefficients and
are shrunk towards 0. In
MATLAB DRTtools this model takes three options, `legacy_prior`, `inductance`
and `published_noise_assignment`
([pyDRTtools and DRTtools](../user-guide.md#what-differs-by-design)). With a
series resistance much larger than the arc, σ_β of the real part then grows to the size of
R_inf (about 500 instead of 1.6 in the example above). `der_used="coefficient
identity"` needs `legacy_prior=True`: the identity penalty repeats the
σ_β term and σ_λ is not identified. `der_used="0th order"`, the L2 Gram
matrix of the basis ([Penalties](rbf.md#penalties)), is not the identity and
is allowed with either prior; on a grid much coarser than the basis width it
approaches a multiple of the identity, and σ_λ is then weakly identified.
The BHT of MATLAB DRTtools takes the 1st and 2nd orders only, see
[pyDRTtools and DRTtools](../user-guide.md#pydrttools-and-drttools).

## Collocation grid

BHT collocates on the legacy grid `tau = 1/f` by default
(`BHTOptions.tau_mode == "1/f"`, `tau_extension == (0, 0)`), unlike the
ridge, Bayesian and peak runs, whose default is `tau = 1/(2 pi f)` continued
0.8 decade toward slow times ([The default collocation
grid](tau-convention.md#the-default-collocation-grid)): on the nodes
`1/(2 pi f)` BHT tells a consistent spectrum from an inconsistent
one much less well. For an exact ZARC on 41 frequencies from 10 mHz to 1 MHz
against the same spectrum with `Z''` halved, `s_HD` of the real part is:

| Grid | `s_HD_re`, consistent | `s_HD_re`, halved |
| --- | --- | --- |
| `1/f` (the BHT default) | 0.77 | 0.11 |
| `1/(2pi f)` continued 0.8 decade toward slow times | 0.61 | 0.42 |

`s_JSD_re` is 0.92 and 0.15 on the first grid, 0.81 and 0.47 on the second.
The unextended `1/(2pi f)` grid scores as the second and `1/f` continued by
0.8 decade as the first, so the node rule, not the extension, makes the
difference. The imaginary part and `s_mu` keep their separation on both. The
`1/(2pi f)` nodes also leave L_0 about ten times less determined, as their
fastest basis functions trade against it: for a 2e-5 H inductance in front of
an RC with 0.01 Ω noise the posterior standard deviation of L_0 is 1.3e-7 H on
`1/f` and 1.5e-6 H on the second grid.

`tau_mode` and `tau_extension` change the grid and `tau_grid` replaces it by
a custom one, which may hold more or fewer times than there are frequencies,
as in the ridge runs
([Extending the collocation grid](tau-convention.md#extending-the-collocation-grid)).
`result.tau` holds the grid, and the width of the basis follows its spacing.
`run_batch(method="bht")` without grid options uses the BHT default as well.

The GUI sends its inductance choice to a BHT run. While its **τ grid** and
**τ grid extension** are as at start-up (τ = 1/(2πf), 0; 0.8, the default of
the other runs), a Hilbert Transform run uses the BHT default `1/f`; once τ
grid has been changed, or an extension other than 0; 0.8 entered, it uses the
grid shown, as the other runs do. The run details name the grid of the run.

## Scores without a relaxation signal

When the DRT and Hilbert-transform means of a part are both below 1e-8 of
|Z| (`BHT.NO_SIGNAL_RTOL`), the part carries no relaxation signal: on a pure
resistance R_inf takes the whole real part. Its `s_mu`, `s_HD` and `s_JSD`
would compare round-off with round-off (s_mu could come out 0 for 10 Ω and
1 for 0 Ω), so they are NaN, a `RuntimeWarning` says so and the score plot marks
the bars n/a. The residual scores are kept.

The kernels are assembled on unit-free frequencies and times. Both are scaled
by one factor, the geometric mean of the frequencies, so every product f·τ is
that of the grid asked for, on a default, an extended or a custom grid.

Basis functions faster than the data trade against R_inf
([Grid diagnostics](tau-convention.md#grid-diagnostics)). For
`Z = 5 + 20 / (1 + i 2 pi f 0.002) + 8 / (1 + i 2 pi f 0.2)` on 51
frequencies from 10 kHz to 0.1 Hz, the default grid `1/f` gives R_inf = 5.00 Ω and
`tau_grid=np.logspace(-7, 2, 91)`, which reaches three decades past
`1/f_max`, gives 4.84 Ω; the scores stay between 0 and 1 on both.

## Hyperparameters and reproducibility

Each part maximizes its marginal likelihood over the noise level and the two
prior scales with L-BFGS-B over unconstrained `u`, with
`log(θ/s) = c + 6 ln(10) tanh(u)`: at most six decades around a unit-free
centre `c`. `s` is the RMS of the projected data, and `c` puts σ_n at 1 % of
it, σ_β where the prior response `A γ` has unit size and σ_λ where the
penalty matches the ridge term in trace. `c` comes from the DRT columns and
their penalty only, also with `legacy_prior=True`, where R_inf or L_0 stays
in the evidence: the L_0 column, 2πf in Hz, would otherwise move the search
by the decades of the highest frequency, so the scores do not depend on where
the frequency window lies. Every fit runs from five starts,
`u = 0` and the first four Halton points (bases 2, 3, 5) in `[-0.8, 0.8]³`,
and keeps the lowest negative log marginal likelihood (the earliest start on
a tie). The start of each part is in `optimizer_diagnostics["real"]["theta_0"]`
and `["imag"]["theta_0"]`. On many spectra the data bound σ_λ from below
only: the negative log marginal likelihood keeps falling, flat to about
1e-6, as σ_λ grows and the derivative prior fades, and the starts stall at
different points of that plateau. Each part therefore fits σ_n and σ_β again
from the best start with σ_λ at the upper end of the search,
`log(σ_λ/s) = c + 6 ln(10)`. If that fit does not converge, it is repeated
from all five starts and the lowest valid NMLL is kept.
`optimizer_diagnostics[part]["sigma_lambda_limit_status"]` records the
outcome:

- `"at_limit"`: the fit with σ_λ at the limit is not worse than the best
  start and is the result. The data do not bound σ_λ, and the identity prior
  σ_β alone regularizes;
- `"interior"`: that fit converged and is worse, so the data bound σ_λ and
  the best start stays;
- `"undetermined"`: that fit did not converge from any start. The best start
  stays and the run issues a `RuntimeWarning` that names the part.

`optimizer_diagnostics[part]["sigma_lambda_at_limit"]` is True when the fit
returned has σ_λ at the limit, that is for `"at_limit"` only.
`optimizer_diagnostics[part]["objective"]` is the NMLL of the fit returned,
and the metadata that `pyDRTtools.io.export_metadata` writes carry the status
of both parts under
`sigma_lambda_limit_status`, keyed `"real"` and `"imag"`. The example spectrum keeps an interior σ_λ; `data_1.csv` and
`LIB_data.txt` put it at the limit in both parts. The marginal likelihood is
evaluated in the eigenvectors of the penalty matrix, where the prior
precision is diagonal: 1/σ_β² + m/σ_λ² for an eigenvalue m, and exactly
1/σ_β² on the null space of the penalty (eigenvalues up to n ε times the
largest, n the number of coefficients, count as zero), however many decades
σ_λ lies below σ_β. The one log determinant left, of a matrix with
eigenvalues of at least 1, comes from an equilibrated Cholesky factor. The
null space of the penalty is exact, but the Gram matrix AᵀA of the data
term can still lose digits where σ_β exceeds σ_n by so many decades that
(σ_β/σ_n)² ‖A‖² nears 1/ε, a region whose evidence lies far above any fit
of the bundled spectra. Nothing is random, so a run gives the same scores
every time on the same machine. Where
the likelihood has several interior optima, a different BLAS library may
still reach a different one, and changing the impedance in its last digit or
the number of BLAS threads can then move `s_HD` and `s_JSD`.

## Noise floor

On noise-free data the marginal likelihood keeps increasing as σ_n goes to
zero, and the fit degenerates. The noise level of each part is therefore
bounded below by 10^-4 times the RMS of that part after R_inf or L_0 is
projected out (`optimizer_diagnostics[part]["noise_floor"]`; with
`legacy_prior=True`, 10^-4 times the median |Z|): ten times below the 0.1 %
accuracy of impedance analysers, so on measured and other noisy spectra the
fit is exactly the one without the floor, and a large R_inf does not raise
it. The bound enters only when the free fit falls below it; that part is
then refitted from all five starts with σ_n ≥ the floor.

On noise-free data the residual bands are therefore the floored σ_n, far
below the discretisation error of the Hilbert transform, and `s_res` is not
meaningful: on the noise-free tutorial spectra (`tutorial/data/*_exact.csv`,
`*_truth.csv`) it ranges from near 0 to 1 at 1 σ without saying anything
about consistency.

## References

- J. Liu, T. H. Wan, F. Ciucci, A Bayesian view on the Hilbert transform and
  the Kramers-Kronig transform of electrochemical impedance data: probabilistic
  estimates and quality scores, *Electrochimica Acta* 357 (2020) 136864.
- F. Ciucci, The Gaussian process Hilbert transform (GP-HT): testing the
  consistency of electrochemical impedance spectroscopy data,
  *J. Electrochem. Soc.* 167 (2020) 126503.
