# Bayesian credible bands

A Bayesian run starts with a Simple run. At the λ that run selected, the ridge
problem defines a Gaussian posterior for the coefficients (Ciucci and Chen,
2015; Effat and Ciucci, 2017). The DRT coefficients are sampled from this
posterior truncated to `gamma >= 0`, and the credible band is the central
`credible_level` interval (default 0.99) of the sampled DRT at every output
time.

The MAP (the Simple run the band is centred on) is a QP that constrains
R, L >= 0 together with the DRT. The sampler holds the series terms fixed at
these MAP values, `(L_MAP, R_inf_MAP)`, and samples the DRT from the exact
Gaussian conditional given them: with `F` the series columns and `S` the DRT
columns of the joint Gaussian of the ridge problem, the precision is
`Sigma_inv[S, S]` and the linear term
`mu_numerator[S] - Sigma_inv[S, F] @ x_map[F]`. The band is therefore the
uncertainty of the DRT at the reported R_inf and L, which are never negative
and are not sampled; `result.simple.resistance` and `result.simple.inductance`
hold them. On a grid that reaches far below `1/f_max`
([custom or extended](tau-convention.md#extending-the-collocation-grid)), where
the fastest basis functions respond like a resistance, the band stays at the
MAP there: on a noise-free two-RC spectrum (5 Ω in series with 20 Ω at 2 ms
and 8 Ω at 0.2 s, 10 kHz to 0.1 Hz) collocated on `np.logspace(-7, 2, 91)` at
λ = 1e-2, the 99 % upper bound stays below 0.05 Ω for τ < 1e-4 s.

The prior is the non-hierarchical penalty of the Simple run, a function norm
of the DRT over `ln tau`: `der_used` must be `"0th order"` (the L2 norm of
`gamma`), `"1st order"` or `"2nd order"` ([Penalties](rbf.md#penalties));
`"coefficient identity"`, which depends on the basis and the grid, raises an
`OptionError`.

![99% credible band of the bundled example against its exact DRT](../figures/bayesian_band.png)

```python
from pyDRTtools import example_eis_path, run_bayesian

result = run_bayesian(example_eis_path(), seed=1, NMC_sample=600, burn_in=100)
print(result.message)  # chains, R-hat, ESS, noise level and any warnings
print(result.simple.lambda_value, result.mean.shape, result.lower_bound.shape)
print(result.diagnostics["rhat_max"], result.diagnostics["ess_bulk_min"])
```

## Samplers

`sampler` chooses how the truncated posterior is drawn: `"rejection"`,
`"hmc"`, or `"auto"` (the default), as in MATLAB DRTtools.

**Orthant rejection.** In units of `1/sqrt(P_ii)`, the coefficients that are
positive at the MAP (above `1e-8` times its largest one) form a Gaussian block
`a`; the others, `u`, sit on the wall `gamma = 0` and get independent
exponential proposals with rates `v = ∇φ(t)`, where `φ` is the negative log
marginal density of `u` (its Hessian `C'C` comes from one block Cholesky
factor). A proposal draws `u`, then `a` from its unconstrained Gaussian
conditional given `u`, and is accepted when `a >= 0` and
`U < exp(-|C (u - t)|^2 / 2)`. Since
`φ(u) = φ(t) + v'(u - t) + |C (u - t)|^2 / 2` exactly, the accepted draws
are exact and independent; the tangent point `t` (damped Newton towards
`t_j v_j = 1`) only sets the efficiency. Rejection fills the same chains as
HMC (`NMC_sample` per chain, from the same per-chain seeds, `burn_in`
discarded), so R-hat and the ESS are computed as for HMC; for independent
draws they are near 1 and near the number of draws.
`diagnostics["proposal_acceptance_rate"]` is the share of accepted proposals.
A forced `sampler="rejection"` stops with a `SolverError` after 65 536
consecutive rejected proposals, or when the envelope cannot be built.

**Choice.** `"auto"` draws 256 pilot proposals from its own fixed random
stream, independent of `seed`, and uses rejection when at least 8 are
accepted, else HMC. The pilot draws are discarded, so the choice depends on
the fit only, and a run that falls back to HMC draws exactly what
`sampler="hmc"` draws. `diagnostics["sampler"]` says which ran and
`diagnostics["pilot_accepted"]` how many pilot proposals were accepted. The
envelope works when few coefficients of the Gaussian block are likely to be
negative, as on sharp spectra whose MAP lies on many walls, where HMC
struggles most; on the bundled example and `LIB_data.txt` the pilot accepts
none of 256 and HMC runs.

## Sampler

The HMC sampler is exact Hamiltonian Monte Carlo for truncated Gaussians (Pakman
and Paninski, 2014). Each draw follows the exact trajectory for
`trajectory_time` (default π/2) and reflects off the `gamma >= 0` walls. A
trajectory that needs more than `max_bounces_per_trajectory` reflections
(default 10 000), or that roundoff carries through a wall,
is rejected and the chain stays where it is, which is a valid Metropolis step;
no sample is negative. `diagnostics["self_transition_fraction"]` is the share
of rejected trajectories, `diagnostics["capped_fraction"]` the share rejected
at the reflection cap and `diagnostics["drift_rejection_fraction"]` the share
rejected for roundoff.

`random_trajectory_time` (default `"auto"`) can draw the travel time of each
trajectory uniformly from `(0, trajectory_time]`, independently of the state,
so the target is unchanged. Short trajectories reflect less: on a sharp
spectrum whose MAP lies on many nearly parallel walls `gamma = 0`, this about
halves the reflections and lets chains mix that the fixed time leaves stuck.
On an ordinary spectrum it costs efficiency, since the fixed π/2 decorrelates a
Gaussian best: on the bundled example, drawn times gave a bulk ESS of 140–260
instead of about 1100 for 4 × 750 draws, and R-hat above 1.01. `"auto"`
therefore keeps the fixed time until a warmup trajectory reaches the
reflection cap and draws it from then on; `True` always draws it (as MATLAB
DRTtools does), `False` never. `diagnostics["random_trajectory_time"]`
says, per chain, whether the retained draws drew their time.

The trajectory time adapts during warmup only. In the first `burn_in` draws,
every 10 rejections in a row halve `trajectory_time`, down to π/64; from draw
`burn_in` on it is frozen, so the retained draws come from one
time-homogeneous reversible chain. `diagnostics["trajectory_time"]` reports
the value each chain ended warmup with. With `burn_in=0` nothing adapts; the
`"auto"` switch to drawn travel times is frozen with it.

The chains start strictly inside the constraints, off the walls: the first at
the MAP coefficients raised by 0.1 of their unconstrained marginal standard
deviation, the others a further `|N(0, 1)|` times that deviation higher, so
that chains that do not mix end in different places and R-hat shows it. The
deviation is bounded by the largest MAP coefficient, because past the measured
timescales it can be a hundred times the DRT. A start at the MAP floored at
`1e-10 * max(x)` would lie on the walls of most coefficients, where
trajectories reflect the most.

Every chain is checked after its first 100 trajectories (all of them in a
shorter chain): when more than half reached the reflection cap, or fewer than
5 in 100 moved the chain, the run stops with a `SolverError` that names λ and
the basis. Such a chain would hardly mix, at the full cost of the cap for most
draws.

The check is a cut on a random count. Far from it the verdict is the same
for every seed: 95 of 100 capped trajectories stop the run, and a healthy
run has none. Near it the seed decides: on a noise-free single ZARC at
λ = 1e-12, 240 seeds gave 42 to 74 capped trajectories per chain, and in 5
of them no chain of two exceeded 50, so the run completed, with convergence
warnings, instead of stopping. The count also depends on last bits: with
the same seed it differed by up to 5 between Windows and Linux. Either
outcome reports the problem, as an error or as warnings with
`diagnostics["capped_fraction"]`; which of the two it is, is not
reproducible there.

The chains sample `x / s`, where `s` is the power of two nearest the RMS of the
measured impedance (`diagnostics["sampling_scale"]`), so the sampler sees
numbers of order one in any unit. A power of two scales floating-point numbers
exactly: the same spectrum multiplied by any power of two gives the same draws,
scaled, bit for bit. Another factor (1000 for kΩ) changes the inputs in their
last bit, and the chains then differ by Monte Carlo noise only.

## Band

The band and the posterior mean are computed on the fine output grid
`out_tau` for every basis: each retained draw of the coefficients is turned
into a DRT curve there, by the RBF expansion or, for `PWL`, by hat
interpolation in `ln tau`, and the band edges are the pointwise quantiles of
these curves at `(1 - credible_level) / 2` and `1 - (1 - credible_level) / 2`.
A PWL band thus has `output_tau_density` points per collocation time like an
RBF band; it is not the quantile of the coefficients at the collocation
times, and between two nodes it is not the line through their quantiles.
`lower_bound`, `upper_bound`, `mean` and `result.simple.gamma` share
`out_tau`.

Outside `[1/(2 pi f_max), 1/(2 pi f_min)]` the data do not constrain the DRT
and the band reflects the prior. When the band there is more than 1.5 times
as wide as the widest band inside that window, the run warns and lists the
ratio in `result.warnings`; read the band past the window as unconstrained.

## Chains, seeds and convergence

`n_chains` (default 4) independent chains each store `NMC_sample` draws
(default 750); the first `burn_in` are warmup and are discarded. The default,
`burn_in=None`, is half of the draws (`NMC_sample // 2`), which leaves 375
per chain; `result.options.burn_in` holds the number used, and at least six
draws per chain must remain. The chains are seeded from
`numpy.random.SeedSequence(seed).spawn(n_chains)`, so the same seed repeats
the run bit for bit on the same machine with the same libraries. Intel MKL
(the BLAS of Anaconda's NumPy) repeats its last bits from process to process
only in a conditional numerical reproducibility mode, which it reads from the
environment variable `MKL_CBWR` when NumPy loads it: importing pyDRTtools
before NumPy sets `MKL_CBWR=AUTO` unless the variable is already set. After
`import numpy` the mode cannot change any more; set `MKL_CBWR=AUTO` before
Python starts instead. `diagnostics["blas"]` names the BLAS (and the mode of
MKL), and `diagnostics["blas_repeatable"]` is False, with a `RuntimeWarning`
in `result.warnings`, when MKL runs without the mode, so that the same seed
can give other draws in another process. With `seed=None` a seed is drawn and
recorded in `diagnostics["seed"]`. `parallel=True` runs the chains in worker processes
with the same draws as a sequential run; a script must then start the run
under `if __name__ == "__main__":`. If the processes cannot start, the chains
run one after the other and a `RuntimeWarning` says so. The GUI and
`pyDRTtools batch` always ask for worker processes. MATLAB DRTtools samples
one chain with other defaults, see
[pyDRTtools and DRTtools](../user-guide.md#pydrttools-and-drttools).

`result.diagnostics` reports the rank-normalized split R-hat (`rhat_max`), the
bulk and tail effective sample sizes (`ess_bulk_min`, `ess_tail_min`; the
tail ESS is the smallest at the 5% and 95% quantiles and at the two band
edges), the
number of output rows they leave out (`negligible_rows`, see below), the
Monte Carlo standard error of each band edge, the fraction of rejected
trajectories (`self_transition_fraction`), the mean number of reflections per
trajectory and the run time.

The band is computed and returned unless the chains did not move (see
[near-noiseless spectra](#near-noiseless-spectra)). If R-hat exceeds 1.01, a bulk or
tail ESS is below 100 per chain, or more than 5% of trajectories are rejected
at the cap or for numerical drift, the run emits a `RuntimeWarning` and lists the problem in
`result.warnings` and `result.message`. Run longer chains before interpreting
such a band.

The default 1,500 retained draws are a starting point. On the bundled
example, seed 20240601 gave R-hat 1.0078 on Windows and 1.0103 on Linux.
Over seeds 1 to 60 on Windows, R-hat ranged from 1.0040 to 1.0097 (median
1.0061), and over seeds 1 to 12 on Linux from 1.0047 to 1.0075, so a default
run lies close to the 1.01 at which it warns.
Check the diagnostics for each run. For example, try `NMC_sample=1500`
with `burn_in=None` to retain 750 draws per chain, then check R-hat and
both ESS values again. If many trajectories reach the cap, address that
first. A longer run alone may leave the chains stuck.

### What the band is conditional on

R-hat, the ESS and these warnings tell whether the chains sampled the
posterior well. They do not tell whether the posterior is the right one. The
band is conditional on the choices of the run:

- **the basis**: `rbf_type`, its shape, the collocation grid
  ([`tau_mode`](tau-convention.md#basis-collocation-grid-tau_mode),
  `tau_extension`, `tau_grid`) and the penalty order `der_used`, which
  forms the prior;
- **λ**: selected once by the Simple run (or fixed), then held fixed. The
  band does not include the uncertainty of the λ choice;
- **the noise model**: independent Gaussian errors with the standard
  deviation `sigma_n` you give, or the σ̂ estimated from the residuals
  ([Noise level](#noise-level));
- **the series terms**: `R_inf` and L held at their fitted (MAP) values, or L
  left out or its points discarded, as `induct_used` says; and the data you
  fitted (`data_used`, the frequency range).

Another choice of any of these gives another band, and two bands from the
same data under different choices need not overlap. A converged run with a
narrow band does not show that a peak belongs to a physical process.
Before interpreting a peak, compare runs over these choices, for example
λ/10 and 10λ, a second grid, and the inductance fitted and not fitted.

The run time grows with the number of draws and the number of reflections per
trajectory, which is large for broad bases and nearly unconstrained
posteriors: the bundled spectrum needs about 2000 reflections per trajectory
with the default Gaussian basis. In Python the chains run one after the other
by default, so the speed of a single core sets the time: expect a minute or
more for the default four chains of 750 draws, and time a run on your own
machine before planning a batch. With one process per chain (`parallel=True`,
and always in the GUI and the command line) the wall time is that of one
chain when as many cores are free. A PWL basis is several times faster.

## Near-noiseless spectra

On noiseless or nearly noiseless data the selector can pick a tiny λ (the
lower end 1e-8 of the interval on `tutorial/data/1ZARC_exact.csv`, see below),
so the posterior is nearly
unregularized and every HMC trajectory needs more reflections than
`max_bounces_per_trajectory`. Warmup first draws the travel times and
shortens them, which sometimes frees the chains (check R-hat and the ESS). The
run stops with a `SolverError` when the first chain accepts nothing and 20
trajectories in a row are rejected at a time that warmup can no longer
shorten, or when any chain fails the check after its first 100 trajectories
(see Sampler): seconds instead of minutes. A run whose chains end with an
infinite R-hat or a bulk ESS of 0 raises the same error. The ridge MAP is kept in `exc.details["simple_result"]`, and the GUI
still plots it. Fix λ with `cv_type="custom"` (λ = 1e-6 or larger worked on a
noiseless single ZARC). Supplying `sigma_n` or raising
`max_bounces_per_trajectory` does not help.

A sharp spectrum can stall HMC at an ordinary λ too. On a noise-free single
RC (`tests/fixtures/A_RC_Ohm_Ohm.csv`, Gaussian basis at the
default width, first order), the default sampler takes the rejection
envelope; with `sampler="hmc"` and 4 × 1000 draws:

| λ | HMC | default (rejection), 4 × 5000 draws |
|---|---|---|
| 1 | R-hat 1.005, ESS 1018, 22 s | R-hat 1.001, ESS 8743, 9 s |
| 0.1 | R-hat 1.02, ESS 253–310, about 2.3 minutes | R-hat 1.001, ESS 9382, 8 s |
| 1e-2, 1e-3 | stops after 100 trajectories, about 20 s | R-hat ≤ 1.002, ESS about 9000, 7–9 s |
| 1e-3, cap 1e5 | R-hat 1.02, ESS 319, about 10 minutes | — |

The times include the ridge fit and the bands; the 20 000 rejection draws
themselves take 0.05 s. With HMC a larger λ or a narrower basis helps, and so
does a larger `max_bounces_per_trajectory`, at the cost of time.
Cross-validation picks a λ far below 0.1 on such noise-free data.

The table is on the legacy grid `1/f`, MATLAB's. Besides its ten frequencies
per decade the file has one at `1/(2π τ0)` = 1.5915 Hz, 0.0018 decade from
1.5849 Hz, and every node rule that follows the frequencies doubles that
node. On `1/f` the pair lies at 0.63 s, where the DRT is zero: two nearly
parallel walls, which stall HMC at λ = 1e-2 and 1e-3. On the default grid it
lies on `τ0`, where both coefficients are positive: HMC mixes at 1e-2
(R-hat 1.006, ESS 1259, no capped trajectory, about 110 s) and at 0.1 (R-hat
1.005, ESS 916, 50 s), while the rejection envelope, whose Gaussian block
then holds a nearly unconstrained difference, accepts 5 to 10 % of its
proposals instead of 60 to 70 % (`proposal_acceptance_rate`); its draws stay
exact and independent and the run stays silent, at about ten times the
proposals. Without the extra frequency the default grid accepts 50 to 64 %,
as `1/f` does: the acceptance follows the doubled node, not the slow nodes
or the number of nodes.

Nearly equal frequencies can stall HMC on any grid that follows the
frequencies. Two neighbouring collocation times count as nearly equal when
their step in ln τ is below a tenth of the median step. Since 2.5.4 an HMC
stall error, and the convergence warnings of an HMC run whose trajectories
reached the reflection cap, name the two times and three remedies: a
regular grid of about the same span and size, the same grid without one of
the two times (as `tau_grid`), and the data without one of the two
frequencies. On a custom `tau_grid` the message says that the two times are
on that grid and names the regular grid and the custom grid without one of
the two times. Runs where no trajectory reached the cap do not: on the sharp
RC above, the doubled node lies on the peak and does no harm.

An example is the 65-point spectrum of the inductive-tail checks: a ZARC with
20 µH in series, from 1 MHz to 10 mHz, with the second frequency 0.01 % below
the first. On the default grid:

- Without the inductance, at λ = 1e-2, 95 of the first 100 trajectories of a
  chain reach the cap. λ = 0.1 and 1 do not move the chains either.
- With the inductance, at the selected λ, 61 of 100 reach the cap. At
  λ = 1e-2, a run of 100 draws per chain ends with R-hat 1.30 and a tail ESS
  of 0.

On the regular grid of the message, `tau_grid=np.logspace(-6.8, 2.08, 72)`,
no trajectory reaches the cap with the inductance fitted, λ = 1e-2 and seed 1:
of 3,000 draws per chain, 2,500 remain after warmup and R-hat is 1.001.
Removing one of the two times from the default grid, or one of the two
frequencies from the data, works as well. Each remedy changes the fit, and
which changes it least depends on the spectrum and on λ, so the message does
not rank them. With a default `run_simple`:

- On the sharp RC above, whose doubled node lies on the peak, the regular
  grid moves the peak by 15 % of its height (and selects another λ), the
  data without one of the two frequencies by 1.8 % or 2.3 %, and the
  default grid without one of the two times by 1.7 %.
- On the 65-point spectrum, every remedy moves γ by less than 0.03 % of its
  peak, the regular grid least (0.01 %).

Compare the fit with and without the remedy before relying on either.
pyDRTtools does not merge the two nodes itself: a method does what its name
says, and `tau_mode="1/(2pi f)"` puts one node on each frequency.

### Lower-end fallback in Bayesian runs

A selector that ends on the lower end of `lambda_interval` would put the
chains in the same place. A Bayesian run selects λ in its one Simple run, with
the same `fallback_on_boundary` (default `"auto"`,
[Lower-end fallback](lambda-selection.md#lower-end-fallback)): when `GCV`,
`mGCV`, `rGCV` or `kf` select the lower end and `blocked-kf-1se` selects a
λ that is not smaller, neither on the upper end of its widened grid nor above
`lambda_interval`, the run warns once with a `RuntimeWarning` that names
both methods, keeps that note in `result.warnings`, and samples at the
`blocked-kf-1se` λ. `result.options` keep the requested `cv_type` and
`fallback_on_boundary`; `result.simple.lambda_selection` records
`requested_method`, `effective_method` (`blocked-kf-1se`) and
`fallback_reason`. With the default mGCV on the legacy grid the band of
`tutorial/data/measured/LIB_data.txt` is sampled at λ = 2.5e-4, that of
`data_1.csv` at 1.6e-4 and that of `LIB_data_2.txt` at 1.6e-5, instead of
raising this error at 1e-8. On the default grid mGCV selects inside its
interval on these spectra, and the
[legacy-grid test](lambda-selection.md#the-legacy-grid-test-of-the-default-grid)
falls back as well: the bands are sampled at 1e-3, 4.0e-4 and 1e-5.

On the noise-free `tutorial/data/1ZARC_exact.csv` mGCV ends at 1e-8 too, and
`blocked-kf-1se` widens its grid past the interval and selects 2.5e-14 on
the default grid (6.3e-12 on the legacy grid), where the chains could not
move: `"auto"` keeps λ = 1e-8 with its boundary warning, and the run samples
there once warmup has shortened the trajectories. `fallback_on_boundary=True`
would sample at that λ.
Nothing falls back, and a lower-end λ on which the chains cannot move raises
the error, with `fallback_on_boundary=False`, when λ is fixed with
`cv_type="custom"` (also at 1e-8), when `LC`, `re-im` or `blocked-kf-1se`
selected it, or when the spectrum has fewer than 40 frequencies, too few for
blocked validation (the 39 slowest of every second frequency of
`LIB_data.txt` keep λ = 1e-8 and fail within seconds).

The same error comes from a broad basis at an ordinary λ. A small ε is a broad
basis: with λ about 5e-4 on the bundled example, a trajectory needs 524
reflections at ε 7.2, 2257 at the default ε 3.6, 3840 at ε 3.3 and more than
5000 at ε 3.0 (`shape_control="Shape Factor"`, `coeff=3.0`), or at
`FWHM Coefficient` 0.3 (ε 2.17). At Shape Factor 3.0 a fixed λ of 1e-6 fails
the same way, λ = 1e-2 runs (R-hat 1.01), and so does a narrower basis at the
selected λ (Shape Factor 3.6 or 5.0, R-hat 1.02). The message names λ, how it
was selected, ε, `rbf_type`, `shape_control` and `coeff`.

A message for a basis already narrower than the default (FWHM Coefficient 0.5)
advises a larger fixed λ only.

On a dense grid with a Gaussian basis (ε above about 24, for example more than
about 66 points per decade at the default `coeff`), the basis on the outermost
rows of the output grid is below 1e-16 of its largest value, subnormal or
exactly 0, so γ there is rounding or 0 in every draw. A row is left out of
R-hat and ESS when its largest basis value is at most the machine epsilon
(2.2e-16) times the largest over the output grid; `diagnostics["negligible_rows"]`
counts these rows, and their band is kept as computed. The bundled example
scaled to 1 mΩ at `coeff=3.5` has 140 such rows of the 1716 of its output
grid on the default grid (140 of 1576 on the legacy grid), of which 12 are
exactly 0.

## Noise level

`sigma_n` is a known noise standard deviation in Ω, shared by both parts or
given as `(sigma_re, sigma_im)`. With `sigma_n=None` (default) the noise is
estimated from the ridge residuals and recorded in `diagnostics["sigma_n"]`,
with `diagnostics["sigma_n_estimated"]` set to `True`. The value is a residual
scale (noise plus model misfit): where the model cannot follow the spectrum,
as on a sharp one, the misfit enters it
([Envelope suggestion](lambda-selection.md#envelope-suggestion-gui)):

σ̂ = min(σ_λ, σ_ref), with σ = sqrt(RSS / ν) for each of the two.

σ_λ belongs to the MAP fit at the selected λ. RSS is its residual sum of
squares over the n residuals of the branch(es) used (2N for combined data);
the residuals are not demeaned. ν is the residual degrees of freedom of the
active free set: the coefficients that the constraint holds at 0 absorb no
noise, so only the free ones (`x > 0`, with R and L) count. With S the hat
matrix of the unconstrained ridge fit on the free columns at λ,

ν = n − 2 tr S + tr S²,

kept at 1 or more. Dividing by n instead is biased low.

At a large λ the residuals of the MAP fit are mostly smoothing bias, not
noise, and σ_λ would widen the band many times. σ_ref is therefore the same
estimate from a low-bias reference fit: the nonnegative ridge fit at
λ_ref = min(λ, 1e-6 ‖A_S‖_F² / tr M_S), with A_S and M_S the DRT columns of the
design and penalty matrices (the series columns are left out: the inductance
column 2πf is many decades larger). The reference fit only sets the noise
level; λ and the MAP of the posterior are unchanged. On the two-RC spectrum
above with 0.05 Ω of noise, at λ = 1e-2, σ̂ is 0.07 Ω and the 99 % upper bound
for τ > 10 s stays below 1.5 Ω; from the residuals at λ alone it would
exceed 5 Ω.

σ̂ is floored at 1e-6 times the RMS of the data, so a noise-free spectrum
keeps a finite precision.

## References

- F. Ciucci, C. Chen, Analysis of electrochemical impedance spectroscopy data
  using the distribution of relaxation times: a Bayesian and hierarchical
  Bayesian approach, *Electrochimica Acta* 167 (2015) 439-454.
- M. B. Effat, F. Ciucci, Bayesian and hierarchical Bayesian based
  regularization for deconvolving the distribution of relaxation times from
  electrochemical impedance spectroscopy data, *Electrochimica Acta* 247 (2017)
  1117-1129.
- A. Pakman, L. Paninski, Exact Hamiltonian Monte Carlo for truncated
  multivariate Gaussians, *J. Comput. Graph. Stat.* 23 (2014) 518-542.
