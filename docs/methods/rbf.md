# Bases, shape control and penalties

## Bases

The DRT is expanded as `gamma(ln tau) = sum_m x_m phi_m(ln tau)` with one
basis function per collocation time: by default `tau_m = 1/(2 pi f_m)`, the
characteristic times, continued by 0.8 decade toward slow times, and on the
legacy grid `tau_m = 1/f_m` (Wan et al., 2015); the extra times of any other
extension (`tau_extension`) as well, or the times of a custom grid (`tau_grid`; see
[Extending the collocation grid](tau-convention.md#extending-the-collocation-grid)).
`rbf_type` selects the basis:

| `rbf_type` | `phi(u)`, `u = epsilon * ln(tau/tau_m)` |
| --- | --- |
| `Gaussian` (default) | `exp(-u^2)` |
| `C0 Matern`, `C2 Matern`, `C4 Matern`, `C6 Matern` | Matérn functions of increasing smoothness |
| `Inverse Quadratic` | `1/(1+u^2)` |
| `PWL` | piecewise-linear hat functions on the collocation grid |

DRTtools and pyDRTtools 0.2 also had `Inverse Quadric`, `1/sqrt(1+u^2)`, and
`Cauchy`, `1/(1+abs(u))`. They are not available: selecting one raises
`OptionError`. Their tails decay so slowly that the forward integral over the
whole line diverges, and with the integral cut at `ln(tau/tau_m)` = ±50, as
in 0.2, the fit takes the series resistance into the DRT. On
`tutorial/data/2ZARC1.csv` (R_inf = 10 Ω, noise 0.05 Ω) both returned
R_inf = 0, left residuals of 2.4 and 4.3 Ω, and gave a DRT 44 % and 52 % away
from the exact one, where the bases above are within 9 %.

For `PWL`, `gamma` is the continuous piecewise-linear interpolant of the
coefficients in `ln tau`, and it is zero outside the collocation grid. Each
column of the forward matrix `A` is the integral of its hat function against
the Debye kernel, computed element by element with a 16-point Gauss-Legendre
rule (an element wider than 1 in `ln tau` is split into equal panels), on
ascending and descending grids, evenly spaced or not. Versions before 2.4.1
used a lumped formula instead, the kernel at the node times half the distance
between its neighbours, which differs from the integral by a few per cent at
interior nodes and by more at the two end nodes; PWL results therefore differ
from those of earlier versions.

Every basis, PWL included, reports the DRT on the fine output grid `out_tau`,
in ascending order. `rbf_kernels.basis_matrix(out_tau, tau, epsilon, rbf_type)`
returns the matrix `B` of the basis functions there, with `gamma = B @ x`.

`out_tau` reaches at least half a decade past the first and the last
collocation time, and further when the basis at those times has not decayed
there, so a heavy tail is not cut off at the plot edge. The pad on each side
is `min(max(0.5, x_pad / (epsilon ln 10)), 3)` decades
(`spectrum.fine_tau_grid(tau, density, rbf_type=..., epsilon=...)`), where
`x_pad` is the distance in `u` at which `phi` falls to `exp(-9)` (3 for the
Gaussian, 9 for `C0 Matern`, 11.5, 13.3 and 14.8 for `C2`, `C4` and
`C6 Matern`), or to 1e-2 for the algebraic tail of `Inverse Quadratic`
(`sqrt(99)`). The number of points grows with the span, so the log spacing is
never coarser than that of the half-decade grid. At the default
`FWHM Coefficient` 0.5 on ten points per decade the pads are 0.5 decades for
the Gaussian (unchanged) and 1.30, 0.69, 0.57 and 0.52 decades for
`C0`, `C2`, `C4` and `C6 Matern`, and 1.0 decade for `Inverse Quadratic`;
a broader Gaussian (a smaller `coeff` or Shape Factor) gets a wider pad too.
PWL, zero outside the collocation grid, keeps half a decade. Versions before
2.4.1 used half a decade for every basis.

A basis narrower than the grid spacing (a large `coeff`) also adds points:
the log spacing of `out_tau` is at most a fifth of the basis FWHM
(`spectrum.MIN_POINTS_PER_FWHM`), up to `spectrum.MAX_OUTPUT_TAU_POINTS`
(100 000) points with a warning. The default `coeff=0.5` makes the FWHM two
grid steps, so its ten points per frequency already hold 20 per FWHM and the
grid is unchanged. 2.4.1 kept `output_tau_density` points per frequency
whatever the basis: at `coeff=20` they stepped over the Gaussians and the area
of the returned DRT of a 50 Ω RC came out 23.3 Ω.

The forward integral of an RBF runs over the whole line of
`x = ln(tau/tau_m)`. pyDRTtools 0.2 cut it to `[-50, 50]` for every basis,
which matters for `Inverse Quadratic` only.

The tails of `Inverse Quadratic` still take up part of the series resistance:
on the bundled example (R_inf = 10 Ω) it reports 9.57 Ω, where `Gaussian`
gives 10.00 Ω. Read R_inf from a fit with a fast-decaying basis.

## Shape control

`coeff` sets the width of the RBFs (PWL has no width). Its meaning depends on
`shape_control`:

- `"FWHM Coefficient"` (default): the full width at half maximum of the basis
  is the mean spacing of `ln tau` divided by `coeff`. The shape factor is
  `epsilon = coeff * FWHM_phi / mean(abs(diff(ln tau)))`, where `tau` is the
  collocation grid of the run and `FWHM_phi` is the full width at half maximum
  of `phi` in `u` (`2 sqrt(ln 2)` for the Gaussian). The default `coeff=0.5`
  therefore adapts to the grid: to the spacing of the frequencies on the
  grids of `tau_mode`, extended or not, and to the spacing of a custom
  `tau_grid`.
- `"Shape Factor"`: `coeff` is `epsilon` itself.

The same number therefore defines different models in the two modes.

A model can have an improper posterior: if a direction of the coefficients changes
neither the fit nor the penalty, the ridge problem has no unique solution.
This happens with Gaussians too broad for the collocation grid, which the
data and the penalty cannot tell apart to working precision: at ten
frequencies per decade, a `FWHM Coefficient` of about 0.22 or less, or a
`Shape Factor` of about 1.5 or less, and on a closely spaced spectrum, whose
default grid gains many slow nodes at its step, at larger values too. The
check scales the rows and columns of `[A; M]` to unit max-abs and counts
singular values at or below `max(m, n) * eps * s_max` as null, before any λ
selection. A Bayesian run, which samples the posterior, then raises
`EISInputError` and names the remedy. A Simple or peak run, which reports the
ridge solution only, completes with one `RuntimeWarning` that names the
remedy too: the penalty of a smooth basis is positive definite, so an
unconstrained direction adds a DRT of roundoff size, and nonnegative
coefficients of nonnegative bases cannot grow along it without bound. The
DRT is determined (reversing the rows of such a spectrum changes it by
about 1e-15 of its peak); its coefficients, `mu` and `Sigma_inv` are not.
PWL, whose first- and second-order penalties vanish on constant and linear
DRTs, raises in every run. An ill-conditioned but proper model only warns.

## Penalties

`der_used` selects the regularization `lambda * x.T @ M @ x`:

- `"0th order"` (`"zeroth order"` is accepted): the integral of `gamma^2`
  over `ln tau`, the L2 norm of the DRT, as the 0th-order penalty of MATLAB
  DRTtools. `M` is the Gram matrix `M_ij = integral phi_i(u) phi_j(u) du` of
  the basis, `u = ln tau`, in closed form for every RBF: for the Gaussian
  `sqrt(pi/2) exp(-a^2/2) / epsilon`, with `a = epsilon ln(tau_i/tau_j)`,
  for `C0 Matern` `(1 + |a|) exp(-|a|) / epsilon`, and for
  `Inverse Quadratic` `2 pi / ((4 + a^2) epsilon)`.
- `"1st order"` (default) and `"2nd order"`: the integral of the squared first
  or second derivative of `gamma` over `ln tau`. The Gram matrices are computed
  analytically for each basis. The second derivative of `C0 Matern` is not
  square-integrable, so `"2nd order"` is rejected for it.
- `"coefficient identity"` (`M = I`): penalizes the coefficients themselves.
  It is not a function norm, because the coefficients depend on the basis and
  the grid: on an even grid the Gaussian Gram matrix of `"0th order"` has
  `sqrt(pi/2) / epsilon` on its diagonal and couples neighbouring
  coefficients, so the two penalties differ by more than a scale of λ.
  `rbf_kernels.assemble_M_0(tau)`, called without `epsilon` and `rbf_type`,
  still returns this identity.

`pyDRTtools batch --help` lists `"0th order"`, `"1st order"` and
`"2nd order"` (`options.DERIVATIVE_OPTIONS`), and the GUI's **Derivative
Order** shows them as `0th-order`, `1st-order` and `2nd-order`; every options
class and `--der-used` accept `"coefficient identity"` as well. A Bayesian run takes
the three function norms and rejects the identity
([Bayesian](bayesian.md)); BHT takes the identity only with
`legacy_prior=True` ([BHT](bht.md)).

For `PWL`, all three penalties are integrals over `ln tau` too. `"0th order"`
is the exact integral of the squared interpolant, the mass matrix
`(h/6) [[2, 1], [1, 2]]` for each element of width `h` in `ln tau`.
`"1st order"` is
the exact integral of the squared slope of the interpolant:
`(1/h) [[1, -1], [-1, 1]]` for each element of width `h` in `ln tau`.
`"2nd order"` is the three-point second difference at each interior node,
squared and weighted by the cell of that node, half the sum of the widths of
its two elements; it approximates the integral of the squared second
derivative. The same λ therefore smooths alike on a finer, a coarser or an
uneven grid. Versions before 2.4.1 summed the squared differences without
these weights (and doubled the two end rows of the second difference): on an
even grid of spacing `h` the first-order matrix is `h` times the earlier one,
so a first-order PWL λ of an earlier version corresponds to λ / `h` here
(`h` = 0.23 at ten points per decade).

## References

- M. Saccoccio, T. H. Wan, C. Chen, F. Ciucci, Optimal regularization in
  distribution of relaxation times applied to electrochemical impedance
  spectroscopy: ridge and lasso regression methods - a theoretical and
  experimental study, *Electrochimica Acta* 147 (2014) 470-482.
- T. H. Wan, M. Saccoccio, C. Chen, F. Ciucci, Influence of the discretization
  methods on the distribution of relaxation times deconvolution: implementing
  radial basis functions with DRTtools, *Electrochimica Acta* 184 (2015) 483-499.
