"""One frozen result dataclass per run method.

The run implementations return these objects and :mod:`pyDRTtools.api` returns them directly.
Array fields are read-only and mapping fields are read-only proxies (values nested inside them are not).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from .options import data_parts
from .validation import readonly

if TYPE_CHECKING:
    from .lambda_selection import LambdaSelection
    from .options import BayesianOptions, BHTOptions, PeakOptions, RidgeOptions

METHOD_SIMPLE = "simple"
METHOD_BAYESIAN = "bayesian"
METHOD_BHT_CONSISTENCY = "bht_consistency"
METHOD_PEAK_ANALYSIS = "peak_analysis"
# Other accepted spellings of the method labels ("credit", "BHT", "peak").
_METHOD_ALIASES = {
    "credit": METHOD_BAYESIAN,
    "bht": METHOD_BHT_CONSISTENCY,
    "peak": METHOD_PEAK_ANALYSIS,
}

# The keys of SimpleResult.window_fractions: extrapolated_fraction (window 1/(2 pi f)), then extension_fraction
# (window 1/f), each fast then slow.
WINDOW_FRACTION_KEYS = tuple(
    f"{name}_{window}_{side}"
    for name, window in (("extrapolated_fraction", "1/(2πf)"), ("extension_fraction", "1/f"))
    for side in ("fast", "slow")
)

# The columns of PeakAnalysisResult.peak_table, named as in the peak table of DRTtools, plus the peak area and the
# origin of the seed of each peak.
PEAK_TABLE_COLUMNS = (
    "peak_number",
    "peak_height_ohm",
    "mu_ln_tau",
    "sigma_ln_tau",
    "tau_peak_s",
    "characteristic_frequency_peak_hz",
    "peak_area_ohm",
    "seed_origin",
)
# The seed_origin of a peak: a maximum of the ridge DRT that passed the detection thresholds, or the residual that
# the earlier components left.
SEED_ON_DRT_MAXIMUM = "drt_maximum"
SEED_ON_RESIDUAL = "residual"


def normalize_method(name) -> str:
    """Return the canonical name of a run-method label such as ``"BHT"`` or ``"peak"``."""
    normalized = str(name).strip().lower().replace("-", "_")
    return _METHOD_ALIASES.get(normalized, normalized)


@dataclass(frozen=True, kw_only=True, eq=False)
class _Result:
    status: str = "ok"
    message: str = ""
    warnings: tuple[str, ...] = ()
    # Unit of every impedance-valued field (and of the DRT): the EIS_object's impedance_unit, "Ω" by default.
    impedance_unit: str = "Ω"

    def __post_init__(self) -> None:
        for f in fields(self):
            object.__setattr__(self, f.name, readonly(getattr(self, f.name)))

    @property
    def ridge(self) -> SimpleResult | None:
        """The ridge (Simple) result the run was built on, or ``None`` for a BHT run, which has none."""
        return getattr(self, "simple", None)

    def __getstate__(self) -> dict:
        # Mapping proxies cannot be pickled or deep-copied; store the dicts they wrap.
        return {k: dict(v) if isinstance(v, MappingProxyType) else v for k, v in self.__dict__.items()}

    def __setstate__(self, state) -> None:
        # Copied and unpickled arrays come back writeable and dicts unwrapped.
        self.__dict__.update(state)
        self.__post_init__()


@dataclass(frozen=True, kw_only=True)
class GridSensitivity:
    """The grid comparison of a ridge run: the run against a refit on its grid continued past both ends.

    The refit keeps the lambda, the noise model and the basis width (epsilon) of the run and differs from it only
    by the basis functions added past the ends (:func:`pyDRTtools.grid_diagnostics.grid_sensitivity`). Pairs are
    ordered ``(fast, slow)`` or ``(run, refit)``.

    Attributes
    ----------
    decades : tuple of float
        ``(fast, slow)`` decades added to the grid of the run, at most up to ``MAX_TAU_EXTENSION_DECADES``.
    tau_extension : tuple of float
        ``tau_extension`` of the refit: that of the run plus ``decades``.
    grid_ends : tuple of float
        Fastest and slowest collocation time of the run.
    lambda_value, epsilon : float
        Regularization parameter and RBF shape factor of the run and of the refit (epsilon 0 for PWL).
    moved_fraction : tuple of float
        ``(fast, slow)`` shares of the refit's polarization resistance carried by basis functions centred faster
        than ``grid_ends[0]`` and slower than ``grid_ends[1]``: 0 when the refit is the fit of the run.
    moved_resistance : tuple of float
        The same, in the impedance unit: ``moved_fraction`` times the polarization resistance of the refit (the
        integral of its ``gamma`` over ``ln tau``).
    resistance, inductance : tuple of float
        ``R_inf`` and ``L`` of the run and of the refit, NaN where the fitted part does not determine them.
    rss_ratio : float
        Weighted residual sum of squares of the refit over that of the run (at most about 1: the refit can only
        add freedom).
    fast_peak_tau : float or None
        The fastest maximum of the run's ``gamma`` within ``edge_peak_reach`` of the fastest collocation time, with
        a prominence of at least ``GRID_CHECK_PEAK_MIN_PROMINENCE`` of the largest ``gamma`` (an end value
        included); ``None`` without one.
    refit_peak_tau : float or None
        The maximum of the refit nearest to ``fast_peak_tau`` (same prominence rule); ``None`` without either.
    peak_shift_decades : float or None
        ``|log10(refit_peak_tau / fast_peak_tau)|``; ``None`` without either.
    level : {"warning", "note"} or None
        The grade of the fast end: ``"warning"`` from ``moved_fraction[0] >= GRID_CHECK_WARN_FRACTION``, or from
        ``GRID_CHECK_NOTE_FRACTION`` with a peak shift above ``GRID_CHECK_PEAK_SHIFT_DECADES``; ``"note"`` from
        ``GRID_CHECK_NOTE_FRACTION`` alone; else ``None``. On a grid of the run that reaches ``1/(2 pi f_max)``
        (``grid_diagnostics.reaches_band_limit``) a ``"warning"`` is graded ``"note"``: the refit moves that
        resistance beyond the measured band, traded against ``R_inf``, which does not show a grid too short. The slow
        end is reported, never graded.
    fast_peak_share : float or None
        Share of the run's polarization resistance from the fast end of ``out_tau`` to the first valley slower than
        ``fast_peak_tau``: the resistance that peak stands for. ``None`` without ``fast_peak_tau``. At the band limit
        the note calls the peak unresolved from ``grid_diagnostics.BAND_LIMIT_PEAK_MIN_SHARE``.
    """

    decades: tuple[float, float]
    tau_extension: tuple[float, float]
    grid_ends: tuple[float, float]
    lambda_value: float
    epsilon: float
    moved_fraction: tuple[float, float]
    moved_resistance: tuple[float, float]
    resistance: tuple[float, float]
    inductance: tuple[float, float]
    rss_ratio: float
    fast_peak_tau: float | None = None
    refit_peak_tau: float | None = None
    peak_shift_decades: float | None = None
    level: str | None = None
    fast_peak_share: float | None = None


@dataclass(frozen=True)
class GridComparison:
    """Two ridge runs on two grids, returned by :func:`pyDRTtools.api.compare_grids`.

    Attributes
    ----------
    base : SimpleResult
        The run with the options as given.
    extended : SimpleResult
        The same options at the lambda of ``base`` (``cv_type="custom"``) on its grid continued past both ends, with
        ``grid_check=False``: its ``grid_sensitivity`` is ``None``, and it has no grid comparison note or warning.
    sensitivity : GridSensitivity
        The comparison of ``extended`` against ``base``.
    """

    base: SimpleResult
    extended: SimpleResult
    sensitivity: GridSensitivity


@dataclass(frozen=True, kw_only=True, eq=False)
class SimpleResult(_Result):
    """Ridge (Tikhonov) DRT returned by ``api.run_simple``.

    Attributes
    ----------
    options : RidgeOptions
        Options of the run.
    frequency : numpy.ndarray
        Input frequencies.
    tau : numpy.ndarray
        Collocation times, one per entry of ``x``: ``1/(2 pi frequency)``
        with ``options.tau_mode="1/(2pi f)"`` (the default) or ``1/frequency``
        with ``"1/f"``, continued past both ends at the mean log spacing by
        ``options.tau_extension`` (0.8 decade toward slow times by default),
        or ``options.tau_grid``, so it can differ in length from
        ``frequency``.
    out_tau, gamma : numpy.ndarray
        Output relaxation times and the recovered DRT.
    z_real_fit, z_imag_fit : numpy.ndarray
        Fitted real and signed imaginary impedance; NaN for the part that
        contains an undetermined series element (see below).
    residual_real, residual_imag : numpy.ndarray
        Fit minus data; NaN where the fit is.
    resistance, inductance : float
        Series resistance and inductance. The imaginary part does not
        determine R_inf, nor the real part L: ``resistance`` is NaN for
        ``data_used="Im Data"``, and ``inductance`` for ``"Re Data"`` with
        ``induct_used=1``. ``inductance`` is 0 for a model without one
        (``induct_used`` 0 or 2).
    lambda_value : float
        Regularization parameter used.
    lambda_selection : LambdaSelection
        Selector, scanned grid and scores, and boundary flag.
    discarded_inductive_points : int
        Points dropped at the high-frequency end by ``induct_used=2``
        (:func:`pyDRTtools.pretreatment.discard_high_freq_inductive`); 0
        otherwise.
    relative_residual : float
        ``||fit - data|| / ||data||`` over the parts that
        ``options.data_used`` fits and the points in ``frequency``: the
        relative impedance residual. It is shown, never judged: noise sets
        its floor, and a small one does not validate a model.
    x : numpy.ndarray
        DRT coefficients without the series R/L entries.
    x_map : numpy.ndarray
        The full nonnegative MAP coefficient vector: the ``N_RL`` series
        L/R entries, then ``x``.
    mu, Sigma_inv : numpy.ndarray
        Gaussian posterior mean and precision of the full coefficient vector.
    mu_numerator : numpy.ndarray
        Linear term of that Gaussian, ``Sigma_inv @ mu = mu_numerator``.
    epsilon : float
        RBF shape factor.
    N_RL : int
        Leading coefficient columns reserved for R and L.
    A_re, A_im, M : numpy.ndarray
        Padded discretization and regularization matrices.
    b_re, b_im : numpy.ndarray
        Real and imaginary data.
    noise_diagnostics : mapping
        Noise model (branch weights, sigma and its source). A sigma whose
        source is ``"estimated"`` is a residual scale (noise plus model
        misfit), not a pure noise estimate.
    edge_peak : bool
        Whether ``gamma`` has a peak within two basis FWHM, at most a
        quarter of the grid span, of the first or last collocation time, or
        has not decayed at the fastest one (``edge_level``), which a warning
        reports with the ``tau_extension`` to try, or for a fast end on a grid
        that reaches ``1/(2 pi f_max)`` with the reason why none helps
        (:mod:`pyDRTtools.grid_diagnostics`).
    edge_level : tuple of float
        ``(fast, slow)`` end shares: the DRT coefficient (for PWL, the DRT
        value) of the fastest and of the slowest collocation time over the
        largest DRT coefficient; ``(0, 0)`` without a positive one. A fast
        share of at least ``grid_diagnostics.EDGE_LEVEL_MIN_FRACTION`` sets
        ``edge_peak``; the slow share is reported only, as a diffusion or
        blocking tail legitimately ends high there.
    suggested_tau_extension : tuple of float or None
        That ``tau_extension``, ``(fast, slow)`` decades, which moves each end
        with an edge peak, and a fast end that the grid comparison grades
        ``"warning"``, one decade out (a fast end of the ``1/f`` grid extended
        by less than ``grid_diagnostics.ANGULAR_GAP_DECADES``, 0.8, to 0.8,
        which reaches ``1/(2 pi f_max)``). On a grid that reaches
        ``1/(2 pi f_max)`` already (``grid_diagnostics.reaches_band_limit``:
        the default grid, ``tau_mode="1/(2pi f)"``, ``1/f`` extended by 0.8
        decades or more) a flagged fast end adds nothing, since a longer grid
        would trade the process against ``R_inf``; only a flagged slow end is
        extended there. ``None`` when nothing changes: without a flagged end
        that can move, on a custom ``tau_grid`` or when the extension is at
        its limit. The GUI offers it on the Extend τ grid button; it is never
        applied by itself.
    extrapolated_fraction : tuple of float
        ``(fast, slow)`` fractions of the polarization resistance carried by
        basis functions centred faster than ``1/(2 pi f_max)`` and slower than
        ``1/(2 pi f_min)``. A fraction above
        ``grid_diagnostics.EXTRAPOLATED_FRACTION_THRESHOLD`` raises a warning,
        except the slow one on the default grid (``tau_mode="1/(2pi f)"``,
        ``tau_extension=(0, 0.8)``) and on the legacy grid (``"1/f"``,
        ``(0, 0)``), which is reported in ``notes``. Labelled ``1/(2πf)`` in summaries and
        exports.
    extension_fraction : tuple of float
        The same ``(fast, slow)`` fractions outside ``[1/f_max, 1/f_min]``,
        the measured grid ``tau = 1/f``: the share carried by the basis
        functions that ``options.tau_extension`` or ``tau_mode="1/(2pi f)"``
        placed there, ``(0, 0)`` on the legacy grid. On the default grid the
        fast entry is the share between ``1/(2 pi f_max)`` and ``1/f_max``.
        It raises no warning. Labelled ``1/f`` in summaries and
        exports.
    lambda_sensitivity : mapping or None
        ``{"lambda": (lambda/10, lambda, 10 lambda), "R_inf": (...), "L": (...),
        "peaks": (...), "peak_neighbours": ..., "peak_shift_decades": ...,
        "unstable_peaks": ...}``: the series resistance, inductance and peak
        times of the prepared ridge system re-solved at a tenth and ten times
        ``lambda_value`` (no re-assembly), and the stability of the peaks of
        the selected-lambda fit (``grid_diagnostics.peak_stability``). Each
        unstable peak, one that moves by more than
        ``grid_diagnostics.LAMBDA_SENSITIVITY_PEAK_SHIFT_DECADES`` or
        vanishes, adds a note. Computed for every run; ``None`` only when one
        of the two solves fails, which a note says. When
        ``options.tau_extension`` is neither ``(0, 0)`` nor, on the default
        ``tau_mode``, the default ``(0, 0.8)``, when ``options.tau_grid`` is
        set or when ``edge_peak`` is set, a ``CollocationGridWarning`` reports an
        ``R_inf`` spread above
        ``grid_diagnostics.LAMBDA_SENSITIVITY_R_INF_FRACTION`` of the
        polarization resistance (the integral of ``gamma`` over ``ln tau``).
    grid_sensitivity : GridSensitivity or None
        The grid comparison: the run re-solved at its lambda and epsilon on
        its grid continued by ``grid_diagnostics.GRID_CHECK_DECADES`` on
        each side. A fast end graded ``"warning"`` raises a
        ``CollocationGridWarning`` (folded into the edge-peak warning when
        that fired) and sets ``suggested_tau_extension``; ``"note"`` adds a
        note. On a grid that reaches ``1/(2 pi f_max)`` the fast end grades
        at most ``"note"``. ``None`` with ``options.grid_check=False``, on a custom
        ``tau_grid``, at the extension limit on both sides, or when the
        shape control would change epsilon (with a note saying so).
    status, message, warnings
        ``"ok"``, empty, and any warning raised for the result (such as a
        lambda on the interval boundary).
    notes : tuple of str
        Observations about the spectrum that are not warnings, logged at
        INFO and listed in the GUI run details; empty by default. On the
        default and on the legacy grid, a slow ``extrapolated_fraction`` above the threshold is
        a note, not a warning: either grid already reaches 0.8 decades past
        ``1/(2 pi f_min)``, so the mass there points to a diffusion or
        blocking element (such as a Warburg element or a CPE) rather than to
        a grid too short. The note quotes the slow ``extrapolated_fraction``
        and ``extension_fraction``. On any other grid the same mass raises
        a ``CollocationGridWarning``. A peak of ``gamma`` that the lambda
        sensitivity finds unstable is a note too. A Bayesian or peak result
        reads the notes from its ``simple`` result.
    """

    method: ClassVar[str] = METHOD_SIMPLE

    @property
    def ridge(self) -> SimpleResult:
        """This result: a Simple run is its own ridge result."""
        return self

    @property
    def relative_residual(self) -> float:
        """``||fit - data|| / ||data||`` over the fitted parts (see the class docstring)."""
        residual = np.concatenate(data_parts(self.options.data_used, self.residual_real, self.residual_imag))
        scale = np.linalg.norm(np.concatenate(data_parts(self.options.data_used, self.b_re, self.b_im)))
        return float(np.linalg.norm(residual) / scale) if scale > 0.0 else float("nan")

    def lambda_summary(self) -> str:
        """Return which rule selected lambda and how the DRT peaks change between lambda/10, lambda and 10 lambda.

        The first sentence is :meth:`~pyDRTtools.lambda_selection.LambdaSelection.describe`: lambda and the
        method that selected it and, after a lower-end fallback, that the requested method fell back, with both
        names and the fallback reason. The second is
        :func:`~pyDRTtools.grid_diagnostics.lambda_sensitivity_summary` of ``lambda_sensitivity``: the number
        of peaks at each of the three lambdas and the unstable peaks. The batch command line prints it for every
        item; a Bayesian or peak result gives it as ``result.ridge.lambda_summary()``.
        """
        from .grid_diagnostics import lambda_sensitivity_summary  # grid_diagnostics imports this module

        return f"{self.lambda_selection.describe()} {lambda_sensitivity_summary(self.lambda_sensitivity)}"

    def window_fractions(self) -> dict[str, float]:
        """``extrapolated_fraction`` and ``extension_fraction`` by side, keyed with their windows ``1/(2πf)`` and ``1/f``.

        The keys are the column names of the summaries and exports.
        """
        values = (*self.extrapolated_fraction, *self.extension_fraction)
        return {key: float(value) for key, value in zip(WINDOW_FRACTION_KEYS, values, strict=True)}

    options: RidgeOptions
    frequency: np.ndarray
    tau: np.ndarray
    out_tau: np.ndarray
    gamma: np.ndarray
    z_real_fit: np.ndarray
    z_imag_fit: np.ndarray
    residual_real: np.ndarray
    residual_imag: np.ndarray
    resistance: float
    inductance: float
    lambda_value: float
    lambda_selection: LambdaSelection
    x: np.ndarray
    x_map: np.ndarray
    mu: np.ndarray
    mu_numerator: np.ndarray
    Sigma_inv: np.ndarray
    epsilon: float
    N_RL: int
    A_re: np.ndarray
    A_im: np.ndarray
    M: np.ndarray
    b_re: np.ndarray
    b_im: np.ndarray
    noise_diagnostics: dict
    edge_peak: bool = False
    edge_level: tuple[float, float] = (float("nan"), float("nan"))
    suggested_tau_extension: tuple[float, float] | None = None
    extrapolated_fraction: tuple[float, float] = (float("nan"), float("nan"))
    extension_fraction: tuple[float, float] = (float("nan"), float("nan"))
    lambda_sensitivity: dict | None = None
    grid_sensitivity: GridSensitivity | None = None
    notes: tuple[str, ...] = ()
    discarded_inductive_points: int = 0


@dataclass(frozen=True, kw_only=True, eq=False)
class BayesianResult(_Result):
    """Credible band returned by ``api.run_bayesian``.

    The series R/L are held at their MAP values ``simple.x_map[:N_RL]``; the
    gamma coefficients are sampled from the ridge posterior conditioned on
    them and truncated to gamma >= 0.

    Attributes
    ----------
    options : BayesianOptions
        Options of the run.
    simple : SimpleResult
        The ridge MAP, its fit and the lambda the posterior was sampled at.
    out_tau, mean, lower_bound, upper_bound : numpy.ndarray
        Output relaxation times, posterior mean and credible band of the DRT.
    mu_gamma, Sigma_inv_gamma, Sigma_gamma : numpy.ndarray
        Mean, precision and covariance of the untruncated gamma posterior
        conditioned on the MAP series R/L.
    Xs_gamma_chains : numpy.ndarray
        Draws with shape ``(chain, gamma_coordinate, draw)``, burn-in included.
    diagnostics : mapping
        ``sampler`` (``"rejection"`` or ``"hmc"``), ``proposal_acceptance_rate``
        (draws per rejection proposal, burn-in included, the pilot excluded;
        NaN for HMC), ``pilot_accepted`` (of the 256 pilot proposals of
        ``sampler="auto"``; ``None`` without a pilot), ``n_chains``,
        ``draws_per_chain`` (retained), ``seed``,
        ``rhat_max``, ``ess_bulk_min``, ``ess_tail_min`` (over the rows where the
        basis is not negligible; the tail ESS also covers the band edges), ``negligible_rows``, ``lower_bound_mcse``,
        ``upper_bound_mcse``, ``self_transition_fraction`` (the share of
        rejected HMC trajectories), ``capped_fraction`` (the share rejected
        at the reflection cap), ``drift_rejection_fraction`` (the share
        rejected for roundoff), ``bounces_per_trajectory``,
        ``trajectory_time`` (per chain, the value warmup ended with),
        ``random_trajectory_time`` (per chain, whether the retained draws drew
        their travel time), ``relative_jitter``, ``sampling_scale`` (the
        power of two by which the chains scale the impedance), ``sigma_n``,
        ``sigma_n_estimated``, ``blas`` (the BLAS, and the mode of MKL),
        ``blas_repeatable`` (False when MKL runs without its reproducibility
        mode) and ``runtime_s``.
    status, message, warnings
        ``"ok"``; a one-line summary; convergence warnings. The band is
        returned regardless of the warnings.
    """

    method: ClassVar[str] = METHOD_BAYESIAN

    options: BayesianOptions
    simple: SimpleResult
    out_tau: np.ndarray
    mean: np.ndarray
    lower_bound: np.ndarray
    upper_bound: np.ndarray
    mu_gamma: np.ndarray
    Sigma_inv_gamma: np.ndarray
    Sigma_gamma: np.ndarray
    Xs_gamma_chains: np.ndarray
    diagnostics: dict


@dataclass(frozen=True, kw_only=True, eq=False)
class BHTConsistencyResult(_Result):
    """BHT scores returned by ``api.run_bht_consistency``.

    Optimizer failures are not exceptions: they give ``status="failed"``, the
    reason in ``message``, NaN scores and NaN arrays. The scores of an
    ``"ok"`` run are finite and lie between 0 and 1.

    Attributes
    ----------
    options : BHTOptions
        Options of the run.
    frequency, tau : numpy.ndarray
        Input frequencies and collocation times, as ``options.tau_mode``,
        ``options.tau_extension`` or ``options.tau_grid`` sets them: by
        default ``1/frequency``, the legacy grid, which BHT uses although
        the ridge runs default to ``1/(2 pi frequency)`` (see
        :class:`~pyDRTtools.options.BHTOptions`).
    scores : mapping
        ``s_res``, ``s_mu``, ``s_HD`` and ``s_JSD`` of both branches.
    errors : tuple of str
        Error of the failed branch fit; empty on an ``"ok"`` run.
    optimizer_diagnostics : mapping
        Deterministic start ``theta_0`` and per-branch optimizer summaries.
        ``sigma_lambda_limit_status`` of a branch is the outcome of the fit
        with ``sigma_lambda`` at the upper end of the search:
        ``"at_limit"`` when that fit is not worse, so the data do not bound
        ``sigma_lambda`` and that fit is returned; ``"interior"`` when it
        converged and is worse, so the data bound ``sigma_lambda``;
        ``"undetermined"`` when it did not converge from any start, in which
        case the fit inside the search is returned and the run warns.
        ``sigma_lambda_at_limit`` is True when the fit returned has
        ``sigma_lambda`` at the upper end of the search, that is when the
        status is ``"at_limit"``.
    epsilon : float
        RBF shape factor.
    A_re, A_im, A_H_re, A_H_im, M_temp, M, b_re, b_im : numpy.ndarray
        Discretization, regularization and data arrays.
    z_real_fit, z_imag_fit, cov_Z_re, cov_Z_im : numpy.ndarray
        Regressed impedance of each branch and its variance.
    resistance, resistance_var, inductance, inductance_var : float
        Series resistance R_inf and inductance L_0 and their variances, named as
        on :class:`SimpleResult`.
    mu_Z_DRT_re, mu_Z_DRT_im, cov_Z_DRT_re, cov_Z_DRT_im : numpy.ndarray
        DRT part of each branch.
    mu_Z_H_re, mu_Z_H_im, cov_Z_H_re, cov_Z_H_im : numpy.ndarray
        Hilbert-transform predictions.
    sigma_n_re, sigma_n_im : float
        Fitted noise levels.
    theta_re, theta_im : numpy.ndarray
        Fitted hyperparameters ``(sigma_n, sigma_beta, sigma_lambda)`` of each
        branch; ``sigma_n`` is ``theta[0]``. ``sigma_lambda`` at six decades
        above the centre of the search means that the data do not bound it
        (``optimizer_diagnostics[branch]["sigma_lambda_at_limit"]``).
    mu_gamma_re, mu_gamma_im, out_tau, mu_gamma_fine_re, mu_gamma_fine_im : numpy.ndarray
        Branch coefficients and their curves on ``out_tau``.
    mu_Z_H_re_agm, mu_Z_H_im_agm, band_re_agm, band_im_agm, res_H_re, res_H_im : numpy.ndarray
        Hilbert fits with R_inf/L_0, their one-sigma bands and residuals.
    status, message, warnings
        ``"ok"`` or ``"failed"`` and why.
    """

    method: ClassVar[str] = METHOD_BHT_CONSISTENCY

    options: BHTOptions
    frequency: np.ndarray
    tau: np.ndarray
    scores: dict
    errors: tuple[str, ...]
    optimizer_diagnostics: dict
    epsilon: float
    A_re: np.ndarray
    A_im: np.ndarray
    A_H_re: np.ndarray
    A_H_im: np.ndarray
    b_re: np.ndarray
    b_im: np.ndarray
    M_temp: np.ndarray
    M: np.ndarray
    z_real_fit: np.ndarray
    z_imag_fit: np.ndarray
    cov_Z_re: np.ndarray
    cov_Z_im: np.ndarray
    resistance: float
    resistance_var: float
    inductance: float
    inductance_var: float
    mu_Z_DRT_re: np.ndarray
    mu_Z_DRT_im: np.ndarray
    cov_Z_DRT_re: np.ndarray
    cov_Z_DRT_im: np.ndarray
    mu_Z_H_re: np.ndarray
    mu_Z_H_im: np.ndarray
    cov_Z_H_re: np.ndarray
    cov_Z_H_im: np.ndarray
    sigma_n_re: float
    sigma_n_im: float
    theta_re: np.ndarray
    theta_im: np.ndarray
    mu_gamma_re: np.ndarray
    mu_gamma_im: np.ndarray
    out_tau: np.ndarray
    mu_gamma_fine_re: np.ndarray
    mu_gamma_fine_im: np.ndarray
    mu_Z_H_re_agm: np.ndarray
    mu_Z_H_im_agm: np.ndarray
    band_re_agm: np.ndarray
    band_im_agm: np.ndarray
    res_H_re: np.ndarray
    res_H_im: np.ndarray


@dataclass(frozen=True, kw_only=True, eq=False)
class PeakAnalysisResult(_Result):
    """Gaussian peak fit returned by ``api.run_peak_analysis``.

    Attributes
    ----------
    options : PeakOptions
        Options of the run.
    simple : SimpleResult
        The ridge DRT the peaks were fitted to.
    gamma_fit_tot : numpy.ndarray
        Total fitted DRT on ``simple.out_tau``, the sum of ``component_curves``.
    component_curves : numpy.ndarray
        Fitted component curves on ``simple.out_tau``, shape
        ``(N_peaks, out_tau.size)``, one row per component in the order of
        ``component_centers_log_tau``.
    column_headings : list of str
        Component names ``Gaussian_k``, one per row of ``component_curves``;
        the column names of the peak export.
    candidates, selected_candidates : tuple of PeakCandidate
        Maxima of the DRT that pass the detection thresholds, and the seeds
        of the sequential fit in increasing-tau order: maxima of the running
        residual, or its largest positive value where a shoulder has none.
        The ``basin_bounds`` of a seed are the centre bounds of its fit.
    component_seed_origins : tuple of str
        Where each component was seeded, in the order of
        ``component_centers_log_tau``: ``"drt_maximum"``
        (:data:`SEED_ON_DRT_MAXIMUM`) on one of ``candidates`` not taken by an
        earlier seed, a maximum that the ridge DRT itself shows, or
        ``"residual"`` (:data:`SEED_ON_RESIDUAL`) anywhere else on the
        residual of the earlier components.
    component_centers_log_tau, component_amplitudes, component_widths_log_tau : numpy.ndarray
        The fitted parameters: centres (increasing natural-log tau), heights
        ``sigma_f**2`` and log-tau standard deviations.
    optimizer_diagnostics : mapping
        ``sequential_status`` (one least-squares status per component) and
        ``sequential_evaluations``; ``joint_status``, ``joint_message`` and
        ``joint_evaluations`` of the joint refinement, ``None`` in separate mode.
    relative_l2_error : float
        Norm of ``gamma_fit_tot - simple.gamma`` over the norm of
        ``simple.gamma``: how closely the Gaussians reproduce the ridge DRT,
        not whether they are the processes of the cell.
    status, message, warnings
        ``"ok"``, empty, and nonfatal fit warnings.

    The fitted peaks are tabulated by :meth:`peak_table`.
    """

    method: ClassVar[str] = METHOD_PEAK_ANALYSIS

    options: PeakOptions
    simple: SimpleResult
    gamma_fit_tot: np.ndarray
    component_curves: np.ndarray
    column_headings: list
    candidates: tuple
    selected_candidates: tuple
    component_seed_origins: tuple
    component_centers_log_tau: np.ndarray
    component_amplitudes: np.ndarray
    component_widths_log_tau: np.ndarray
    optimizer_diagnostics: dict
    relative_l2_error: float

    def peak_table(self) -> dict[str, np.ndarray]:
        """The fitted peaks, one per row, numbered by increasing tau: the columns :data:`PEAK_TABLE_COLUMNS`.

        ``mu_ln_tau`` and ``sigma_ln_tau`` are the centre and the standard deviation of the Gaussian in
        ln(tau / 1 s), ``peak_height_ohm`` its height, ``tau_peak_s = exp(mu_ln_tau)``,
        ``characteristic_frequency_peak_hz = 1 / (2 pi tau_peak_s)`` and ``peak_area_ohm =
        peak_height_ohm * sigma_ln_tau * sqrt(2 pi)``, the resistance of the peak. ``seed_origin`` is the
        :attr:`component_seed_origins` entry of the peak, ``"drt_maximum"`` or ``"residual"``. The keys are the
        column names of the peak table of the exports, as in DRTtools, plus the area and the seed origin.
        """
        mu = np.asarray(self.component_centers_log_tau, dtype=float)
        order = np.argsort(mu, kind="stable")
        mu = mu[order]
        height = np.asarray(self.component_amplitudes, dtype=float)[order]
        sigma = np.asarray(self.component_widths_log_tau, dtype=float)[order]
        tau = np.exp(mu)
        columns = (
            np.arange(1, mu.size + 1),
            height,
            mu,
            sigma,
            tau,
            1.0 / (2.0 * np.pi * tau),
            height * sigma * np.sqrt(2.0 * np.pi),
            np.asarray(self.component_seed_origins, dtype=str)[order],
        )
        return dict(zip(PEAK_TABLE_COLUMNS, columns, strict=True))


@dataclass(frozen=True, kw_only=True)
class BatchItemResult:
    """Outcome of one input of :func:`pyDRTtools.api.run_batch`.

    Attributes
    ----------
    input : str
        Source path or input label.
    method : str
        Canonical method name.
    status : {"succeeded", "failed"}
        A BHT result with ``status="failed"`` is a failed item that keeps its result.
    result : SimpleResult, BayesianResult, BHTConsistencyResult or None
        Result of the item, if any.
    error, exception_type : str or None
        Failure message and exception class name.
    warnings : tuple of str
        Texts of the warnings that pyDRTtools raised while the item ran, also of a
        failed item, whatever the warning filters show; a warning that they turn
        into an error is the item's error instead.
    imaginary, imaginary_source : str or None
        Imaginary convention applied to the input and where it came from, as
        :class:`~pyDRTtools.spectrum.EIS_object` records them; ``None`` when
        the input could not be read.
    impedance_unit : str or None
        Unit of the impedance of the input after reading, as
        :attr:`~pyDRTtools.spectrum.EIS_object.impedance_unit` records it
        ("Ω", or an area-specific unit such as "Ω cm²"), also for an item
        that failed after reading; ``None`` when the input could not be read.
    """

    input: str
    method: str
    status: str
    result: Any | None = None
    error: str | None = None
    exception_type: str | None = None
    warnings: tuple[str, ...] = ()
    imaginary: str | None = None
    imaginary_source: str | None = None
    impedance_unit: str | None = None


@dataclass(frozen=True)
class BatchResult:
    """Ordered item outcomes returned by :func:`pyDRTtools.api.run_batch`.

    Attributes
    ----------
    items : tuple of BatchItemResult
        One outcome per input, in order.
    options : RidgeOptions, BayesianOptions, BHTOptions or None
        Options every item was run with; :func:`~pyDRTtools.batch.export_batch`
        records them for an item that failed without a result.
    """

    items: tuple[BatchItemResult, ...]
    options: Any | None = None

    @property
    def total(self) -> int:
        """Number of attempted inputs."""
        return len(self.items)

    @property
    def succeeded(self) -> int:
        """Number of successful inputs."""
        return sum(item.status == "succeeded" for item in self.items)

    @property
    def failed(self) -> int:
        """Number of failed inputs."""
        return self.total - self.succeeded


__all__ = [
    "SimpleResult",
    "BayesianResult",
    "BHTConsistencyResult",
    "PeakAnalysisResult",
    "GridSensitivity",
    "GridComparison",
    "BatchItemResult",
    "BatchResult",
]
