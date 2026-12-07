"""Ridge system assembly, noise model, solve and Gaussian posterior moments.

Every function takes validated options (:class:`~pyDRTtools.options.RidgeOptions`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import rbf_kernels, ridge_nnls
from .exceptions import EISInputError, SolverError
from .linalg_utils import cholesky, one_blas_thread, require_psd, symmetrize
from .options import COMBINED, IM_DATA, RE_DATA, DataUsed, RBFType, data_parts
from .run_warnings import warn_in_run
from .spectrum import fine_tau_grid, resolve_collocation_tau

# Above this condition number of the equilibrated [A_w; M] the DRT is fragile.
ILL_CONDITION_THRESHOLD = 1.0 / np.sqrt(np.finfo(float).eps)
# An estimated noise SD is at least this fraction of the RMS response.
SIGMA_FLOOR_FRACTION = 1e-6
# The low-bias reference lambda of the noise estimate, relative to ||A_S||_F^2 / tr M_S.
REFERENCE_LAMBDA_FRACTION = 1e-6


@dataclass(frozen=True)
class PreparedRidgeSystem:
    """Padded matrices ``A_re``, ``A_im``, ``M`` (series R/L columns first), the response and the grids."""

    epsilon: float
    A_re: np.ndarray
    A_im: np.ndarray
    M: np.ndarray
    b_re: np.ndarray
    b_im: np.ndarray
    N_RL: int
    tau: np.ndarray
    tau_fine: np.ndarray
    rbf_type: RBFType
    data_used: DataUsed
    induct_used: int


@dataclass(frozen=True)
class RidgeNoiseModel:
    """Normalized branch weights ``w`` and posterior precision scale ``q_bar`` of one ridge likelihood."""

    sigma_re: float | None
    sigma_im: float | None
    q_re: float | None
    q_im: float | None
    q_bar: float | None
    w_re: float
    w_im: float
    source: str

    def diagnostics(self, data_used: DataUsed) -> dict:
        """Return the noise model as a plain dict, with ``data_used``."""
        return {"data_used": data_used, **{k: getattr(self, k) for k in self.__dataclass_fields__}}


@dataclass(frozen=True)
class SolvedPreparedRidge:
    """Ridge solution at one lambda with its fit, residuals, Gaussian posterior moments and noise model.

    ``hat_trace`` is ``n - dof`` when the noise is estimated, ``dof = n - 2 tr S + tr S^2`` being the residual
    degrees of freedom of the ridge fit on the free (``x > 0``) coefficients, else 0.
    ``x_map`` is the full nonnegative MAP vector (series L/R columns first) and ``mu_numerator`` the
    linear term of the Gaussian posterior, ``Sigma_inv @ mu = mu_numerator``.
    """

    lambda_value: float
    inductance: float
    resistance: float
    x: np.ndarray
    x_map: np.ndarray
    out_tau: np.ndarray
    gamma: np.ndarray
    mu: np.ndarray
    mu_numerator: np.ndarray
    Sigma_inv: np.ndarray
    z_real_fit: np.ndarray
    z_imag_fit: np.ndarray
    residual_real: np.ndarray
    residual_imag: np.ndarray
    noise: RidgeNoiseModel
    hat_trace: float


def ridge_noise_model(data_used: DataUsed, sigma_n, *, b_re=None, b_im=None, res_re=None, res_im=None, hat_trace=0.0):
    """Return the normalized likelihood weights and the noise precision.

    Combined tuple noise uses ``q_bar=(q_re+q_im)/2`` and ``w=q/q_bar``; scalar
    and estimated shared noise keep unit weights. Single-branch fits use unit
    weight and the noise of their branch. ``sigma_n=None`` with residuals
    estimates the noise as ``sqrt(RSS / max(n - hat_trace, 1))`` (with a
    data-scale floor), ``hat_trace`` being the degrees of freedom the fit absorbs.
    :func:`solve_prepared_ridge` estimates the noise itself and passes it here as a scalar.
    """
    sigma_re = sigma_im = None
    if sigma_n is None and res_re is not None:
        if data_used == COMBINED:
            sigma_re = sigma_im = _residual_sd_with_floor(
                np.concatenate([res_re, res_im]), np.concatenate([b_re, b_im]), hat_trace
            )
        elif data_used == RE_DATA:
            sigma_re = _residual_sd_with_floor(res_re, b_re, hat_trace)
        else:
            sigma_im = _residual_sd_with_floor(res_im, b_im, hat_trace)
    elif isinstance(sigma_n, tuple):
        sigma_re, sigma_im = sigma_n
    elif sigma_n is not None:
        sigma_re = sigma_im = sigma_n
    if data_used == RE_DATA:
        sigma_im = None
    elif data_used == IM_DATA:
        sigma_re = None
    q_re = None if sigma_re is None else 1.0 / sigma_re**2
    q_im = None if sigma_im is None else 1.0 / sigma_im**2
    if any(q is not None and not np.isfinite(q) for q in (q_re, q_im)):
        raise ValueError("sigma_n produces a non-finite noise precision; use a less extreme positive value.")
    source = "estimated" if sigma_n is None else "supplied"
    if data_used == RE_DATA:
        return RidgeNoiseModel(sigma_re, None, q_re, None, q_re, 1.0, 0.0, source)
    if data_used == IM_DATA:
        return RidgeNoiseModel(None, sigma_im, None, q_im, q_im, 0.0, 1.0, source)
    if q_re is None or q_im is None:
        return RidgeNoiseModel(sigma_re, sigma_im, q_re, q_im, None, 1.0, 1.0, source)
    q_bar = 0.5 * (q_re + q_im)
    if not np.isfinite(q_bar):
        raise ValueError("sigma_n produces a non-finite combined noise precision.")
    return RidgeNoiseModel(sigma_re, sigma_im, q_re, q_im, q_bar, q_re / q_bar, q_im / q_bar, source)


def _residual_sd_with_floor(residuals, observations, hat_trace) -> float:
    """Return ``sqrt(RSS / max(n - hat_trace, 1))`` floored at ``1e-6 * rms(y)`` (finite for a near-exact fit).

    The residuals are not demeaned: a constant residual is misfit, not a nuisance offset.
    """
    residuals = np.asarray(residuals, dtype=float).ravel()
    observations = np.asarray(observations, dtype=float).ravel()
    # The fit absorbs n - dof < n degrees of freedom, so RSS/n would be biased low. With more
    # coefficients than residuals and a tiny lambda, the dof round to 0; keep one degree of freedom.
    sigma = np.sqrt(float(np.dot(residuals, residuals)) / max(residuals.size - hat_trace, 1.0))
    obs_scale = np.linalg.norm(observations) / np.sqrt(observations.size)
    # An all-zero response has no unit scale; keep one conventional floor for it.
    sigma_floor = SIGMA_FLOOR_FRACTION * obs_scale if obs_scale > 0.0 else np.finfo(float).eps
    return max(sigma, sigma_floor)


def _free_set_dof(A_w, M_root, lambda_value, x) -> float:
    """Return the residual degrees of freedom ``n - 2 tr S + tr S^2`` of the ridge fit on the free set ``x > 0``.

    Coefficients at the bound ``x = 0`` are held fixed by the constraint and absorb no degrees of freedom;
    ``S`` is the unconstrained ridge hat matrix of the free columns, so ``E||(I - S) y||^2 = sigma^2 tr (I - S)^2``
    for pure noise. With no free coefficient the fit is zero and every row is a residual.
    """
    n = A_w.shape[0]
    free = np.flatnonzero(x > 0.0)
    if free.size == 0:
        return float(n)
    B_J, _ = ridge_nnls.hat_factors(A_w[:, free], M_root[:, free], lambda_value)
    tr_S = float(np.einsum("ij,ij->", B_J, B_J))
    tr_S2 = float(np.sum(np.square(B_J.T @ B_J)))
    return max(float(n) - 2.0 * tr_S + tr_S2, 1.0)


def _estimate_sigma(prepared, noise, M_root, lambda_value, x) -> tuple[float, float]:
    """Return the shared noise estimate and ``n - dof``, the degrees of freedom the fit at ``lambda_value`` absorbs.

    The estimate is the smaller of the residual SD at ``lambda_value`` and at a low-bias reference
    ``lambda_ref = min(lambda_value, 1e-6 ||A_S||_F^2 / tr M_S)`` over the penalized DRT columns ``S``,
    each with its free-set degrees of freedom. At a large lambda the smoothing bias of the fit, not
    the noise, dominates the residuals and would inflate sigma (and the credible bands) many times.
    The series L/R columns are excluded from ``S``: the inductance column ``2 pi f`` is many decades
    larger than the DRT columns and would push ``lambda_ref`` above every useful lambda.
    """
    weighted = weighted_branches(prepared, noise)
    A_w = np.vstack(data_parts(prepared.data_used, *weighted[:2]))
    b_w = np.concatenate([np.ravel(part) for part in data_parts(prepared.data_used, *weighted[2:])])
    n = b_w.size
    dof = _free_set_dof(A_w, M_root, lambda_value, x)
    sigma = _residual_sd_with_floor(A_w @ x - b_w, b_w, n - dof)
    N_RL = prepared.N_RL
    norm_A_S_sq = float(np.sum(np.square(A_w[:, N_RL:])))
    tr_M_S = max(float(np.trace(prepared.M[N_RL:, N_RL:])), 1e-30)
    lambda_ref = min(lambda_value, REFERENCE_LAMBDA_FRACTION * norm_A_S_sq / tr_M_S)
    if lambda_ref < lambda_value:
        x_ref = solve_ridge_nnls(*weighted, M_root, lambda_ref, prepared.data_used)
        dof_ref = _free_set_dof(A_w, M_root, lambda_ref, x_ref)
        sigma = min(sigma, _residual_sd_with_floor(A_w @ x_ref - b_w, b_w, n - dof_ref))
    return sigma, n - dof


def weighted_branches(prepared: PreparedRidgeSystem, noise: RidgeNoiseModel):
    """Return ``(A_re, A_im, b_re, b_im)`` scaled by the square roots of the branch weights."""
    w_re, w_im = np.sqrt(noise.w_re), np.sqrt(noise.w_im)
    return w_re * prepared.A_re, w_im * prepared.A_im, w_re * prepared.b_re, w_im * prepared.b_im


def require_proper_posterior(prepared: PreparedRidgeSystem, options, *, point_estimate: bool = False) -> None:
    """Raise ``EISInputError`` unless ``null(A_w) ∩ null(M) = {0}``, i.e. the posterior is proper.

    The rows of ``[A_w; M]`` and then its columns are scaled to unit max-abs so
    the rank is unit independent. Singular values at or below
    ``max(m, n) * eps * s_max``, the roundoff of the decomposition, are null:
    smaller values are rounding noise, and a rule that read them would accept or
    reject the same spectrum by its last bits. A basis too broad for the grid is
    rejected by this rule too, since the data and the regularizer cannot tell its
    coefficients apart. A poorly conditioned full-rank system warns.

    With ``point_estimate`` (the Simple and peak runs, which report the ridge
    solution only) a smooth basis too broad for the grid warns instead: its
    penalty is positive definite, so a direction left unconstrained to working
    precision adds a DRT of roundoff size, and the nonnegative coefficients of
    the nonnegative bases cannot grow along it unbounded. The DRT is determined;
    its coefficients and the Gaussian posterior are not. PWL, whose 1st and
    2nd order penalties vanish on constant and linear DRTs, still raises.
    """
    A_re, A_im, _, _ = weighted_branches(prepared, ridge_noise_model(prepared.data_used, options.sigma_n))
    stacked = np.vstack([*data_parts(prepared.data_used, A_re, A_im), prepared.M])
    row_scale = np.max(np.abs(stacked), axis=1)
    stacked = stacked[row_scale > 0.0] / row_scale[row_scale > 0.0, None]
    column_scale = np.max(np.abs(stacked), axis=0) if stacked.size else np.zeros(stacked.shape[1])
    stacked[:, column_scale > 0.0] /= column_scale[column_scale > 0.0]
    n = stacked.shape[1]
    s = np.linalg.svd(stacked, compute_uv=False) if stacked.size else np.zeros(0)
    largest = float(s[0]) if s.size else 0.0
    rank = int(np.count_nonzero(s > max(stacked.shape) * np.finfo(float).eps * largest))
    if rank < n:
        if options.rbf_type == "PWL":
            hint = "use the other data branch, or a different regularization order"
        elif options.shape_control == "Shape Factor":
            hint = f"the shape factor {options.coeff:g} is too broad for this grid; use a larger value or the FWHM Coefficient"
        else:
            hint = f"use a FWHM coefficient larger than {options.coeff:g} (effective epsilon {prepared.epsilon:g})"
        unconstrained = (
            f"the active data and the {options.der_used} regularizer leave {n - rank} of {n} directions "
            "unconstrained to working precision"
        )
        if not point_estimate or options.rbf_type == "PWL":
            raise EISInputError(
                f"{unconstrained[0].upper()}{unconstrained[1:]}, so the ridge posterior is improper; {hint}. "
                "No setting was changed automatically."
            )
        warn_in_run(
            f"The ridge system is ill conditioned: {unconstrained}. The DRT is determined to roundoff, its "
            f"coefficients and their Gaussian posterior are not, and a Bayesian run refuses this model; {hint}."
        )
        return
    if s[-1] == 0.0 or largest / s[-1] > ILL_CONDITION_THRESHOLD:
        warn_in_run(
            f"The ridge system is ill conditioned (condition number above {ILL_CONDITION_THRESHOLD:g}); "
            "interpret the DRT with care."
        )


def prepare_ridge_system(entry, options) -> PreparedRidgeSystem:
    """Assemble the padded discretization and regularization matrices of one entry.

    The collocation grid is :func:`~pyDRTtools.spectrum.resolve_collocation_tau`: ``options.tau_grid``, or the
    nodes of ``options.tau_mode`` continued past both ends by ``options.tau_extension``.
    The FWHM Coefficient converts to epsilon through the log spacing of that grid.
    """
    rbf_type, data_used, induct_used = options.rbf_type, options.data_used, options.induct_used
    tau = resolve_collocation_tau(entry, options)
    epsilon = rbf_kernels.compute_epsilon(tau, options.coeff, rbf_type, options.shape_control)
    A_re_temp, A_im_temp = rbf_kernels.assemble_A_re_im(entry.freq, tau, epsilon, rbf_type)
    M_temp = rbf_kernels.assemble_regularization_M(tau, epsilon, rbf_type, options.der_used)

    # Leading columns: the series inductance (imaginary part only), then the resistance (real part only).
    inductance, resistance = induct_used == 1 and data_used != RE_DATA, data_used != IM_DATA
    N_RL = int(inductance) + int(resistance)
    shape = (entry.freq.shape[0], A_re_temp.shape[1] + N_RL)
    A_re, A_im = np.zeros(shape), np.zeros(shape)
    A_re[:, N_RL:], A_im[:, N_RL:] = A_re_temp, A_im_temp
    if inductance:
        A_im[:, 0] = 2 * np.pi * entry.freq
    if resistance:
        A_re[:, N_RL - 1] = 1

    return PreparedRidgeSystem(
        epsilon=epsilon,
        A_re=A_re,
        A_im=A_im,
        M=rbf_kernels.pad_regularization_M(M_temp, N_RL),
        b_re=entry.Z_exp.real,
        b_im=entry.Z_exp.imag,
        N_RL=N_RL,
        tau=tau,
        tau_fine=fine_tau_grid(tau, options.output_tau_density, rbf_type=rbf_type, epsilon=epsilon),
        rbf_type=rbf_type,
        data_used=data_used,
        induct_used=induct_used,
    )


def solve_ridge_nnls(A_re, A_im, b_re, b_im, M_root, lambda_value, data_used) -> np.ndarray:
    """Solve the ridge QP with every coefficient (DRT, series R and L) nonnegative, in units of ``max|b| = 1``.

    ``M_root`` is :func:`pyDRTtools.ridge_nnls.penalty_root` of the penalty
    matrix. The solution is positively homogeneous in the response, so it is
    unit independent while the solver works on a bounded problem.
    """
    A = np.vstack(data_parts(data_used, A_re, A_im))
    b = np.concatenate([np.ravel(part) for part in data_parts(data_used, b_re, b_im)])
    response_scale = float(np.max(np.abs(b)))
    if not np.isfinite(response_scale) or response_scale == 0.0:
        response_scale = 1.0
    return response_scale * ridge_nnls.solve_ridge(A, b / response_scale, M_root, lambda_value)


def solve_prepared_ridge(prepared: PreparedRidgeSystem, lambda_value, sigma_n=None):
    """Solve the ridge QP at ``lambda_value`` and form the Gaussian posterior moments.

    A series element that the fitted part cannot determine (R_inf of an
    ``Im Data`` fit, a requested L of a ``Re Data`` fit) is NaN, and so are
    the fit and residual of the other part, which depend on it.
    """
    with one_blas_thread():  # as in the lambda scan, so that the result does not depend on the thread count
        return _solve_prepared_ridge(prepared, lambda_value, sigma_n)


def _solve_prepared_ridge(prepared, lambda_value, sigma_n):
    noise = ridge_noise_model(prepared.data_used, sigma_n)
    M_root = ridge_nnls.penalty_root(prepared.M)
    x = solve_ridge_nnls(*weighted_branches(prepared, noise), M_root, lambda_value, prepared.data_used)

    A_re, A_im, b_re, b_im = prepared.A_re, prepared.A_im, prepared.b_re, prepared.b_im
    mu_Z_re, mu_Z_im = A_re @ x, A_im @ x
    res_re, res_im = mu_Z_re - b_re, mu_Z_im - b_im
    # A single-branch fit has weight 0 on the unused branch, so one formula covers every data_used.
    gram = noise.w_re * (A_re.T @ A_re) + noise.w_im * (A_im.T @ A_im)
    precision = gram + lambda_value * prepared.M
    hat_trace = 0.0
    if sigma_n is None and np.all(np.isfinite(precision)):
        # The weights of estimated noise are 1, so the shared estimate keeps them; x and lambda stay unchanged.
        sigma, hat_trace = _estimate_sigma(prepared, noise, M_root, lambda_value, x)
        noise = replace(ridge_noise_model(prepared.data_used, sigma), source="estimated")
    else:
        noise = ridge_noise_model(prepared.data_used, sigma_n, b_re=b_re, b_im=b_im, res_re=res_re, res_im=res_im)
    Sigma_inv = noise.q_bar * precision
    mu_numerator = noise.q_bar * (noise.w_re * (A_re.T @ b_re) + noise.w_im * (A_im.T @ b_im))
    if not np.all(np.isfinite(Sigma_inv)):
        raise SolverError("The ridge posterior precision is not finite.")
    Sigma_inv = symmetrize(Sigma_inv)

    # One factorization of the equilibrated precision is the PD certificate
    # and the solve; only a repaired precision is checked for indefiniteness.
    factorization = cholesky(Sigma_inv, name="ridge posterior precision", nearest_pd=True, equilibrate=True)
    if factorization.repair > 0.0:
        try:
            require_psd(Sigma_inv, name="ridge posterior precision", equilibrate=True)
        except ValueError as exc:
            raise SolverError(f"{exc} No numerical repair was applied.") from None
    mu = factorization.solve(mu_numerator)

    # Leading coefficients: L when fitted, then R when fitted (prepare_ridge_system).
    N_RL, data_used = prepared.N_RL, prepared.data_used
    L_value = x[0] if N_RL == 2 or (N_RL == 1 and data_used == IM_DATA) else 0.0
    R_value = x[N_RL - 1] if N_RL == 2 or (N_RL == 1 and data_used != IM_DATA) else 0.0
    # The model has R_inf, and L when induct_used is 1. A series element that the fitted part does not determine
    # is unknown, not 0, and so is the fit of the other part, which contains it.
    if data_used == IM_DATA:
        R_value, mu_Z_re, res_re = np.nan, np.full_like(mu_Z_re, np.nan), np.full_like(res_re, np.nan)
    elif data_used == RE_DATA and prepared.induct_used == 1:
        L_value, mu_Z_im, res_im = np.nan, np.full_like(mu_Z_im, np.nan), np.full_like(res_im, np.nan)
    out_tau_vec, gamma = rbf_kernels.x_to_gamma(
        x[N_RL:], prepared.tau_fine, prepared.tau, prepared.epsilon, prepared.rbf_type
    )

    return SolvedPreparedRidge(
        lambda_value=lambda_value,
        inductance=L_value,
        resistance=R_value,
        x=x[N_RL:],
        x_map=x,
        out_tau=out_tau_vec,
        gamma=gamma,
        mu=mu,
        mu_numerator=mu_numerator,
        Sigma_inv=factorization.matrix_used,
        z_real_fit=mu_Z_re,
        z_imag_fit=mu_Z_im,
        residual_real=res_re,
        residual_imag=res_im,
        noise=noise,
        hat_trace=hat_trace,
    )
