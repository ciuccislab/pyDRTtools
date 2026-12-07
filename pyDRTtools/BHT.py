"""
Bayesian Hilbert transform (BHT) of electrochemical impedance data.

Reference:
    J. Liu, T. H. Wan, F. Ciucci, A Bayesian view on the Hilbert transform and the Kramers-Kronig transform of electrochemical impedance data: Probabilistic estimates and quality scores, Electrochimica Acta. 357 (2020) 136864.
"""

import logging
from math import log, pi

import numpy as np
import scipy.linalg
from scipy.optimize import minimize
from scipy.special import expit, ndtri

from .exceptions import SolverError
from .linalg_utils import cholesky, symmetrize
from .progress import report_progress

logger = logging.getLogger(__name__)

# The hyperparameters are optimized over unconstrained u, log(theta / scale) = center + _LOG_HALF_RANGE * tanh(u):
# at most six decades on either side of the unit-free center of the branch.
_LOG_HALF_RANGE = 6.0 * np.log(10.0)
# Four extra deterministic starts of every fit besides u = 0: the first unscrambled Halton points
# (bases 2, 3, 5) mapped to [-0.8, 0.8]^3.
_HALTON_POINTS = np.array([[1 / 2, 1 / 3, 1 / 5], [1 / 4, 2 / 3, 2 / 5], [3 / 4, 1 / 9, 3 / 5], [1 / 8, 4 / 9, 4 / 5]])
_EXTRA_STARTS = 1.6 * _HALTON_POINTS - 0.8
# Lower bound on sigma_n relative to the RMS of the data the evidence sees: ten times below the ~0.1 % accuracy
# of impedance analysers, so it never binds on measured data, but keeps the evidence finite on noise-free data.
NOISE_FLOOR = 1e-4
# Large finite penalty returned when the NMLL cannot be evaluated; a finite
# value keeps gradient-based optimizers stable, unlike inf or an exception.
_NMLL_PENALTY = 1e10
# Two NMLL values closer than this, relative to max(1, |NMLL|), are a tie: the optimizer stops on ftol = 1e-12, so a
# difference of 1e-10 between the limit fit and the best start is round-off, not evidence that one is better.
_NMLL_TIE_RTOL = 1e-9
# A part whose DRT and Hilbert-transform means are both below this fraction of |Z| carries no relaxation signal (a
# pure resistance, R_inf takes it all): its shape scores would compare round-off with round-off and are unavailable.
NO_SIGNAL_RTOL = 1e-8

# Jensen-Shannon Monte Carlo. Each expectation of the JSD is averaged over the same seeded antithetic
# standard normal draws [z, -z], so the score is deterministic and never touches the global RNG. The draws are
# stratified, one per probability interval [i / n, (i + 1) / n): on the smooth bounded integrand this keeps the
# error below 1e-4 for any width ratio, where plain draws leave about 2e-3.
_JSD_SEED = 0
_JSD_DRAWS = 4096
# Rows per block, so the n x 2 * _JSD_DRAWS work arrays stay a few megabytes.
_JSD_BLOCK = 64
# Above this |log p - log q| the term expit(-|Delta|) * log(1 + e^|Delta|) is below 1e-15.
_JSD_DELTA_CUTOFF = 40.0


def _jsd_standard_draws():
    strata = np.arange(_JSD_DRAWS) + np.random.default_rng(_JSD_SEED).random(_JSD_DRAWS)
    z = ndtri(strata / _JSD_DRAWS)
    return np.concatenate((z, -z))


def _jsd_integrand(delta):
    """ln 2 minus the binary entropy of p / (p + q), from Delta = log p - log q: nonnegative, at most ln 2."""
    a = np.abs(delta)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        tail = np.where(a < _JSD_DELTA_CUTOFF, expit(-a) * np.logaddexp(0.0, a), 0.0)
        return np.log(2.0) - expit(a) * np.logaddexp(0.0, -a) - tail


def _jsd_expectation(mu_a, sigma_a, mu_b, sigma_b, z):
    """Mean of the integrand at x = mu_a + sigma_a z, with log a(x) - log b(x) formed in log space."""
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        u = ((mu_a - mu_b) / sigma_b)[:, None] + (sigma_a / sigma_b)[:, None] * z[None, :]
        delta = 0.5 * (u * u - z * z) + (np.log(sigma_b) - np.log(sigma_a))[:, None]
        # NaN only from opposite infinities: the Gaussians are separated beyond double range.
        delta = np.where(np.isnan(delta), np.inf, delta)
    return _jsd_integrand(delta).mean(axis=1)


def _compute_jsd_monte_carlo(mu_P, sigma_P, mu_Q, sigma_Q):
    """JSD = (E_P[h(Delta)] + E_Q[h(Delta)]) / 2 for every Gaussian pair, h the integrand above."""
    z = _jsd_standard_draws()
    values = np.empty(mu_P.size)
    for start in range(0, mu_P.size, _JSD_BLOCK):
        rows = slice(start, start + _JSD_BLOCK)
        P, Q = (mu_P[rows], sigma_P[rows]), (mu_Q[rows], sigma_Q[rows])
        values[rows] = 0.5 * (_jsd_expectation(*P, *Q, z) + _jsd_expectation(*Q, *P, z))
    return np.clip(values, 0.0, np.log(2.0))


def _marginals(mu_P, Sigma_P, mu_Q, Sigma_Q):
    """Means and variances of both families, the regular components and the identical point masses."""
    mu_P = np.atleast_1d(np.asarray(mu_P, dtype=float))
    mu_Q = np.atleast_1d(np.asarray(mu_Q, dtype=float))
    var_P = np.maximum(np.diag(np.atleast_2d(Sigma_P)), 0.0)
    var_Q = np.maximum(np.diag(np.atleast_2d(Sigma_Q)), 0.0)
    same_point_mass = (var_P == 0.0) & (var_Q == 0.0) & (mu_P == mu_Q)
    return mu_P, var_P, mu_Q, var_Q, (var_P > 0.0) & (var_Q > 0.0), same_point_mass


def compute_JSD(mu_P, Sigma_P, mu_Q, Sigma_Q):
    """Jensen-Shannon divergence between the univariate Gaussian marginals of two families.

    Parameters
    ----------
    mu_P, mu_Q : array-like
        Mean vectors.
    Sigma_P, Sigma_Q : array-like
        Covariance matrices; only their diagonals are used.

    Returns
    -------
    numpy.ndarray
        One divergence per component, at most log 2. A zero variance is a point
        mass: identical point masses have divergence 0, every other pair
        involving one has log 2. Two Gaussians are compared by deterministic
        seeded Monte Carlo of the log density ratio.
    """
    mu_P, var_P, mu_Q, var_Q, regular, same = _marginals(mu_P, Sigma_P, mu_Q, Sigma_Q)
    out_JSD = np.where(same, 0.0, np.log(2.0))
    out_JSD[regular] = _compute_jsd_monte_carlo(
        mu_P[regular], np.sqrt(var_P[regular]), mu_Q[regular], np.sqrt(var_Q[regular])
    )
    return out_JSD


def compute_SHD(mu_P, Sigma_P, mu_Q, Sigma_Q):
    """Squared Hellinger distance between the univariate Gaussian marginals of two families.

    Parameters
    ----------
    mu_P, mu_Q : array-like
        Mean vectors.
    Sigma_P, Sigma_Q : array-like
        Covariance matrices; only their diagonals are used.

    Returns
    -------
    numpy.ndarray
        One distance in [0, 1] per component; point masses give 0 when identical, else 1.
    """
    mu_P, var_P, mu_Q, var_Q, regular, same = _marginals(mu_P, Sigma_P, mu_Q, Sigma_Q)
    out_SHD = np.where(same, 0.0, 1.0)
    sigma_P = np.sqrt(var_P[regular])
    sigma_Q = np.sqrt(var_Q[regular])
    sigma_scale = np.maximum(sigma_P, sigma_Q)
    ratio = np.minimum(sigma_P, sigma_Q) / sigma_scale
    sum_scaled_variance = 1.0 + ratio**2
    # Equation (38), normalized so that large or tiny variances cannot overflow.
    with np.errstate(over="ignore", under="ignore"):
        standardized_delta = (mu_P[regular] - mu_Q[regular]) / sigma_scale
        out_SHD[regular] = 1.0 - np.sqrt(2.0 * ratio / sum_scaled_variance) * np.exp(
            -0.25 * standardized_delta**2 / sum_scaled_variance
        )
    return np.clip(out_SHD, 0.0, 1.0)


def compute_res_score(res, band):
    """Fractions of residuals inside the 1, 2 and 3 sigma bands.

    Parameters
    ----------
    res : array-like
        Residuals.
    band : array-like
        One-sigma band, same shape as ``res``.

    Returns
    -------
    numpy.ndarray
        The three fractions.
    """
    res = np.asarray(res, dtype=float)
    band = np.asarray(band, dtype=float)
    sigma = np.arange(1.0, 4.0)[:, None]
    with np.errstate(over="ignore"):
        return np.mean(np.abs(res)[None, :] <= sigma * band[None, :], axis=1)


def _precisions(theta, A, M):
    """Prior precision W, equation (18), and posterior precision K_agm, (21b), of one branch."""
    sigma_n, sigma_beta, sigma_lambda = theta
    W = 1 / (sigma_beta**2) * np.eye(A.shape[1]) + 1 / (sigma_lambda**2) * M
    return W, 1 / (sigma_n**2) * A.T @ A + W


def _half_log_det(factorization):
    """0.5 * log|matrix| of an equilibrated factorization of ``D @ matrix @ D``."""
    return np.sum(np.log(np.diag(factorization.factor))) - np.sum(np.log(factorization.scale))


def NMLL_fct(theta, Z, A, M):
    """Negative marginal log-likelihood of one BHT branch, equation (32).

    Parameters
    ----------
    theta : array-like
        ``(sigma_n, sigma_beta, sigma_lambda)``.
    Z : numpy.ndarray
        Data the evidence sees: the projected branch, or the branch itself with the legacy prior.
    A : numpy.ndarray
        Matching design matrix of the coefficients under the Gaussian prior.
    M : numpy.ndarray
        Regularization matrix of those coefficients.

    Returns
    -------
    float
    """
    sigma_n, _, _ = theta
    N_freqs = A.shape[0]
    W, K_agm = _precisions(theta, A, M)
    # Equilibrated factors: the prior and data terms of K_agm can differ by many decades.
    fac_W = cholesky(W, name="BHT prior precision", nearest_pd=True, equilibrate=True)
    fac_agm = cholesky(K_agm, name="BHT posterior precision", nearest_pd=True, equilibrate=True)
    mu_x = 1 / (sigma_n**2) * fac_agm.solve(A.T @ Z)  # (21a)
    E_mu_x = 0.5 / (sigma_n**2) * np.linalg.norm(A @ mu_x - Z) ** 2 + 0.5 * (mu_x.T @ (W @ mu_x))  # SI (6)
    return -(
        _half_log_det(fac_W)
        - _half_log_det(fac_agm)
        - N_freqs / 2.0 * log(sigma_n**2)
        - E_mu_x
        - N_freqs / 2 * log(2 * pi)
    )


def NMLL_log_fct(log_theta, Z, A, M):
    """NMLL at ``exp(log_theta)``, or a large finite penalty where it cannot be evaluated.

    Parameters
    ----------
    log_theta : array-like
        Logarithms of the hyperparameters.
    Z, A, M
        As in :func:`NMLL_fct`.

    Returns
    -------
    float
    """
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        try:
            out_NMLL = NMLL_fct(np.exp(log_theta), Z, A, M)
        except (np.linalg.LinAlgError, ValueError):
            return _NMLL_PENALTY
    return float(out_NMLL) if np.isfinite(out_NMLL) else _NMLL_PENALTY


def _evidence_problem(Z_exp, A_nuis, A_DRT, M_DRT, legacy_prior):
    """Data, design and penalty of the evidence of one branch, and the QR factors of its nuisance columns.

    With the flat nuisance prior the nuisance columns are projected out (REML): the evidence sees
    ``Q_perp.T @ Z`` and ``Q_perp.T @ A_DRT``. The legacy prior keeps them as Gaussian coefficients
    shrunk by ``sigma_beta``, ahead of the DRT coefficients.
    """
    k = A_nuis.shape[1]
    if legacy_prior:
        A = np.column_stack((A_nuis, A_DRT))
        M = np.pad(M_DRT, ((k, 0), (k, 0)))
        return Z_exp, A, M, None
    if k == 0:
        return Z_exp, A_DRT, M_DRT, None
    Q_full, R_full = scipy.linalg.qr(A_nuis, mode="full")
    Q_F, Q_perp = Q_full[:, :k], Q_full[:, k:]
    return Q_perp.T @ Z_exp, Q_perp.T @ A_DRT, M_DRT, (Q_F, R_full[:k, :k])


def _log_center(A, M):
    """Unit-free start of ``log(theta / scale)``: 1 % noise, a unit fitted response, matched prior traces.

    ``A`` and ``M`` are the DRT design and penalty the evidence sees, without a nuisance column.
    """
    n = A.shape[1]
    s_A = np.sqrt(max(np.trace(A.T @ A) / n, 1e-12))
    s_M = np.sqrt(max(np.trace(M) / n, 1e-12))
    return np.array([np.log(1e-2), -np.log(s_A), np.log(s_M / s_A)])


def _nuisance_posterior(Z_exp, A_DRT, nuisance, sigma_n, mu_DRT, Sigma_DRT):
    """Conditional posterior mean and covariance of the nuisance coefficient and its covariance with the DRT."""
    Q_F, R_F = nuisance
    B = scipy.linalg.solve_triangular(R_F, Q_F.T @ A_DRT)
    mu = scipy.linalg.solve_triangular(R_F, Q_F.T @ (Z_exp - A_DRT @ mu_DRT))
    R_inv = scipy.linalg.solve_triangular(R_F, np.eye(R_F.shape[0]))
    variance = sigma_n**2 * (R_inv @ R_inv.T) + B @ Sigma_DRT @ B.T
    return mu, variance, -B @ Sigma_DRT


def HT_single_est(
    Z_exp,
    A_nuis,
    A_DRT,
    A_H,
    M_DRT,
    progress_callback=None,
    progress_metadata=None,
    noise_floor=0.0,
    relative_noise_floor=0.0,
    legacy_prior=False,
):
    """Fit the hyperparameters of one branch and return its posterior moments.

    The marginal likelihood is minimized over unconstrained ``u`` with
    ``log(theta / scale) = center + 6 ln(10) tanh(u)`` from ``u = 0`` and four
    Halton starts in ``[-0.8, 0.8]^3``; the lowest NMLL wins, the earliest start
    on a tie. ``sigma_n`` and ``sigma_beta`` are then fitted again from the
    winner with ``sigma_lambda`` at the upper end of the search; if that NMLL is
    not higher (to a relative tie tolerance of 1e-9), the data do not bound
    ``sigma_lambda`` and the limit fit is returned. ``scale`` is the RMS of the data the evidence sees and ``center``
    depends only on the DRT design and penalty (without the nuisance column,
    also under the legacy prior), so the start is unit-free.

    Parameters
    ----------
    Z_exp : array-like
        One impedance branch, shape ``(N_freqs,)``.
    A_nuis : numpy.ndarray
        Nuisance column (R_inf or L_0), shape ``(N_freqs, 1)``, or ``(N_freqs, 0)`` for none.
    A_DRT : numpy.ndarray
        DRT design matrix of the branch, shape ``(N_freqs, N_taus)``.
    A_H : numpy.ndarray
        Hilbert-transform matrix of the other branch, shape ``(N_freqs, N_taus)``.
    M_DRT : numpy.ndarray
        Regularization matrix of the DRT coefficients, shape ``(N_taus, N_taus)``.
    progress_callback : callable, optional
        Receives one event per optimizer iteration.
    progress_metadata : mapping, optional
        Extra metadata attached to those events.
    noise_floor : float, optional
        Absolute lower bound on ``sigma_n``; without one the marginal likelihood
        of noise-free data keeps decreasing as ``sigma_n`` goes to zero.
    relative_noise_floor : float, optional
        Lower bound on ``sigma_n`` relative to the RMS of the data the evidence
        sees; the larger of the two floors applies.
    legacy_prior : bool, optional
        Shrink the nuisance coefficient with the Gaussian prior ``sigma_beta``
        of the DRT coefficients (Liu et al., 2020) instead of the flat prior.

    Returns
    -------
    dict
        ``mu_gamma``, ``Sigma_gamma`` (nuisance first, 0 when there is none),
        ``mu_Z``, ``Sigma_Z``, ``mu_Z_DRT``, ``Sigma_Z_DRT``, ``mu_Z_H``,
        ``Sigma_Z_H``, ``theta`` and ``optimizer_diagnostics`` (with the
        chosen ``start``, the start ``theta_0``, the ``noise_floor``, and
        ``sigma_lambda_at_limit``, True when ``sigma_lambda`` is at the upper end
        of the search because the data do not bound it).

    Raises
    ------
    SolverError
        If the optimizer fails from every start.
    """
    Z_exp = np.ascontiguousarray(Z_exp, dtype=float)
    A_nuis, A_DRT, A_H, M_DRT = (np.ascontiguousarray(m, dtype=float) for m in (A_nuis, A_DRT, A_H, M_DRT))
    A_nuis = A_nuis.reshape(Z_exp.size, -1)
    k, n_taus = A_nuis.shape[1], A_DRT.shape[1]
    if k > 1:
        raise ValueError(f"A branch takes at most one nuisance column; got {k}.")
    y, A, M, nuisance = _evidence_problem(Z_exp, A_nuis, A_DRT, M_DRT, legacy_prior)
    rms_y = float(np.linalg.norm(y) / np.sqrt(max(y.size, 1)))
    scale = rms_y if np.isfinite(rms_y) and rms_y > 0.0 else 1.0
    y_scaled = y / scale
    # The centre comes from the DRT block only: the legacy nuisance column of the imaginary part is 2 pi f in Hz,
    # whose trace would move the search by the decades of f_max.
    center = _log_center(A[:, k:], M[k:, k:]) if legacy_prior else _log_center(A, M)
    floor = max(float(noise_floor), float(relative_noise_floor) * rms_y)
    iteration = 0
    metadata = dict(progress_metadata or {})

    def to_theta(u):
        with np.errstate(over="ignore", under="ignore"):
            return scale * np.exp(center + _LOG_HALF_RANGE * np.tanh(u))

    def objective(u):
        return NMLL_log_fct(center + _LOG_HALF_RANGE * np.tanh(u), y_scaled, A, M)

    def objective_at_limit(v):
        return objective(np.append(v, np.inf))

    def log_progress(u):
        nonlocal iteration
        iteration += 1
        theta = to_theta(u)
        logger.debug("sigma_n = %.5e; sigma_beta = %4.6f; sigma_lambda = %4.6f", theta[0], theta[1], theta[2])
        report_progress(
            progress_callback, "bht_optimizer_iteration", "Optimizing BHT hyperparameters.", iteration, None, **metadata
        )

    # The floor only enters when the free fit falls below it, so it never moves a fit that respects it.
    floor_position = (np.log(floor / scale) - center[0]) / _LOG_HALF_RANGE if floor > 0.0 else -1.0
    floor_u = np.arctanh(min(floor_position, 1.0 - 1e-12)) if floor_position > -1.0 else None
    starts = (np.zeros(3), *_EXTRA_STARTS)
    options = {"gtol": 1e-7, "ftol": 1e-12, "maxiter": 2000, "maxls": 50}
    for lower in (None, floor_u):
        bounds = ((lower, None), (None, None), (None, None))
        res = theta = None
        failures = []
        for start, u_0 in enumerate(starts):
            u_0 = u_0.copy()
            if lower is not None:
                u_0[0] = max(u_0[0], lower)
            fit = minimize(
                objective,
                u_0,
                method="L-BFGS-B",
                bounds=bounds,
                callback=log_progress,
                options=options,
            )
            fitted = to_theta(fit.x)
            if not fit.success:
                failures.append(f"start {start}: optimizer failed: {fit.message}")
            elif not np.isfinite(fit.fun) or fit.fun >= _NMLL_PENALTY * (1.0 - 1e-12):
                failures.append(f"start {start}: optimizer returned the penalty objective: {fit.message}")
            elif not np.all(np.isfinite(fitted)) or np.any(fitted <= 0.0):
                failures.append(f"start {start}: optimizer returned non-finite or zero hyperparameters")
            elif res is None or fit.fun < res.fun:
                res, theta, best_start = fit, fitted, start
        if res is None:
            raise SolverError(f"BHT hyperparameter optimizer failed from every start ({'; '.join(failures)}).")
        # Where the data bound sigma_lambda from below only, the NMLL keeps falling, flat to round-off, as it grows
        # and every start stalls somewhere on that plateau. Fit sigma_n and sigma_beta again with sigma_lambda at the
        # upper end of the search; if that is not worse, the data do not bound sigma_lambda and the limit is the fit.
        limit = minimize(
            objective_at_limit,
            res.x[:2],
            method="L-BFGS-B",
            bounds=bounds[:2],
            callback=lambda v: log_progress(np.append(v, np.inf)),
            options=options,
        )
        limit_theta = to_theta(np.append(limit.x, np.inf))
        at_limit = bool(
            limit.success
            and np.isfinite(limit.fun)
            and limit.fun < _NMLL_PENALTY * (1.0 - 1e-12)
            and np.all(np.isfinite(limit_theta))
            and np.all(limit_theta > 0.0)
            and limit.fun <= res.fun + _NMLL_TIE_RTOL * max(1.0, abs(res.fun))
        )
        if at_limit:
            res, theta = limit, limit_theta
        if floor_u is None or theta[0] >= floor:
            break
    sigma_n = theta[0]

    # Posterior of gamma, equations (21a-b), then the fitted impedance,
    # DRT (30a-b) and Hilbert-transform (25a-b) distributions.
    K_agm = symmetrize(_precisions(theta, A, M)[1])
    fac_agm = cholesky(K_agm, name="BHT posterior precision", nearest_pd=True, equilibrate=True, report_repair=True)
    Sigma = symmetrize(fac_agm.solve(np.eye(A.shape[1])))
    mu = 1 / (sigma_n**2) * (Sigma @ A.T) @ y
    # Nuisance coefficient first, 0 with no variance when the branch has none.
    mu_gamma, Sigma_gamma = np.zeros(n_taus + 1), np.zeros((n_taus + 1, n_taus + 1))
    first = n_taus + 1 - mu.size
    mu_gamma[first:], Sigma_gamma[first:, first:] = mu, Sigma
    if nuisance is not None:
        mu_nuis, var_nuis, cross = _nuisance_posterior(Z_exp, A_DRT, nuisance, sigma_n, mu, Sigma)
        mu_gamma[0], Sigma_gamma[0, 0] = mu_nuis[0], var_nuis[0, 0]
        Sigma_gamma[0, 1:] = Sigma_gamma[1:, 0] = cross[0]
    A_full = np.column_stack((A_nuis if k else np.zeros((Z_exp.size, 1)), A_DRT))
    Sigma_gamma_DRT = Sigma_gamma[1:, 1:]
    return {
        "mu_gamma": mu_gamma,
        "Sigma_gamma": Sigma_gamma,
        "mu_Z": A_full @ mu_gamma,
        "Sigma_Z": symmetrize(A_full @ (Sigma_gamma @ A_full.T) + sigma_n**2 * np.eye(A_full.shape[0])),
        "mu_Z_DRT": A_DRT @ mu_gamma[1:],
        "Sigma_Z_DRT": symmetrize(A_DRT @ (Sigma_gamma_DRT @ A_DRT.T)),
        "mu_Z_H": A_H @ mu_gamma[1:],
        "Sigma_Z_H": symmetrize(A_H @ (Sigma_gamma_DRT @ A_H.T)),
        "theta": theta,
        "optimizer_diagnostics": {
            "start": best_start,
            "failed_starts": len(failures),
            "theta_0": [float(value) for value in to_theta(np.zeros(3))],
            "noise_floor": floor,
            "sigma_lambda_at_limit": at_limit,
            "nuisance_prior": "legacy Gaussian" if legacy_prior else "flat",
            "message": str(res.message),
            "objective": float(res.fun),
            "iterations": int(res.nit),
            "function_evaluations": int(res.nfev),
        },
    }


def _mean_similarity(mu_P, mu_Q):
    denominator = np.linalg.norm(mu_P) + np.linalg.norm(mu_Q)
    if denominator == 0.0:
        return 1.0
    return 1.0 - np.linalg.norm(mu_P - mu_Q) / denominator


def hilbert_fit(freq_vec, Z_exp, out_dict_real, out_dict_imag, legacy_prior=False):
    """Hilbert-transform fits with R_inf and L_0, their one-sigma bands and residuals.

    Parameters
    ----------
    freq_vec : numpy.ndarray
        Frequencies.
    Z_exp : numpy.ndarray
        Complex impedance.
    out_dict_real, out_dict_imag : dict
        :func:`HT_single_est` outputs for the real and imaginary branches.
    legacy_prior : bool, optional
        Reproduce the 2020 bands, which add the noise variance of the other branch. By default each band
        adds the noise of the measured part its residual compares with: sigma_n_re for the real part,
        sigma_n_im for the imaginary part.

    Returns
    -------
    dict
        ``mu_Z_H_{re,im}_agm``, ``band_{re,im}_agm`` and ``res_H_{re,im}``.
    """
    # The imaginary branch predicts the real part through the Hilbert transform and vice versa.
    omega_vec = 2.0 * pi * freq_vec
    cov_R_inf = max(out_dict_real["Sigma_gamma"][0, 0], 0.0)
    cov_L_0 = max(out_dict_imag["Sigma_gamma"][0, 0], 0.0)
    cov_Z_H_re = np.maximum(np.diag(out_dict_imag["Sigma_Z_H"]), 0.0)
    cov_Z_H_im = np.maximum(np.diag(out_dict_real["Sigma_Z_H"]), 0.0)
    mu_Z_H_re_agm = out_dict_real["mu_gamma"][0] + out_dict_imag["mu_Z_H"]
    mu_Z_H_im_agm = omega_vec * out_dict_imag["mu_gamma"][0] + out_dict_real["mu_Z_H"]
    noise_re, noise_im = out_dict_real["theta"][0] ** 2, out_dict_imag["theta"][0] ** 2
    if legacy_prior:
        noise_re, noise_im = noise_im, noise_re
    return {
        "mu_Z_H_re_agm": mu_Z_H_re_agm,
        "band_re_agm": np.sqrt(np.maximum(cov_R_inf + cov_Z_H_re + noise_re, 0.0)),
        "res_H_re": mu_Z_H_re_agm - Z_exp.real,
        "mu_Z_H_im_agm": mu_Z_H_im_agm,
        "band_im_agm": np.sqrt(np.maximum((omega_vec**2) * cov_L_0 + cov_Z_H_im + noise_im, 0.0)),
        "res_H_im": mu_Z_H_im_agm - Z_exp.imag,
    }


def shape_signal_parts(Z_exp, out_dict_real, out_dict_imag):
    """Parts (``"re"``, ``"im"``) whose DRT and Hilbert-transform means carry a relaxation signal.

    A part is left out when ``|mu_Z_DRT| + |mu_Z_H|`` is at most ``NO_SIGNAL_RTOL * |Z_exp|``: on a pure
    resistance, for instance, R_inf takes the whole real part and both means are round-off.
    """
    threshold = NO_SIGNAL_RTOL * float(np.linalg.norm(Z_exp))
    pairs = {"re": (out_dict_real, out_dict_imag), "im": (out_dict_imag, out_dict_real)}
    return tuple(
        part
        for part, (drt, ht) in pairs.items()
        if np.linalg.norm(drt["mu_Z_DRT"]) + np.linalg.norm(ht["mu_Z_H"]) > threshold
    )


def EIS_score(freq_vec, Z_exp, out_dict_real, out_dict_imag, legacy_prior=False):
    """Kramers-Kronig consistency scores of a BHT fit (1 means consistent).

    Parameters
    ----------
    freq_vec : numpy.ndarray
        Frequencies.
    Z_exp : numpy.ndarray
        Complex impedance.
    out_dict_real, out_dict_imag : dict
        :func:`HT_single_est` outputs for the real and imaginary branches.
    legacy_prior : bool, optional
        Score the residuals against the 2020 bands; see :func:`hilbert_fit`.

    Returns
    -------
    dict
        ``s_res_re`` and ``s_res_im`` (three band fractions each) and the
        scalar ``s_mu``, ``s_HD`` and ``s_JSD`` scores of both branches. The
        three shape scores of a part without a relaxation signal (see
        :func:`shape_signal_parts`) are NaN; its residual scores are kept.
    """
    # The imaginary branch predicts the real part through the Hilbert transform and vice versa.
    marginals = {
        part: (drt["mu_Z_DRT"], drt["Sigma_Z_DRT"], ht["mu_Z_H"], ht["Sigma_Z_H"])
        for part, drt, ht in (("re", out_dict_real, out_dict_imag), ("im", out_dict_imag, out_dict_real))
    }
    fit = hilbert_fit(freq_vec, Z_exp, out_dict_real, out_dict_imag, legacy_prior)
    scores = {f"s_res_{part}": compute_res_score(fit[f"res_H_{part}"], fit[f"band_{part}_agm"]) for part in marginals}
    for part, (mu_DRT, _, mu_H, _) in marginals.items():
        scores[f"s_mu_{part}"] = _mean_similarity(mu_DRT, mu_H)  # (36a), (36b)
    for part, pair in marginals.items():
        scores[f"s_HD_{part}"] = 1.0 - np.sqrt(compute_SHD(*pair)).mean()  # (40a), (40b)
    for part, pair in marginals.items():
        scores[f"s_JSD_{part}"] = (log(2) - np.mean(compute_JSD(*pair))) / log(2)  # (44a), (44b)
    with_signal = shape_signal_parts(Z_exp, out_dict_real, out_dict_imag)
    for part in marginals:
        if part not in with_signal:
            scores.update({f"s_{name}_{part}": np.nan for name in ("mu", "HD", "JSD")})
    return scores
