"""Equivalence with the reference implementation: the GCV-family scores and optima, and the HMC credible band.

The GCV-family score functions below are those of the reference implementation, verbatim.
The band reference (20,000 retained draws of the reference HMC sampler on the current 1ZARC
target) is stored in ``tests/golden/legacy/hmc_band_1ZARC.npz``. Every run uses the
legacy collocation grid ``1/f`` (``LEGACY_GRID``), the grid of the reference implementation.
"""

import warnings
from concurrent.futures import ProcessPoolExecutor

import gibbs
import numpy as np
import pytest
from conftest import EXAMPLE, ROOT
from numpy.linalg import norm
from scipy.optimize import minimize_scalar

from pyDRTtools import api, bayesian, linalg_utils
from pyDRTtools.lambda_scores import LambdaScorer
from pyDRTtools.options import LEGACY_GRID, BayesianOptions

# reference HMC band of the 1ZARC target with the GCV ridge
REFERENCE = ROOT / "tests" / "golden" / "legacy" / "hmc_band_1ZARC.npz"
BURN_IN = 501
GIBBS_SWEEPS, GIBBS_THIN = 1_000_000, 100


def _legacy_K(A, Z, M, lambda_value):
    A_in = A.T @ A + lambda_value * M
    if not linalg_utils.is_PD(A_in):
        A_in = linalg_utils.nearest_PD(A_in)
    return A @ np.linalg.solve(A_in, A.T)


def _legacy_GCV(log_lambda, A, Z, M):
    lambda_value = np.exp(log_lambda)
    n_cv = Z.shape[0]
    K = _legacy_K(A, Z, M, lambda_value)
    num = 1 / n_cv * norm((np.eye(n_cv) - K) @ Z) ** 2
    dom = (1 / n_cv * np.trace(np.eye(n_cv) - K)) ** 2
    return num / dom


def _legacy_mGCV(log_lambda, A, Z, M):
    lambda_value = np.exp(log_lambda)
    n_cv = Z.shape[0]
    K = _legacy_K(A, Z, M, lambda_value)
    rho = 1.3 if n_cv < 50 else 2
    num = 1 / n_cv * norm((np.eye(n_cv) - K) @ Z) ** 2
    dom = ((1 / n_cv) * (np.trace(np.eye(n_cv) - rho * K))) ** 2
    return num / dom


def _legacy_rGCV(log_lambda, A, Z, M):
    lambda_value = np.exp(log_lambda)
    n_cv = Z.shape[0]
    K = _legacy_K(A, Z, M, lambda_value)
    num = 1 / n_cv * norm((np.eye(n_cv) - K) @ Z) ** 2
    dom = ((1 / n_cv) * (np.trace(np.eye(n_cv) - K))) ** 2
    gcv = num / dom
    xi = 0.2 if n_cv < 100 else 0.3
    mu_2 = (1 / n_cv) * np.trace(K.T @ K)
    return (xi + (1 - xi) * mu_2) * gcv


LEGACY = {"GCV": _legacy_GCV, "mGCV": _legacy_mGCV, "rGCV": _legacy_rGCV}


def _score_tolerance(A, Z, M, lambda_value):
    """Relative tolerance for two evaluations of a GCV-family score at one lambda.

    Each score is quadratic in the residual r = Z - A x of the regularized least-squares problem
    min |A x - Z|^2 + lambda x'M x. The condition number kappa of that problem is the square root of that of
    H = A'A + lambda M after symmetric diagonal scaling: on the example, cond(H) is 3.4e20 at lambda = 1e-6,
    mostly from the units of L, and 1.2e13 scaled, so kappa = 3.4e6; at lambda = 0.1 it is 1.1e4. A relative
    rounding eps of A and Z changes r by at most eps (kappa + 2 |Z| / |r|) in relative terms (first-order
    least-squares perturbation theory, Wedin 1973), and the score by twice that; 10 is the safety factor of
    this suite. The tolerance is 1.5e-8 at lambda = 1e-6, where the scores differ by 1.4e-11 (Windows, MKL),
    and 5e-11 at lambda = 0.1, where they differ by 1e-13.
    """
    H = linalg_utils.symmetrize(A.T @ A + lambda_value * M)
    kappa = np.sqrt(np.linalg.cond(linalg_utils.equilibrated(H)[1]))
    residual = Z - A @ np.linalg.solve(H, A.T @ Z)
    return 2.0 * 10.0 * np.finfo(float).eps * (kappa + 2.0 * norm(Z) / norm(residual))


@pytest.mark.parametrize("path", [EXAMPLE, ROOT / "tutorial" / "data" / "2ZARC0.csv"], ids=["1ZARC", "2ZARC0"])
@pytest.mark.parametrize("cv_type", list(LEGACY))
def test_gcv_family_scores_and_selected_lambda_equal_the_legacy_selector(path, cv_type):
    result = api.run_simple(path, cv_type=cv_type, **LEGACY_GRID)
    A, Z = np.vstack((result.A_re, result.A_im)), np.concatenate((result.b_re, result.b_im))
    scorer = LambdaScorer(result.A_re, result.A_im, result.b_re, result.b_im, result.M)
    for lam in (1e-6, 1e-3, 1e-1):
        score = getattr(scorer, cv_type.lower())(np.log(lam))
        assert score == pytest.approx(
            LEGACY[cv_type](np.log(lam), A, Z, result.M), rel=_score_tolerance(A, Z, result.M, lam)
        )
    legacy = minimize_scalar(
        LEGACY[cv_type],
        bounds=(np.log(1e-8), np.log(1e2)),
        args=(A, Z, result.M),
        method="bounded",
        options={"maxiter": 2000, "xatol": 1e-8},
    )
    # Both searches stop at xatol-level resolution in log lambda.
    assert result.lambda_value == pytest.approx(np.exp(legacy.x), rel=1e-5)
    assert not result.lambda_selection.at_boundary


def _simple():
    return api.run_simple(EXAMPLE, cv_type="GCV", **LEGACY_GRID)


def _assert_band_agrees(lower, upper, lower_se, upper_se):
    """Both edges within 3 combined Monte Carlo SE at all but 2% of the tau points."""
    ref = np.load(REFERENCE)
    outside = 0
    for value, se, ref_value, ref_se in (
        (lower, lower_se, ref["lower"], ref["lower_se"]),
        (upper, upper_se, ref["upper"], ref["upper_se"]),
    ):
        tolerance = 3 * np.hypot(se, ref_se) + 1e-12 * np.abs(ref_value).max()
        outside += np.count_nonzero(np.abs(value - ref_value) > tolerance)
    assert outside <= 0.02 * 2 * ref["lower"].size


@pytest.mark.slow
def test_hmc_band_matches_legacy_hmc(worker_startup_error):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # The reference sampler never caps the reflections of a trajectory; the default cap would reject a quarter here.
        result = api.run_bayesian(
            EXAMPLE,
            cv_type="GCV",
            NMC_sample=5000 + BURN_IN,
            burn_in=BURN_IN,
            n_chains=4,
            seed=7,
            parallel=worker_startup_error is None,  # the same draws either way; workers only make it faster
            max_bounces_per_trajectory=20_000,
            **LEGACY_GRID,
        )
    np.testing.assert_allclose(result.out_tau, np.load(REFERENCE)["tau"])
    d = result.diagnostics
    _assert_band_agrees(result.lower_bound, result.upper_bound, d["lower_bound_mcse"], d["upper_bound_mcse"])


def _thinned_gibbs_chain(seed):
    Q, r, x0 = bayesian._sampling_target(_simple())
    rng, x, kept = np.random.default_rng(seed), x0, []
    for _ in range(GIBBS_SWEEPS // GIBBS_THIN):
        x = gibbs.sample_positive_gibbs(Q, r, x, GIBBS_THIN, rng=rng)[:, -1]
        kept.append(x)
    return np.array(kept).T


@pytest.mark.slow
def test_gibbs_band_matches_legacy_hmc():
    # Coordinate Gibbs mixes slowly on the correlated DRT posterior: a million
    # sweeps per chain, thinned by 100, give a bulk ESS of a few hundred.
    with ProcessPoolExecutor(4) as pool:
        chains = np.stack(list(pool.map(_thinned_gibbs_chain, np.random.SeedSequence(11).spawn(4))))
    options = BayesianOptions(
        NMC_sample=chains.shape[2], burn_in=chains.shape[2] // 10, credible_level=0.99, **LEGACY_GRID
    )
    _, band = bayesian._bands(_simple(), chains, options)
    assert band["rhat"].max() < 1.05
    _assert_band_agrees(band["lower"], band["upper"], band["lower_se"], band["upper_se"])
