"""Lambda scores against dense references, and lambda selection behaviour."""

import re
import time
import warnings

import numpy as np
import pytest
import scipy.linalg
import threadpoolctl
from boundary20 import LEGACY_GRID, STUDY_OPTIONS, boundary20_spectrum
from conftest import (
    EXAMPLE,
    ROOT,
    assert_roundoff_equal,
    brent_resolution,
    design_matrix,
    expected_warnings,
    roundoff_budget,
    zarc_entry,
)
from scipy.optimize import minimize_scalar, nnls
from scipy.stats import chi2

from pyDRTtools import api, grid_diagnostics, lambda_scores, lambda_selection, pretreatment, ridge_core, ridge_nnls
from pyDRTtools.exceptions import CancelledByCallback, EISInputError, OptionError
from pyDRTtools.lambda_scores import LambdaScorer, gcv_score
from pyDRTtools.lambda_selection import (
    BOUNDARY_LOG_ATOL,
    FALLBACK_METHODS,
    LEGACY_LOWER_END_METHODS,
    SCAN_POINTS,
    SIGMA_CHECK_TAIL,
    LambdaSelection,
    _one_se,
    local_minima,
    select_lambda,
    suggest_lambda_by_envelope,
)
from pyDRTtools.options import DEFAULT_LAMBDA_INTERVAL, BayesianOptions, RidgeOptions, data_parts

COMBINED, RE, IM = "Combined Re-Im Data", "Re Data", "Im Data"
NONUNIFORM = ROOT / "tests" / "fixtures" / "nonuniform_noisy_eis.csv"
FORTY = np.logspace(-2.0, 6.0, 40)  # the fewest frequencies blocked-kf-1se accepts
LOWER_END = r"{} selected lambda=\S+ on the lower end of the search interval"
EDGE_PEAK = r"The DRT peaks at tau = "
FAST_LEVEL = r"The DRT has not decayed at the fastest collocation time"
R_INF_SPREAD = r"R_inf = .* at lambda = .*: its spread"
# A fallback, used or refused, beside a flagged fast end of the final fit.
FALLBACK_GRID = r"The lambda selection fell back, or refused its fallback, and the fast end of the collocation grid"
BAND_TAIL = r"The credible band past the measured timescales"
# Convergence warnings of a Bayesian run with a few dozen retained draws.
SHORT_CHAINS = (r"R-hat is ", r"Bulk ESS is ", r"Tail ESS is ")


def _problem(seed=0, n=14, p=5, noise=1e-3, general_m=True):
    """A small ridge problem whose unconstrained solution is strictly positive."""
    rng = np.random.default_rng(seed)
    A_re = rng.uniform(0.2, 1.0, size=(n, p))
    A_im = -rng.uniform(0.2, 1.0, size=(n, p))
    x = rng.uniform(0.5, 1.5, size=p)
    Z_re = A_re @ x + noise * rng.normal(size=n)
    Z_im = A_im @ x + noise * rng.normal(size=n)
    if general_m:
        D = np.diff(np.eye(p), axis=0)
        M = D.T @ D + 0.1 * np.eye(p)
    else:
        M = np.eye(p)
    return A_re, A_im, Z_re, Z_im, M


def _dense_hat(A, M, lam):
    return A @ np.linalg.solve(A.T @ A + lam * M, A.T)


def _dense_gcv(A, Z, M, lam, rho=1.0, robust=False):
    n = Z.size
    K = _dense_hat(A, M, lam)
    residual = Z - K @ Z
    score = (residual @ residual / n) / ((n - rho * np.trace(K)) / n) ** 2
    if robust:
        xi = 0.2 if n < 100 else 0.3
        score *= xi + (1 - xi) * np.trace(K.T @ K) / n
    return score


@pytest.mark.parametrize("data_used", [COMBINED, RE, IM])
@pytest.mark.parametrize("lam", [1e-4, 1e-2, 1.0])
def test_gcv_family_scores_match_dense_hat_matrix(data_used, lam):
    A_re, A_im, Z_re, Z_im, M = _problem()
    scorer = LambdaScorer(A_re, A_im, Z_re, Z_im, M, data_used)
    A, Z = design_matrix(A_re, A_im, Z_re, Z_im, data_used)
    rho = 1.3 if Z.size < 50 else 2.0
    s = np.log(lam)
    assert scorer.gcv(s) == pytest.approx(_dense_gcv(A, Z, M, lam), rel=1e-8)
    assert scorer.mgcv(s) == pytest.approx(_dense_gcv(A, Z, M, lam, rho=rho), rel=1e-8)
    assert scorer.rgcv(s) == pytest.approx(_dense_gcv(A, Z, M, lam, robust=True), rel=1e-8)


def test_gcv_score_is_inf_outside_the_degree_of_freedom_domain():
    assert gcv_score(1.0, 10.0, 10, 10) == np.inf
    assert gcv_score(1.0, 9.0, 10, 10, rho=2.0) == np.inf
    assert gcv_score(-1.0, 1.0, 10, 10) == np.inf
    assert np.isfinite(gcv_score(1.0, 2.0, 10, 10))


def test_gcv_matches_the_dense_reference_along_the_whole_interval():
    A_re, A_im, Z_re, Z_im, M = _problem(seed=3)
    scorer = LambdaScorer(A_re, A_im, Z_re, Z_im, M)
    A, Z = design_matrix(A_re, A_im, Z_re, Z_im, COMBINED)
    for lam in np.geomspace(1e-8, 1e2, 15):
        assert scorer.gcv(np.log(lam)) == pytest.approx(_dense_gcv(A, Z, M, lam), rel=1e-7)


def _lc_reference(A, Z, M, lam, h=1e-2):
    """Minus the curvature of (log eta, log theta) by central differences in s = log lambda.

    The step is 1e-2, not smaller: the second differences divide the rounding of the solves by h**2, and with
    h = 1e-3 that error depends on the BLAS (3e-4 of the score with one build, 7e-6 with another). At 1e-2 the
    truncation error, at most 1.3e-4 here, is the same with every BLAS.
    """

    def point(s):
        x = np.linalg.solve(A.T @ A + np.exp(s) * M, A.T @ Z)
        r = A @ x - Z
        return np.log(r @ r), np.log(x @ M @ x)

    s = np.log(lam)
    (e0, t0), (e1, t1), (e2, t2) = point(s - h), point(s), point(s + h)
    de, dt = (e2 - e0) / (2 * h), (t2 - t0) / (2 * h)
    dde, ddt = (e2 - 2 * e1 + e0) / h**2, (t2 - 2 * t1 + t0) / h**2
    return -(de * ddt - dt * dde) / (de**2 + dt**2) ** 1.5


@pytest.mark.parametrize("general_m", [False, True])
@pytest.mark.parametrize("lam", [1e-3, 1e-1])
def test_l_curve_score_is_the_corner_curvature_for_a_general_regularizer(general_m, lam):
    A_re, A_im, Z_re, Z_im, M = _problem(seed=1, noise=0.05, general_m=general_m)
    scorer = LambdaScorer(A_re, A_im, Z_re, Z_im, M)
    A, Z = design_matrix(A_re, A_im, Z_re, Z_im, COMBINED)
    assert scorer.lc(np.log(lam)) == pytest.approx(_lc_reference(A, Z, M, lam), rel=1e-3)


@pytest.mark.parametrize("descending", [False, True])
def test_kfold_matches_interleaved_unconstrained_reference_and_is_reproducible(descending):
    A_re, A_im, Z_re, Z_im, M = _problem(seed=2, n=17)
    lam = 1e-3
    frequencies = np.geomspace(1e-2, 1e4, 17)
    # fold k holds out every fifth frequency from the k-th in ascending order, whatever the row order
    rows = np.arange(17)[::-1] if descending else np.arange(17)
    scorer = LambdaScorer(A_re[rows], A_im[rows], Z_re[rows], Z_im[rows], M, frequencies=frequencies[rows])
    reference = 0.0
    for fold in range(5):
        test = np.arange(fold, 17, 5)
        train = np.setdiff1d(np.arange(17), test)
        A = np.vstack((A_re[train], A_im[train]))
        # the training fit keeps the penalty per fitted frequency of the full fit
        x = np.linalg.solve(A.T @ A + lam * train.size / 17 * M, A.T @ np.concatenate((Z_re[train], Z_im[train])))
        loss = np.sum((Z_re[test] - A_re[test] @ x) ** 2) + np.sum((Z_im[test] - A_im[test] @ x) ** 2)
        reference += loss / test.size
    reference /= 5
    first = scorer.kfold(np.log(lam))
    assert first == pytest.approx(reference, rel=1e-5)
    again = LambdaScorer(A_re[rows], A_im[rows], Z_re[rows], Z_im[rows], M, frequencies=frequencies[rows])
    assert again.kfold(np.log(lam)) == first


@pytest.mark.parametrize("n_rl", [1, 2])
def test_re_im_matches_cross_branch_reference(n_rl):
    A_re, A_im, _, _, M = _problem(seed=4, p=5 + n_rl)
    # leading unpenalized series columns: [R] or [L, R]
    A_re[:, :n_rl], A_im[:, :n_rl] = 0.0, 0.0
    A_re[:, n_rl - 1] = 1.0
    if n_rl == 2:
        A_im[:, 0] = np.linspace(0.1, 1.0, A_im.shape[0])
    M[:n_rl, :] = M[:, :n_rl] = 0.0
    x_true = np.random.default_rng(4).uniform(0.5, 1.5, M.shape[0])
    Z_re, Z_im = A_re @ x_true, A_im @ x_true
    lam = 1e-3
    scorer = LambdaScorer(A_re, A_im, Z_re, Z_im, M)
    # each part does not see the other's series element: its coefficient is free and does not enter the score
    x_re = np.linalg.lstsq(A_re.T @ A_re + lam * M, A_re.T @ Z_re)[0]
    x_im = np.linalg.lstsq(A_im.T @ A_im + lam * M, A_im.T @ Z_im)[0]
    assert np.all(x_re[n_rl - 1 :] > 0) and np.all(x_im[n_rl:] > 0)  # the nonnegative QPs are unconstrained here
    if n_rl == 2:
        assert x_im[0] > 0
    x_re_cv = np.concatenate((x_re[:n_rl], x_im[n_rl:]))
    x_im_cv = np.concatenate((x_im[:n_rl], x_re[n_rl:]))
    reference = np.sum((Z_re - A_re @ x_re_cv) ** 2) + np.sum((Z_im - A_im @ x_im_cv) ** 2)
    assert scorer.re_im(np.log(lam)) == pytest.approx(reference, rel=1e-5)
    with pytest.raises(ValueError):
        api.run_simple(api.load_eis_file(EXAMPLE), cv_type="re-im", data_used=RE)


@pytest.mark.parametrize("method", ["kfold", "re_im"])
def test_qp_failure_scores_infinity(monkeypatch, method):
    A_re, A_im, Z_re, Z_im, M = _problem()

    def fail(*_args, **_kwargs):
        raise RuntimeError("solver did not converge")

    monkeypatch.setattr(ridge_nnls, "solve_ridge", fail)
    assert getattr(LambdaScorer(A_re, A_im, Z_re, Z_im, M), method)(np.log(1e-3)) == np.inf


def _broad_basis_problem(lam):
    """A noisy ZARC on a basis broad enough that the Gram matrix at ``lam`` has no Cholesky factor.

    The stacked system ``[A; sqrt(lam) L]`` keeps full column rank, so a Householder QR of it is an independent
    reference. Returns the scorer, ``A``, ``Z`` and the stacked matrix with unit columns.
    """
    entry = zarc_entry(noise=0.05, seed=1)
    prepared = ridge_core.prepare_ridge_system(entry, RidgeOptions(coeff=0.25))  # with the inductance column
    scorer = LambdaScorer(prepared.A_re, prepared.A_im, prepared.b_re, prepared.b_im, prepared.M)
    A, Z = design_matrix(prepared.A_re, prepared.A_im, prepared.b_re, prepared.b_im, COMBINED)
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.cholesky(A.T @ A + lam * prepared.M)
    eigenvalues, eigenvectors = np.linalg.eigh(prepared.M)
    root = (np.sqrt(np.clip(eigenvalues, 0.0, None)) * eigenvectors).T
    return scorer, A, Z, root


def _stacked(A, root, lam):
    stacked = np.vstack([A, np.sqrt(lam) * root])
    return stacked / np.linalg.norm(stacked, axis=0)


@pytest.mark.parametrize("lam", [1e-7, 1e-5])
def test_gcv_family_scores_of_a_gram_without_a_cholesky_factor_match_a_qr_reference(lam):
    # A diagonal added to make such a Gram factor would be sized by the inductance entry, 1e12 times the DRT
    # block, and would score another problem: GCV would select lambda = 37 where 5e-4 is right.
    scorer, A, Z, root = _broad_basis_problem(lam)
    n = Z.size
    Q = scipy.linalg.qr(_stacked(A, root, lam), mode="economic")[0][:n]  # the hat matrix is Q Q'
    trace, residual = np.sum(Q * Q), Z - Q @ (Q.T @ Z)

    def reference(rho=1.0, robust=False):
        score = (residual @ residual / n) / ((n - rho * trace) / n) ** 2
        return score * (0.3 + 0.7 * np.sum((Q.T @ Q) ** 2) / n) if robust else score

    s = np.log(lam)
    assert scorer.gcv(s) == pytest.approx(reference(), rel=1e-6)
    assert scorer.mgcv(s) == pytest.approx(reference(rho=2.0), rel=1e-6)
    assert scorer.rgcv(s) == pytest.approx(reference(robust=True), rel=1e-6)


def test_l_curve_score_of_a_gram_without_a_cholesky_factor_is_the_corner_curvature():
    # The stacked system has a condition number of about 4e8: with h = 1e-3 the second differences are rounding
    # (0.55 % off with OpenBLAS, the BLAS of the Linux and Windows wheels of NumPy). See _lc_reference.
    lam, h = 1e-5, 1e-2
    scorer, A, Z, root = _broad_basis_problem(lam)
    norms = np.linalg.norm(np.vstack([A, np.sqrt(lam) * root]), axis=0)

    def point(s):  # (log misfit, log penalty) of the least-squares solution of the stacked system
        scaled = np.vstack([A, np.exp(0.5 * s) * root]) / norms
        x = np.linalg.lstsq(scaled, np.concatenate([Z, np.zeros(root.shape[0])]), rcond=None)[0] / norms
        return np.log(np.sum((A @ x - Z) ** 2)), np.log(np.sum((root @ x) ** 2))

    s = np.log(lam)
    (e0, t0), (e1, t1), (e2, t2) = point(s - h), point(s), point(s + h)
    de, dt = (e2 - e0) / (2 * h), (t2 - t0) / (2 * h)
    dde, ddt = (e2 - 2 * e1 + e0) / h**2, (t2 - 2 * t1 + t0) / h**2
    assert scorer.lc(s) == pytest.approx(-(de * ddt - dt * dde) / (de**2 + dt**2) ** 1.5, rel=1e-3)


def test_lc_warns_when_the_l_curve_has_no_corner():
    # A noise-free spectrum has no corner: the largest curvature is 0.01, against 5 with noise.
    with pytest.warns(RuntimeWarning, match="LC found no corner"):
        result = api.run_simple(zarc_entry(), cv_type="LC")
    assert any("LC found no corner" in text for text in result.warnings)
    noisy = api.run_simple(zarc_entry(noise=0.05, seed=1), cv_type="LC")
    assert not noisy.warnings and 1e-5 < noisy.lambda_value < 1e-2


def test_every_selector_respects_data_used():
    A_re, A_im, Z_re, Z_im, M = _problem(seed=5, n=30)
    scorer = LambdaScorer(A_re, A_im, Z_re, Z_im, M, RE, weights=(1.0, 0.0))
    changed = LambdaScorer(A_re, A_im, Z_re, 10.0 * Z_im + 1.0, M, RE, weights=(1.0, 0.0))
    s = np.log(1e-2)
    for method in ("gcv", "mgcv", "rgcv", "lc", "kfold"):
        assert getattr(scorer, method)(s) == pytest.approx(getattr(changed, method)(s), rel=1e-10), method
    A, Z = design_matrix(A_re, A_im, Z_re, Z_im, RE)
    assert scorer.gcv(s) == pytest.approx(_dense_gcv(A, Z, M, 1e-2), rel=1e-8)


def test_blocked_kfold_averages_the_layouts_and_needs_forty_frequencies():
    A_re, A_im, Z_re, Z_im, M = _problem(seed=7, n=81)
    frequencies = np.geomspace(1e-2, 1e4, 81)
    scorer = LambdaScorer(A_re, A_im, Z_re, Z_im, M, frequencies=frequencies)
    lambdas = np.geomspace(1e-6, 1e0, 5)
    mean, se = scorer.blocked_kfold_1se(lambdas)
    assert np.all(np.isfinite(mean)) and np.all(se > 0)
    # mean over layouts of the pooled loss, and of each layout's fold standard error (never divided by sqrt(K))
    _, labels, mass = scorer._blocked
    losses = np.stack([scorer._fold_losses[value] for value in lambdas], axis=2)
    folds = labels.max() + 1
    layout_se = [
        np.std([loss[row == f].sum(axis=0) / mass[row == f].sum() for f in range(folds)], axis=0, ddof=1)
        for row, loss in zip(labels, losses)
    ]
    np.testing.assert_allclose(mean, np.mean(losses.sum(axis=1) / mass.sum(), axis=0))
    np.testing.assert_allclose(se, np.mean(layout_se, axis=0) / np.sqrt(folds))
    short = LambdaScorer(A_re[:40], A_im[:40], Z_re[:40], Z_im[:40], M, frequencies=frequencies[:40])
    assert np.all(np.isfinite(short.blocked_kfold_1se([1e-3])[0]))
    shorter = LambdaScorer(A_re[:39], A_im[:39], Z_re[:39], Z_im[:39], M, frequencies=frequencies[:39])
    with pytest.raises(ValueError):
        shorter.blocked_kfold_1se([1e-3])


def _blocked_scorer(path, **options):
    entry = api.load_eis_file(path)
    ridge_options = RidgeOptions.build(**options)
    return lambda_selection.scorer_for(ridge_core.prepare_ridge_system(entry, ridge_options), entry.freq, ridge_options)


def _cold_fold_losses(scorer, value):
    """Held-out losses of every fold with its QP solved from scratch by solve_ridge_nnls, without warm starts."""
    folds, _, mass = scorer._blocked
    A_re, A_im, Z_re, Z_im = scorer.raw
    w_re, w_im = scorer.weights
    losses = np.full((lambda_scores.BLOCK_LAYOUTS, mass.size), np.nan)
    for layout, train, valid in folds:
        share = float(np.sum(mass[train])) / float(np.sum(mass))
        x = ridge_core.solve_ridge_nnls(
            scorer.A_re[train],
            scorer.A_im[train],
            scorer.Z_re[train],
            scorer.Z_im[train],
            scorer.M_root,
            float(value * share),
            scorer.data_used,
        )
        loss = np.zeros(valid.size)
        if scorer.data_used in (COMBINED, RE):
            loss += w_re * (Z_re[valid] - A_re[valid] @ x) ** 2
        if scorer.data_used in (COMBINED, IM):
            loss += w_im * (Z_im[valid] - A_im[valid] @ x) ** 2
        losses[layout, valid] = loss
    return losses


def _assert_cold_fold_losses(scorer, value):
    """The fold losses at ``value`` are those of cold solves to roundoff.

    Both end on the Householder solution of the same passive set, the same bits where the BLAS gives the same bits
    for the same input. Intel MKL need not, even with MKL_CBWR=AUTO: on Windows about 800 of the 810 losses of the
    bundled example at the selected lambda differ by up to 8e-14 (8e-12 relative). The budget takes the number of
    coefficients for ``n`` and the largest condition number of the unit-column regularized training systems of the
    folds for ``kappa``.
    """
    folds, _, mass = scorer._blocked
    kappa = 1.0
    for _, train, _ in folds:
        share = float(np.sum(mass[train])) / float(np.sum(mass))
        A = np.vstack(data_parts(scorer.data_used, scorer.A_re[train], scorer.A_im[train]))
        C = np.vstack((A, np.sqrt(value * share) * scorer.M_root))
        norms = np.linalg.norm(C, axis=0)
        kappa = max(kappa, float(np.linalg.cond(C[:, norms > 0.0] / norms[norms > 0.0])))
    cold = _cold_fold_losses(scorer, value)
    assert_roundoff_equal(scorer._fold_losses[value], cold, dimension=scorer.A_re.shape[1], condition_number=kappa)


def _cold_scorer(path, lambdas, **options):
    """A blocked-kf-1se scorer of the spectrum whose fold losses at ``lambdas`` are those of cold solves."""
    scorer = _blocked_scorer(path, **options)
    scorer._blocked_geometry()
    for value in lambdas:
        scorer._fold_losses[float(value)] = _cold_fold_losses(scorer, value)
    return scorer


@pytest.mark.parametrize(
    "path, options",
    [
        (ROOT / "tutorial" / "data" / "measured" / "LIB_data.txt", {}),
        (EXAMPLE, {"rbf_type": "PWL", "data_used": IM}),  # a rank-deficient penalty and a zero R_inf column
    ],
)
def test_blocked_kf_1se_warm_started_fold_solves_are_the_cold_solves_to_roundoff(path, options):
    # Each fold QP continues the Lawson-Hanson iteration from the solution at the nearest lambda already solved;
    # its end point is the Householder solution on the same passive set as a cold solve.
    # A decade between lambdas, down to 1e-8 where LIB_data.txt is ill-conditioned, keeps the starts far away.
    scorer = _blocked_scorer(path, **options)
    lambdas = np.geomspace(1e-8, 1e2, 11)
    for half in (lambdas[1::2], lambdas[::2]):  # a second call starts from the solutions of the first
        scorer.blocked_kfold_1se(half)
    for value in lambdas:
        _assert_cold_fold_losses(scorer, value)
    mean, se = scorer.blocked_kfold_1se(lambdas)
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(se))
    cold = _cold_scorer(path, lambdas, **options)
    assert _one_se(mean, se)[:2] == _one_se(*cold.blocked_kfold_1se(lambdas))[:2]
    assert cold.evaluations == 0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("rcond_min", [lambda_scores.GRAM_RCOND_MIN, np.inf])
def test_blocked_kf_1se_solves_one_fold_qp_from_scratch_per_spectrum(monkeypatch, rcond_min):
    # Solving all 11340 fold QPs of LIB_data.txt from scratch takes about 40 s; warm starts take a seventh of that.
    # The iterates follow the normal equations of their passive sets, or Householder solves where those are too
    # ill-conditioned (every one with rcond_min = inf); the end point is a Householder solve either way.
    monkeypatch.setattr(lambda_scores, "GRAM_RCOND_MIN", rcond_min)
    calls = []
    cold = ridge_nnls.solve_nnls
    monkeypatch.setattr(ridge_nnls, "solve_nnls", lambda *args: calls.append(1) or cold(*args))
    scorer = _blocked_scorer(EXAMPLE)
    selection = select_lambda("blocked-kf-1se", scorer)
    assert scorer.evaluations == selection.grid.size * len(scorer._blocked[0]) > 1000
    assert len(calls) == 1
    _assert_cold_fold_losses(scorer, selection.lambda_)
    # The same lambda, selected from the losses of cold solves on the same grid.
    cold = _cold_scorer(EXAMPLE, selection.grid)
    cold_selection = select_lambda("blocked-kf-1se", cold)
    assert cold.evaluations == 0
    np.testing.assert_array_equal(cold_selection.grid, selection.grid)
    assert cold_selection.lambda_ == selection.lambda_


@pytest.mark.slow
def test_blocked_kf_1se_selection_on_lib_data_is_unchanged_by_the_warm_starts():
    # The reference fallback lambda on LIB_data.txt, selected from a grid of 81 lambdas, on the legacy grid.
    selection = api.run_simple(
        ROOT / "tutorial" / "data" / "measured" / "LIB_data.txt", cv_type="blocked-kf-1se", **LEGACY_GRID
    ).lambda_selection
    assert selection.lambda_ == pytest.approx(10.0**-3.6, rel=1e-12) and selection.grid.size == 81


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_blocked_kf_1se_lambda_barely_depends_on_the_layout_seed(monkeypatch):
    entry = zarc_entry(FORTY, noise=0.05, seed=3)
    chosen = []
    for seed in (lambda_scores.BLOCK_SEED, 1, 2):
        monkeypatch.setattr(lambda_scores, "BLOCK_SEED", seed)
        chosen.append(api.run_simple(entry, cv_type="blocked-kf-1se").lambda_value)
    assert max(chosen) / min(chosen) <= 10.0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_every_search_scores_with_one_blas_thread(monkeypatch):
    # The systems are small, so BLAS threads only cost time: with 24 OpenBLAS threads on Windows,
    # blocked-kf-1se needs 170 s instead of 30 s on tutorial/data/measured/data_1.csv.
    def blas_threads():
        return {pool["num_threads"] for pool in threadpoolctl.threadpool_info() if pool["user_api"] == "blas"}

    if not blas_threads():
        pytest.skip("this BLAS (Apple Accelerate) has no thread pool that threadpoolctl can limit")
    A_re, A_im, Z_re, Z_im, M = _problem(seed=7, n=81)
    scorer = LambdaScorer(A_re, A_im, Z_re, Z_im, M, frequencies=np.geomspace(1e-2, 1e4, 81))
    threads = {}
    for name in ("gcv", "blocked_kfold_1se"):

        def recording(self, argument, name=name, real=getattr(LambdaScorer, name)):
            threads.setdefault(name, blas_threads())
            return real(self, argument)

        monkeypatch.setattr(LambdaScorer, name, recording)
    # Two threads around the searches, whatever OMP_NUM_THREADS and its relatives say (CI sets them to 1):
    # a search that left BLAS alone would score with two.
    with threadpoolctl.threadpool_limits(limits=2, user_api="blas"):
        before = blas_threads()
        if before == {1}:
            pytest.skip("this BLAS cannot use two threads here")
        select_lambda("GCV", scorer)
        select_lambda("blocked-kf-1se", scorer)
        after = blas_threads()
    assert threads == {"gcv": {1}, "blocked_kfold_1se": {1}}
    assert after == before  # each search lifts its limit again


def test_local_minima_merges_plateaus_and_splits_runs():
    scores = np.array([3.0, 1.0, 1.0, 2.0, np.inf, 5.0, 4.0, 6.0, 0.5])
    assert local_minima(scores) == [(1, 0, 3), (6, 5, 8), (8, 5, 8)]


def _underregularized_problem():
    """GCV keeps decreasing towards small lambda: the optimum sits on the lower boundary."""
    A_re, A_im, Z_re, Z_im, M = _problem(seed=8, noise=0.0)
    return LambdaScorer(A_re, A_im, Z_re, Z_im, M)


def test_boundary_optimum_warns_and_adaptive_expansion_moves_the_interval():
    scorer = _underregularized_problem()
    with pytest.warns(RuntimeWarning):
        selection = select_lambda("GCV", scorer, (1e-2, 1e2))
    assert selection.at_boundary and abs(np.log(selection.lambda_ / 1e-2)) <= brent_resolution(np.log(1e-2))
    with pytest.warns(RuntimeWarning):
        expanded = select_lambda("GCV", scorer, (1e-2, 1e2), adaptive=True, expansion_factor=10.0, max_expansions=2)
    assert expanded.at_boundary and abs(np.log(expanded.lambda_ / 1e-4)) <= brent_resolution(np.log(1e-4))
    assert expanded.grid[0] == pytest.approx(1e-4)


def test_interior_selection_does_not_warn_and_refines_off_grid():
    A_re, A_im, Z_re, Z_im, M = _problem(seed=9, noise=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        selection = select_lambda("GCV", LambdaScorer(A_re, A_im, Z_re, Z_im, M))
    assert not selection.at_boundary and selection.n_local_minima >= 1
    assert selection.grid.size == selection.scores.size == 201
    assert np.min(np.abs(np.log(selection.grid / selection.lambda_))) > 0.0
    assert selection.scores.flags.writeable is False


def test_unknown_method_and_custom_selection():
    with pytest.raises(ValueError):
        select_lambda("legacy-gcv", _underregularized_problem())
    custom = LambdaSelection(1e-3, "custom")
    summary = custom.summary()
    assert (summary["requested_method"], summary["effective_method"]) == ("custom", "custom")
    assert (summary["lambda"], summary["at_boundary"], summary["fallback_reason"]) == (1e-3, False, "")


@pytest.mark.parametrize("cv_type", ["GCV", "mGCV", "rGCV", "kf"])
def test_a_noise_free_lower_end_selection_is_kept_with_a_warning_by_default(cv_type):
    # Noise-free: these scores keep falling towards lambda -> 0, and so does the blocked held-out loss, whose
    # selection follows its widened grid below 1e-8. fallback_on_boundary="auto" keeps the lower end. On the
    # legacy grid 1/f: on the default grid mGCV selects inside the interval here.
    entry = zarc_entry(FORTY)
    with expected_warnings(LOWER_END.format(cv_type)):
        result = api.run_simple(entry, cv_type=cv_type, **LEGACY_GRID)
    selection = result.lambda_selection
    assert result.options.fallback_on_boundary == "auto"
    assert (selection.requested_method, selection.effective_method) == (cv_type, cv_type)
    assert selection.at_boundary and selection.fallback_reason == "" and selection.lambda_ < 1.1e-8
    assert any("on the lower end of the search interval" in text for text in result.warnings)


@pytest.mark.parametrize("cv_type", ["GCV", "rGCV", "kf"])
def test_on_the_default_grid_a_noise_free_lower_end_selection_is_kept_with_a_warning(cv_type):
    # The spectrum of the test above on the default grid: GCV, rGCV and kf still select the lower end and keep it.
    entry = zarc_entry(FORTY)
    with expected_warnings(LOWER_END.format(cv_type)):
        result = api.run_simple(entry, cv_type=cv_type)
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method) == (cv_type, cv_type)
    assert selection.at_boundary and selection.fallback_reason == "" and selection.lambda_ < 1.1e-8


def test_on_the_default_grid_mgcv_selects_inside_the_interval_of_the_noise_free_zarc():
    # Eight more basis functions than frequencies leave the mGCV score a minimum (measured 4.0e-8): no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = api.run_simple(zarc_entry(FORTY), cv_type="mGCV")
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "mGCV")
    assert not selection.at_boundary and not selection.fallback_reason and 2e-8 < selection.lambda_ < 1e-7


def test_the_noise_free_exact_zarc_keeps_the_mgcv_lower_end_by_default():
    with expected_warnings(LOWER_END.format("mGCV")):
        result = api.run_simple(ROOT / "tutorial" / "data" / "1ZARC_exact.csv")
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "mGCV")
    assert selection.at_boundary and selection.fallback_reason == "" and selection.lambda_ < 1.1e-8


@pytest.mark.parametrize(
    ("cv_type", "grid"),
    [
        *((cv_type, "legacy") for cv_type in ("GCV", "mGCV", "rGCV", "kf")),
        *((cv_type, "default") for cv_type in ("GCV", "rGCV", "kf")),
    ],
)
def test_a_lower_end_selection_falls_back_to_blocked_kf_1se_on_request(cv_type, grid):
    # fallback_on_boundary=True switches whatever blocked-kf-1se selects, here below the interval. On the legacy
    # grid 1/f every selector here selects the lower end; on the default grid mGCV selects inside it (above).
    entry, options = zarc_entry(FORTY), (LEGACY_GRID if grid == "legacy" else {})
    with pytest.warns(RuntimeWarning):
        result = api.run_simple(entry, cv_type=cv_type, fallback_on_boundary=True, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        blocked = api.run_simple(entry, cv_type="blocked-kf-1se", **options)
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method) == (cv_type, "blocked-kf-1se")
    assert selection.fallback_reason in result.warnings
    assert result.lambda_value == blocked.lambda_value < 1e-8
    np.testing.assert_array_equal(result.gamma, blocked.gamma)


def test_an_unknown_fallback_mode_is_rejected():
    for value in ("always", None, 2):
        with pytest.raises(ValueError, match="fallback_on_boundary must be 'auto', True, or False"):
            select_lambda("GCV", _underregularized_problem(), fallback_on_boundary=value)


DATA_1 = ROOT / "tutorial" / "data" / "measured" / "data_1.csv"
# The blocked-kf-1se lambda of data_1.csv, 10**-3.8, the reference fallback value. These runs are on the
# legacy grid 1/f, where mGCV selects the lower end; the default grid is tested below.
DATA_1_LAMBDA = 0.00015848931924611142
DATA_1_FALLBACK = (
    "mGCV selected lambda=1e-08, the lower end of the search interval [1e-08, 100]; blocked-kf-1se was used instead."
)


@pytest.fixture(scope="module")
def data_1_simple():
    # The final fit after the fallback peaks at the fast end, so the run also advises to select lambda again there.
    with expected_warnings(re.escape(DATA_1_FALLBACK), allowed=(EDGE_PEAK, FALLBACK_GRID)):
        return api.run_simple(DATA_1, **LEGACY_GRID)


def test_the_default_mgcv_on_data_1_falls_back_to_blocked_kf_1se(data_1_simple):
    # 107 frequencies from 999 Hz to 5 mHz: eight inductive points, charge-transfer arcs and an open Warburg
    # tail that mGCV chases down to the lower end 1e-8, where tr K is about 30 of 107.
    selection = data_1_simple.lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "blocked-kf-1se")
    assert not selection.at_boundary and selection.fallback_reason == DATA_1_FALLBACK
    assert data_1_simple.lambda_value == pytest.approx(DATA_1_LAMBDA, rel=1e-12)
    assert selection.fallback_reason in data_1_simple.warnings


# The default lambda of the bundled measured spectra on the default grid: mGCV selects inside its interval
# (1.84e-7, 2.20e-6 and 3.26e-7) and on the legacy grid on its lower end, so "auto" asks blocked-kf-1se, which
# selects 10**-3.4, 10**-3 and 10**-5 there (measured).
DEFAULT_GRID_FALLBACK = {
    "data_1.csv": 0.00039810717055349773,
    "LIB_data.txt": 0.001,
    "LIB_data_2.txt": 1e-05,
}
SLOW_END_PEAK = EDGE_PEAK + r"\S+ s, within .* of the slowest collocation time"


@pytest.mark.parametrize(
    "name",
    [pytest.param("data_1.csv", marks=pytest.mark.slow), pytest.param("LIB_data_2.txt", marks=pytest.mark.slow)]
    + ["LIB_data.txt"],
)
def test_on_the_default_grid_the_measured_spectra_fall_back_as_on_the_legacy_grid(name):
    # Without the fallback mGCV keeps its interior lambda here, and its DRT oscillates; "auto" makes the
    # legacy-grid test and falls back. The DRT of LIB_data_2.txt still peaks at the slow end of the grid at the
    # fallback lambda.
    path = ROOT / "tutorial" / "data" / "measured" / name
    with expected_warnings(allowed=(SLOW_END_PEAK,)):
        kept = api.run_simple(path, fallback_on_boundary=False)
    with expected_warnings(
        r"^mGCV selected lambda=\S+ on the collocation grid of the run and lambda=1e-08, the lower end of the search "
        r"interval \[1e-08, 100\], on the grid tau = 1/f; blocked-kf-1se was used instead\.$",
        allowed=(SLOW_END_PEAK,),
    ):
        result = api.run_simple(path)
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "blocked-kf-1se")
    assert (selection.fallback, selection.fallback_trigger) == ("used", "legacy_lower_end")
    assert result.lambda_value == pytest.approx(DEFAULT_GRID_FALLBACK[name], rel=1e-12) and not selection.at_boundary
    assert selection.requested_lambda == kept.lambda_value and not kept.lambda_selection.at_boundary
    assert kept.lambda_selection.fallback_trigger == "" and selection.fallback_reason in result.warnings


# An extension of the default grid keeps the legacy-grid test. Without the test mGCV would keep its interior
# lambda (1.7e-5 on LIB_data.txt with the (0, 1.8) that the grid diagnostics suggest on LIB_data_2.txt,
# 59 times below the 1e-3 of the default grid; 2.42e-6 with (1, 0.8)). blocked-kf-1se selects on the grid of the run
# (measured): 10**-2.6 and 10**-3.
EXTENDED_GRID_FALLBACK = {(0.0, 1.8): 0.002511886431509582, (1.0, 0.8): 0.001}
# The slow-mass and fast-limit warnings of LIB_data.txt on these grids, and the slow-end peak of the interior lambda.
EXTENDED_GRID_ALLOWED = (
    r"of the polarization resistance is carried by basis functions centred slower than",
    r"The DRT has not decayed at the fast limit of the measured band",
    SLOW_END_PEAK,
)


@pytest.mark.parametrize("extension", [(0.0, 1.8), pytest.param((1.0, 0.8), marks=pytest.mark.slow)], ids=str)
def test_an_extended_default_grid_falls_back_as_the_default_grid_does(extension):
    path = ROOT / "tutorial" / "data" / "measured" / "LIB_data.txt"
    with expected_warnings(allowed=EXTENDED_GRID_ALLOWED):
        kept = api.run_simple(path, tau_extension=extension, fallback_on_boundary=False)
    with expected_warnings(
        r"^mGCV selected lambda=\S+ on the collocation grid of the run and lambda=1e-08, the lower end of the search "
        r"interval \[1e-08, 100\], on the grid tau = 1/f; blocked-kf-1se was used instead\.$",
        allowed=EXTENDED_GRID_ALLOWED,
    ):
        result = api.run_simple(path, tau_extension=extension)
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "blocked-kf-1se")
    assert (selection.fallback, selection.fallback_trigger) == ("used", "legacy_lower_end")
    assert result.lambda_value == pytest.approx(EXTENDED_GRID_FALLBACK[extension], rel=1e-12)
    assert selection.requested_lambda == kept.lambda_value and not kept.lambda_selection.at_boundary
    assert result.lambda_value > 10.0 * kept.lambda_value


@pytest.mark.parametrize("path", [EXAMPLE, ROOT / "tutorial" / "data" / "measured" / "zarc_data.txt"])
def test_on_the_default_grid_a_selection_inside_the_interval_on_both_grids_is_kept(path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result, kept = api.run_simple(path), api.run_simple(path, fallback_on_boundary=False)
    selection = result.lambda_selection
    assert selection.effective_method == "mGCV" and (selection.fallback_trigger, selection.fallback) == ("", "")
    assert result.lambda_value == kept.lambda_value
    np.testing.assert_array_equal(result.gamma, kept.gamma)


def test_describe_names_the_end_of_an_interval_whose_lambda_squared_overflows():
    # describe() handles lambda**2 above about 1e154, where float arithmetic raises OverflowError.
    with expected_warnings(LOWER_END.format("GCV")):
        result = api.run_simple(DATA_1, lambda_interval=(1e200, 1e300), cv_type="GCV", fallback_on_boundary=False)
    assert result.lambda_selection.describe() == (
        "lambda = 1e+200 (GCV) on the lower end of the search interval [1e+200, 1e+300]."
    )
    upper = LambdaSelection(1e300, "GCV", grid=[1e200, 1e300], at_boundary=True)
    assert upper.describe() == "lambda = 1e+300 (GCV) on the upper end of the search interval [1e+200, 1e+300]."


def test_the_peak_analysis_of_data_1_fits_the_fallback_drt(data_1_simple):
    # The final fit after the fallback peaks at the fast end, so the run also advises to select lambda again there.
    with expected_warnings(
        re.escape(DATA_1_FALLBACK), allowed=(EDGE_PEAK, FALLBACK_GRID, r"Peak fit relative L2 error")
    ):
        result = api.run_peak_analysis(DATA_1, N_peaks=2, **LEGACY_GRID)
    assert result.simple.lambda_selection.effective_method == "blocked-kf-1se"
    assert result.simple.lambda_value == pytest.approx(DATA_1_LAMBDA, rel=1e-12)
    np.testing.assert_array_equal(result.simple.gamma, data_1_simple.gamma)


def test_the_bayesian_run_of_data_1_samples_at_the_fallback_lambda():
    # The final fit after the fallback peaks at the fast end, so the run also advises to select lambda again there.
    with expected_warnings(re.escape(DATA_1_FALLBACK), allowed=(EDGE_PEAK, FALLBACK_GRID, BAND_TAIL, *SHORT_CHAINS)):
        result = api.run_bayesian(DATA_1, NMC_sample=120, burn_in=60, n_chains=2, seed=1, **LEGACY_GRID)
    assert result.simple.lambda_selection.effective_method == "blocked-kf-1se"
    assert result.simple.lambda_value == pytest.approx(DATA_1_LAMBDA, rel=1e-12)
    assert result.warnings.count(DATA_1_FALLBACK) == 1
    assert np.all(np.isfinite(result.upper_bound)) and result.diagnostics["ess_bulk_min"] > 0.0


class _FirstCellScorer:
    """GCV minimum a third of a grid step inside the lower end; blocked loss minimal at lambda = 1."""

    def __init__(self, lower, upper):
        self.optimum = np.log(lower) + np.log(upper / lower) / (SCAN_POINTS - 1) / 3.0

    def gcv(self, log_lambda):
        return 1.0 + (log_lambda - self.optimum) ** 2

    def blocked_kfold_1se(self, lambdas):
        log_lambda = np.log10(np.asarray(lambdas))
        return 1.0 + log_lambda**2, np.full(log_lambda.shape, 0.01)


def test_a_minimum_refined_inside_the_first_grid_cell_is_a_lower_end_selection():
    scorer = _FirstCellScorer(1e-2, 1e2)
    with expected_warnings(LOWER_END.format("GCV")):
        kept = select_lambda("GCV", scorer, (1e-2, 1e2), fallback_on_boundary=False)
    assert kept.effective_method == "GCV" and kept.at_boundary and not kept.fallback_reason and kept.fallback == ""
    # The blocked held-out loss has an interior minimum: both "auto" (the default) and True select with it.
    for mode in ("auto", True):
        with expected_warnings(r"GCV selected lambda=0\.01\d*, the lower end .*; blocked-kf-1se was used instead\.$"):
            selection = select_lambda("GCV", scorer, (1e-2, 1e2), fallback_on_boundary=mode)
        assert (selection.requested_method, selection.effective_method) == ("GCV", "blocked-kf-1se")
        assert selection.fallback_reason and 0.1 < selection.lambda_ < 10.0 and not selection.at_boundary


# The blocked-kf-1se selection that fallback_on_boundary="auto" replaces a lower-end selection with, and the one it
# does not use because its one-SE rule ran to the upper end of its widened grid.
FALLBACK_USED = r"{} selected lambda=\S+, the lower end .*; blocked-kf-1se was used instead\.$"
UNUSED_FALLBACK = r"the blocked-kf-1se fallback was not used: its one-SE rule ran to the upper end of its grid"
# The default lambda of the bundled measured spectra: mGCV at the lower end, replaced by blocked-kf-1se inside the
# interval; the reference values, as in tests/golden/ (10**-3.6, 10**-4.8 and 10**-3.8).
MEASURED_FALLBACK = {
    "LIB_data.txt": 0.0002511886431509582,
    "LIB_data_2.txt": 1.584893192461114e-05,
    "data_1.csv": DATA_1_LAMBDA,
}


class _UpwardScorer:
    """GCV falling to the lower end; blocked held-out loss falling towards large lambda, or least at ``optimum``."""

    def __init__(self, optimum=None):
        self.optimum = optimum

    def gcv(self, log_lambda):
        return 1.0 + 1e-3 * log_lambda

    mgcv = rgcv = kfold = gcv

    def blocked_kfold_1se(self, lambdas):
        log_lambda = np.log10(np.asarray(lambdas))
        mean = -log_lambda if self.optimum is None else 1.0 + (log_lambda - np.log10(self.optimum)) ** 2
        return mean, np.full(log_lambda.shape, 0.01)


class _TieScorer:
    """GCV falling to the lower end; blocked held-out loss low up to ``lower`` and high above it, so that its
    one-SE rule selects the grid node at ``lower`` itself."""

    def __init__(self, lower):
        self.lower = lower

    def gcv(self, log_lambda):
        return 1.0 + 1e-3 * log_lambda

    mgcv = rgcv = kfold = gcv

    def blocked_kfold_1se(self, lambdas):
        lambdas = np.asarray(lambdas)
        return np.where(lambdas <= self.lower * (1.0 + 1e-9), 0.0, 1.0), np.full(lambdas.shape, 0.01)


@pytest.mark.parametrize("lower", [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
def test_a_fallback_that_selects_the_lower_end_itself_is_decided_the_same_way_for_every_interval(lower):
    # Regression. The scan returns exp(log(lower)), which lies a few units in the last place below or above
    # ``lower`` (1e-8: 9.999999999999982e-09 with NumPy 2.5.5, 1.0000000000000018e-08 with NumPy 1.26.0 on Linux;
    # 1e-6: 1.0000000000000004e-06 with both), and the blocked grid holds ``lower`` exactly. "auto" used the
    # blocked-kf-1se selection only if it was larger as a float, so the same tie was a fallback for one interval
    # and none for another, and for the default interval on one platform and not on another (Boundary20 C06
    # under mGCV: the test of its fallback failed on Linux with NumPy 1.26.0). A tie now counts as the
    # blocked-kf-1se selection, as it did for the default interval on the stacks of the golden outputs.
    with expected_warnings(FALLBACK_USED.format("GCV")):
        selection = select_lambda("GCV", _TieScorer(lower), (lower, 1e2))
    assert (selection.requested_method, selection.effective_method) == ("GCV", "blocked-kf-1se")
    assert selection.fallback == "used" and selection.lambda_ == lower
    assert abs(np.log(selection.requested_lambda / lower)) <= brent_resolution(np.log(lower))


def test_auto_keeps_a_lower_end_selection_whose_fallback_runs_to_the_upper_end():
    scorer = _UpwardScorer()
    with expected_warnings(UNUSED_FALLBACK, LOWER_END.format("GCV")) as caught:
        kept = select_lambda("GCV", scorer, (1e-2, 1e2))
    assert (kept.requested_method, kept.effective_method) == ("GCV", "GCV") and kept.at_boundary
    assert abs(np.log(kept.lambda_ / 1e-2)) <= brent_resolution(np.log(1e-2))
    assert kept.requested_lambda == kept.lambda_
    unused = [str(record.message) for record in caught if "fallback was not used" in str(record.message)]
    # Three widenings of 100 above the interval, none below it: the loss falls towards large lambda.
    assert unused == [kept.fallback_reason] and "(lambda=1e+08 on its grid [0.01, 1e+08])" in unused[0]
    assert kept.fallback == "refused"
    assert "Check the grid diagnostics" in unused[0]
    # True is an explicit request: it takes the upper end, with the warnings of that selection.
    with expected_warnings(
        FALLBACK_USED.format("GCV"),
        r"blocked-kf-1se selected lambda=1e\+08, outside the requested lambda_interval",
        r"blocked-kf-1se selected lambda=\S+ on the upper end of the search interval \[0\.01, 1e\+08\]",
    ):
        taken = select_lambda("GCV", scorer, (1e-2, 1e2), fallback_on_boundary=True)
    assert (taken.requested_method, taken.effective_method) == ("GCV", "blocked-kf-1se") and taken.at_boundary
    assert taken.lambda_ == pytest.approx(1e8, rel=1e-12) and taken.requested_lambda == kept.lambda_
    assert taken.fallback == "used"


def test_auto_keeps_a_lower_end_selection_whose_fallback_lies_above_the_interval():
    # The loss is least at 1e4: the grid is widened to 1e6, and the one-SE rule stops inside it, above 1e2.
    with expected_warnings(
        r"ran above the requested lambda_interval \[0\.01, 100\] \(lambda=1e\+04 on its grid \[0\.01, 1e\+06\]\)",
        LOWER_END.format("GCV"),
    ):
        kept = select_lambda("GCV", _UpwardScorer(1e4), (1e-2, 1e2))
    assert kept.effective_method == "GCV" and kept.requested_lambda == kept.lambda_ and kept.lambda_ < 1.1e-2
    # A loss least inside the interval replaces the lower end.
    with expected_warnings(FALLBACK_USED.format("GCV")):
        used = select_lambda("GCV", _UpwardScorer(10.0), (1e-2, 1e2))
    assert (used.requested_method, used.effective_method) == ("GCV", "blocked-kf-1se") and not used.at_boundary
    assert used.lambda_ == pytest.approx(10.0, rel=1e-12) and used.requested_lambda == kept.lambda_


def test_requested_lambda_is_summarised_and_described_when_a_fallback_replaced_it():
    custom = api.run_simple(zarc_entry(), cv_type="custom", reg_param=1e-3, **LEGACY_GRID).lambda_selection
    assert custom.requested_lambda == custom.lambda_ == 1e-3 and custom.summary()["requested_lambda"] == 1e-3
    assert custom.describe() == "lambda = 0.001 (custom)."
    replaced = LambdaSelection(6.3, "blocked-kf-1se", requested_method="mGCV", requested_lambda=1e-8)
    assert replaced.summary()["requested_lambda"] == 1e-8 and replaced.summary()["lambda"] == 6.3
    assert replaced.describe() == (
        "lambda = 6.3 (blocked-kf-1se, by fallback from the requested mGCV, which selected 1e-08)."
    )


@pytest.mark.parametrize("case_id", ["C07", pytest.param("C19", marks=pytest.mark.slow)])
def test_auto_keeps_the_mgcv_lower_end_of_a_target_faster_than_the_grid(case_id):
    # A fallback to 1e8, the upper end of the widened grid, would give three warnings: a DRT area of 1.9e-5 Ohm
    # for a true 10 Ohm on C07, and a relative impedance error of 15.0 % against 10.9 % at 1e-8. "auto" refuses
    # it; the refused fallback beside the edge peak adds the advice to select lambda again on an extended grid.
    with expected_warnings(UNUSED_FALLBACK, LOWER_END.format("mGCV"), FALLBACK_GRID, allowed=(EDGE_PEAK,)) as caught:
        result = api.run_simple(boundary20_spectrum(case_id), **STUDY_OPTIONS, cv_type="mGCV", **LEGACY_GRID)
    selection = result.lambda_selection
    assert abs(np.log(result.lambda_value / DEFAULT_LAMBDA_INTERVAL[0])) <= BOUNDARY_LOG_ATOL
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "mGCV") and selection.at_boundary
    assert selection.requested_lambda == selection.lambda_
    unused = [str(record.message) for record in caught if "fallback was not used" in str(record.message)]
    assert unused == [selection.fallback_reason] and result.warnings.count(selection.fallback_reason) == 1
    assert "(lambda=1e+08 on its grid [1e-14, 1e+08])" in unused[0]
    assert grid_diagnostics.polarization_resistance(result.out_tau, result.gamma) > 1.0


def test_auto_still_falls_back_inside_the_interval_on_c06():
    # At the fallback lambda (6.3) gamma has not decayed at the first node: the fast end level warns, and the used
    # fallback beside it adds the advice to select lambda again on an extended grid.
    with expected_warnings(FALLBACK_USED.format("mGCV"), FALLBACK_GRID, allowed=(FAST_LEVEL, R_INF_SPREAD)):
        result = api.run_simple(boundary20_spectrum("C06"), **STUDY_OPTIONS, cv_type="mGCV", **LEGACY_GRID)
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "blocked-kf-1se")
    assert abs(np.log(selection.requested_lambda / DEFAULT_LAMBDA_INTERVAL[0])) <= BOUNDARY_LOG_ATOL
    assert DEFAULT_LAMBDA_INTERVAL[0] < selection.lambda_ < DEFAULT_LAMBDA_INTERVAL[1]
    assert selection.lambda_ != selection.requested_lambda and not selection.at_boundary


@pytest.mark.slow
def test_fallback_on_request_still_takes_the_upper_end_on_c07():
    # At 1e8 the DRT has not decayed at the first node, so the used fallback beside it adds the advice to select
    # lambda again on an extended grid; the R_inf spread over a DRT of 2e-5 Ohm may warn as well.
    with expected_warnings(
        FALLBACK_USED.format("mGCV"),
        r"blocked-kf-1se selected lambda=1e\+08, outside the requested lambda_interval",
        r"blocked-kf-1se selected lambda=\S+ on the upper end of the search interval \[1e-14, 1e\+08\]",
        FAST_LEVEL,
        FALLBACK_GRID,
        allowed=(R_INF_SPREAD,),
    ):
        result = api.run_simple(
            boundary20_spectrum("C07"), **STUDY_OPTIONS, cv_type="mGCV", fallback_on_boundary=True, **LEGACY_GRID
        )
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "blocked-kf-1se")
    assert selection.lambda_ == pytest.approx(1e8, rel=1e-12) and selection.at_boundary
    assert abs(np.log(selection.requested_lambda / DEFAULT_LAMBDA_INTERVAL[0])) <= BOUNDARY_LOG_ATOL


@pytest.mark.parametrize(
    "name",
    [pytest.param("LIB_data.txt", marks=pytest.mark.slow), pytest.param("LIB_data_2.txt", marks=pytest.mark.slow)]
    + ["data_1.csv"],
)
def test_the_measured_spectra_keep_their_fallback_lambda(name):
    # The final fit after the fallback peaks at the fast end, so the run also advises to select lambda again there.
    with expected_warnings(FALLBACK_USED.format("mGCV"), allowed=(EDGE_PEAK, FALLBACK_GRID)):
        result = api.run_simple(ROOT / "tutorial" / "data" / "measured" / name, **LEGACY_GRID)
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "blocked-kf-1se")
    assert result.lambda_value == pytest.approx(MEASURED_FALLBACK[name], rel=1e-12)
    assert abs(np.log(selection.requested_lambda / DEFAULT_LAMBDA_INTERVAL[0])) <= BOUNDARY_LOG_ATOL


class _InteriorScorer:
    """GCV least at ``optimum``; blocked held-out loss least at ``blocked``, or falling towards large lambda."""

    def __init__(self, optimum, blocked=None):
        self.optimum, self.blocked, self.blocked_calls = np.log(optimum), blocked, 0

    def gcv(self, log_lambda):
        return 1.0 + (log_lambda - self.optimum) ** 2

    mgcv = rgcv = kfold = gcv

    def blocked_kfold_1se(self, lambdas):
        self.blocked_calls += 1
        log_lambda = np.log10(np.asarray(lambdas))
        mean = -log_lambda if self.blocked is None else 1.0 + (log_lambda - np.log10(self.blocked)) ** 2
        return mean, np.full(log_lambda.shape, 0.01)


class _LegacyScorers:
    """A ``legacy_grid_scorer``: counts its calls and returns a GCV falling to the lower end, one least at
    ``optimum``, or raises ``error``."""

    def __init__(self, optimum=None, error=None):
        self.optimum, self.error, self.calls = optimum, error, 0

    def __call__(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return _UpwardScorer() if self.optimum is None else _InteriorScorer(self.optimum)


class _UnscorableScorer:
    def gcv(self, log_lambda):
        return np.inf


# The reason of a fallback that the legacy-grid test of "auto" asked: GCV selects 0.1 on the grid of the run, and
# the lower end on the legacy grid.
LEGACY_LOWER_END = (
    r"^GCV selected lambda=0\.1 on the collocation grid of the run and lambda=0\.01, the lower end of the search "
    r"interval \[0\.01, 100\], on the grid tau = 1/f; "
)
LEGACY_NOTE = r"^The GCV selection was not tested on the grid tau = 1/f \(.+\); fallback_on_boundary='auto' kept it"


def test_auto_asks_blocked_kf_1se_when_the_selection_on_the_legacy_grid_is_on_the_lower_end():
    legacy = _LegacyScorers()
    with expected_warnings(LEGACY_LOWER_END + r"blocked-kf-1se was used instead\.$") as caught:
        selection = select_lambda("GCV", _InteriorScorer(0.1, blocked=10.0), (1e-2, 1e2), legacy_grid_scorer=legacy)
    assert legacy.calls == 1 and [str(record.message) for record in caught] == [selection.fallback_reason]
    assert (selection.requested_method, selection.effective_method) == ("GCV", "blocked-kf-1se")
    assert selection.lambda_ == pytest.approx(10.0, rel=1e-12) and not selection.at_boundary
    assert abs(np.log(selection.requested_lambda / 0.1)) <= brent_resolution(np.log(0.1))
    assert (selection.fallback, selection.fallback_trigger, selection.note) == ("used", "legacy_lower_end", "")
    summary = selection.summary()
    assert (summary["fallback"], summary["fallback_trigger"]) == ("used", "legacy_lower_end")


def test_the_legacy_grid_test_covers_gcv_mgcv_and_rgcv_and_not_kf():
    # On noisy white-noise controls kf would make the test fire where the rule of the lower end keeps its lambda,
    # so kf is not in LEGACY_LOWER_END_METHODS: it keeps the rule of the lower end alone. The scorers of the test
    # above, under every selector of the GCV family.
    assert LEGACY_LOWER_END_METHODS == ("GCV", "mGCV", "rGCV") and "kf" in FALLBACK_METHODS
    for method in LEGACY_LOWER_END_METHODS:
        legacy = _LegacyScorers()
        reason = LEGACY_LOWER_END.replace("^GCV", f"^{method}") + r"blocked-kf-1se was used instead\.$"
        with expected_warnings(reason):
            selection = select_lambda(
                method, _InteriorScorer(0.1, blocked=10.0), (1e-2, 1e2), legacy_grid_scorer=legacy
            )
        assert legacy.calls == 1 and (selection.requested_method, selection.fallback_trigger) == (
            method,
            "legacy_lower_end",
        )
    scorer, legacy = _InteriorScorer(0.1, blocked=10.0), _LegacyScorers()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        selection = select_lambda("kf", scorer, (1e-2, 1e2), legacy_grid_scorer=legacy)
    assert legacy.calls == 0 and scorer.blocked_calls == 0
    assert (selection.effective_method, selection.fallback_trigger, selection.fallback) == ("kf", "", "")
    assert abs(np.log(selection.lambda_ / 0.1)) <= brent_resolution(np.log(0.1))


def test_auto_keeps_an_interior_selection_that_is_interior_on_the_legacy_grid_too():
    scorer, legacy = _InteriorScorer(0.1, blocked=10.0), _LegacyScorers(optimum=0.3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        selection = select_lambda("GCV", scorer, (1e-2, 1e2), legacy_grid_scorer=legacy)
    assert legacy.calls == 1 and scorer.blocked_calls == 0
    assert (selection.effective_method, selection.fallback_reason, selection.fallback) == ("GCV", "", "")
    assert (selection.fallback_trigger, selection.note) == ("", "")
    assert abs(np.log(selection.lambda_ / 0.1)) <= brent_resolution(np.log(0.1))


@pytest.mark.parametrize(
    "legacy",
    [_LegacyScorers(error=np.linalg.LinAlgError("Matrix is singular")), lambda: _UnscorableScorer()],
    ids=["assembly fails", "no finite score"],
)
def test_a_legacy_grid_test_that_cannot_be_made_keeps_the_selection_with_a_note(legacy):
    scorer = _InteriorScorer(0.1, blocked=10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        selection = select_lambda("GCV", scorer, (1e-2, 1e2), legacy_grid_scorer=legacy)
    assert re.search(LEGACY_NOTE, selection.note) and scorer.blocked_calls == 0
    assert (selection.effective_method, selection.fallback_reason, selection.fallback_trigger) == ("GCV", "", "")
    assert abs(np.log(selection.lambda_ / 0.1)) <= brent_resolution(np.log(0.1))


def test_auto_keeps_the_selection_when_blocked_kf_1se_asked_by_the_legacy_test_is_not_larger():
    # The blocked loss is least at 0.02: its one-SE rule selects 10**-1.6, below the GCV selection 0.1. As after a
    # lower-end selection, "auto" keeps the selection and says nothing; the trigger is recorded.
    scorer = _InteriorScorer(0.1, blocked=0.02)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        selection = select_lambda("GCV", scorer, (1e-2, 1e2), legacy_grid_scorer=_LegacyScorers())
    assert scorer.blocked_calls == 1 and selection.effective_method == "GCV" and not selection.at_boundary
    assert (selection.fallback_reason, selection.fallback, selection.fallback_trigger) == ("", "", "legacy_lower_end")
    assert selection.requested_lambda == selection.lambda_


def test_auto_refuses_a_fallback_asked_by_the_legacy_test_that_runs_to_the_upper_end():
    with expected_warnings(LEGACY_LOWER_END + UNUSED_FALLBACK) as caught:
        selection = select_lambda("GCV", _InteriorScorer(0.1), (1e-2, 1e2), legacy_grid_scorer=_LegacyScorers())
    assert [str(record.message) for record in caught] == [selection.fallback_reason]
    assert (selection.effective_method, selection.fallback, selection.fallback_trigger) == (
        "GCV",
        "refused",
        "legacy_lower_end",
    )
    assert not selection.at_boundary and selection.requested_lambda == selection.lambda_
    assert "(lambda=1e+08 on its grid [0.01, 1e+08])" in selection.fallback_reason


def test_false_true_and_a_lower_end_selection_make_no_legacy_grid_test():
    for mode in (False, True):
        legacy = _LegacyScorers()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            selection = select_lambda(
                "GCV", _InteriorScorer(0.1, 10.0), (1e-2, 1e2), fallback_on_boundary=mode, legacy_grid_scorer=legacy
            )
        assert legacy.calls == 0 and selection.effective_method == "GCV" and selection.fallback_trigger == ""
    # A lower-end selection follows the rule of the lower end, whatever the legacy grid gives.
    legacy = _LegacyScorers(optimum=0.3)
    with expected_warnings(FALLBACK_USED.format("GCV")):
        selection = select_lambda("GCV", _UpwardScorer(10.0), (1e-2, 1e2), legacy_grid_scorer=legacy)
    assert legacy.calls == 0 and (selection.effective_method, selection.fallback_trigger) == (
        "blocked-kf-1se",
        "lower_end",
    )


@pytest.fixture
def legacy_grid_tests(monkeypatch):
    """Count the legacy-grid tests of the runs and their assemblies on the legacy grid."""
    tests, assemblies = [], []
    test, prepare = lambda_selection._legacy_lower_end, ridge_core.prepare_ridge_system

    def counted_test(*args):
        tests.append(args[0])
        return test(*args)

    def counted_prepare(entry, options):
        grid = (options.tau_mode, tuple(options.tau_extension), options.tau_grid)
        assemblies.append(grid == (LEGACY_GRID["tau_mode"], LEGACY_GRID["tau_extension"], None))
        return prepare(entry, options)

    monkeypatch.setattr(lambda_selection, "_legacy_lower_end", counted_test)
    monkeypatch.setattr(ridge_core, "prepare_ridge_system", counted_prepare)
    return tests, assemblies


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.filterwarnings("ignore::pyDRTtools.grid_diagnostics.CollocationGridWarning")
@pytest.mark.parametrize(
    ("options", "tested"),
    [
        ({}, True),
        ({"cv_type": "GCV"}, True),
        ({"cv_type": "rGCV"}, True),
        ({"cv_type": "kf"}, False),
        ({"cv_type": "custom", "reg_param": 1e-3}, False),
        ({"cv_type": "LC"}, False),
        ({"cv_type": "re-im"}, False),
        ({"cv_type": "blocked-kf-1se"}, False),
        ({"fallback_on_boundary": False}, False),
        ({"fallback_on_boundary": True}, False),
        (LEGACY_GRID, False),
        # Every extension of the grid tau = 1/(2 pi f) is tested, not the default one alone.
        ({"tau_extension": (0.0, 0.0)}, True),
        ({"tau_extension": (0.5, 0.8)}, True),
        ({"tau_extension": (0.0, 1.8)}, True),
        ({"tau_mode": "1/f", "tau_extension": (0.0, 0.8)}, False),
        ({"tau_grid": tuple(np.logspace(-6.0, 2.0, 60))}, False),
    ],
    ids=lambda value: str(value) if isinstance(value, bool) else ",".join(map(str, value)) or "default",
)
def test_only_auto_on_a_grid_of_tau_1_over_2pi_f_selects_on_the_legacy_grid_too(legacy_grid_tests, options, tested):
    # On the example mGCV, GCV, rGCV and kf select inside their interval on both grids: nothing falls back. kf makes
    # no legacy-grid test (LEGACY_LOWER_END_METHODS): no second selection, no assembly on 1/f. Grids of tau = 1/f
    # and a custom tau_grid keep the rule of the lower end alone.
    tests, assemblies = legacy_grid_tests
    result = api.run_simple(EXAMPLE, **options)
    on_legacy_grid = options == LEGACY_GRID
    assert len(tests) == int(tested) and sum(assemblies) == int(tested) + int(on_legacy_grid)
    assert result.lambda_selection.fallback_trigger == "" and result.lambda_selection.note == ""


def test_a_run_whose_legacy_grid_test_fails_keeps_its_lambda_and_notes_why(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kept = api.run_simple(EXAMPLE, fallback_on_boundary=False)
    prepare = ridge_core.prepare_ridge_system

    def failing(entry, options):
        if options.tau_mode == LEGACY_GRID["tau_mode"]:
            raise np.linalg.LinAlgError("Matrix is singular")
        return prepare(entry, options)

    monkeypatch.setattr(ridge_core, "prepare_ridge_system", failing)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = api.run_simple(EXAMPLE)
    note = result.lambda_selection.note
    assert note.startswith("The mGCV selection was not tested on the grid tau = 1/f (Matrix is singular)")
    assert note in result.notes and result.lambda_value == kept.lambda_value
    np.testing.assert_array_equal(result.gamma, kept.gamma)


class _BlockedScorer:
    """Blocked held-out loss with its minimum at ``optimum``."""

    def __init__(self, optimum):
        self.optimum = optimum

    def blocked_kfold_1se(self, lambdas):
        log_lambda = np.log10(np.asarray(lambdas) / self.optimum)
        return 1.0 + log_lambda**2, np.full(log_lambda.shape, 0.01)


def test_blocked_kf_1se_warns_when_its_widened_grid_selects_outside_the_interval():
    with pytest.warns(RuntimeWarning):
        outside = select_lambda("blocked-kf-1se", _BlockedScorer(1e-5), (1e-2, 1e2))
    assert outside.lambda_ < 1e-2 and not outside.at_boundary
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inside = select_lambda("blocked-kf-1se", _BlockedScorer(1.0), (1e-2, 1e2))
    assert 1e-2 < inside.lambda_ < 1e2


def test_blocked_kf_1se_handles_finite_bounds_whose_ratio_overflows():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        selection = select_lambda("blocked-kf-1se", _BlockedScorer(1.0), (1e-200, 1e200))

    assert selection.lambda_ == pytest.approx(1.0)
    assert selection.grid.size == 2001
    assert selection.grid[0] == 1e-200 and selection.grid[-1] == 1e200
    assert np.all(np.isfinite(selection.grid)) and np.all(np.diff(selection.grid) > 0.0)


class _FallingScorer:
    """Blocked held-out loss that keeps falling towards lambda -> 0; records every scored grid."""

    def __init__(self):
        self.grids = []

    def blocked_kfold_1se(self, lambdas):
        self.grids.append(np.asarray(lambdas, dtype=float))
        log_lambda = np.log10(self.grids[-1])
        return log_lambda, np.full(log_lambda.shape, 0.01)


@pytest.mark.parametrize("adaptive", [False, True])
def test_blocked_kf_1se_widens_its_grid_by_the_expansion_settings_and_reports_it(adaptive):
    scorer = _FallingScorer()
    with pytest.warns(RuntimeWarning) as caught:
        selection = select_lambda("blocked-kf-1se", scorer, (1e-2, 1e2), adaptive, 10.0, 2)
    # two extensions of one decade each, scored once each: adaptive does not restart the search on a wider interval
    assert len(scorer.grids) == 3 and selection.grid[0] == pytest.approx(1e-4)
    assert selection.at_boundary and selection.lambda_ == selection.grid[0]
    boundary = [str(record.message) for record in caught if "end of the search interval" in str(record.message)]
    assert len(boundary) == 1 and "after 2 expansion(s)" in boundary[0]
    assert "raise lambda_max_expansions" in boundary[0] and "adaptive_lambda_interval" not in boundary[0]


def test_blocked_kf_1se_widens_an_interval_of_no_whole_number_of_steps_by_the_expansion_factor():
    # The two-point grid of this interval has a spacing of 1.1, not 0.2 decades; each extension still covers 100.
    scorer = _FallingScorer()
    with pytest.warns(RuntimeWarning):
        selection = select_lambda("blocked-kf-1se", scorer, (1e-3, 1.1e-3), False, 100.0, 1)
    assert 100.0 <= 1e-3 / selection.grid[0] < 100.0 * 1.1


def test_blocked_kf_1se_can_expand_a_grid_whose_end_ratio_overflows():
    scorer = _FallingScorer()
    with pytest.warns(RuntimeWarning):
        selection = select_lambda("blocked-kf-1se", scorer, (1e-200, 1e200), False, 10.0, 2)

    assert len(scorer.grids) == 3 and selection.grid.size == 2011
    assert selection.lambda_ / 1e-202 == pytest.approx(1.0)
    assert selection.at_boundary and selection.lambda_ == selection.grid[0]
    assert np.all(np.isfinite(selection.grid)) and np.all(selection.grid > 0.0)


def test_blocked_kf_1se_on_too_few_frequencies_is_an_input_error():
    # A property of the spectrum, as in a batch of files of different lengths, not a solver failure.
    with pytest.raises(EISInputError, match="needs at least 40 frequencies; this spectrum has 20"):
        api.run_simple(zarc_entry(FORTY[::2], noise=0.05, seed=3), cv_type="blocked-kf-1se")


def test_the_boundary_warning_suggests_the_adaptive_interval_only_when_it_is_off():
    for adaptive, expansions in ((False, 0), (True, 2)):
        with pytest.warns(RuntimeWarning) as caught:
            select_lambda("GCV", _underregularized_problem(), (1e-2, 1e2), adaptive, 10.0, 2)
        text = " ".join(str(record.message) for record in caught)
        assert f"after {expansions} expansion(s)" in text
        assert ("set adaptive_lambda_interval=True" in text) is not adaptive
        assert ("raise lambda_max_expansions" in text) is adaptive


class _InteriorValleyScorer:
    """Grid minimum on the lower end; a narrower interior valley between two grid points refines lower."""

    def __init__(self, lower, upper):
        self.lower, step = np.log(lower), np.log(upper / lower) / (SCAN_POINTS - 1)
        self.centre, self.slope = self.lower + 100.5 * step, 1.002 / step

    def gcv(self, log_lambda):
        return min(1.0 + 1e-3 * (log_lambda - self.lower), 0.5 + self.slope * abs(log_lambda - self.centre))


def test_a_lower_score_refined_in_an_interior_valley_is_an_interior_selection():
    scorer = _InteriorValleyScorer(1e-2, 1e2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        selection = select_lambda("GCV", scorer, (1e-2, 1e2))
    assert np.argmin(selection.scores) == 0 and not selection.at_boundary
    assert selection.effective_method == "GCV"
    assert abs(np.log(selection.lambda_) - scorer.centre) <= brent_resolution(scorer.centre)


def test_kf_on_a_noise_free_two_arc_spectrum_falls_back_on_request():
    with pytest.warns(RuntimeWarning):
        result = api.run_simple(
            ROOT / "tutorial" / "data" / "2ZARC1_truth.csv", cv_type="kf", fallback_on_boundary=True
        )
    selection = result.lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("kf", "blocked-kf-1se")


def test_one_se_rule_picks_the_largest_lambda_within_one_standard_error():
    mean = np.array([5.0, 3.0, 1.25, 1.0, 1.2, 1.5, 3.0])
    se = np.array([0.3, 0.3, 0.3, 0.3, np.nan, 0.3, 0.3])
    minimum, selected, admissible = _one_se(mean, np.full(7, 0.3))
    # the minimum is at index 3; indices 2 and 4 are within one SE, and the rule moves to larger lambda
    assert (minimum, selected) == (3, 4) and admissible.tolist() == [False, False, True, True, True, False, False]
    # a point without a finite standard error is not admissible
    assert _one_se(mean, se)[:2] == (3, 3)
    assert _one_se(np.full(3, np.nan), np.ones(3)) is None


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_bayesian_band_is_sampled_at_the_fallback_lambda():
    # The legacy grid 1/f, on which mGCV selects the lower end of this noise-free spectrum.
    ridge = dict(rbf_type="PWL", **LEGACY_GRID)
    result = api.run_bayesian(
        zarc_entry(FORTY), **ridge, NMC_sample=30, burn_in=10, n_chains=1, seed=1, fallback_on_boundary=True
    )
    selection = result.simple.lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "blocked-kf-1se")
    assert selection.fallback_reason in result.warnings
    blocked = api.run_simple(zarc_entry(FORTY), **ridge, cv_type="blocked-kf-1se")
    assert result.simple.lambda_value == blocked.lambda_value
    np.testing.assert_array_equal(result.simple.mu, blocked.mu)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_other_selectors_and_unscorable_spectra_keep_their_lower_end_selection():
    lc = api.run_simple(zarc_entry(), cv_type="LC").lambda_selection
    assert lc.effective_method == lc.requested_method == "LC" and not lc.fallback_reason
    # blocked-kf-1se cannot score a scorer without frequencies, so GCV keeps its boundary choice and says why
    selection = select_lambda("GCV", _underregularized_problem(), (1e-2, 1e2), fallback_on_boundary=True)
    assert selection.effective_method == selection.requested_method == "GCV" and selection.at_boundary
    assert selection.fallback_reason and selection.fallback == "not applicable"
    short = api.run_simple(zarc_entry(np.logspace(-2.0, 6.0, 30)), cv_type="GCV", fallback_on_boundary=True)
    assert short.lambda_selection.effective_method == "GCV" and short.lambda_selection.fallback_reason in short.warnings
    assert short.lambda_selection.fallback == "not applicable"
    # "auto" keeps them with the boundary warning alone: blocked validation is not applicable, not failed.
    with expected_warnings(LOWER_END.format("GCV")):
        selection = select_lambda("GCV", _underregularized_problem(), (1e-2, 1e2))
    assert selection.effective_method == "GCV" and selection.at_boundary and selection.fallback_reason == ""
    assert selection.fallback == ""
    with expected_warnings(LOWER_END.format("GCV")):
        short = api.run_simple(zarc_entry(np.logspace(-2.0, 6.0, 30)), cv_type="GCV")
    assert short.lambda_selection.effective_method == "GCV" and short.lambda_selection.fallback_reason == ""


def test_selection_emits_progress_and_cancels():
    A_re, A_im, Z_re, Z_im, M = _problem()
    events = []
    select_lambda("GCV", LambdaScorer(A_re, A_im, Z_re, Z_im, M, progress_callback=events.append))
    assert events and all(event.phase == "lambda_selection_candidate" for event in events)
    assert [event.current for event in events] == list(range(1, len(events) + 1))
    for method in ("GCV", "kf"):
        stop = LambdaScorer(A_re, A_im, Z_re, Z_im, M, progress_callback=lambda event: event.current < 3)
        with pytest.raises(CancelledByCallback):
            select_lambda(method, stop)
        assert stop.evaluations == 3


def test_envelope_suggestion_is_the_smallest_lambda_meeting_the_threshold():
    entry = api.load_eis_file(EXAMPLE)
    options = dict(rbf_type="Gaussian", data_used=COMBINED, induct_used=1, der_used="1st order")
    options.update(shape_control="FWHM Coefficient", coeff=0.5)
    suggestion = suggest_lambda_by_envelope(entry, lambda_grid=np.geomspace(1e-6, 1e0, 7), **options)
    meets = suggestion.ratios <= suggestion.threshold
    assert suggestion.lambda_ == suggestion.grid[np.flatnonzero(meets)[0]]
    assert suggestion.noise_source == "residual_rms_plugin"
    assert np.all(suggestion.ratios[: np.flatnonzero(meets)[0]] > suggestion.threshold)
    strict = suggest_lambda_by_envelope(entry, threshold=1e-12, lambda_grid=[1e-3, 1e-2], sigma_n=1e-3, **options)
    assert strict.lambda_ is None and strict.noise_source == "supplied"


@pytest.mark.parametrize(
    "name, sigma_n, ratio, flagged, at_end",
    [
        ("2ZARC2", 0.001, "53", True, False),
        ("2ZARC2", 0.02, "2.6", True, False),
        ("2ZARC2", 0.05, "1.1", False, False),
        ("2ZARC2", 0.08, "0.66", True, False),
        ("2ZARC2", 0.2, "0.26", True, False),
        ("2ZARC5", 0.05, "0.93", False, False),
        ("2ZARC0", 0.05, "1.1", False, False),
    ],
)
def test_envelope_flags_a_supplied_noise_far_from_the_plug_in_estimate(name, sigma_n, ratio, flagged, at_end):
    # 2ZARC0-5 carry Gaussian noise of 0.05 ohm. The ratios were measured on the legacy grid 1/f.
    entry = api.load_eis_file(ROOT / "tutorial" / "data" / f"{name}.csv")
    suggestion = suggest_lambda_by_envelope(entry, sigma_n=sigma_n, **LEGACY_GRID)
    assert len(suggestion.sigma_ratio) == 1 and f"{suggestion.sigma_ratio[0]:.2g}" == ratio
    lower, upper = suggestion.sigma_ratio_bounds
    assert lower < 1.0 < upper and suggestion.sigma_mismatch is flagged
    assert suggestion.at_grid_minimum is at_end and (suggestion.lambda_ == suggestion.grid[0]) == at_end


def test_on_a_noise_free_sharp_rc_the_residual_scale_of_the_noise_check_is_model_misfit():
    """Characterization (N1): the ideal RC of the envelope review (0.3 Ω + 1 Ω with tau = 0.1 s, 41 frequencies)
    without noise. A default run without σ_n already leaves a residual scale above 5e-3 Ω (measured 0.00652 Ω), as
    large as the 0.00638 Ω reported with 0.001 Ω of noise: the number measures misfit as well as noise."""
    freq = np.logspace(4, -2, 41)
    z = 0.3 + 1 / (1 + 1j * 2 * np.pi * freq * 0.1)
    sigma_n = 1e-5
    suggestion = suggest_lambda_by_envelope(api.EIS_object(freq, z.real, z.imag, imaginary="Zpp"), sigma_n=sigma_n)
    (ratio,) = suggestion.sigma_ratio
    assert ratio * sigma_n > 5e-3 and suggestion.sigma_mismatch


def test_envelope_flags_a_noise_level_below_the_fit_error_of_an_exact_spectrum():
    # 1ZARC_exact has no noise: its residuals are the error of the best nonnegative fit of the RBF basis. mGCV
    # stops at the lower end, and blocked-kf-1se picks the reference lambda on a CV curve that is flat below
    # 1e-10, where cond(G + lambda M) exceeds 1/eps; that lambda and tr K, and so the ratio, change with the
    # LAPACK build (3.20 with NumPy 2.5, 3.14 with 1.26). The decision does not. Every nonnegative fit has
    # RSS >= RSS_nnls and 0 <= tr K <= p, so ratio = sqrt(RSS / (n - tr K)) / sigma_n >= sqrt(RSS_nnls / n) / sigma_n;
    # the band's upper edge falls as nu = n - tr K grows, so it is at most its value at nu = n - p. Neither
    # inequality needs a tolerance: their margins, sqrt(n / (n - tr K)) and about 2.6 / 1.4, are not roundoff.
    # All on the legacy grid 1/f: the default grid, eight basis functions more, fits the exact spectrum with an
    # RSS floor below the band, and only the selected lambda decides there (tested below).
    sigma_n = 1e-5
    entry = api.load_eis_file(ROOT / "tutorial" / "data" / "1ZARC_exact.csv")
    suggestion = suggest_lambda_by_envelope(entry, sigma_n=sigma_n, **LEGACY_GRID)
    (ratio,) = suggestion.sigma_ratio
    lower, upper = suggestion.sigma_ratio_bounds
    assert np.isfinite(ratio) and lower < 1.0 < upper

    prepared = ridge_core.prepare_ridge_system(entry, RidgeOptions(**LEGACY_GRID))
    A = np.vstack([prepared.A_re, prepared.A_im])
    n, p = A.shape
    unit = np.linalg.norm(A, axis=0)  # unit columns keep the active-set solves scaled; the fitted values are the same
    ratio_floor = nnls(A / unit, np.concatenate([prepared.b_re, prepared.b_im]))[1] / np.sqrt(n) / sigma_n
    widest_upper = np.sqrt(chi2.isf(SIGMA_CHECK_TAIL, n - p) / (n - p))
    assert ratio_floor > widest_upper  # flagged whatever lambda the reference selection returns
    assert ratio >= ratio_floor and ratio > upper and suggestion.sigma_mismatch

    # The envelope is already narrow at the smallest scanned lambda: the end of the scan, not a threshold crossing.
    assert suggestion.at_grid_minimum and suggestion.lambda_ == suggestion.grid[0] == DEFAULT_LAMBDA_INTERVAL[0]
    assert suggestion.ratios[0] <= suggestion.threshold


def test_on_the_default_grid_the_envelope_flags_the_noise_level_of_the_exact_spectrum_too():
    # No bound decides here: the ratio at the reference lambda (measured 2.24, 3.13 on the legacy grid) lies above
    # the upper edge of the band (1.32).
    entry = api.load_eis_file(ROOT / "tutorial" / "data" / "1ZARC_exact.csv")
    suggestion = suggest_lambda_by_envelope(entry, sigma_n=1e-5)
    (ratio,) = suggestion.sigma_ratio
    assert ratio > suggestion.sigma_ratio_bounds[1] and suggestion.sigma_mismatch
    assert suggestion.at_grid_minimum and suggestion.lambda_ == suggestion.grid[0] == DEFAULT_LAMBDA_INTERVAL[0]


def test_envelope_says_when_its_lambda_is_the_end_of_the_scan():
    plug_in = suggest_lambda_by_envelope(api.load_eis_file(ROOT / "tutorial" / "data" / "2ZARC2.csv"))
    assert plug_in.sigma_ratio is None and plug_in.sigma_ratio_bounds is None and not plug_in.sigma_mismatch


def test_a_sigma_n_pair_is_checked_with_the_degrees_of_freedom_of_one_part():
    # Each part's noise is estimated from half of the rows, so its band has (n - tr K) / 2 degrees of freedom.
    entry = api.load_eis_file(ROOT / "tutorial" / "data" / "2ZARC2.csv")
    pair = suggest_lambda_by_envelope(entry, sigma_n=(0.05, 0.05), lambda_grid=[1e-3, 1e-2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = api.run_simple(entry)  # the default run without sigma_n that the check compares with
    prepared = ridge_core.prepare_ridge_system(entry, RidgeOptions())
    trace = ridge_core.solve_prepared_ridge(prepared, reference.lambda_value, None).hat_trace
    nu = (2 * entry.freq.size - trace) / 2
    expected = [np.sqrt(chi2.ppf(SIGMA_CHECK_TAIL, nu) / nu), np.sqrt(chi2.isf(SIGMA_CHECK_TAIL, nu) / nu)]
    assert len(pair.sigma_ratio) == 2 and pair.sigma_ratio_bounds == pytest.approx(expected, rel=1e-12)
    single = suggest_lambda_by_envelope(entry, sigma_n=0.05, lambda_grid=[1e-3, 1e-2])
    assert single.sigma_ratio_bounds[0] > pair.sigma_ratio_bounds[0]
    assert single.sigma_ratio_bounds[1] < pair.sigma_ratio_bounds[1]


def test_the_envelope_suggestion_uses_the_credible_level_of_a_bayesian_run_by_default(example):
    # The default is 0.99, as in the GUI and BayesianOptions: 0.0178 on the example, against 0.00681 at 0.95.
    suggestion = suggest_lambda_by_envelope(example)
    assert suggestion.credible_level == BayesianOptions.build().credible_level == 0.99
    assert suggestion.lambda_ == suggest_lambda_by_envelope(example, credible_level=0.99).lambda_
    assert f"{suggestion.lambda_:.3g}" == "0.0178"


@pytest.mark.parametrize(
    "argument, message",
    [
        (dict(credible_level=1.0), r"credible_level must be strictly between 0 and 1; got 1\.0"),
        (dict(credible_level=1.5), r"credible_level must be strictly between 0 and 1; got 1\.5"),
        (dict(credible_level="abc"), "credible_level must be a finite scalar; got 'abc'"),
        (dict(credible_level=None), "credible_level must be a finite scalar; got None"),
        (dict(credible_level=True), "credible_level must be a finite scalar; boolean"),
        (dict(threshold="a"), "threshold must be a positive finite scalar; got 'a'"),
        (dict(threshold=None), "threshold must be a positive finite scalar; got None"),
        (dict(threshold=float("nan")), "threshold must be a positive finite scalar; got nan"),
        (dict(threshold=-1.0), r"threshold must be a positive finite scalar; got -1\.0"),
        (dict(threshold=0.0), r"threshold must be a positive finite scalar; got 0\.0"),
        (dict(threshold=[0.3]), r"threshold must be a positive finite scalar; got \[0\.3\]"),
        (dict(lambda_grid="abc"), "lambda_grid must be a one-dimensional numeric vector.*; got 'abc'"),
        (dict(lambda_grid=[-1.0, 1.0]), r"lambda_grid must contain strictly positive values; got \[-1\.0, 1\.0\]"),
        (dict(lambda_grid=[1e-3, np.inf]), "lambda_grid must contain only finite values; got"),
        (dict(lambda_grid=[1e-3]), r"lambda_grid must contain at least 2 value\(s\); got \[0\.001\]"),
        (dict(lambda_grid=[[1e-3, 1e-2]]), "lambda_grid must be a one-dimensional numeric vector; got shape"),
        (dict(rbf_type="cubic"), "rbf_type"),
    ],
)
def test_every_bad_argument_of_the_envelope_suggestion_raises_option_error(argument, message):
    # A bad credible_level, threshold or lambda_grid raises OptionError, not TypeError or ValueError, and a bad
    # threshold does not pass silently.
    with pytest.raises(OptionError, match=message):
        suggest_lambda_by_envelope(zarc_entry(), **argument)


def test_envelope_with_discard_inductive_data_scans_the_points_a_run_keeps():
    # data_1.csv has 107 points; Discard Inductive Data fits 99. On all 107 the scan suggests 2.15 (0.825 at 95 %).
    entry = api.load_eis_file(DATA_1)
    kept = pretreatment.discard_high_freq_inductive(entry)
    assert (entry.freq.size, kept.freq.size) == (107, 99)
    discarded = suggest_lambda_by_envelope(entry, induct_used=2)
    reference = suggest_lambda_by_envelope(kept, induct_used=0)
    assert discarded.lambda_ == reference.lambda_ and f"{discarded.lambda_:.3g}" == "0.0464"
    # The same scan twice: multithreaded BLAS may change the last digits (5e-11 seen), not the 2.15 of all points.
    np.testing.assert_allclose(discarded.ratios, reference.ratios, rtol=1e-9)
    # The check of a supplied sigma_n compares it with the residuals of the same points.
    checked, expected = (
        suggest_lambda_by_envelope(data, induct_used=induct_used, sigma_n=1e-3, lambda_grid=[1e-3, 1e-2])
        for data, induct_used in ((entry, 2), (kept, 0))
    )
    assert checked.sigma_ratio == pytest.approx(expected.sigma_ratio, rel=1e-9)
    assert checked.sigma_ratio_bounds == pytest.approx(expected.sigma_ratio_bounds, rel=1e-9)


# --------------------------------------------------------------------------- selection inside simple_run


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("cv_type", ["GCV", "mGCV", "rGCV", "LC", "kf", "re-im", "custom"])
def test_every_selector_updates_lambda_on_a_nonuniform_noisy_spectrum(cv_type):
    entry = api.load_eis_file(NONUNIFORM, imaginary="Zpp")
    reg_param = {"reg_param": 1e-3} if cv_type == "custom" else {}  # the API takes reg_param with "custom" only
    result = api.run_simple(entry, rbf_type="PWL", cv_type=cv_type, **reg_param)
    selection = result.lambda_selection
    assert selection.requested_method == cv_type and selection.lambda_ == result.lambda_value > 0.0
    if cv_type == "custom":
        assert result.lambda_value == 1e-3 and selection.grid.size == 0
    else:
        assert result.lambda_value != pytest.approx(1e-3, rel=0.05) and selection.grid.size == selection.scores.size > 0
    residual = np.linalg.norm(result.z_real_fit + 1j * result.z_imag_fit - entry.Z_exp) / np.linalg.norm(entry.Z_exp)
    assert residual < 0.02 and result.gamma.min() >= -1e-8 * result.gamma.max()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("cv_type", ["GCV", "mGCV", "rGCV"])
def test_gcv_family_lambda_grows_with_the_noise(cv_type):
    freq = np.logspace(-2.0, 5.0, 50)

    def selected(noise):
        entry = zarc_entry(freq, noise=noise * 60.0, seed=123, elements=((50.0, 1e-2, 0.8),))
        return api.run_simple(entry, rbf_type="PWL", induct_used=0, cv_type=cv_type).lambda_value

    assert selected(1e-2) > 100.0 * selected(1e-4)


@pytest.mark.parametrize("der_used", ["coefficient identity", "1st order", "2nd order"])
def test_gcv_selects_an_interior_lambda_for_every_penalty_order(der_used):
    entry = zarc_entry(np.logspace(-2.0, 4.0, 32), noise=0.01, seed=17, elements=((3.0, 0.04, 0.8),), R_inf=1.0)
    result = api.run_simple(entry, induct_used=0, der_used=der_used, cv_type="GCV")
    assert 1e-8 < result.lambda_value < 1e2 and not result.lambda_selection.at_boundary


@pytest.mark.filterwarnings("ignore:kf selected lambda:RuntimeWarning")  # five points rarely pin an interior lambda
def test_kfold_runs_on_five_frequencies_and_blocked_kfold_needs_more():
    # The legacy grid 1/f: one collocation time per frequency, ten output points per collocation time.
    entry = zarc_entry(np.logspace(-1.0, 3.0, 5))
    result = api.run_simple(entry, rbf_type="PWL", induct_used=0, cv_type="kf", **LEGACY_GRID)
    assert result.lambda_value > 0.0 and result.gamma.shape == (50,)
    small = zarc_entry(np.logspace(-2.0, 4.0, 30))
    with pytest.raises(ValueError):
        api.run_simple(small, rbf_type="PWL", induct_used=0, cv_type="blocked-kf-1se")


def test_blocked_kf_1se_picks_an_interior_lambda_on_the_example_spectrum(example):
    selection = api.run_simple(example, cv_type="blocked-kf-1se").lambda_selection
    assert selection.effective_method == "blocked-kf-1se" and not selection.at_boundary
    assert selection.n_local_minima >= 1
    finite = np.isfinite(selection.scores)
    best_on_grid = selection.grid[finite][np.argmin(selection.scores[finite])]
    # the one-SE rule moves towards more regularization
    assert selection.lambda_ >= best_on_grid and selection.lambda_ in selection.grid


def _file_order_and_reversed(path, **options):
    entry = api.load_eis_file(path)
    reversed_entry = api.EIS_object(entry.freq[::-1], entry.Z_prime[::-1], entry.Z_double_prime[::-1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return api.run_simple(entry, **options), api.run_simple(reversed_entry, **options)


@pytest.mark.slow
def test_the_default_selection_on_a_measured_spectrum_does_not_depend_on_the_row_order():
    forward, backward = _file_order_and_reversed(ROOT / "tutorial" / "data" / "measured" / "LIB_data.txt")
    # the scores see permuted rows and columns of each file's system: equal up to roundoff of the shape factor
    assert backward.lambda_value == pytest.approx(forward.lambda_value, rel=1e-8)
    np.testing.assert_allclose(backward.gamma, forward.gamma, rtol=1e-9, atol=1e-9 * np.max(forward.gamma))


def test_kf_selection_does_not_depend_on_the_row_order():
    # On the legacy grid 1/f the kf score of this spectrum has its minimum on a kink, where the active set of a fold
    # changes, and both Brent searches end on it. The default grid is tested below.
    forward, backward = _file_order_and_reversed(
        ROOT / "tutorial" / "data" / "measured" / "zarc_data.txt", cv_type="kf", **LEGACY_GRID
    )
    assert backward.lambda_value == pytest.approx(forward.lambda_value, rel=1e-8)


def _kf_score(result):
    noise = ridge_core.ridge_noise_model(result.options.data_used, result.options.sigma_n)
    scorer = LambdaScorer(
        result.A_re,
        result.A_im,
        result.b_re,
        result.b_im,
        result.M,
        result.options.data_used,
        weights=(noise.w_re, noise.w_im),
        frequencies=result.frequency,
    )
    return scorer.kfold


def test_kf_selection_on_the_default_grid_does_not_depend_on_the_row_order():
    # On the default grid the minimum of the kf score of this spectrum is smooth and flat (f''/f = 0.0038 per
    # e-fold squared): the two orders score permuted copies of one system, agree to roundoff (5e-15 of the score),
    # and their Brent searches part inside the band that roundoff leaves flat (measured 6.6e-7 in ln lambda).
    forward, backward = _file_order_and_reversed(
        ROOT / "tutorial" / "data" / "measured" / "zarc_data.txt", cv_type="kf"
    )
    scores = [_kf_score(forward), _kf_score(backward)]
    selected = [np.log(forward.lambda_value), np.log(backward.lambda_value)]
    # The score sums the squared held-out residuals of 2 * 81 rows; residuals are as well conditioned as the data.
    reference = scores[0](selected[0])
    budget = roundoff_budget(reference, dimension=2 * forward.frequency.size)
    for value in selected:
        assert abs(scores[1](value) - scores[0](value)) <= budget
    # Within delta of its minimum a score of relative curvature c is flat over sqrt(2 delta / c) on either side;
    # each search also stops within its Brent resolution.
    step = 1e-2
    curvature = (scores[0](selected[0] + step) - 2.0 * reference + scores[0](selected[0] - step)) / step**2
    assert curvature > 0.0
    flat = np.sqrt(2.0 * budget / curvature)
    assert abs(selected[1] - selected[0]) <= 2.0 * (flat + brent_resolution(selected[0]))


def test_kf_selection_on_the_ascending_example_is_a_minimum_of_its_score(example):
    """The interleaved folds with the training-share lambda select 8.75e-5 on the ascending example (legacy grid).

    Each kf score is a set of exact nonnegative solves, so the selected lambda is a minimum of the score: its
    neighbours a thousandth and a hundredth of an e-fold away score higher.
    """
    reference = np.log(8.746677437438209e-05)
    result = api.run_simple(example, cv_type="kf", **LEGACY_GRID)
    prepared = ridge_core.prepare_ridge_system(example, result.options)
    noise = ridge_core.ridge_noise_model(prepared.data_used, result.options.sigma_n)
    scorer = LambdaScorer(
        prepared.A_re,
        prepared.A_im,
        prepared.b_re,
        prepared.b_im,
        prepared.M,
        prepared.data_used,
        weights=(noise.w_re, noise.w_im),
        frequencies=example.freq,
    )
    selected = np.log(result.lambda_value)
    assert abs(selected - reference) <= 1e-5
    centre = scorer.kfold(selected)
    assert all(centre < scorer.kfold(selected + shift) for shift in (-1e-2, -1e-3, 1e-3, 1e-2))


def test_kf_on_zarc_data_selects_the_minimum_of_its_score():
    # A scan of the interleaved kf score of this spectrum, 61 points over +-3 e-folds, has its minimum at 2.42e-5
    # on the legacy grid 1/f.
    result = api.run_simple(ROOT / "tutorial" / "data" / "measured" / "zarc_data.txt", cv_type="kf", **LEGACY_GRID)
    assert result.lambda_value == pytest.approx(2.4215e-5, rel=2e-3)


def _hat_factor_scores(scorer, lam):
    """GCV, mGCV and rGCV from the stacked SVD of ``ridge_nnls.hat_factors`` at ``lam``."""
    B, _ = ridge_nnls.hat_factors(scorer.A, scorer.M_root, lam)
    n, trace = scorer.n, np.sum(B * B)
    misfit = np.sum((scorer.Z - B @ (B.T @ scorer.Z)) ** 2) / n
    common = (misfit, trace, n, min(n, scorer.A.shape[1]))
    return (
        gcv_score(*common),
        gcv_score(*common, rho=2.0 if n >= 50 else 1.3),
        gcv_score(*common, mu_2=np.sum((B.T @ B) ** 2) / n, xi=0.2 if n < 100 else 0.3),
    )


@pytest.mark.parametrize("name", ["zarc_data.txt", "LIB_data.txt"])
@pytest.mark.parametrize("options", [{}, {"rbf_type": "PWL"}, {"der_used": "2nd order"}, {"data_used": IM}])
def test_spectral_gcv_family_matches_the_stacked_svd_of_every_lambda(name, options):
    # One generalized SVD per problem replaces an SVD of the stacked system per lambda; the PWL penalty is
    # rank deficient, the Gaussian one is not.
    entry = api.load_eis_file(ROOT / "tutorial" / "data" / "measured" / name)
    ridge_options = RidgeOptions.build(**options)
    prepared = ridge_core.prepare_ridge_system(entry, ridge_options)
    scorer = lambda_selection.scorer_for(prepared, entry.freq, ridge_options)
    for lam in np.geomspace(*DEFAULT_LAMBDA_INTERVAL, 11):
        s = np.log(lam)
        spectral = (scorer.gcv(s), scorer.mgcv(s), scorer.rgcv(s))
        for value, reference in zip(spectral, _hat_factor_scores(scorer, lam)):
            assert np.isfinite(value) == np.isfinite(reference)
            if np.isfinite(reference):
                assert abs(value - reference) <= 1e-11 * abs(reference)


def _timed_run(path, **options):
    """A Simple run of the spectrum, and the shortest of three timings of it and of the same run at fixed lambda.

    The two runs alternate in one loop after a warm-up (imports and first-call caches), so the fixed-lambda run,
    which prepares the same system and solves it once, measures the speed of this machine at this moment. Both
    skip the grid comparison, one more assembly and solve that would add the same time to both and hide the cost of
    the selection.
    """
    entry = api.load_eis_file(path)
    options = {**options, "grid_check": False}
    fixed = {**options, "cv_type": "custom", "reg_param": 1e-3}
    calls = (lambda: api.run_simple(entry, **options), lambda: api.run_simple(entry, **fixed))
    elapsed = ([], [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = calls[0]()
        calls[1]()
        for _ in range(3):
            for times, call in zip(elapsed, calls):
                start = time.perf_counter()
                call()
                times.append(time.perf_counter() - start)
    return result, min(elapsed[0]), min(elapsed[1])


@pytest.mark.parametrize("cv_type", ["GCV", "mGCV"])
def test_gcv_selection_on_a_long_measured_spectrum_without_the_fallback_is_fast(cv_type):
    # Without the fallback a lower-end selection is not followed by blocked-kf-1se. An SVD per lambda, for the 227
    # lambdas the selection scores, would add about 0.6 s, 6 times the fixed-lambda run.
    # With one generalized SVD the selection takes about as long as that run. Both runs on the legacy grid 1/f,
    # where both selectors select the lower end here.
    path = ROOT / "tutorial" / "data" / "measured" / "LIB_data.txt"
    result, elapsed, fixed = _timed_run(path, cv_type=cv_type, fallback_on_boundary=False, **LEGACY_GRID)
    assert result.lambda_selection.effective_method == cv_type and result.lambda_selection.at_boundary
    assert elapsed < 3.0 * fixed


def test_gcv_on_zarc_data_is_fast_and_selects_the_minimum_of_its_score():
    # An SVD per lambda, for the 227 lambdas the selection scores, adds about 0.3 s, 7 times the fixed-lambda run;
    # one generalized SVD makes the selection about 1.4 times that run. Both runs and the minima on the legacy
    # grid 1/f.
    path = ROOT / "tutorial" / "data" / "measured" / "zarc_data.txt"
    result, elapsed, fixed = _timed_run(path, cv_type="GCV", **LEGACY_GRID)
    assert elapsed < 3.0 * fixed and not result.lambda_selection.at_boundary
    # The minimum by a tight Brent search of the scored GCV: 1.7088e-4 with the series inductance, 1.6948e-4
    # without it.
    entry = api.load_eis_file(path)
    for options, minimum in ((LEGACY_GRID, 1.70883e-4), ({"induct_used": 0, **LEGACY_GRID}, 1.69477e-4)):
        ridge_options = RidgeOptions.build(cv_type="GCV", **options)
        scorer = lambda_selection.scorer_for(
            ridge_core.prepare_ridge_system(entry, ridge_options), entry.freq, ridge_options
        )
        reference = minimize_scalar(
            scorer.gcv, bounds=np.log([1e-4, 3e-4]), method="bounded", options={"xatol": 1e-10}
        ).x
        selected = api.run_simple(entry, cv_type="GCV", **options).lambda_value
        assert selected == pytest.approx(np.exp(reference), rel=1e-5)
        assert selected == pytest.approx(minimum, rel=1e-5)
