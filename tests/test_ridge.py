"""Exact nonnegative ridge solves, ridge system assembly, noise model and posterior moments."""

import itertools
import time
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.integrate
import scipy.optimize
from conftest import EXAMPLE, ROOT, assert_roundoff_equal, design_matrix, roundoff_budget, zarc_entry

from pyDRTtools import (
    api,
    grid_diagnostics,
    lambda_scores,
    lambda_selection,
    linalg_utils,
    rbf_kernels,
    ridge_core,
    ridge_nnls,
)
from pyDRTtools.exceptions import CancelledByCallback, EISInputError, SolverError
from pyDRTtools.lambda_scores import LambdaScorer
from pyDRTtools.options import DATA_USED_OPTIONS, LEGACY_GRID, RidgeOptions
from pyDRTtools.spectrum import collocation_tau

COMBINED = "Combined Re-Im Data"
TUTORIAL = ROOT / "tutorial" / "data"


# --- independent references ------------------------------------------------------


def _reference_qp(H, c):
    """Exact minimizer of ``0.5 x'Hx + c'x, x >= 0``: the best primal-feasible active-set solution."""
    best = None
    for k in range(c.size + 1):
        for active in itertools.combinations(range(c.size), k):
            free = np.setdiff1d(np.arange(c.size), active)
            x = np.zeros(c.size)
            if free.size:
                x[free] = np.linalg.lstsq(H[np.ix_(free, free)], -c[free], rcond=None)[0]
            if np.all(x >= -1e-14 * max(1.0, np.max(np.abs(x)))):
                x = np.maximum(x, 0.0)
                if best is None or _objective(H, c, x) < _objective(H, c, best):
                    best = x
    return best


def _nnls_objective(H, c):
    """Optimal value of the all-nonnegative QP via ``scipy.optimize.nnls`` in equilibrated coordinates."""
    d = linalg_utils.equilibrated(H)[0]
    L = np.linalg.cholesky((d[:, None] * H) * d[None, :])
    y = scipy.optimize.nnls(L.T, -np.linalg.solve(L, d * c), maxiter=50 * c.size)[0]
    return _objective(H, c, d * y)


def _objective(H, c, x):
    return float(0.5 * x @ H @ x + c @ x)


def _ridge_objective(A, b, M, lambda_value, x):
    return float(np.sum(np.square(A @ x - b)) + lambda_value * x @ M @ x)


def _bvls_minimizer(A, b, M, lambda_value):
    """Minimizer of the ridge problem by SciPy's bounded-variable least squares, another active-set algorithm."""
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (M + M.T))
    root = np.sqrt(np.clip(eigenvalues, 0.0, None))[:, None] * eigenvectors.T
    stacked = np.vstack([A, np.sqrt(lambda_value) * root])
    norms = np.linalg.norm(stacked, axis=0)
    rhs = np.concatenate([b, np.zeros(root.shape[0])])
    fit = scipy.optimize.lsq_linear(
        stacked / norms, rhs, bounds=(0.0, np.inf), method="bvls", tol=1e-15, max_iter=100 * M.shape[0]
    )
    return fit.x / norms


# --- exact nonnegative solves ----------------------------------------------------


def _ridge_problem(entry, der_used, lambda_value):
    """Data rows ``A``, ``b``, penalty ``M`` and lambda of a combined fit with R and L."""
    prepared = ridge_core.prepare_ridge_system(entry, RidgeOptions(der_used=der_used, coeff=0.5, induct_used=1))
    return (
        *design_matrix(prepared.A_re, prepared.A_im, prepared.b_re, prepared.b_im, COMBINED),
        prepared.M,
        lambda_value,
    )


TWO_ZARC = ((25.0, 0.1, 0.8), (50.0, 1e-4, 0.8))
PROBLEMS = {
    "bundled-noisy-1ZARC": lambda: _ridge_problem(api.load_eis_file(EXAMPLE, imaginary="Zpp"), "1st order", 1e-3),
    "synthetic-1ZARC": lambda: _ridge_problem(zarc_entry(), "1st order", 1e-3),
    "two-ZARC-1e-8": lambda: _ridge_problem(zarc_entry(elements=TWO_ZARC), "2nd order", 1e-8),
    "two-ZARC-1e-3": lambda: _ridge_problem(zarc_entry(elements=TWO_ZARC), "2nd order", 1e-3),
    "two-ZARC-0th-order-1e-3": lambda: _ridge_problem(zarc_entry(elements=TWO_ZARC), "0th order", 1e-3),
    "synthetic-1ZARC-coefficient-identity": lambda: _ridge_problem(zarc_entry(), "coefficient identity", 1e-3),
}


def _must_not_run(*args, **kwargs):
    raise AssertionError("the NNLS solver must not be called")


@pytest.mark.parametrize(
    "C, d",
    [
        (np.eye(2), np.array([1.0, -1.0])),
        (np.eye(2), np.array([0.0, -0.03125])),
        (np.diag([1.0, 1.0e12]), np.array([1.0, -1.0])),  # resistance and inductance units
        (
            np.array([[1.0, 0.5, 0.1], [0.0, 1.0, 0.3], [0.0, 0.0, 1.5], [0.2, -0.4, 0.3]]),
            np.array([1.0, -1.0, 0.5, 0.25]),
        ),
        (np.array([[1.0, -1.2, 0.0], [0.0, 1.0, 0.2], [0.3, 0.0, 0.5]]), np.array([-1.0, 0.5, 0.2])),
        (np.array([[2.0, 1.0], [1.0, 1.0], [0.0, 1.0]]), np.array([3.0, 2.0, -1.0])),
    ],
)
def test_solve_nnls_matches_the_exact_active_set_solution(C, d):
    expected = _reference_qp(2.0 * C.T @ C, -2.0 * C.T @ d)
    actual = ridge_nnls.solve_nnls(C, d)
    assert np.all(actual >= 0.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12 * max(1.0, np.max(np.abs(expected))))


@pytest.mark.parametrize("scale", [1e-12, 1e-9, 1e-6, 1.0, 1e6])
@pytest.mark.parametrize(
    "C, direction",
    [(np.eye(2), np.array([1.0, 2.0])), (np.diag([1.0, 1.0e7]), np.array([1.0, 1.0e-7]))],
    ids=["interior", "R-L-units"],
)
def test_solve_nnls_interior_optimum_is_exact_in_any_unit(scale, C, direction):
    expected = scale * direction
    assert_roundoff_equal(ridge_nnls.solve_nnls(C, C @ expected), expected, dimension=2)


def test_solve_nnls_zero_response_returns_exact_zero_without_the_solver(monkeypatch):
    monkeypatch.setattr(ridge_nnls, "nnls", _must_not_run)
    np.testing.assert_array_equal(ridge_nnls.solve_nnls(np.eye(3), np.zeros(3)), np.zeros(3))


def test_solve_nnls_keeps_the_coefficient_of_a_zero_column_at_zero():
    actual = ridge_nnls.solve_nnls(np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]), np.array([2.0, 1.0, 2.0]))
    assert actual[1] == 0.0
    assert_roundoff_equal(actual, [2.0, 0.0], dimension=3)


@pytest.mark.parametrize(
    "M",
    [
        np.diag([0.0, 2.0, 1.0]),
        rbf_kernels.pad_regularization_M(np.array([[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]]), 2),
        np.array([[2.0, 0.1, 0.0], [0.1, 3.0, 0.2], [0.0, 0.2, 4.0]]),
    ],
    ids=["diagonal", "padded-difference", "definite"],
)
def test_penalty_root_factors_the_penalty_with_one_row_per_unit_of_rank(M):
    root = ridge_nnls.penalty_root(M)
    np.testing.assert_allclose(root.T @ root, M, rtol=0.0, atol=1e-14 * np.max(np.abs(M)))
    assert root.shape == (np.linalg.matrix_rank(M), M.shape[0])


@pytest.mark.parametrize("M", [-np.eye(2), np.diag([1.0, -1e-3])])
def test_penalty_root_rejects_an_indefinite_penalty(M):
    with pytest.raises(ValueError, match="positive semidefinite"):
        ridge_nnls.penalty_root(M)


def _gaussian_penalty_with_r_and_l(n_tau=30):
    """First-order Gaussian penalty with unpenalized R and L columns: ``dpstrf`` stops at rank ``n - 2``."""
    tau = np.logspace(-6.0, -1.0, n_tau)
    epsilon = rbf_kernels.compute_epsilon(tau, 0.5, "Gaussian", "FWHM Coefficient")
    return rbf_kernels.pad_regularization_M(rbf_kernels.assemble_M_1(tau, epsilon, "Gaussian"), 2)


def _padded_first_difference(n_tau=12):
    """First-difference penalty with R and L columns: the constant is a null vector too, so the rank is ``n - 3``."""
    D = np.diff(np.eye(n_tau), axis=0)
    return rbf_kernels.pad_regularization_M(D.T @ D, 2)


RANK_DEFICIENT_PENALTIES = pytest.mark.parametrize(
    "M", [_gaussian_penalty_with_r_and_l(), _padded_first_difference()], ids=["gaussian-r-l", "padded-difference"]
)


def _assert_factors(root, M):
    """``root`` is finite and ``root'root = M`` to roundoff; the zero columns of ``M`` stay zero in ``root``."""
    assert root.shape[1] == M.shape[0]
    assert np.all(np.isfinite(root))
    # Backward-stable Cholesky or eigendecomposition: ||L'L - M||_2 <= c n eps ||M||_2, and the roundoff pivots or
    # eigenvalues dropped add at most n eps ||M||_2 more.
    assert_roundoff_equal(root.T @ root, M, dimension=M.shape[0], reference_scale=np.linalg.norm(M, 2))
    np.testing.assert_array_equal(root[:, ~np.any(M != 0.0, axis=0)], 0.0)


def _dpstrf_with(corrupt):
    """Stand-in for LAPACK ``dpstrf`` that returns the real result passed through ``corrupt``."""
    real = ridge_nnls.dpstrf

    def stub(a, **kwargs):
        factor, pivots, rank, info = real(a, **kwargs)
        assert rank < a.shape[0]
        return corrupt(factor.copy(), pivots.copy(), rank, info)

    return stub


def _fill_undefined(fill):
    """Write ``fill`` where ``dpstrf`` stopped at rank ``r`` defines nothing: the trailing block and the lower triangle."""

    def corrupt(factor, pivots, rank, info):
        factor[np.tril_indices_from(factor, -1)] = fill
        factor[rank:, rank:] = fill
        return factor, pivots, rank, info

    return corrupt


def _non_finite_in_a_factor_row(factor, pivots, rank, info):
    factor[rank - 1, -1] = np.nan
    return factor, pivots, rank, info


def _stopped_step_counted(factor, pivots, rank, info):
    """Count the step at which ``dpstrf`` stopped in the rank, its pivot 0 and the rest of its row 0/0.

    One way to get what Intel MKL can return: one non-finite entry in the factor of a penalty with R and L
    columns, and none with L off (a last row of the diagonal alone).
    """
    factor[rank, rank] = 0.0
    factor[rank, rank + 1 :] = np.nan
    return factor, pivots, rank + 1, info


def _pivots_not_a_permutation(factor, pivots, rank, info):
    pivots[-1] = pivots[0]
    return factor, pivots, rank, info


@RANK_DEFICIENT_PENALTIES
@pytest.mark.parametrize("fill", [np.nan, -np.inf, 1e300], ids=["nan", "inf", "huge"])
def test_penalty_root_reads_only_what_dpstrf_defines_below_full_rank(M, fill, monkeypatch):
    reference = ridge_nnls.penalty_root(M)
    monkeypatch.setattr(ridge_nnls, "dpstrf", _dpstrf_with(_fill_undefined(fill)))
    root = ridge_nnls.penalty_root(M)
    np.testing.assert_array_equal(root, reference)
    _assert_factors(root, M)


@RANK_DEFICIENT_PENALTIES
@pytest.mark.parametrize(
    "corrupt",
    [_non_finite_in_a_factor_row, _stopped_step_counted, _pivots_not_a_permutation],
    ids=["non-finite-factor-row", "stopped-step-counted", "pivots-not-a-permutation"],
)
def test_penalty_root_falls_back_to_an_eigendecomposition_without_a_valid_factor(M, corrupt, monkeypatch):
    monkeypatch.setattr(ridge_nnls, "dpstrf", _dpstrf_with(corrupt))
    _assert_factors(ridge_nnls.penalty_root(M), M)


def _report_rc_spectrum():
    """A reference spectrum: R_inf 10 Ohm and 100 Ohm || tau 1 us, 5 MHz to 20 Hz."""
    freq = np.logspace(np.log10(5e6), np.log10(20.0), 152)
    Z = 10.0 + 100.0 / (1.0 + 2j * np.pi * freq * 1e-6)
    return api.EIS_object(freq, Z.real, Z.imag, imaginary="Zpp")


REPORT_RC_OPTIONS = dict(
    rbf_type="Gaussian",
    shape_control="FWHM Coefficient",
    coeff=0.5,
    der_used="1st order",
    cv_type="custom",
    reg_param=1e-3,
    data_used=COMBINED,
)


@pytest.mark.parametrize("grid", [{}, LEGACY_GRID], ids=["default-grid", "legacy-grid"])
@pytest.mark.parametrize("induct_used", [0, 1, 2])
@pytest.mark.parametrize("corrupt", [None, _stopped_step_counted], ids=["this-lapack", "stopped-step-counted"])
def test_the_report_rc_spectrum_fits_finitely_with_every_inductance_setting(grid, induct_used, corrupt, monkeypatch):
    if corrupt is not None:
        monkeypatch.setattr(ridge_nnls, "dpstrf", _dpstrf_with(corrupt))
    result = api.run_simple(_report_rc_spectrum(), induct_used=induct_used, **REPORT_RC_OPTIONS, **grid)
    for field in ("x_map", "gamma", "z_real_fit", "z_imag_fit", "resistance", "inductance"):
        assert np.all(np.isfinite(getattr(result, field))), field


def _nnls_raising_until(calls, limit, returned=np.array([1.0, 1.0])):
    """Stand-in for SciPy's nnls that records its ``maxiter`` and runs out of iterations below ``limit``."""

    def stub(*args, maxiter=None, **kwargs):
        calls.append(maxiter)
        if maxiter < limit:
            raise RuntimeError("Maximum number of iterations reached.")
        return returned, 0.0

    return stub


def test_solve_nnls_runs_the_iteration_again_with_more_iterations_when_it_runs_out(monkeypatch):
    calls = []
    monkeypatch.setattr(ridge_nnls, "nnls", _nnls_raising_until(calls, 200))
    monkeypatch.setattr(ridge_nnls, "lsq_linear", _must_not_run)
    np.testing.assert_array_equal(ridge_nnls.solve_nnls(np.eye(2), np.ones(2)), [1.0, 1.0])
    assert calls == [20, 200]


def test_solve_nnls_takes_the_bounded_solver_when_the_iteration_runs_out_twice(monkeypatch):
    calls = []
    monkeypatch.setattr(ridge_nnls, "nnls", _nnls_raising_until(calls, np.inf))
    np.testing.assert_array_equal(ridge_nnls.solve_nnls(np.eye(2), np.ones(2)), [1.0, 1.0])
    assert calls == [20, 200]


def test_solve_nnls_names_the_steps_tried_when_no_result_passes_the_check(monkeypatch):
    monkeypatch.setattr(ridge_nnls, "nnls", _nnls_raising_until([], np.inf))
    monkeypatch.setattr(ridge_nnls, "lsq_linear", lambda *args, **kwargs: SimpleNamespace(x=np.array([1.0, 0.0])))
    with pytest.raises(SolverError, match="optimality conditions") as exc_info:
        ridge_nnls.solve_nnls(np.eye(2), np.ones(2))
    message = str(exc_info.value)
    for step in ("did not converge in 20 iterations", "did not converge in 200 iterations", "bounded-variable solver"):
        assert step in message
    assert isinstance(exc_info.value.__cause__, RuntimeError)


@pytest.mark.parametrize("lambda_value", [1e-14, 1e-16])
def test_run_simple_fits_a_spectrum_of_the_basis_exactly_at_a_tiny_lambda(lambda_value):
    # On this noise-free spectrum SciPy's nnls runs out of 620 iterations at lambda 1e-14 and below; with 6200 it
    # converges.
    freq = np.logspace(5, -2, 61)
    Z0 = 10 + 1 / (1 + 2j * np.pi * freq * 1e-2)
    prepared = ridge_core.prepare_ridge_system(
        api.EIS_object(freq, Z0.real, Z0.imag), RidgeOptions.build(induct_used=0)
    )
    x = np.zeros(prepared.A_re.shape[1])
    x[0] = 10.0
    x[1:] = 20 * np.exp(-0.5 * ((np.log(prepared.tau) - np.log(1e-2)) / 1.5) ** 2)
    Z = prepared.A_re @ x + 1j * (prepared.A_im @ x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = api.run_simple(
            api.EIS_object(freq, Z.real, Z.imag), cv_type="custom", reg_param=lambda_value, induct_used=0
        )
    residual = max(np.abs(result.residual_real).max(), np.abs(result.residual_imag).max())
    assert residual < 1e-10 * np.abs(Z).max()


@pytest.mark.parametrize(
    "returned",
    [np.array([1.0, 0.0]), np.array([1.0, -1e-3]), np.array([np.nan, 1.0])],
    ids=["missed-coefficient", "negative", "nan"],
)
def test_solve_nnls_continues_from_a_returned_point_that_is_not_the_minimum(returned, monkeypatch):
    # The bounded-variable solver returns the same wrong point: the minimum comes from the continued iteration.
    monkeypatch.setattr(ridge_nnls, "nnls", lambda *args, **kwargs: (returned, 0.0))
    monkeypatch.setattr(ridge_nnls, "lsq_linear", lambda *args, **kwargs: SimpleNamespace(x=returned))
    assert_roundoff_equal(ridge_nnls.solve_nnls(np.eye(2), np.ones(2)), [1.0, 1.0], dimension=2)


@pytest.mark.parametrize(
    "returned",
    [np.array([1.0, 0.0]), np.array([1.0, -1e-3]), np.array([np.nan, 1.0])],
    ids=["missed-coefficient", "negative", "nan"],
)
def test_solve_nnls_falls_back_to_the_bounded_solver_when_the_iteration_misses_the_minimum(returned, monkeypatch):
    monkeypatch.setattr(ridge_nnls, "nnls", lambda *args, **kwargs: (returned, 0.0))
    monkeypatch.setattr(ridge_nnls, "COMPLETION_STEPS_PER_COEFFICIENT", 0)
    np.testing.assert_array_equal(ridge_nnls.solve_nnls(np.eye(2), np.ones(2)), [1.0, 1.0])


def test_solve_nnls_raises_when_neither_the_continued_iteration_nor_the_bounded_solver_reaches_the_minimum(
    monkeypatch,
):
    returned = np.array([1.0, 0.0])
    monkeypatch.setattr(ridge_nnls, "nnls", lambda *args, **kwargs: (returned, 0.0))
    monkeypatch.setattr(ridge_nnls, "lsq_linear", lambda *args, **kwargs: SimpleNamespace(x=returned))
    monkeypatch.setattr(ridge_nnls, "COMPLETION_STEPS_PER_COEFFICIENT", 0)
    with pytest.raises(SolverError, match="optimality conditions"):
        ridge_nnls.solve_nnls(np.eye(2), np.ones(2))


def test_solve_nnls_completes_an_iteration_that_stops_one_active_set_step_short(monkeypatch):
    # The minimum of ||C y - d||, y >= 0, is [1, 2, 0]: d = C [1, 2, 0] + C'^-1 [0, 0, -0.5]. The iteration stops
    # at the passive set {0}; the least-squares fit there leaves the descents 1.79 and 0.44 of coefficients 1 and
    # 2 in unit columns, so coefficient 1 enters and the fit on {0, 1} is the minimum. The bounded-variable
    # solver stops at {0} too.
    C = np.array([[1.0, 0.5, 0.25], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    d = np.array([2.0, 2.0, -0.5])
    short = np.array([1.0, 0.0, 0.0])
    monkeypatch.setattr(ridge_nnls, "nnls", lambda *args, **kwargs: (short, 0.0))
    monkeypatch.setattr(ridge_nnls, "lsq_linear", lambda *args, **kwargs: SimpleNamespace(x=short))
    actual = ridge_nnls.solve_nnls(C, d)
    assert actual[2] == 0.0
    assert_roundoff_equal(actual, [1.0, 2.0, 0.0], dimension=3, condition_number=np.linalg.cond(C))


def test_solve_nnls_reaches_the_minimum_where_scipy_nnls_stops_short_of_it():
    # min x'Hx + 2c'x over x >= 0 with c = [1, 0, 0] has the minimum 0: its gradient there is 2c >= 0. With
    # C'C = H and C'd = -c, columns 1 and 2 are orthogonal to d, so their descent at 0 is rounding, +1.5e-17 and
    # +5.2e-17 with SciPy 1.18.1 and MKL. Its nnls admits one and returns [0, 0, 0.861] in unit columns, whose
    # residual, 1.149, is above the 0.761 at 0. Where the rounding has the other sign, nnls returns 0 itself.
    # The zero is analytic, but the fit on the passive set can leave about 1e-17 in it on some BLAS builds, so
    # the coefficients are held to the roundoff budget of the solve and the residual to that budget times ||C||_2.
    H = np.array([[2.25, -0.75, -1.0], [-0.75, 2.5, 0.75], [-1.0, 0.75, 2.25]])
    C = np.linalg.cholesky(H).T
    d = -np.linalg.solve(C.T, np.array([1.0, 0.0, 0.0]))
    actual = ridge_nnls.solve_nnls(C, d)
    assert np.all(actual >= 0.0)
    # 10 * 3 * eps * cond(C) * ||d|| / ||C||_2 = 10 * 3 * 2.2e-16 * 1.79 * 0.761 / 2 = 4.5e-15.
    kappa, norm_d = np.linalg.cond(C), np.linalg.norm(d)
    scale = norm_d / np.linalg.norm(C, 2)
    assert_roundoff_equal(actual, np.zeros(3), dimension=3, condition_number=kappa, reference_scale=scale)
    # A coefficient error inside that budget moves the residual by at most ||C||_2 times it, 9.1e-15; the iterate
    # that stops short is 0.39 above the minimum.
    residual_budget = roundoff_budget(np.zeros(3), dimension=3, condition_number=kappa, reference_scale=norm_d)
    assert np.linalg.norm(C @ actual - d) <= norm_d + residual_budget


def test_solve_nnls_recomputes_the_coefficients_on_the_passive_set_of_the_iteration(monkeypatch):
    monkeypatch.setattr(ridge_nnls, "nnls", lambda *args, **kwargs: (np.array([1.0, 1.0 + 1e-9]), 0.0))
    np.testing.assert_array_equal(ridge_nnls.solve_nnls(np.eye(2), np.ones(2)), [1.0, 1.0])


def test_solve_nnls_drops_a_coefficient_that_the_iteration_left_positive_at_roundoff(monkeypatch):
    # The least-squares fit on the iteration's passive set {0, 1, 2} is d itself, with a negative last coefficient:
    # that coefficient leaves the set, and the fit on {0, 1} is the minimum.
    monkeypatch.setattr(ridge_nnls, "nnls", lambda *args, **kwargs: (np.array([1.0, 2.0, 1e-20]), 0.0))
    np.testing.assert_array_equal(ridge_nnls.solve_nnls(np.eye(3), np.array([1.0, 2.0, -1.0])), [1.0, 2.0, 0.0])


def _resolution_limited_problem():
    """Unit columns, data and an optimal iterate whose passive-set fit drops a coefficient the minimum needs.

    Column 0 carries D = 2**43 of the data, which sets the rounding bound of every gradient of the optimality
    check: 1000 * (3 + 3 + 2) eps * (|d| + |C y|) = 1000 * 8 eps * 2 D = 31. Columns 1 and 2 have the inner
    product -0.99 and the products 100 and -110 with the data: the unconstrained fit on {0, 1, 2} is negative in
    both (-447 and -553), although the minimum is [D, 100, 0], where the gradient of coefficient 2 is
    -110 + 0.99 * 100 = -11, inside the bound. Dropping both leaves [D, 0, 0], where the gradient of
    coefficient 1 is 100, outside it.
    """
    D, cosine = 2.0**43, -0.99
    sine = np.sqrt(1.0 - cosine**2)
    C = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, cosine], [0.0, 0.0, sine]])
    d = np.array([D, 100.0, (-110.0 - cosine * 100.0) / sine])
    return C, d, np.array([D, 100.0, 1e-20])


def test_solve_nnls_keeps_the_iterate_when_the_shrunk_passive_set_is_not_optimal(monkeypatch):
    C, d, iterate = _resolution_limited_problem()
    monkeypatch.setattr(ridge_nnls, "nnls", lambda *args, **kwargs: (iterate.copy(), 0.0))
    actual = ridge_nnls.solve_nnls(C, d)
    # The iterate in the unit-column coordinates of the solve; the column norms are 1 to rounding.
    assert_roundoff_equal(actual / iterate, np.ones(3), dimension=C.shape[0])
    assert actual[1] > 99.0 and actual[2] > 0.0  # not the shrunk fit [D, 0, 0]


def test_solve_nnls_continues_when_neither_the_shrunk_passive_set_nor_the_iterate_is_optimal(monkeypatch):
    # The fit on the passive set {0, 1} is [1, -1]; without coefficient 1 it is [1, 0, 0], which misses
    # coefficient 2, and the iterate itself has the gradient -1.5 in its positive coefficient 1. Coefficient 2
    # enters the continued iteration, which reaches the minimum [1, 0, 2].
    iterate = np.array([1.0, 0.5, 0.0])
    monkeypatch.setattr(ridge_nnls, "nnls", lambda *args, **kwargs: (iterate, 0.0))
    monkeypatch.setattr(ridge_nnls, "lsq_linear", lambda *args, **kwargs: SimpleNamespace(x=iterate))
    actual = ridge_nnls.solve_nnls(np.eye(3), np.array([1.0, -1.0, 2.0]))
    assert actual[1] == 0.0
    assert_roundoff_equal(actual, [1.0, 0.0, 2.0], dimension=3)


def _small_beside_large():
    """A problem whose minimum [1, 0, 2e-7] has a coefficient 6.7 orders below the data that no coefficient fits.

    The fit on the passive set {0, 2} is a Householder solve of [C_P, d]. The reflection of column 2 mixes row 1,
    whose datum -1.5 stays unfitted, into row 2: the 2e-7 there comes out with an error of about eps * 1.5, a
    relative 1e-9. That is all a normwise backward-stable solve promises, and the gradient of coefficient 2 is
    1e-16 instead of the eps * 2e-7 = 4e-23 that the entries of its own column would suggest.
    """
    return np.eye(3), np.array([1.0, -1.5, 2e-7]), np.array([1.0, 0.0, 2e-7])


def test_solve_nnls_accepts_a_small_coefficient_as_accurate_as_the_large_data_allow():
    C, d, minimum = _small_beside_large()
    actual = ridge_nnls.solve_nnls(C, d)
    # 10 n eps |d|_max, with n = 3 rows mixed by the solve: every coefficient is that accurate in absolute terms.
    budget = roundoff_budget(d, dimension=3)
    np.testing.assert_allclose(actual, minimum, rtol=0.0, atol=budget)
    assert actual[1] == 0.0
    gradient = C.T @ (C @ actual - d)  # of half the squared residual
    assert np.all(np.abs(gradient[actual > 0.0]) <= budget) and np.all(gradient[actual == 0.0] >= 0.0)


@pytest.mark.parametrize(
    "coefficient, change",
    [(0, 1e-6), (0, -1e-6), (2, 1e-3), (1, 1e-9)],
    ids=["large-up", "large-down", "small-by-a-thousandth", "bound-coefficient-raised"],
)
def test_the_optimality_check_rejects_a_point_that_is_off_the_minimum_by_a_clear_margin(coefficient, change):
    # The check allows a gradient of 1000 * (3 + 3 + 2) eps * (|d| + |C y|) = 5e-12 here. Moving the large
    # coefficient by a relative 1e-6 gives the gradient 1e-6, the small one by a thousandth 2e-10 and the bound
    # coefficient by 1e-9 (absolute) 1.5: all are rejected. What passes is a change of the small coefficient
    # below 5e-12 / 2e-7 = 2.5e-5 of itself, the resolution that the large data leave it.
    C, d, minimum = _small_beside_large()
    assert ridge_nnls._kkt_violation(C, d, minimum) is None
    moved = minimum.copy()
    moved[coefficient] = change if minimum[coefficient] == 0.0 else minimum[coefficient] * (1.0 + change)
    assert "optimality conditions" in ridge_nnls._kkt_violation(C, d, moved)
    barely = minimum.copy()
    barely[2] *= 1.0 + 1e-6
    assert ridge_nnls._kkt_violation(C, d, barely) is None


def test_solve_nnls_rejects_a_non_finite_problem_before_solving(monkeypatch):
    monkeypatch.setattr(ridge_nnls, "nnls", _must_not_run)
    with pytest.raises(SolverError, match="non-finite"):
        ridge_nnls.solve_nnls(np.array([[1.0, np.inf]]), np.ones(1))


@pytest.mark.parametrize(
    "exception",
    [TypeError("bad b"), ValueError("shapes"), KeyboardInterrupt(), MemoryError(), CancelledByCallback("stop")],
)
def test_solve_nnls_propagates_programming_cancellation_and_resource_exceptions(exception, monkeypatch):
    def failing(*args, **kwargs):
        raise exception

    monkeypatch.setattr(ridge_nnls, "nnls", failing)
    with pytest.raises(type(exception)) as exc_info:
        ridge_nnls.solve_nnls(np.eye(2), np.ones(2))
    assert exc_info.value is exception


@pytest.mark.parametrize("name", list(PROBLEMS))
def test_ridge_solution_is_the_minimum_found_by_bvls(name):
    A, b, M, lambda_value = PROBLEMS[name]()
    x = ridge_nnls.solve_ridge(A, b, ridge_nnls.penalty_root(M), lambda_value)
    assert np.all(x >= 0.0) and np.any(x == 0.0)  # the active set is exact, not interior-point small
    reference = _ridge_objective(A, b, M, lambda_value, _bvls_minimizer(A, b, M, lambda_value))
    assert _ridge_objective(A, b, M, lambda_value, x) <= reference * (1.0 + 1e-10)


@pytest.mark.parametrize(
    "path, lambda_value",
    [("measured/data_1.csv", 1e-8), ("2ZARC2.csv", 1e-9), ("1ZARC_exact.csv", 6.3e-12)],
)
def test_run_simple_reaches_the_ridge_minimum_at_a_small_lambda(path, lambda_value):
    # A QP solve accepted at a loose KKT residual stops 11.5 % (data_1), 16.9 % (2ZARC2) and 1.3e-4 (1ZARC_exact)
    # above this minimum here, with gamma off by up to 46 % of its peak.
    result = api.run_simple(TUTORIAL / path, cv_type="custom", reg_param=lambda_value)
    A, b = design_matrix(result.A_re, result.A_im, result.b_re, result.b_im, COMBINED)
    x = np.concatenate([[result.inductance, result.resistance][2 - result.N_RL :], result.x])
    reference = _ridge_objective(A, b, result.M, lambda_value, _bvls_minimizer(A, b, result.M, lambda_value))
    assert _ridge_objective(A, b, result.M, lambda_value, x) <= reference * (1.0 + 1e-9)


def test_run_simple_reaches_the_minimum_where_scipy_nnls_stops_short_at_the_longest_tau_extension():
    # SciPy's nnls stops at a passive set of 257 coefficients here, where 4 come out at -9e-16 in the exact fit
    # and a coefficient outside the set descends by 5e-7, far above its roundoff bound of 1.5e-12.
    lambda_value = 100.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the R_inf spread of this grid
        result = api.run_simple(
            TUTORIAL / "1ZARC_exact.csv",
            cv_type="custom",
            reg_param=lambda_value,
            rbf_type="C2 Matern",
            der_used="2nd order",
            tau_extension=(10, 10),
        )
    A, b = design_matrix(result.A_re, result.A_im, result.b_re, result.b_im, COMBINED)
    x = np.concatenate([[result.inductance, result.resistance][2 - result.N_RL :], result.x])
    # The stacked system in the coordinates of the solve: max|b| = 1 and unit columns.
    root = ridge_nnls.penalty_root(result.M)
    C = np.vstack([A, np.sqrt(lambda_value) * root])
    d = np.concatenate([b, np.zeros(root.shape[0])]) / np.max(np.abs(b))
    norms = np.linalg.norm(C, axis=0)
    assert ridge_nnls._kkt_violation(C / norms, d, x * norms / np.max(np.abs(b))) is None


def test_a_ridge_solve_does_not_depend_on_earlier_solves():
    A, b, M, _ = PROBLEMS["two-ZARC-1e-8"]()
    root = ridge_nnls.penalty_root(M)
    first = ridge_nnls.solve_ridge(A, b, root, 1e-8)
    for lambda_value in (1e2, 1e-3, 1e-12):
        ridge_nnls.solve_ridge(A, b, root, lambda_value)
    np.testing.assert_array_equal(ridge_nnls.solve_ridge(A, b, root, 1e-8), first)


# --- nearly dependent problems ------------------------------------------------------


@pytest.mark.parametrize("separation_power", [28, 40])
@pytest.mark.parametrize("scale", [2.0**-20, 2.0**20])
def test_solve_nnls_recovers_the_support_of_a_nearly_dependent_problem(separation_power, scale):
    # C'C = [[1, 1], [1, 1 + 2**-p]]: a small gradient can hide an order-one error along the weak direction;
    # all entries and the exact minimizer [scale/2, scale/2] are binary-representable.
    C = np.array([[1.0, 1.0], [0.0, 2.0 ** (-separation_power / 2)]])
    expected = scale * np.array([0.5, 0.5])
    actual = ridge_nnls.solve_nnls(C, C @ expected)
    assert np.all(actual > 0.0)
    assert_roundoff_equal(actual, expected, dimension=2, condition_number=np.linalg.cond(C))


def test_solve_nnls_keeps_a_true_bound_coordinate():
    # At [1, 0] the second coefficient's descent is -2**-37: it stays at its bound.
    C = np.array([[1.0, 1.0], [0.0, 2.0**-18]])
    actual = ridge_nnls.solve_nnls(C, np.array([1.0, -(2.0**-19)]))
    assert actual[1] == 0.0
    assert_roundoff_equal(actual, [1.0, 0.0], dimension=1)


# --- ridge system assembly -------------------------------------------------------


def _entry():
    freq = np.logspace(2, -1, 8)
    omega_tau = 2.0 * np.pi * freq * 0.2
    return api.EIS_object(freq, 4.0 + 1.0 / (1.0 + omega_tau**2), -omega_tau / (1.0 + omega_tau**2))


# 51 log-spaced frequencies from 10 kHz to 0.1 Hz (10 per decade) and a 91-point grid at the same spacing.
TWO_RC_FREQ = np.logspace(4.0, -1.0, 51)
TWO_RC_TAU_GRID = np.logspace(-7.0, 2.0, 91)
# 91 nodes at a step (0.1006 decade) other than that of the frequencies (0.1 decade), so that A is not Toeplitz and
# its assembly takes the panel quadrature; TWO_RC_TAU_GRID, at the step of the frequencies, is Toeplitz.
TWO_RC_PANEL_TAU_GRID = np.logspace(-7.0, 2.05, 91)


def _two_rc_entry():
    omega = 2.0 * np.pi * TWO_RC_FREQ
    Z = 5.0 + 20.0 / (1.0 + 1j * omega * 0.002) + 8.0 / (1.0 + 1j * omega * 0.2)
    return api.EIS_object(TWO_RC_FREQ, Z.real, Z.imag)


@pytest.mark.parametrize("rbf_type", ["Gaussian", "C2 Matern", "Inverse Quadratic"])
def test_compute_epsilon_follows_the_collocation_grid_spacing(rbf_type):
    entry = _two_rc_entry()
    coarse = np.logspace(-7.0, 2.0, 46)  # 0.2 decades per step: half as dense as 1/f
    fine = np.logspace(-7.0, 2.0, 181)  # 0.05 decades per step: twice as dense
    epsilon = {}
    for name, tau_grid in (("default", None), ("same", TWO_RC_TAU_GRID), ("coarse", coarse), ("fine", fine)):
        prepared = ridge_core.prepare_ridge_system(entry, RidgeOptions(rbf_type=rbf_type, tau_grid=tau_grid))
        expected = rbf_kernels.compute_epsilon(prepared.tau, 0.5, rbf_type, "FWHM Coefficient")
        assert prepared.epsilon == expected
        epsilon[name] = prepared.epsilon
    # The FWHM is 1/coeff grid steps of the collocation grid, not of the 51 frequencies.
    assert epsilon["same"] == pytest.approx(epsilon["default"], rel=1e-12)
    assert epsilon["coarse"] == pytest.approx(epsilon["default"] / 2.0, rel=1e-12)
    assert epsilon["fine"] == pytest.approx(epsilon["default"] * 2.0, rel=1e-12)
    # |diff(ln tau)| == |diff(ln(1/tau))|: the frequencies of the default grid give the same epsilon.
    assert rbf_kernels.compute_epsilon(entry.freq, 0.5, rbf_type, "FWHM Coefficient") == pytest.approx(
        epsilon["default"], rel=1e-14
    )
    # The shape-factor inverse uses the same grid.
    value = rbf_kernels.shape_control_value_from_epsilon(fine, epsilon["fine"], rbf_type, "FWHM Coefficient")
    assert value == pytest.approx(0.5, rel=1e-14)


def _min_times(*calls):
    """The shortest of three timings of each call, after a warm-up, the calls interleaved in one loop."""
    results = [call() for call in calls]  # warm-up: imports and caches
    elapsed = [[] for _ in calls]
    for _ in range(3):
        for times, call in zip(elapsed, calls):
            start = time.perf_counter()
            call()
            times.append(time.perf_counter() - start)
    return results, [min(times) for times in elapsed]


def test_run_simple_on_a_custom_grid_is_fast_and_recovers_the_two_rc_circuit():
    # The reference is the same run on the legacy grid tau = 1/f, one node per frequency, assembled by the Toeplitz
    # path, without the grid comparison, which a custom grid does not run; both runs make the two lambda-sensitivity
    # solves. The custom grid pays the 51 x 91 panel quadrature: 3.4 to 3.6 times the reference (35 and 10 ms). An
    # adaptive quad_vec would take 0.28 s for the assembly alone, about 28 times the reference run.
    entry = _two_rc_entry()
    options = dict(cv_type="custom", reg_param=1e-3, induct_used=0, grid_check=False)
    assert not rbf_kernels._can_use_toeplitz(TWO_RC_FREQ, TWO_RC_PANEL_TAU_GRID)
    (result, _), (custom, legacy) = _min_times(
        lambda: api.run_simple(entry, tau_grid=TWO_RC_PANEL_TAU_GRID, **options),
        lambda: api.run_simple(entry, **options, **LEGACY_GRID),
    )
    assert custom < 10.0 * legacy
    np.testing.assert_array_equal(result.tau, TWO_RC_PANEL_TAU_GRID)
    assert result.resistance == pytest.approx(5.0, abs=0.15)
    assert grid_diagnostics.polarization_resistance(result.out_tau, result.gamma) == pytest.approx(28.0, abs=0.3)


def test_a_simple_run_on_the_default_grid_is_fast():
    # The default grid of 1ZARC.csv, 89 nodes on 81 frequencies, and the 109 of its grid comparison are rectangular
    # Toeplitz assemblies. The reference is the same run on the legacy grid without the comparison, with the two
    # lambda-sensitivity solves: the default run adds the comparison's assembly and solve, 1.6 to 1.7 times the
    # reference (39 and 25 ms). With both rectangular grids assembled by panel quadrature it would take 4.0 times
    # the reference, with either one 2.6 to 2.8 times.
    entry = api.load_eis_file(EXAMPLE)
    options = dict(cv_type="custom", reg_param=1e-3)
    (result, _), (default, legacy) = _min_times(
        lambda: api.run_simple(entry, **options),
        lambda: api.run_simple(entry, grid_check=False, **options, **LEGACY_GRID),
    )
    assert default < 2.5 * legacy
    assert result.tau.size == 89 and result.grid_sensitivity is not None
    assert rbf_kernels._can_use_toeplitz(entry.freq, result.tau)


# The grids of tau_mode on 26 frequencies: the legacy grid, square, and the default grid and the refit grid of its
# comparison, (0, 0.8) and (1, 1.8) decades past 1/(2 pi f), rectangular; either frequency order.
TOEPLITZ_GRIDS = {
    "legacy": ("1/f", (0.0, 0.0), False),
    "default": ("1/(2pi f)", (0.0, 0.8), False),
    "comparison": ("1/(2pi f)", (1.0, 1.8), False),
    "default-ascending": ("1/(2pi f)", (0.0, 0.8), True),
}


@pytest.mark.parametrize("grid", list(TOEPLITZ_GRIDS))
@pytest.mark.parametrize("rbf_type", list(rbf_kernels.RBF_FUNCTIONS))
@pytest.mark.parametrize("epsilon", [0.01, 0.7, 3.6, 1000.0])
def test_toeplitz_and_panel_quadrature_paths_agree(monkeypatch, rbf_type, epsilon, grid):
    tau_mode, extension, ascending = TOEPLITZ_GRIDS[grid]
    freq = np.logspace(3.0, -2.0, 26)[:: -1 if ascending else 1]
    tau = collocation_tau(freq, extension, tau_mode)
    assert rbf_kernels._can_use_toeplitz(freq, tau)
    toeplitz = rbf_kernels.assemble_A_re_im(freq, tau, epsilon, rbf_type)
    monkeypatch.setattr(rbf_kernels, "_can_use_toeplitz", lambda *args, **kwargs: False)
    general = rbf_kernels.assemble_A_re_im(freq, tau, epsilon, rbf_type)
    for fast, slow in zip(toeplitz, general):
        np.testing.assert_allclose(fast, slow, rtol=0.0, atol=1e-12 * np.max(np.abs(slow)))


def test_a_51_by_91_custom_grid_assembles_quickly():
    epsilon = rbf_kernels.compute_epsilon(TWO_RC_PANEL_TAU_GRID, 0.5, "Gaussian", "FWHM Coefficient")
    assert not rbf_kernels._can_use_toeplitz(TWO_RC_FREQ, TWO_RC_PANEL_TAU_GRID)
    # At the step of the frequencies the same size is a rectangular Toeplitz matrix.
    assert rbf_kernels._can_use_toeplitz(TWO_RC_FREQ, TWO_RC_TAU_GRID)
    # The reference is the Toeplitz assembly of the legacy grid tau = 1/f, one row of integrals: the panel
    # quadrature of all 51 x 91 entries takes about 35 times as long, an adaptive quad_vec 0.28 s, about 450
    # times.
    legacy_epsilon = rbf_kernels.compute_epsilon(1.0 / TWO_RC_FREQ, 0.5, "Gaussian", "FWHM Coefficient")
    ((A_re, A_im), _), (custom, legacy) = _min_times(
        lambda: rbf_kernels.assemble_A_re_im(TWO_RC_FREQ, TWO_RC_PANEL_TAU_GRID, epsilon, "Gaussian"),
        lambda: rbf_kernels.assemble_A_re_im(TWO_RC_FREQ, 1.0 / TWO_RC_FREQ, legacy_epsilon, "Gaussian"),
    )
    assert custom < 100.0 * legacy
    assert A_re.shape == A_im.shape == (51, 91)
    np.testing.assert_array_equal(
        A_re, rbf_kernels.assemble_A_re(TWO_RC_FREQ, TWO_RC_PANEL_TAU_GRID, epsilon, "Gaussian")
    )
    np.testing.assert_array_equal(
        A_im, rbf_kernels.assemble_A_im(TWO_RC_FREQ, TWO_RC_PANEL_TAU_GRID, epsilon, "Gaussian")
    )


@pytest.mark.parametrize("data_used", DATA_USED_OPTIONS)
@pytest.mark.parametrize("induct_used", [0, 1, 2])
def test_prepare_ridge_system_pads_series_resistance_and_inductance(data_used, induct_used):
    entry = _entry()
    # The legacy grid collocates on entry.tau = 1/f, the grid the reference matrices are assembled on.
    options = RidgeOptions(data_used=data_used, induct_used=induct_used, cv_type="custom", **LEGACY_GRID)
    prepared = ridge_core.prepare_ridge_system(entry, options)

    inductance = induct_used == 1 and data_used != "Re Data"
    resistance = data_used != "Im Data"
    n_rl = int(inductance) + int(resistance)
    assert prepared.N_RL == n_rl
    epsilon = rbf_kernels.compute_epsilon(entry.tau, 0.5, "Gaussian", "FWHM Coefficient")
    np.testing.assert_array_equal(
        prepared.A_re[:, n_rl:], rbf_kernels.assemble_A_re(entry.freq, entry.tau, epsilon, "Gaussian")
    )
    np.testing.assert_array_equal(
        prepared.A_im[:, n_rl:], rbf_kernels.assemble_A_im(entry.freq, entry.tau, epsilon, "Gaussian")
    )
    expected_re, expected_im = np.zeros((entry.freq.size, n_rl)), np.zeros((entry.freq.size, n_rl))
    if inductance:
        expected_im[:, 0] = 2.0 * np.pi * entry.freq
    if resistance:
        expected_re[:, n_rl - 1] = 1.0
    np.testing.assert_array_equal(prepared.A_re[:, :n_rl], expected_re)
    np.testing.assert_array_equal(prepared.A_im[:, :n_rl], expected_im)
    assert not np.any(prepared.M[:n_rl, :]) and not np.any(prepared.M[:, :n_rl])
    assert prepared.M.shape == (entry.tau.size + n_rl,) * 2


def _tiny_ridge_problem():
    A_re = np.array([[1.0, 0.0, 2.0], [0.5, 1.5, 0.0]])
    A_im = np.array([[-0.25, 1.0, 0.0], [0.0, -1.0, 2.0]])
    M = np.array([[2.0, 0.1, 0.0], [0.1, 3.0, 0.2], [0.0, 0.2, 4.0]])
    return A_re, A_im, np.array([2.0, 3.0]), np.array([-1.0, -4.0]), M


@pytest.mark.parametrize("data_used", DATA_USED_OPTIONS)
def test_solve_ridge_nnls_matches_the_exact_solution_in_any_response_unit(data_used):
    A_re, A_im, b_re, b_im, M = _tiny_ridge_problem()
    A, b = design_matrix(A_re, A_im, b_re, b_im, data_used)
    expected = _reference_qp(2.0 * (A.T @ A + 0.125 * M), -2.0 * A.T @ b)
    for unit in (1e-12, 1.0, 1e12):
        actual = ridge_core.solve_ridge_nnls(
            A_re, A_im, unit * b_re, unit * b_im, ridge_nnls.penalty_root(M), 0.125, data_used
        )
        np.testing.assert_allclose(actual / unit, expected, rtol=1e-12, atol=1e-12 * np.max(np.abs(expected)))


def test_solve_ridge_nnls_matches_a_diagonal_closed_form():
    b_re = np.array([2.0, 1.0, -1.0])
    expected = np.array([2.0 / 1.5, 1.0 / 2.0, 0.0])
    for unit in (1e-12, 1.0, 1e12):
        actual = ridge_core.solve_ridge_nnls(
            np.eye(3),
            np.zeros((3, 3)),
            unit * b_re,
            np.zeros(3),
            ridge_nnls.penalty_root(np.diag([1.0, 2.0, 3.0])),
            0.5,
            COMBINED,
        )
        np.testing.assert_allclose(actual / unit, expected, rtol=1e-14, atol=0.0)


# --- noise model -----------------------------------------------------------------


@pytest.mark.parametrize(
    "data_used, sigma_n, expected",
    [
        (COMBINED, 0.75, (0.75, 0.75, 1.0, 1.0)),
        (COMBINED, (0.5, 1.0), (0.5, 1.0, 1.6, 0.4)),
        ("Re Data", (0.25, 0.5), (0.25, None, 1.0, 0.0)),
        ("Im Data", (0.25, 0.5), (None, 0.5, 0.0, 1.0)),
    ],
)
def test_supplied_sigma_sets_normalized_branch_weights(data_used, sigma_n, expected):
    big = np.full(3, 100.0)
    noise = ridge_core.ridge_noise_model(data_used, sigma_n, b_re=big, b_im=-big, res_re=big, res_im=-big)
    assert (noise.sigma_re, noise.sigma_im, noise.w_re, noise.w_im) == pytest.approx(expected)
    assert noise.source == "supplied"
    active = [q for q in (noise.q_re, noise.q_im) if q is not None]
    assert noise.q_bar == pytest.approx(np.mean(active))


@pytest.mark.parametrize(
    "data_used, residuals",
    [
        ("Re Data", [0.2, -0.1, 0.4]),
        ("Im Data", [-0.3, 0.5, -0.2]),
        (COMBINED, [0.2, -0.1, 0.4, -0.3, 0.5, -0.2]),
    ],
)
@pytest.mark.parametrize("hat_trace", [0.0, 1.5, 3.0])
def test_estimated_sigma_divides_the_rss_by_the_residual_degrees_of_freedom(data_used, residuals, hat_trace):
    res_re, res_im = np.array([0.2, -0.1, 0.4]), np.array([-0.3, 0.5, -0.2])
    b = np.array([1.0, 2.0, 3.0])
    noise = ridge_core.ridge_noise_model(
        data_used, None, b_re=b, b_im=-b, res_re=res_re, res_im=res_im, hat_trace=hat_trace
    )
    sigma = noise.sigma_im if data_used == "Im Data" else noise.sigma_re
    dof = max(len(residuals) - hat_trace, 1.0)
    assert sigma == pytest.approx(np.sqrt(np.sum(np.square(residuals)) / dof))
    assert noise.source == "estimated"


@pytest.mark.parametrize("data_used, n, lambda_value", [("Re Data", 5, 1e-8), ("Im Data", 8, 1e-10)])
def test_estimated_sigma_stays_finite_when_the_fit_absorbs_every_residual(data_used, n, lambda_value):
    entry = zarc_entry(np.logspace(-2.0, 6.0, n))
    result = api.run_simple(entry, data_used=data_used, cv_type="custom", reg_param=lambda_value)
    sigma = result.noise_diagnostics["sigma_re" if data_used == "Re Data" else "sigma_im"]
    residuals = result.residual_real if data_used == "Re Data" else result.residual_imag
    assert np.isfinite(sigma) and sigma >= np.sqrt(np.mean(np.square(residuals)))


@pytest.mark.parametrize("n", [20, 100])
def test_estimated_sigma_of_a_constant_residual_does_not_grow_with_sample_count(n):
    noise = ridge_core.ridge_noise_model(
        "Re Data", None, b_re=np.ones(n), b_im=None, res_re=np.full(n, -0.25), res_im=None
    )
    assert noise.sigma_re == pytest.approx(0.25)


@pytest.mark.parametrize("rbf_type", ["Gaussian", "PWL"])
@pytest.mark.parametrize("der_used", ["1st order", "2nd order"])
def test_estimated_sigma_of_clean_data_is_not_the_smoothing_bias_of_a_large_lambda(rbf_type, der_used):
    # At lambda = 1e-2 the residuals of the clean two-RC fit are smoothing bias (sigma 0.25-0.41 Ohm if read from
    # that fit alone, without the low-bias reference fit); the inductance column 2 pi f must not enter the
    # reference lambda.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = api.run_simple(
            _two_rc_entry(), rbf_type=rbf_type, der_used=der_used, cv_type="custom", reg_param=1e-2, induct_used=1
        )
    assert result.lambda_value == 1e-2 and result.noise_diagnostics["source"] == "estimated"
    assert result.noise_diagnostics["sigma_re"] < 0.065


def test_free_set_dof_ignores_coefficients_at_the_bound():
    rng = np.random.default_rng(3)
    A, root = rng.standard_normal((12, 5)), np.eye(5)
    x = np.array([1.0, 0.0, 2.0, 0.0, 0.0])
    S = A[:, [0, 2]] @ np.linalg.solve(A[:, [0, 2]].T @ A[:, [0, 2]] + 0.5 * np.eye(2), A[:, [0, 2]].T)
    expected = 12 - 2.0 * np.trace(S) + np.trace(S @ S)
    assert ridge_core._free_set_dof(A, root, 0.5, x) == pytest.approx(expected, rel=1e-12)
    assert ridge_core._free_set_dof(A, root, 0.5, np.zeros(5)) == 12.0


@pytest.mark.parametrize("unit", [1e-12, 1.0, 1e12])
def test_exact_fit_sigma_is_floored_at_the_data_scale(unit):
    b = unit * np.array([0.5, -2.0, 4.0])
    noise = ridge_core.ridge_noise_model("Re Data", None, b_re=b, b_im=None, res_re=np.zeros(3), res_im=None)
    expected = 1e-6 * np.linalg.norm(b) / np.sqrt(3)
    assert noise.sigma_re == pytest.approx(expected, rel=8.0 * np.finfo(float).eps)
    zero = ridge_core.ridge_noise_model("Re Data", None, b_re=np.zeros(3), b_im=None, res_re=np.zeros(3), res_im=None)
    assert zero.sigma_re == pytest.approx(np.finfo(float).eps)


# --- posterior moments -----------------------------------------------------------


def _prepared(A_re, A_im, b_re, b_im, M, data_used, N_RL=0, induct_used=0):
    n = M.shape[0]
    return ridge_core.PreparedRidgeSystem(
        epsilon=1.0,
        A_re=A_re,
        A_im=A_im,
        M=M,
        b_re=b_re,
        b_im=b_im,
        N_RL=N_RL,
        tau=np.arange(1.0, n - N_RL + 1.0),
        tau_fine=np.arange(1.0, n - N_RL + 1.0),
        rbf_type="PWL",
        data_used=data_used,
        induct_used=induct_used,
    )


@pytest.mark.parametrize("data_used", DATA_USED_OPTIONS)
@pytest.mark.parametrize("sigma_n", [None, 0.5, (0.2, 3.0)])
def test_posterior_moments_match_the_weighted_gaussian_closed_form(data_used, sigma_n):
    A_re, A_im, b_re, b_im, M = _tiny_ridge_problem()
    solved = ridge_core.solve_prepared_ridge(_prepared(A_re, A_im, b_re, b_im, M, data_used), 0.125, sigma_n)

    x = solved.x
    if data_used == "Im Data":  # the real fit needs R_inf, which the imaginary part does not determine
        assert np.isnan(solved.resistance) and np.all(np.isnan(solved.residual_real))
    else:
        np.testing.assert_allclose(solved.residual_real, A_re @ x - b_re)
    np.testing.assert_allclose(solved.residual_imag, A_im @ x - b_im)
    if sigma_n is None:
        # The smaller residual SD of the fits at lambda and at the low-bias reference lambda, each with the
        # residual degrees of freedom n - 2 tr S + tr S^2 of the ridge fit on its free coefficients.
        A, b = design_matrix(A_re, A_im, b_re, b_im, data_used)
        sigmas = []
        for lam in (0.125, min(0.125, 1e-6 * np.sum(np.square(A)) / np.trace(M))):
            x_lam = _reference_qp(2.0 * (A.T @ A + lam * M), -2.0 * A.T @ b)
            J = np.flatnonzero(x_lam > 0.0)
            S = A[:, J] @ np.linalg.solve(A[:, J].T @ A[:, J] + lam * M[np.ix_(J, J)], A[:, J].T)
            dof = max(b.size - 2.0 * np.trace(S) + np.trace(S @ S), 1.0)
            sigmas.append(np.sqrt(np.sum(np.square(A @ x_lam - b)) / dof))
        q_re = q_im = 1.0 / max(min(sigmas), 1e-6 * np.sqrt(np.mean(np.square(b)))) ** 2
    else:
        s_re, s_im = sigma_n if isinstance(sigma_n, tuple) else (sigma_n, sigma_n)
        q_re, q_im = 1.0 / s_re**2, 1.0 / s_im**2
    q = {COMBINED: (q_re, q_im), "Re Data": (q_re, 0.0), "Im Data": (0.0, q_im)}[data_used]
    q_bar = np.mean([v for v in q if v])
    precision = q[0] * A_re.T @ A_re + q[1] * A_im.T @ A_im + q_bar * 0.125 * M
    numerator = q[0] * A_re.T @ b_re + q[1] * A_im.T @ b_im
    # The reference fit at lambda_ref ~ 1e-7 nearly interpolates the data: its residuals, and so the
    # estimated noise, carry the cancellation of b - A x (relative error ~ eps / lambda_ref).
    rtol = 1e-8 if sigma_n is None else 1e-12
    np.testing.assert_allclose(solved.Sigma_inv, precision, rtol=rtol)
    np.testing.assert_allclose(solved.mu, np.linalg.solve(precision, numerator), rtol=1e-10)
    reference = _reference_qp(2.0 * precision / q_bar, -2.0 * numerator / q_bar)
    # Two exact solves of one 3-coefficient problem: the reference forms the normal equations (condition number
    # cond(precision)) from the 4 data and 3 penalty rows.
    assert_roundoff_equal(solved.x, reference, dimension=7, condition_number=np.linalg.cond(precision))


def test_swapping_branches_and_sigmas_is_symmetric():
    A_re, A_im = np.array([[1.0], [2.0]]), np.array([[3.0], [4.0]])
    b_re, b_im, M = np.array([0.5, 1.5]), np.array([2.5, 3.5]), np.array([[0.25]])
    solved = ridge_core.solve_prepared_ridge(_prepared(A_re, A_im, b_re, b_im, M, COMBINED), 0.4, (0.2, 3.0))
    swapped = ridge_core.solve_prepared_ridge(_prepared(A_im, A_re, b_im, b_re, M, COMBINED), 0.4, (3.0, 0.2))
    np.testing.assert_allclose(swapped.Sigma_inv, solved.Sigma_inv)
    np.testing.assert_allclose(swapped.mu, solved.mu)


def test_supplied_sigma_scales_the_precision_but_not_the_mean():
    prepared = _prepared(*_tiny_ridge_problem(), COMBINED)
    half, one = (ridge_core.solve_prepared_ridge(prepared, 0.125, sigma) for sigma in (0.5, 1.0))
    np.testing.assert_allclose(one.Sigma_inv, half.Sigma_inv / 4.0)
    np.testing.assert_allclose(one.mu, half.mu)
    np.testing.assert_array_equal(one.x, half.x)


@pytest.mark.parametrize(
    "data_used, induct_used, N_RL, expected_L, expected_R",
    [
        (COMBINED, 1, 2, 1.25, 2.5),
        (COMBINED, 0, 1, 0.0, 1.25),
        ("Im Data", 1, 1, 1.25, np.nan),  # the imaginary part does not determine R_inf
        ("Im Data", 2, 0, 0.0, np.nan),
        ("Re Data", 0, 1, 0.0, 1.25),  # a model without L
        ("Re Data", 1, 1, np.nan, 1.25),  # nor the real part a requested L
    ],
)
def test_series_inductance_and_resistance_are_read_from_the_leading_coefficients(
    monkeypatch, data_used, induct_used, N_RL, expected_L, expected_R
):
    A_re, A_im, b_re, b_im, M = _tiny_ridge_problem()
    M = rbf_kernels.pad_regularization_M(M[N_RL:, N_RL:], N_RL) + 0.5 * np.eye(3)
    prepared = _prepared(A_re, A_im, b_re, b_im, M, data_used, N_RL=N_RL, induct_used=induct_used)
    monkeypatch.setattr(ridge_core, "solve_ridge_nnls", lambda *_args: np.array([1.25, 2.5, 3.75]))
    solved = ridge_core.solve_prepared_ridge(prepared, 0.125, 1.0)
    np.testing.assert_array_equal([solved.inductance, solved.resistance], [expected_L, expected_R])
    np.testing.assert_array_equal(solved.x, [1.25, 2.5, 3.75][N_RL:])
    # A part's fit and residual contain its series element, so they are unknown when it is.
    assert np.all(np.isnan(solved.z_real_fit)) == np.all(np.isnan(solved.residual_real)) == np.isnan(expected_R)
    assert np.all(np.isnan(solved.z_imag_fit)) == np.all(np.isnan(solved.residual_imag)) == np.isnan(expected_L)


def test_singular_regularizer_is_proper_when_the_likelihood_constrains_its_null_space():
    prepared = _prepared(np.eye(2), np.zeros((2, 2)), np.array([1.0, 2.0]), np.zeros(2), np.diag([0.0, 1.0]), "Re Data")
    ridge_core.require_proper_posterior(prepared, RidgeOptions(rbf_type="PWL", sigma_n=1.0))
    solved = ridge_core.solve_prepared_ridge(prepared, 0.5, 1.0)
    np.testing.assert_allclose(solved.Sigma_inv, np.diag([1.0, 1.5]))
    # A diagonal problem (condition number 1.5) of two data rows and one penalty row.
    assert_roundoff_equal(solved.x, [1.0, 2.0 / 1.5], dimension=3, condition_number=1.5)


def test_require_proper_posterior_rejects_an_improper_posterior_and_warns_when_ill_conditioned():
    options = RidgeOptions(rbf_type="PWL", sigma_n=1.0)
    b = np.array([1.0, 2.0])
    improper = _prepared(np.diag([0.0, 1.0]), np.zeros((2, 2)), b, np.zeros(2), np.zeros((2, 2)), "Re Data")
    with pytest.raises(EISInputError):
        ridge_core.require_proper_posterior(improper, options)
    fragile = _prepared(
        np.array([[1.0, 1.0], [1.0, 1.0 + 1e-9]]), np.zeros((2, 2)), b, np.zeros(2), np.zeros((2, 2)), "Re Data"
    )
    with pytest.warns(RuntimeWarning):
        ridge_core.require_proper_posterior(fragile, options)


def test_a_point_estimate_on_a_smooth_basis_warns_where_the_posterior_is_improper():
    b = np.array([1.0, 2.0])
    improper = _prepared(np.diag([0.0, 1.0]), np.zeros((2, 2)), b, np.zeros(2), np.zeros((2, 2)), "Re Data")
    smooth = RidgeOptions(rbf_type="Gaussian", shape_control="Shape Factor", coeff=1.5, sigma_n=1.0)
    with pytest.warns(RuntimeWarning, match=r"ill conditioned: .* 1 of 2 directions unconstrained") as shown:
        ridge_core.require_proper_posterior(improper, smooth, point_estimate=True)
    assert len(shown) == 1 and "shape factor 1.5 is too broad" in str(shown[0].message)
    # A Bayesian run samples the posterior, and the penalty of PWL vanishes on whole DRTs: both still raise.
    with pytest.raises(EISInputError, match="posterior is improper"):
        ridge_core.require_proper_posterior(improper, smooth)
    with pytest.raises(EISInputError, match="posterior is improper"):
        ridge_core.require_proper_posterior(improper, RidgeOptions(rbf_type="PWL", sigma_n=1.0), point_estimate=True)


@pytest.mark.parametrize(("coeff", "proper"), [(0.3, True), (0.17, False)])
def test_the_proper_posterior_decision_does_not_depend_on_the_last_bit_of_the_frequencies(coeff, proper):
    # A basis too broad for the grid has singular values at rounding noise; a rule that read them would accept or
    # reject the same spectrum from one last-bit change of its frequencies to the next. On the default grid, 81
    # frequencies give 90 nodes and R_inf.
    entry, rng = zarc_entry(noise=0.05, seed=1), np.random.default_rng(0)
    for trial in range(6):
        freq = entry.freq
        if trial:
            freq = np.nextafter(freq, freq * (1.0 + rng.choice([-1.0, 1.0], freq.size)))
        spectrum = api.EIS_object(freq, entry.Z_prime, entry.Z_double_prime)
        if proper:
            assert api.run_simple(spectrum, cv_type="custom", coeff=coeff).resistance == pytest.approx(10.0, abs=0.1)
        else:
            # The Simple run reports the ridge solution, which stays determined; the Bayesian run samples the
            # improper posterior and refuses it before any lambda selection.
            with pytest.warns(RuntimeWarning, match="18 of 91 directions unconstrained.*larger than 0.17") as shown:
                result = api.run_simple(spectrum, cv_type="custom", coeff=coeff)
            assert len(shown) == 1 and result.resistance == pytest.approx(10.0, abs=0.1)
            with pytest.raises(EISInputError, match="posterior is improper; use a FWHM coefficient larger than 0.17"):
                api.run_bayesian(spectrum, cv_type="custom", coeff=coeff)


def test_one_coefficient_weighted_ridge_matches_the_gaussian_location():
    prepared = _prepared(
        np.ones((1, 1)),
        np.ones((1, 1)),
        np.array([0.0]),
        np.array([10.0]),
        np.zeros((1, 1)),
        COMBINED,
    )
    solved = ridge_core.solve_prepared_ridge(prepared, 1.0, sigma_n=(0.1, 10.0))
    expected = 10.0 * 0.01 / (100.0 + 0.01)
    assert_roundoff_equal(solved.x, [expected], dimension=2)
    assert_roundoff_equal(solved.mu, [expected], dimension=2)


# --- api.run_simple ---------------------------------------------------------------


@pytest.mark.parametrize("sigma_n", [None, (0.5, 1.0)])
def test_simple_run_solves_the_weighted_ridge_nnls_at_the_selected_lambda(sigma_n, monkeypatch):
    scorers = []

    def select(method, scorer, *args, **kwargs):
        scorers.append(scorer)
        return lambda_selection.LambdaSelection(1e-3, method)

    monkeypatch.setattr(lambda_selection, "select_lambda", select)
    entry = _entry()
    result = api.run_simple(entry, rbf_type="Gaussian", induct_used=1, cv_type="GCV", sigma_n=sigma_n)

    w = (1.0, 1.0) if sigma_n is None else (1.6, 0.4)
    # The scores see the descending spectrum sorted by ascending frequency: the prepared rows and collocation
    # columns permuted, equal to the system prepared from the sorted spectrum up to roundoff of the shape factor.
    ascending = ridge_core.prepare_ridge_system(
        api.EIS_object(entry.freq[::-1], entry.Z_prime[::-1], entry.Z_double_prime[::-1]), result.options
    )
    np.testing.assert_allclose(scorers[0].A_re, np.sqrt(w[0]) * ascending.A_re, rtol=1e-13, atol=0.0)
    np.testing.assert_array_equal(scorers[0].Z_im, np.sqrt(w[1]) * ascending.b_im)
    np.testing.assert_allclose(scorers[0].Z_im, np.sqrt(w[1]) * result.b_im[::-1])
    assert result.lambda_value == 1e-3
    x = np.concatenate([[result.inductance, result.resistance], result.x])
    A, b = design_matrix(result.A_re, result.A_im, result.b_re, result.b_im, COMBINED, w)
    H, c = 2.0 * (A.T @ A + 1e-3 * result.M), -2.0 * A.T @ b
    reference = _nnls_objective(H, c)
    assert np.all(x >= 0.0)
    assert _objective(H, c, x) <= reference + 1e-9 * abs(reference)
    np.testing.assert_allclose(result.residual_real, result.A_re @ x - result.b_re)


def _run(sigma_n):
    return api.run_simple(_entry(), rbf_type="PWL", induct_used=0, cv_type="GCV", sigma_n=sigma_n)


def test_equal_tuple_sigma_matches_the_scalar_sigma_exactly():
    scalar, paired = _run(0.7), _run((0.7, 0.7))
    assert paired.lambda_value == scalar.lambda_value
    for name in ("x", "Sigma_inv", "mu", "z_real_fit", "z_imag_fit", "residual_real", "residual_imag"):
        np.testing.assert_array_equal(getattr(paired, name), getattr(scalar, name))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_common_sigma_scale_preserves_the_point_estimate_and_scales_the_covariance():
    original, scaled = _run((0.1, 10.0)), _run((0.3, 30.0))
    assert scaled.lambda_value == original.lambda_value
    np.testing.assert_allclose(scaled.x, original.x, rtol=2e-12, atol=2e-12)
    # The precision has condition number ~1.6e9 here, so the solved mean carries amplified roundoff.
    np.testing.assert_allclose(scaled.mu, original.mu, rtol=5e-7, atol=2e-9)
    np.testing.assert_allclose(scaled.Sigma_inv, original.Sigma_inv / 9.0, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("data_used", DATA_USED_OPTIONS)
@pytest.mark.parametrize("sigma_n", [0.7, (0.2, 3.0)])
def test_blocked_kfold_training_and_validation_share_the_branch_weights(monkeypatch, data_used, sigma_n):
    frequency = np.logspace(-2.0, 2.0, 81)
    coordinate = np.linspace(-1.0, 1.0, frequency.size)
    A_re = np.column_stack((np.ones(frequency.size), 0.5 + coordinate))
    A_im = np.column_stack((1.0 - 0.25 * coordinate, np.ones(frequency.size)))
    Z_re, Z_im = np.linspace(1.0, 2.0, frequency.size), np.linspace(-0.8, 0.4, frequency.size)
    noise = ridge_core.ridge_noise_model(data_used, sigma_n)
    training = []

    def zero_solution(A_train, b_train, *args):
        training.append((A_train, b_train))
        return np.zeros(2)

    # Every fold QP is solved by the warm-started solver, on the training rows stacked as solve_ridge_nnls does.
    monkeypatch.setattr(lambda_scores, "_warm_ridge_nnls", zero_solution)
    scorer = LambdaScorer(
        A_re, A_im, Z_re, Z_im, np.eye(2), data_used, weights=(noise.w_re, noise.w_im), frequencies=frequency
    )
    mean, _ = scorer.blocked_kfold_1se([1e-4, 1e-2])

    # With a zero model the validation loss is the weighted mean square of the data.
    used_re, used_im = data_used != "Im Data", data_used != "Re Data"
    loss = noise.w_re * Z_re**2 * used_re + noise.w_im * Z_im**2 * used_im
    mass = noise.w_re * used_re + noise.w_im * used_im
    np.testing.assert_allclose(mean, np.sum(loss) / (mass * frequency.size))
    # The first training fit (first fold) has the same branch weights, sqrt(w) on its rows, and only the used parts.
    _, train, _ = scorer._blocked[0][0]
    branches = ((noise.w_re, A_re, Z_re, used_re), (noise.w_im, A_im, Z_im, used_im))
    parts = [(np.sqrt(w), A, Z) for w, A, Z, used in branches if used]
    A_train, b_train = training[0]
    np.testing.assert_allclose(A_train, np.vstack([root * A[train] for root, A, _ in parts]), rtol=1e-15)
    np.testing.assert_allclose(b_train, np.concatenate([root * Z[train] for root, _, Z in parts]), rtol=1e-15)


def test_scaling_M_up_and_lambda_down_leaves_the_solution_unchanged():
    prepared = ridge_core.prepare_ridge_system(zarc_entry(noise=0.05, seed=1), RidgeOptions(induct_used=0))
    baseline = ridge_core.solve_prepared_ridge(prepared, 1e-3)
    scaled = ridge_core.solve_prepared_ridge(replace(prepared, M=17.0 * prepared.M), 1e-3 / 17.0)
    np.testing.assert_allclose(scaled.gamma, baseline.gamma, rtol=2e-10, atol=2e-11)
    np.testing.assert_allclose(scaled.z_real_fit, baseline.z_real_fit, rtol=2e-11, atol=2e-12)
    assert scaled.resistance == pytest.approx(baseline.resistance, rel=2e-11)
    assert scaled.inductance == baseline.inductance == 0.0


# --- PWL discretization ----------------------------------------------------------


def _pwl_quad_A(freq_vec, tau_vec, part):
    """PWL A by scipy quad: each hat basis function in u = ln(tau) against the Debye kernel, element by element."""
    u = np.log(tau_vec)
    A = np.zeros((freq_vec.size, tau_vec.size))
    for i, f in enumerate(freq_vec):
        log_omega = np.log(2.0 * np.pi * f)

        def kernel(v):
            real, imag = rbf_kernels._debye_factors(log_omega + v)
            return real if part == "re" else -imag

        for j in range(tau_vec.size):
            for k in range(tau_vec.size):
                lo, hi = sorted((u[j], u[k]))
                if k == j or np.any((u > lo) & (u < hi)):
                    continue  # u[k] is not a neighbour of u[j]

                def hat(v, j=j, k=k):
                    return (v - u[k]) / (u[j] - u[k])

                A[i, j] += scipy.integrate.quad(
                    lambda v: hat(v) * kernel(v), lo, hi, epsabs=1e-15, epsrel=1e-12, limit=200
                )[0]
    return A


PWL_A_GRIDS = {
    "uniform": np.logspace(-4.0, 3.0, 29),
    "coarse": np.logspace(-4.0, 3.0, 15),  # 2 points per decade
    "irregular": np.exp(np.array([-9.0, -5.0, -4.7, -1.0, 0.2, 6.0])),
    "descending": np.logspace(3.0, -4.0, 15),
}


@pytest.mark.parametrize("tau_vec", PWL_A_GRIDS.values(), ids=PWL_A_GRIDS.keys())
def test_pwl_A_matches_quad_of_the_hat_basis_functions(tau_vec):
    freq_vec = np.logspace(-3.0, 4.0, 15)
    A_re, A_im = rbf_kernels.assemble_A_re_im(freq_vec, tau_vec, 0.0, "PWL")
    np.testing.assert_array_equal(A_re, rbf_kernels.assemble_A_re(freq_vec, tau_vec, 0.0, "PWL"))
    np.testing.assert_array_equal(A_im, rbf_kernels.assemble_A_im(freq_vec, tau_vec, 0.0, "PWL"))
    assert np.max(np.abs(A_re - _pwl_quad_A(freq_vec, tau_vec, "re"))) < 1e-12
    assert np.max(np.abs(A_im - _pwl_quad_A(freq_vec, tau_vec, "im"))) < 1e-12


def test_pwl_A_of_a_reversed_grid_is_the_column_reversed_A():
    freq_vec, tau_vec = np.logspace(-2.0, 3.0, 11), np.exp(np.array([-6.0, -3.5, -3.0, 0.5, 2.0]))
    for part in ("re", "im"):
        ascending = rbf_kernels.assemble_A(freq_vec, tau_vec, 0.0, "PWL", part)
        descending = rbf_kernels.assemble_A(freq_vec, tau_vec[::-1], 0.0, "PWL", part)
        np.testing.assert_allclose(descending, ascending[:, ::-1], rtol=1e-13, atol=1e-16)


def test_pwl_A_stays_finite_at_extreme_omega_tau():
    tau_vec = np.logspace(-3.0, 3.0, 7)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        A_re, A_im = rbf_kernels.assemble_A_re_im(np.array([1e200, 1.0, 1e-200]), tau_vec, 0.0, "PWL")
    assert np.all(np.isfinite(A_re)) and np.all(np.isfinite(A_im))
    assert np.all(A_re >= 0.0) and np.all(A_im <= 0.0)
    assert np.max(np.abs(A_re[0])) < 1e-190 and np.max(np.abs(A_im[[0, 2]])) < 1e-190


def test_pwl_penalties_converge_to_the_continuous_derivative_energies():
    # gamma(u) = sin(u) on [-2, 2]: int cos^2 = 2 + sin(4)/2 and int sin^2 = 2 - sin(4)/2.
    exact_1, exact_2 = 2.0 + 0.5 * np.sin(4.0), 2.0 - 0.5 * np.sin(4.0)
    errors_2 = []
    for N in (21, 41, 81, 161):
        u = np.linspace(-2.0, 2.0, N)
        g, tau_vec = np.sin(u), np.exp(u)
        energy_1 = g @ rbf_kernels.assemble_M_1(tau_vec, 0.0, "PWL") @ g
        energy_2 = g @ rbf_kernels.assemble_M_2(tau_vec, 0.0, "PWL") @ g
        # The same energies on the reversed grid.
        assert g[::-1] @ rbf_kernels.assemble_M_1(tau_vec[::-1], 0.0, "PWL") @ g[::-1] == pytest.approx(energy_1)
        assert g[::-1] @ rbf_kernels.assemble_M_2(tau_vec[::-1], 0.0, "PWL") @ g[::-1] == pytest.approx(energy_2)
        if N >= 41:
            assert energy_1 == pytest.approx(exact_1, rel=0.01)
        errors_2.append(abs(energy_2 - exact_2) / exact_2)
    # The curvature energy converges at first order (the half cells at the ends), not diverging with N.
    assert all(later < 0.6 * earlier for earlier, later in zip(errors_2, errors_2[1:]))
    assert errors_2[-1] < 0.01


def test_pwl_simple_run_reports_an_interpolated_drt_on_an_ascending_fine_grid():
    result = api.run_simple(_entry(), rbf_type="PWL", induct_used=0, cv_type="custom", reg_param=1e-3)
    assert result.out_tau.size > result.tau.size
    assert np.all(np.diff(result.out_tau) > 0.0)
    np.testing.assert_allclose(
        result.gamma, rbf_kernels.x_to_gamma(result.x, result.out_tau, result.tau, 0.0, "PWL")[1], rtol=0, atol=0
    )
    outside = (result.out_tau < result.tau.min()) | (result.out_tau > result.tau.max())
    assert np.any(outside) and np.all(result.gamma[outside] == 0.0)


# The basis names of the table and those of the options.
_DRTTOOLS_TABLE_BASES = {
    "Gaussian": "Gaussian",
    "C2 Matérn": "C2 Matern",
    "Inverse quadratic": "Inverse Quadratic",
    "Piecewise linear": "PWL",
}


def test_the_drttools_table_of_the_user_guide_states_what_run_simple_gives():
    """The R_inf column of pyDRTtools in "pyDRTtools and DRTtools" is that of run_simple on data_1.csv.

    The section states its numbers for tau = 1/f, the legacy grid, which DRTtools uses by default.
    """
    text = (ROOT / "docs" / "user-guide.md").read_text(encoding="utf-8")
    header = "| Basis, penalty, inductance | R_inf pyDRTtools / Ω | R_inf DRTtools / Ω |"
    lines = text[text.index(header) :].splitlines()[2:]
    rows = [line.strip() for line in itertools.takewhile(lambda line: line.strip().startswith("|"), lines)]
    assert len(rows) == 7
    entry = api.load_eis_file(ROOT / "tutorial" / "data" / "measured" / "data_1.csv")
    for row in rows:
        label, documented, _ = (cell.strip() for cell in row.strip("|").split("|"))
        basis, order, inductance = (part.strip() for part in label.split(","))
        options = {
            "rbf_type": _DRTTOOLS_TABLE_BASES[basis],
            "der_used": f"{order} order",
            "induct_used": int(inductance.startswith("with L")),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = api.run_simple(entry, cv_type="custom", reg_param=1e-3, **LEGACY_GRID, **options)
        assert result.resistance == pytest.approx(float(documented), abs=5e-10), row
