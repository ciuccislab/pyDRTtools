"""Hypothesis invariants of matrix assembly and quadratic solves.

Every ``settings`` uses ``derandomize=True`` and ``database=None``: no ``.hypothesis``
state is kept and one command draws the same examples every time. The examples do
depend on the modules imported before the test runs (Hypothesis also tries the
constants it finds in them), so a property can fail in one file order and pass in
another; a failure shape found that way gets an explicit ``@example``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from conftest import expected_warnings
from hypothesis import example, given, settings
from hypothesis import strategies as st

from pyDRTtools import api, rbf_kernels, ridge_nnls
from pyDRTtools.grid_diagnostics import CollocationGridWarning
from pyDRTtools.options import LEGACY_GRID

pytestmark = pytest.mark.property

NON_PWL_RBFS = tuple(rbf_kernels.RBF_FUNCTIONS)
VALID_ANALYTIC_M_PAIRS = tuple(
    (rbf, order)
    for rbf in NON_PWL_RBFS
    for order in (1, 2)
    if order == 1 or rbf not in rbf_kernels.SECOND_DERIVATIVE_UNDEFINED_RBFS
)
FAST_A_RBFS = ("Gaussian", "C0 Matern", "Inverse Quadratic")
PARTS = ("re", "im")

EPSILON = st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False, width=64)


@st.composite
def _uniform_log_grid(draw, min_size=6, max_size=30):
    """Positive-grid logarithms with exact construction and safe spacing."""
    size = draw(st.integers(min_value=min_size, max_value=max_size))
    lower = draw(st.floats(min_value=-6.0, max_value=-2.0, allow_nan=False, allow_infinity=False, width=64))
    max_spacing = min(0.45, (6.0 - lower) / (size - 1))
    spacing = draw(st.floats(min_value=0.08, max_value=max_spacing, allow_nan=False, allow_infinity=False, width=64))
    return lower + spacing * np.arange(size, dtype=float)


@st.composite
def _aligned_log_grids(draw, min_size=6, max_size=30):
    log_tau = draw(_uniform_log_grid(min_size, max_size))
    offset = draw(st.floats(min_value=-0.75, max_value=0.75, allow_nan=False, allow_infinity=False, width=64))
    log_inv_freq = log_tau + offset
    return np.exp(-log_inv_freq), np.exp(log_tau)


@st.composite
def _near_uniform_log_grid(draw, min_size=6, max_size=30):
    base = draw(_uniform_log_grid(min_size, max_size))
    relative_perturbation = draw(
        st.floats(min_value=1e-7, max_value=5e-3, allow_nan=False, allow_infinity=False, width=64)
    )
    direction = draw(st.sampled_from((-1.0, 1.0)))
    changed_gap = draw(st.integers(min_value=0, max_value=base.size - 2))
    perturbed = base.copy()
    perturbed[changed_gap + 1 :] += direction * relative_perturbation * (base[1] - base[0])
    return base, perturbed, relative_perturbation


@st.composite
def _clearly_nonuniform_log_grid(draw, min_size=6, max_size=30):
    base = draw(_uniform_log_grid(min_size, max_size))
    amplitude = draw(st.floats(min_value=0.08, max_value=0.35, allow_nan=False, allow_infinity=False, width=64))
    gaps = np.diff(base)
    gap_factors = np.where(np.arange(gaps.size) % 2, 1.0 + amplitude, 1.0 - 0.5 * amplitude)
    return np.concatenate(([base[0]], base[0] + np.cumsum(gaps * gap_factors)))


def _general_A(freq, tau, epsilon, rbf_type, part):
    return rbf_kernels._assemble_A_brute_force(freq, tau, epsilon, rbf_type, (part,))[0]


def _assemble_A(freq, tau, epsilon, rbf_type, part):
    """``assemble_A``, which must not warn."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return rbf_kernels.assemble_A(freq, tau, epsilon, rbf_type, part=part)


def _assemble_M(tau, epsilon, rbf_type, derivative_order):
    function = rbf_kernels.assemble_M_1 if derivative_order == 1 else rbf_kernels.assemble_M_2
    return function(tau, epsilon, rbf_type)


def _assert_symmetric_positive_semidefinite(matrix):
    scale = max(1.0, float(np.linalg.norm(matrix, ord=2)))
    assert float(np.linalg.norm(matrix - matrix.T, ord=np.inf)) <= 2e-12 * scale
    assert float(np.linalg.eigvalsh(matrix)[0]) >= -1e-10 * scale


def _independent_fixed_A_entry(alpha, epsilon, rbf_type, part, panels=400, order=24):
    """Refined panel rule kept independent of the production quadrature cache."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(-50.0, 50.0, panels + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    half_widths = 0.5 * np.diff(edges)
    x = (centers[:, None] + half_widths[:, None] * nodes).ravel()
    w = (half_widths[:, None] * weights).ravel()
    alpha_sq = alpha * alpha
    if part == "re":
        kernel = 1.0 / (1.0 + alpha_sq * np.exp(2.0 * x))
    else:
        kernel = alpha / (np.exp(-x) + alpha_sq * np.exp(x))
    return float((rbf_kernels.rbf_eval(rbf_type, x, epsilon) * kernel) @ w)


def test_gaussian_toeplitz_scalar_minimized_regression():
    epsilon = 5.5390625
    alpha = 16.409772908624873
    expected = 0.0012226840522529633
    independent = _independent_fixed_A_entry(alpha, epsilon, "Gaussian", "re")

    actual = rbf_kernels.assemble_A_re(np.array([alpha / (2.0 * np.pi)]), np.array([1.0]), epsilon, "Gaussian")[0, 0]
    # A frozen scalar oracle for one Gaussian A-matrix entry: the tolerance is
    # the stored value's own printed precision, not a computation's budget.
    np.testing.assert_allclose(independent, expected, rtol=2e-13, atol=1e-15)
    np.testing.assert_allclose(actual, independent, rtol=2e-10, atol=2e-13)

    log_tau = 0.96 * np.arange(4, dtype=float)
    tau = np.exp(log_tau)
    freq = np.exp(0.96 - log_tau)
    assert rbf_kernels._can_use_toeplitz(freq, tau)
    matrix = rbf_kernels.assemble_A(freq, tau, epsilon, "Gaussian", part="re")
    np.testing.assert_allclose(matrix[0, 0], expected, rtol=2e-10, atol=2e-13)


@pytest.mark.parametrize("rbf_type", FAST_A_RBFS)
@pytest.mark.parametrize("part", PARTS)
@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(grids=_aligned_log_grids(), epsilon=EPSILON)
def test_aligned_toeplitz_A_matches_general_quadrature_fast(rbf_type, part, grids, epsilon):
    freq, tau = grids
    assert rbf_kernels._can_use_toeplitz(freq, tau)

    actual = _assemble_A(freq, tau, epsilon, rbf_type, part)
    expected = _general_A(freq, tau, epsilon, rbf_type, part)
    np.testing.assert_allclose(actual, expected, rtol=5e-9, atol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("rbf_type", NON_PWL_RBFS)
@settings(max_examples=3, deadline=None, derandomize=True, database=None)
@given(grids=_aligned_log_grids(4, 8), epsilon=EPSILON)
def test_aligned_toeplitz_A_matches_general_quadrature_all_rbfs(rbf_type, grids, epsilon):
    freq, tau = grids
    assert rbf_kernels._can_use_toeplitz(freq, tau)

    for part in PARTS:
        actual = _assemble_A(freq, tau, epsilon, rbf_type, part)
        expected = _general_A(freq, tau, epsilon, rbf_type, part)
        np.testing.assert_allclose(actual, expected, rtol=5e-9, atol=1e-10)


@settings(max_examples=30, deadline=None, derandomize=True, database=None)
@given(
    grids=_near_uniform_log_grid(),
    offset=st.floats(min_value=-0.75, max_value=0.75, allow_nan=False, allow_infinity=False, width=64),
    epsilon=EPSILON,
    rbf_type=st.sampled_from(NON_PWL_RBFS),
    part=st.sampled_from(PARTS),
)
def test_a_grid_with_one_perturbed_spacing_takes_the_general_path_and_stays_near_the_toeplitz_result(
    grids, offset, epsilon, rbf_type, part
):
    exact, perturbed, relative_perturbation = grids
    freq = np.exp(-(exact + offset))
    tau = np.exp(perturbed)

    assert not rbf_kernels._log_spacing_is_uniform(np.diff(np.log(tau)))
    assert not rbf_kernels._can_use_toeplitz(freq, tau)
    assert rbf_kernels._can_use_toeplitz(freq, np.exp(exact))

    general = _assemble_A(freq, tau, epsilon, rbf_type, part)
    toeplitz = _assemble_A(freq, np.exp(exact), epsilon, rbf_type, part)
    # The perturbed times are shifted by `shift` in ln(tau). An entry is the integral of a basis function, at
    # most 1, against a Debye kernel, 1 / (1 + e^(2y)) or 1 / (2 cosh y), of total variation 1: it moves by at
    # most `shift`, and by as much again where a finite integration window moves with tau. 5e-9 relative is the
    # agreement of the two quadratures (test_aligned_toeplitz_A_matches_general_quadrature_fast).
    shift = relative_perturbation * (exact[1] - exact[0])
    np.testing.assert_allclose(general, toeplitz, rtol=5e-9, atol=2.0 * shift + 1e-10)


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    log_freq=_clearly_nonuniform_log_grid(),
    log_tau=_clearly_nonuniform_log_grid(),
    epsilon=EPSILON,
    rbf_type=st.sampled_from(NON_PWL_RBFS),
    part=st.sampled_from(PARTS),
)
def test_A_reversal_covariance(log_freq, log_tau, epsilon, rbf_type, part):
    freq = np.exp(log_freq)
    tau = np.exp(log_tau)
    forward = _assemble_A(freq, tau, epsilon, rbf_type, part)
    reversed_result = _assemble_A(freq[::-1], tau[::-1], epsilon, rbf_type, part)
    np.testing.assert_allclose(reversed_result, forward[::-1, ::-1], rtol=5e-12, atol=5e-13)


@settings(max_examples=30, deadline=None, derandomize=True, database=None)
@given(
    log_tau=_clearly_nonuniform_log_grid(),
    epsilon=EPSILON,
    rbf_and_order=st.sampled_from(VALID_ANALYTIC_M_PAIRS),
)
def test_M_reversal_is_permutation_similarity(log_tau, epsilon, rbf_and_order):
    rbf_type, derivative_order = rbf_and_order
    tau = np.exp(log_tau)
    forward = _assemble_M(tau, epsilon, rbf_type, derivative_order)
    reversed_result = _assemble_M(tau[::-1], epsilon, rbf_type, derivative_order)
    np.testing.assert_allclose(reversed_result, forward[::-1, ::-1], rtol=5e-12, atol=5e-13)


@pytest.mark.parametrize(("rbf_type", "derivative_order"), VALID_ANALYTIC_M_PAIRS)
@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(log_tau=st.one_of(_uniform_log_grid(), _clearly_nonuniform_log_grid()), epsilon=EPSILON)
def test_analytic_M_is_symmetric_positive_semidefinite(rbf_type, derivative_order, log_tau, epsilon):
    matrix = _assemble_M(np.exp(log_tau), epsilon, rbf_type, derivative_order)
    _assert_symmetric_positive_semidefinite(matrix)


@st.composite
def _well_conditioned_qp(draw):
    size = draw(st.integers(min_value=2, max_value=8))
    entries = draw(
        st.lists(
            st.floats(min_value=-0.3, max_value=0.3, allow_nan=False, allow_infinity=False, width=64),
            min_size=size * size,
            max_size=size * size,
        )
    )
    diagonal = draw(
        st.lists(
            st.floats(min_value=1.0, max_value=2.0, allow_nan=False, allow_infinity=False, width=64),
            min_size=size,
            max_size=size,
        )
    )
    c = np.asarray(
        draw(
            st.lists(
                st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False, width=64),
                min_size=size,
                max_size=size,
            )
        ),
        dtype=float,
    )
    basis = np.asarray(entries, dtype=float).reshape(size, size) / np.sqrt(size)
    H = basis.T @ basis + np.diag(diagonal)
    return H, c


# A coefficient far below the data that no coefficient fits: the Householder solve on the passive set returns it
# with the absolute accuracy of the large rows (see _small_beside_large in test_ridge.py). Hypothesis reaches
# such a problem in some runs only, since its examples depend on the modules already imported.
_SMALL_BESIDE_UNFITTED = (np.diag([1.0, 1.5]), np.array([1.5, -2e-11]))
_COUPLING = np.zeros((7, 7))
_COUPLING[0, 3] = _COUPLING[3, 0] = 0.1
_SMALL_BESIDE_COUPLED = (np.eye(7) + _COUPLING, np.array([-0.13, 0.16, 0.15, -0.24, 0.10, 1.5e-3, -2.5e-7]))


@settings(max_examples=50, deadline=None, derandomize=True, database=None)
@given(problem=_well_conditioned_qp())
@example(problem=_SMALL_BESIDE_UNFITTED)
@example(problem=_SMALL_BESIDE_COUPLED)
def test_nnls_solution_is_a_kkt_point_to_roundoff(problem):
    H, c = problem
    # ||C x - d||^2 = x'Hx + 2c'x + const with C'C = H and C'd = -c.
    C = np.linalg.cholesky(H).T
    x = ridge_nnls.solve_nnls(C, -np.linalg.solve(C.T, c))
    gradient = H @ x + c
    tolerance = 1e-12 * max(1.0, float(np.max(np.abs(c))), float(np.max(np.abs(H) @ x)))
    assert np.all(x >= 0.0)
    assert np.all(np.abs(gradient[x > 0.0]) <= tolerance)
    assert np.all(gradient[x == 0.0] >= -tolerance)


@pytest.mark.slow
@pytest.mark.parametrize("grid", [{}, LEGACY_GRID], ids=["default", "legacy"])
@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(log_freq=_clearly_nonuniform_log_grid(6, 10))
def test_simple_run_is_covariant_to_input_order_with_custom_lambda(grid, log_freq):
    freq = np.exp(log_freq)
    impedance = 4.0 + 12.0 / (1.0 + 1j * 2.0 * np.pi * freq * 0.08)
    outputs, warned = [], []

    for index in (np.arange(freq.size), np.arange(freq.size)[::-1]):
        entry = api.EIS_object(freq[index], impedance.real[index], impedance.imag[index], imaginary="Zpp")
        # A Gaussian of shape factor 1.5 is ill conditioned on the closely spaced grids, and the run says so.
        # The grid diagnostics may also warn on these six to ten collocation times; only the conditioning counts.
        # The 0.8 decade of slow nodes of the default grid, at the step of these grids, leaves the broad basis
        # directions that the data and the penalty do not constrain: the run warns, and its DRT is still determined.
        with expected_warnings(allowed=("The ridge system is ill conditioned",)) as shown, warnings.catch_warnings():
            warnings.simplefilter("ignore", CollocationGridWarning)
            result = api.run_simple(
                entry,
                rbf_type="Gaussian",
                data_used="Combined Re-Im Data",
                induct_used=0,
                der_used="1st order",
                cv_type="custom",
                reg_param=1e-3,
                shape_control="Shape Factor",
                coeff=1.5,
                **grid,
            )
        warned.append(len(shown))
        tau_order = np.argsort(result.out_tau)
        fit_order = np.argsort(entry.freq)
        outputs.append(
            (
                result.out_tau[tau_order],
                result.gamma[tau_order],
                result.z_real_fit[fit_order] + 1j * result.z_imag_fit[fit_order],
            )
        )

    assert warned[0] == warned[1] <= 1  # the same warning, if any, in either order
    np.testing.assert_allclose(outputs[1][0], outputs[0][0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(outputs[1][1], outputs[0][1], rtol=2e-8, atol=2e-9)
    np.testing.assert_allclose(outputs[1][2], outputs[0][2], rtol=2e-9, atol=2e-10)
