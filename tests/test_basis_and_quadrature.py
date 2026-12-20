"""RBF bases, regularization matrices and forward quadrature against independent references.

References are computed inside the tests (scipy.integrate.quad, closed forms,
CubicSpline bending energy, a scipy NNLS ridge solve).
"""

import warnings
from functools import cache

import numpy as np
import pytest
from conftest import assert_roundoff_equal, roundoff_budget
from scipy import integrate
from scipy.optimize import nnls
from scipy.special import digamma, expit

from pyDRTtools import api, options, rbf_kernels, spectrum
from pyDRTtools.exceptions import OptionError, SolverError
from pyDRTtools.options import LEGACY_GRID, BayesianOptions, BHTOptions, RidgeOptions

ALL_RBFS = tuple(rbf_kernels.RBF_FUNCTIONS)
UNDEFINED_M2 = tuple(sorted(rbf_kernels.SECOND_DERIVATIVE_UNDEFINED_RBFS))
SMOOTH_RBFS = tuple(rbf for rbf in ALL_RBFS if rbf not in UNDEFINED_M2)
EPSILON = 1.0


def _scaled_derivative(rbf_type, u, order):
    """Derivative of order 0, 1 or 2 of phi(u), written out by hand."""
    r = np.abs(u)
    e = np.exp(-r)
    zeroth = {
        "Gaussian": lambda: np.exp(-(u**2)),
        "C0 Matern": lambda: e,
        "C2 Matern": lambda: (1 + r) * e,
        "C4 Matern": lambda: (3 + 3 * r + r**2) * e / 3,
        "C6 Matern": lambda: (15 + 15 * r + 6 * r**2 + r**3) * e / 15,
        "Inverse Quadratic": lambda: 1 / (1 + u**2),
    }
    first = {
        "Gaussian": lambda: -2 * u * np.exp(-(u**2)),
        "C0 Matern": lambda: -np.sign(u) * e,
        "C2 Matern": lambda: -u * e,
        "C4 Matern": lambda: -u * (1 + r) * e / 3,
        "C6 Matern": lambda: -u * (3 + 3 * r + r**2) * e / 15,
        "Inverse Quadratic": lambda: -2 * u / (1 + u**2) ** 2,
    }
    second = {
        "Gaussian": lambda: (4 * u**2 - 2) * np.exp(-(u**2)),
        "C2 Matern": lambda: (r - 1) * e,
        "C4 Matern": lambda: (r**2 - r - 1) * e / 3,
        "C6 Matern": lambda: (r**3 - 3 * r - 3) * e / 15,
        "Inverse Quadratic": lambda: (6 * u**2 - 2) / (1 + u**2) ** 3,
    }
    return (zeroth, first, second)[order][rbf_type]()


@cache
def _unit_inner_product(rbf_type, distance, order):
    """integral phi^(k)(u) phi^(k)(u - distance) du over the real line, split at both centers."""

    def integrand(u):
        return _scaled_derivative(rbf_type, u, order) * _scaled_derivative(rbf_type, u - distance, order)

    bounds = [-np.inf, *sorted({0.0, distance}), np.inf]
    return sum(
        integrate.quad(integrand, lo, hi, epsabs=1e-13, epsrel=1e-12, limit=500)[0]
        for lo, hi in zip(bounds[:-1], bounds[1:])
    )


def _reference_M(log_tau, epsilon, rbf_type, order):
    scale = epsilon ** (2 * order - 1)
    d = np.abs(epsilon * (log_tau[:, None] - log_tau[None, :]))
    return scale * np.vectorize(lambda x: _unit_inner_product(rbf_type, float(x), order))(d)


def _M_assembler(order):
    return (rbf_kernels.assemble_M_0, rbf_kernels.assemble_M_1, rbf_kernels.assemble_M_2)[order]


# ---------------------------------------------------------------------------
# Regularization matrices of the RBF bases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("rbf_type", ALL_RBFS)
@pytest.mark.parametrize(
    "log_tau",
    [np.linspace(-2.0, 2.0, 4), np.array([-1.4, -0.1, 1.8])],
    ids=["uniform", "nonuniform"],
)
def test_M_matches_derivative_quadrature(log_tau, rbf_type, order):
    epsilon = 0.73
    if order == 2 and rbf_type in UNDEFINED_M2:
        with pytest.raises(ValueError, match="undefined"):
            _M_assembler(order)(np.exp(log_tau), epsilon, rbf_type)
        return
    matrix = _M_assembler(order)(np.exp(log_tau), epsilon, rbf_type)
    expected = _reference_M(log_tau, epsilon, rbf_type, order)
    np.testing.assert_allclose(matrix, expected, rtol=3e-9, atol=1e-11)
    assert_roundoff_equal(matrix, matrix.T, dimension=matrix.shape[0])


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("bad_rbf_type", ["Gausian", "", None])
def test_M_assemblers_reject_unknown_rbf_types(order, bad_rbf_type):
    with pytest.raises(ValueError):
        _M_assembler(order)(np.logspace(-2, 2, 5), EPSILON, bad_rbf_type)


@pytest.mark.parametrize(
    "order, rbf_type", [(o, rbf) for o in (0, 1) for rbf in ALL_RBFS] + [(2, rbf) for rbf in SMOOTH_RBFS]
)
def test_M_is_symmetric_psd_on_a_wide_grid(order, rbf_type):
    matrix = _M_assembler(order)(np.logspace(-3, 1, 13), EPSILON, rbf_type)
    scale = max(1.0, float(np.linalg.norm(matrix, 2)))
    assert np.all(np.isfinite(matrix))
    np.testing.assert_allclose(matrix, matrix.T, rtol=1e-8, atol=1e-10)
    assert np.linalg.eigvalsh(matrix).min() >= -1e-10 * scale


@pytest.mark.parametrize("order", [0, 1, 2])
def test_M_on_perturbed_gaussian_grid_matches_pairwise_inner_products(order):
    log_tau = np.linspace(-3.0, 3.0, 15)
    log_tau[7] += 5e-4 * (log_tau[1] - log_tau[0])
    tau = np.exp(log_tau)
    pair = _M_assembler(order)
    expected = np.array([[pair(tau[[n, m]], EPSILON, "Gaussian")[0, 1] for m in range(15)] for n in range(15)])
    assert_roundoff_equal(_M_assembler(order)(tau, EPSILON, "Gaussian"), expected, dimension=15)


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("epsilon", [0.0, -1.0, np.nan, np.inf])
def test_M_assemblers_reject_invalid_epsilon(order, epsilon):
    for rbf_type in ("Gaussian", "Inverse Quadratic", "C0 Matern"):
        with pytest.raises(ValueError):
            _M_assembler(order)(np.logspace(-2, 2, 5), epsilon, rbf_type)


# ---------------------------------------------------------------------------
# Coefficient identity, PWL penalties and dispatch
# ---------------------------------------------------------------------------


def _reference_pwl_m1(tau_vec):
    """Element stiffness (1/h) [[1, -1], [-1, 1]] summed over the elements, in the order of tau_vec."""
    log_tau = np.log(tau_vec)
    M = np.zeros((tau_vec.size, tau_vec.size))
    for n in range(tau_vec.size - 1):
        h = abs(log_tau[n + 1] - log_tau[n])
        M[np.ix_([n, n + 1], [n, n + 1])] += np.array([[1.0, -1.0], [-1.0, 1.0]]) / h
    return M


def _reference_pwl_m2(tau_vec):
    """Three-point curvature at each interior node, weighted by its Voronoi cell, in the order of tau_vec."""
    spacing = np.abs(np.diff(np.log(tau_vec)))
    n_taus = tau_vec.size
    M = np.zeros((n_taus, n_taus))
    for p in range(n_taus - 2):
        left, right = spacing[p], spacing[p + 1]
        row = np.zeros(n_taus)
        row[p] = 2.0 / (left * (left + right))
        row[p + 1] = -2.0 / (left * right)
        row[p + 2] = 2.0 / (right * (left + right))
        M += 0.5 * (left + right) * np.outer(row, row)
    return M


PWL_GRIDS = [np.exp(np.array([-3.0, -1.25, 0.0, 0.9, 2.2])), np.exp(np.array([2.2, 0.9, 0.0, -1.25, -3.0]))]


@pytest.mark.parametrize("tau_vec", [np.array([2.5]), np.logspace(-4, 4, 9)])
def test_coefficient_identity_is_the_exact_identity(tau_vec):
    np.testing.assert_array_equal(rbf_kernels.assemble_M_0(tau_vec), np.eye(tau_vec.size))


@pytest.mark.parametrize("tau_vec", [1.0, [], [[1.0]], [1.0 + 1.0j], [np.nan], [np.inf], [0.0], [-1.0], ["bad"]])
def test_coefficient_identity_rejects_invalid_timescales(tau_vec):
    with pytest.raises(ValueError):
        rbf_kernels.assemble_M_0(tau_vec)


@pytest.mark.parametrize("tau_vec", PWL_GRIDS, ids=["ascending", "descending"])
def test_pwl_matrices_match_reference_loops(tau_vec):
    assert_roundoff_equal(rbf_kernels.assemble_M_1(tau_vec, EPSILON, "PWL"), _reference_pwl_m1(tau_vec), dimension=5)
    assert_roundoff_equal(rbf_kernels.assemble_M_2(tau_vec, EPSILON, "PWL"), _reference_pwl_m2(tau_vec), dimension=5)


def test_pwl_second_order_penalty_annihilates_log_linear_gamma():
    tau_vec = np.exp(np.array([0.0, 1.0, 3.0]))
    gamma = np.log(tau_vec)
    M = rbf_kernels.assemble_M_2(tau_vec, EPSILON, "PWL")
    budget = roundoff_budget(np.abs(gamma) @ np.abs(M) @ np.abs(gamma), dimension=gamma.size**2)
    assert gamma @ M @ gamma == pytest.approx(0.0, abs=budget)
    assert np.min(np.linalg.eigvalsh(M)) >= -budget


@pytest.mark.parametrize(
    "call",
    [
        lambda: rbf_kernels.assemble_M_1(np.array([1.0]), EPSILON, "PWL"),
        lambda: rbf_kernels.assemble_M_2(np.array([1.0, 10.0]), EPSILON, "PWL"),
        lambda: rbf_kernels.assemble_M_2(np.exp(np.array([0.0, 2.0, 1.0])), EPSILON, "PWL"),
        lambda: rbf_kernels.assemble_M_2(np.exp(np.array([0.0, 0.0, 1.0])), EPSILON, "PWL"),
        lambda: rbf_kernels.assemble_M_1(np.exp(np.array([0.0, 2.0, 1.0])), EPSILON, "PWL"),
        lambda: rbf_kernels.assemble_A(np.array([1.0, 10.0]), np.array([1.0]), EPSILON, "PWL", part="re"),
    ],
)
def test_pwl_rejects_too_few_unordered_or_mismatched_definitions(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize(
    "der_used, expected",
    [
        ("coefficient identity", lambda tau: np.eye(tau.size)),
        ("0th order", lambda tau: rbf_kernels.assemble_M_0(tau, 0.8, "PWL")),
        ("1st order", lambda tau: rbf_kernels.assemble_M_1(tau, 0.8, "PWL")),
        ("2nd order", lambda tau: rbf_kernels.assemble_M_2(tau, 0.8, "PWL")),
    ],
)
def test_regularization_dispatch_and_nuisance_padding(der_used, expected):
    tau = np.logspace(-2.0, 2.0, 5)
    M = rbf_kernels.assemble_regularization_M(tau, 0.8, "PWL", der_used)
    np.testing.assert_array_equal(M, expected(tau))

    padded = rbf_kernels.pad_regularization_M(M, 2)
    x = np.concatenate(([1e6, -2e-7], np.linspace(0.25, -0.75, 5)))
    np.testing.assert_array_equal(padded[:2], 0.0)
    # The DRT part of x is linear, so its 2nd-order penalty is round-off (about 1e-18): compare on the scale of M.
    budget = 1e-12 * np.abs(M).max() * (x[2:] @ x[2:])
    np.testing.assert_allclose(x @ padded @ x, x[2:] @ M @ x[2:], rtol=1e-7, atol=budget)


@pytest.mark.parametrize("rbf_type", UNDEFINED_M2)
def test_second_order_penalty_rejection_reaches_every_options_class(rbf_type):
    assert rbf_kernels.penalty_problem(rbf_type, "2nd order")
    for options_type in (RidgeOptions, BayesianOptions, BHTOptions):
        with pytest.raises(OptionError):
            options_type(rbf_type=rbf_type, der_used="2nd order")
    assert RidgeOptions(rbf_type=rbf_type, der_used="coefficient identity").der_used == "coefficient identity"
    for rbf in SMOOTH_RBFS:
        assert not rbf_kernels.penalty_problem(rbf, "2nd order")
    assert not rbf_kernels.penalty_problem("PWL", "2nd order")


# ---------------------------------------------------------------------------
# 0th order: the L2 Gram matrix int gamma(u)**2 du over u = ln(tau)
# ---------------------------------------------------------------------------

ZEROTH_ORDER_GRIDS = {
    "uniform-ascending": np.linspace(-2.0, 2.0, 5),
    "uniform-descending": np.linspace(2.0, -2.0, 5),
    "nonuniform-ascending": np.array([-3.0, -1.25, 0.0, 0.9, 2.2]),
    "nonuniform-descending": np.array([2.2, 0.9, 0.0, -1.25, -3.0]),
}
ZEROTH_ORDER_TOLERANCE = 1e-11


def _hat(log_tau, index):
    """Hat function of log_tau[index] by np.interp, 0 outside the grid."""
    order = np.argsort(log_tau)
    nodes, values = log_tau[order], np.eye(log_tau.size)[index][order]
    return lambda u: np.interp(u, nodes, values, left=0.0, right=0.0)


def _pwl_reference_M0(log_tau):
    """int hat_n(u) hat_m(u) du by QUADPACK on each element (the integrand is a quadratic there)."""
    nodes = np.sort(log_tau)
    hats = [_hat(log_tau, n) for n in range(log_tau.size)]
    return np.array(
        [
            [
                sum(
                    integrate.quad(lambda u: hn(u) * hm(u), lo, hi, epsabs=1e-13, epsrel=1e-12)[0]
                    for lo, hi in zip(nodes[:-1], nodes[1:])
                )
                for hm in hats
            ]
            for hn in hats
        ]
    )


def _gamma_l2_squared(x_vec, log_tau, epsilon, rbf_type):
    """int gamma(u)**2 du over the real line, gamma the package's own basis expansion, split at the centres."""
    if rbf_type == "PWL":

        def gamma(u):
            return rbf_kernels.x_to_gamma(x_vec, np.array([np.exp(u)]), np.exp(log_tau), epsilon, rbf_type)[1][0]

        bounds = list(np.sort(log_tau))
    else:

        def gamma(u):
            return float(rbf_kernels.rbf_eval(rbf_type, u - log_tau, epsilon) @ x_vec)

        bounds = [-np.inf, *np.sort(log_tau), np.inf]
    return sum(
        integrate.quad(lambda u: gamma(u) ** 2, lo, hi, epsabs=1e-14, epsrel=1e-13, limit=500)[0]
        for lo, hi in zip(bounds[:-1], bounds[1:])
    )


@pytest.mark.parametrize("rbf_type", ALL_RBFS)
@pytest.mark.parametrize("epsilon", [0.4, 1.7])
@pytest.mark.parametrize("log_tau", ZEROTH_ORDER_GRIDS.values(), ids=ZEROTH_ORDER_GRIDS.keys())
def test_zeroth_order_rbf_matrix_matches_l2_quadrature(log_tau, epsilon, rbf_type):
    matrix = rbf_kernels.assemble_regularization_M(np.exp(log_tau), epsilon, rbf_type, "0th order")
    np.testing.assert_array_equal(matrix, rbf_kernels.assemble_M_0(np.exp(log_tau), epsilon, rbf_type))
    expected = _reference_M(log_tau, epsilon, rbf_type, 0)
    np.testing.assert_allclose(matrix, expected, rtol=ZEROTH_ORDER_TOLERANCE, atol=ZEROTH_ORDER_TOLERANCE)
    np.testing.assert_array_equal(matrix, matrix.T)
    np.linalg.cholesky(matrix)  # positive definite


@pytest.mark.parametrize("log_tau", ZEROTH_ORDER_GRIDS.values(), ids=ZEROTH_ORDER_GRIDS.keys())
def test_zeroth_order_pwl_matrix_is_the_exact_hat_mass_matrix(log_tau):
    tau_vec = np.exp(log_tau)
    matrix = rbf_kernels.assemble_regularization_M(tau_vec, 0.0, "PWL", "0th order")
    np.testing.assert_allclose(matrix, _pwl_reference_M0(log_tau), rtol=0.0, atol=ZEROTH_ORDER_TOLERANCE)
    # Element mass (h/6) [[2, 1], [1, 2]] summed over the elements, in the order of tau_vec.
    loop = np.zeros((tau_vec.size, tau_vec.size))
    for n in range(tau_vec.size - 1):
        h = abs(log_tau[n + 1] - log_tau[n])
        loop[np.ix_([n, n + 1], [n, n + 1])] += h / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
    assert_roundoff_equal(matrix, loop, dimension=tau_vec.size)
    np.testing.assert_array_equal(matrix, matrix.T)
    np.linalg.cholesky(matrix)  # positive definite
    # A constant gamma = 1 has the squared L2 norm of the grid's length in ln(tau).
    ones = np.ones(tau_vec.size)
    assert ones @ matrix @ ones == pytest.approx(np.ptp(log_tau), rel=1e-14)


@pytest.mark.parametrize("rbf_type", [*ALL_RBFS, "PWL"])
@pytest.mark.parametrize("log_tau", ZEROTH_ORDER_GRIDS.values(), ids=ZEROTH_ORDER_GRIDS.keys())
def test_zeroth_order_quadratic_form_is_the_l2_norm_of_gamma(log_tau, rbf_type):
    epsilon = 0.9
    x_vec = np.array([0.7, -1.3, 2.1, 0.4, -0.6])
    M_0 = rbf_kernels.assemble_regularization_M(np.exp(log_tau), epsilon, rbf_type, "0th order")
    scale = np.abs(x_vec) @ np.abs(M_0) @ np.abs(x_vec)
    expected = _gamma_l2_squared(x_vec, log_tau, epsilon, rbf_type)
    assert x_vec @ M_0 @ x_vec == pytest.approx(expected, rel=ZEROTH_ORDER_TOLERANCE, abs=1e-12 * scale)


@pytest.mark.parametrize("rbf_type", ALL_RBFS)
def test_zeroth_order_differs_from_the_coefficient_identity_and_scales_with_the_basis_width(rbf_type):
    tau_vec = np.logspace(-2.0, 2.0, 9)
    M_0 = rbf_kernels.assemble_M_0(tau_vec, 1.0, rbf_type)
    assert not np.allclose(M_0, np.eye(tau_vec.size))
    # int phi(epsilon u)**2 du = int phi(s)**2 ds / epsilon: halving epsilon on a doubled grid spacing doubles M_0.
    doubled = rbf_kernels.assemble_M_0(tau_vec**2, 0.5, rbf_type)
    assert_roundoff_equal(doubled, 2.0 * M_0, dimension=tau_vec.size)


def test_zeroth_order_one_timescale_and_legacy_identity_call():
    one = np.array([3.0])
    for rbf_type in ALL_RBFS:
        expected = _unit_inner_product(rbf_type, 0.0, 0) / 0.6
        np.testing.assert_allclose(rbf_kernels.assemble_M_0(one, 0.6, rbf_type), [[expected]], rtol=1e-12)
    with pytest.raises(ValueError, match="at least 2"):
        rbf_kernels.assemble_M_0(one, 0.6, "PWL")
    with pytest.raises(ValueError, match="strictly monotonic"):
        rbf_kernels.assemble_M_0(np.exp(np.array([0.0, 2.0, 1.0])), 0.6, "PWL")
    tau_vec = np.logspace(-1.0, 1.0, 4)
    np.testing.assert_array_equal(rbf_kernels.assemble_M_0(tau_vec), np.eye(4))
    np.testing.assert_array_equal(
        rbf_kernels.assemble_regularization_M(tau_vec, 0.6, "Gaussian", "coefficient identity"), np.eye(4)
    )


@pytest.mark.parametrize("rbf_type", ["Gaussian", "C0 Matern", "PWL"])
def test_zeroth_order_options_are_the_l2_penalty_and_keep_the_identity_apart(rbf_type):
    assert options.DERIVATIVE_OPTIONS == ("0th order", "1st order", "2nd order")
    for spelling in ("0th order", "zeroth order", "0th-order", "0th-order L2"):
        for options_type in (RidgeOptions, BayesianOptions, BHTOptions):
            assert options_type(rbf_type=rbf_type, der_used=spelling).der_used == "0th order"
    assert RidgeOptions(rbf_type=rbf_type, der_used="coefficient identity").der_used == "coefficient identity"
    assert BHTOptions(rbf_type=rbf_type, der_used="coefficient identity", legacy_prior=True).der_used == (
        "coefficient identity"
    )
    with pytest.raises(OptionError, match="coefficient identity"):
        BayesianOptions(rbf_type=rbf_type, der_used="coefficient identity")
    with pytest.raises(OptionError, match="legacy_prior"):
        BHTOptions(rbf_type=rbf_type, der_used="coefficient identity")
    for bad in ("0th-Order", "L0", "0", None):
        with pytest.raises(OptionError, match="0th order"):
            RidgeOptions(rbf_type=rbf_type, der_used=bad)


# ---------------------------------------------------------------------------
# Forward A matrices
# ---------------------------------------------------------------------------


def _debye_kernel(y, part):
    return expit(-2.0 * y) if part == "re" else np.exp(-np.logaddexp(-y, y))


def _x_reference(log_alpha, epsilon, rbf_type, part):
    """QUADPACK over x = ln(tau/tau_m) on base-3 subintervals with basis-scaled infinite tails."""

    def integrand(x):
        return float(rbf_kernels.rbf_eval(rbf_type, x, epsilon) * _debye_kernel(log_alpha + x, part))

    edges = {0.0, -log_alpha}
    for radius in (1.0, 3.0, 9.0, 27.0, 81.0):
        edges.update({-log_alpha - radius, -log_alpha + radius, -radius / epsilon, radius / epsilon})
    points = sorted(edges)
    pieces = [(integrand, lo, hi) for lo, hi in zip(points[:-1], points[1:])]
    left, right = points[0], points[-1]
    pieces.append((lambda z: integrand(left - z / epsilon) / epsilon, 0.0, np.inf))
    pieces.append((lambda z: integrand(right + z / epsilon) / epsilon, 0.0, np.inf))

    def total(epsabs, epsrel):
        return sum(integrate.quad(f, a, b, epsabs=epsabs, epsrel=epsrel, limit=500)[0] for f, a, b in pieces)

    # A coarse pass sets the scale for a meaningful absolute tolerance on empty
    # panels; a QUADPACK warning in the accurate pass is a reference failure.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", integrate.IntegrationWarning)
        scale = abs(total(0.0, 1e-6))
    with warnings.catch_warnings():
        warnings.simplefilter("error", integrate.IntegrationWarning)
        return total(1e-13 * scale, 1e-12)


def _A_entry(log_alpha, epsilon, rbf_type, part):
    """Magnitude of the single A entry at alpha = 2 pi f tau."""
    frequency = np.array([np.exp(log_alpha) / (2.0 * np.pi)])
    return abs(rbf_kernels.assemble_A(frequency, np.array([1.0]), epsilon, rbf_type, part)[0, 0])


def _reference_A(freq_vec, tau_vec, epsilon, rbf_type, part):
    sign = 1.0 if part == "re" else -1.0
    log_alpha = np.log(2.0 * np.pi * np.outer(freq_vec, tau_vec))
    return sign * np.vectorize(lambda la: _x_reference(la, epsilon, rbf_type, part))(log_alpha)


@pytest.mark.parametrize("rbf_type", ALL_RBFS)
@pytest.mark.parametrize("part", ["re", "im"])
@pytest.mark.parametrize(
    "epsilon, log_alpha",
    [(1e-6, 0.0), (1e-5, -40.0), (0.02, -3.0), (1.0, 5.0), (30.0, 25.0), (200.0, 25.0), (1000.0, 0.0)],
)
def test_A_entry_matches_independent_quadpack(rbf_type, part, epsilon, log_alpha):
    expected = _x_reference(log_alpha, epsilon, rbf_type, part)
    assert expected > 0.0
    assert _A_entry(log_alpha, epsilon, rbf_type, part) == pytest.approx(expected, rel=5e-9, abs=0.0)


@pytest.mark.parametrize(
    "rbf_type, part, epsilon, expected",
    [
        *[("Gaussian", "re", e, np.sqrt(np.pi) / (2 * e)) for e in (0.01, 1.0, 100.0, 1000.0)],
        # integral of exp(-|u|)(1 + |u|) is 4; the symmetric real kernel keeps half of it.
        *[("C2 Matern", "re", e, 2.0 / e) for e in (0.2, 5.0)],
        *[("Inverse Quadratic", "re", e, np.pi / (2 * e)) for e in (1e-6, 1e-3, 1.0, 1000.0)],
        # integral exp(-eps|x|) / (2 cosh x) dx as a digamma series
        *[
            ("C0 Matern", "im", e, 0.5 * (digamma((e + 3.0) / 4.0) - digamma((e + 1.0) / 4.0)))
            for e in np.logspace(-6, 3, 4)
        ],
    ],
)
def test_alpha_one_entries_match_closed_forms(rbf_type, part, epsilon, expected):
    assert _A_entry(0.0, epsilon, rbf_type, part) == pytest.approx(expected, rel=1e-10, abs=0.0)


@pytest.mark.parametrize("rbf_type", ALL_RBFS)
@pytest.mark.parametrize("epsilon", [1e-6, 1e-5])
def test_broad_basis_imaginary_entry_recovers_the_debye_area(rbf_type, epsilon):
    assert abs(_A_entry(0.0, epsilon, rbf_type, "im") - np.pi / 2.0) < 4.0 * epsilon


@pytest.mark.parametrize("part", ["re", "im"])
@pytest.mark.parametrize("epsilon", [1e-5, 0.7, 300.0])
def test_toeplitz_path_matches_independent_references(part, epsilon):
    freq_vec = np.logspace(-1.0, 3.0, 5)
    tau_vec = 1.0 / freq_vec
    actual = rbf_kernels.assemble_A(freq_vec, tau_vec, epsilon, "Gaussian", part=part)
    expected = _reference_A(freq_vec, tau_vec, epsilon, "Gaussian", part)
    np.testing.assert_allclose(actual, expected, rtol=5e-9, atol=1e-11 * np.max(np.abs(expected)))


@pytest.mark.parametrize("part", ["re", "im"])
@pytest.mark.parametrize("epsilon", [1e-5, 0.7])
@pytest.mark.parametrize("rbf_type", ["C4 Matern", "Inverse Quadratic"])
def test_general_path_matches_independent_references(part, epsilon, rbf_type):
    freq_vec = np.array([120.0, 11.0, 1.7, 0.3])
    tau_vec = np.array([0.004, 0.09, 0.5, 2.0, 30.0])
    actual = rbf_kernels.assemble_A(freq_vec, tau_vec, epsilon, rbf_type, part=part)
    expected = _reference_A(freq_vec, tau_vec, epsilon, rbf_type, part)
    np.testing.assert_allclose(actual, expected, rtol=5e-9, atol=1e-11 * np.max(np.abs(expected)))


@pytest.mark.parametrize("part", ["re", "im"])
@pytest.mark.parametrize("epsilon", [0.01, 1000.0])
@pytest.mark.parametrize("descending", [False, True])
def test_toeplitz_and_general_paths_agree(monkeypatch, part, epsilon, descending):
    frequency = np.logspace(2.0, -2.0, 7)
    tau = 1.0 / frequency
    if descending:
        frequency, tau = frequency[::-1], tau[::-1]
    toeplitz_matrix = rbf_kernels.assemble_A(frequency, tau, epsilon, "Gaussian", part=part)
    monkeypatch.setattr(rbf_kernels, "_can_use_toeplitz", lambda *args, **kwargs: False)
    general_matrix = rbf_kernels.assemble_A(frequency, tau, epsilon, "Gaussian", part=part)
    np.testing.assert_allclose(toeplitz_matrix, general_matrix, rtol=1e-12, atol=1e-14)


def _perturbed(log_grid, index, fraction=5e-4):
    log_grid = log_grid.copy()
    log_grid[index] += fraction * (log_grid[1] - log_grid[0])
    return log_grid


@pytest.mark.parametrize(
    "freq_vec, tau_vec, eligible",
    [
        (np.logspace(-4.0, 4.0, 81), np.logspace(4.0, -4.0, 81), True),
        (np.logspace(4.0, -4.0, 81), np.logspace(-4.0, 4.0, 81), True),
        # Rectangular, at the step of the frequencies: the default grid, 0.8 decade past 1/(2 pi f).
        (np.logspace(4.0, -4.0, 81), np.logspace(-4.8, 4.0, 89) / (2.0 * np.pi), True),
        (np.logspace(4.0, -4.0, 81), np.logspace(-4.8, 4.0, 90) / (2.0 * np.pi), False),
        (np.logspace(4.0, -4.0, 81), np.logspace(4.0, -4.8, 89), False),
        (np.array([1.0, 10.0, 100.0]), np.array([1.0, 10.0, 100.0]), False),
        (np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 0.5]), False),
        (np.logspace(3.0, -3.0, 13), np.logspace(-3.0, 3.0006, 13), False),
        (np.exp(-np.arange(4) * 4e-13), np.exp(-np.arange(4) * 4e-13), False),
        (
            np.exp(-_perturbed(np.linspace(-6.0, 6.0, 21), 10)),
            np.exp(_perturbed(np.linspace(-6.0, 6.0, 21), 10)),
            False,
        ),
    ],
)
def test_toeplitz_alignment_check(freq_vec, tau_vec, eligible):
    assert rbf_kernels._can_use_toeplitz(freq_vec, tau_vec) is eligible


def test_general_path_chunking_is_seamless(monkeypatch):
    freq_vec = np.logspace(2.0, -2.0, 9) * np.array([1.0, 1.05, 0.97, 1.02, 1.0, 0.99, 1.03, 1.0, 1.01])
    tau_vec = np.logspace(-2.5, 2.5, 11)
    monkeypatch.setattr(rbf_kernels, "_A_QUAD_MAX_PANEL_VALUES", 7 * 18)
    chunked = rbf_kernels.assemble_A(freq_vec, tau_vec, 0.02, "Gaussian", part="im")
    monkeypatch.setattr(rbf_kernels, "_A_QUAD_MAX_PANEL_VALUES", 2**17)
    np.testing.assert_array_equal(chunked, rbf_kernels.assemble_A(freq_vec, tau_vec, 0.02, "Gaussian", part="im"))


@pytest.mark.parametrize("rbf_type", [*ALL_RBFS, "PWL"])
def test_A_matrices_are_finite_with_nonpositive_imaginary_part(rbf_type):
    freq_vec = np.logspace(-1, 3, 17)
    A_re = rbf_kernels.assemble_A_re(freq_vec, 1.0 / freq_vec, EPSILON, rbf_type)
    A_im = rbf_kernels.assemble_A_im(freq_vec, 1.0 / freq_vec, EPSILON, rbf_type)
    assert A_re.shape == A_im.shape == (17, 17)
    assert np.all(np.isfinite(A_re)) and np.all(np.isfinite(A_im))
    assert np.all(A_im <= 1e-12)


def test_pwl_A_on_two_descending_timescales_matches_closed_form():
    # The two hats of one element sum to 1 on it, so each row sums to the Debye kernel integrated over the
    # element: int 1/(1 + e^(2y)) dy = y - log(1 + e^(2y))/2 and int e^y/(1 + e^(2y)) dy = arctan(e^y).
    freq_vec, tau_vec = np.array([0.5, 2.0]), np.array([10.0, 0.25])
    y = np.log(2 * np.pi * freq_vec)[:, None] + np.log(tau_vec)[None, :]
    re_antiderivative = y - 0.5 * np.logaddexp(0.0, 2.0 * y)
    im_antiderivative = np.arctan(np.exp(y))
    A_re = rbf_kernels.assemble_A(freq_vec, tau_vec, EPSILON, "PWL", part="re")
    A_im = rbf_kernels.assemble_A(freq_vec, tau_vec, EPSILON, "PWL", part="im")
    np.testing.assert_allclose(A_re.sum(axis=1), re_antiderivative[:, 0] - re_antiderivative[:, 1], rtol=1e-13)
    np.testing.assert_allclose(A_im.sum(axis=1), im_antiderivative[:, 1] - im_antiderivative[:, 0], rtol=1e-13)


def test_run_simple_broad_gaussian_fit_matches_independent_nnls_ridge():
    frequencies, epsilon = np.logspace(-2, 2, 5), 1e-5
    result = api.run_simple(
        api.EIS_object(frequencies, np.ones(5), -np.ones(5)),
        data_used="Im Data",
        induct_used=0,
        der_used="coefficient identity",
        cv_type="custom",
        shape_control="Shape Factor",
        coeff=epsilon,
        reg_param=1.0,
        **LEGACY_GRID,
    )
    tau_vec = 1.0 / frequencies
    np.testing.assert_array_equal(result.tau, tau_vec)
    # The forward matrix of the run against QUADPACK, to the agreement of the two quadratures (5e-9, as above).
    reference_A = _reference_A(frequencies, tau_vec, epsilon, "Gaussian", "im")
    np.testing.assert_allclose(result.A_im, reference_A, rtol=5e-9, atol=1e-11 * np.max(np.abs(reference_A)))
    # min ||A x - b||^2 + ||x||^2 with x >= 0 is NNLS on the stacked system. With the run's own A, the run and
    # SciPy solve one problem of 10 rows, whose condition number is that of the stacked matrix.
    stacked = np.vstack((result.A_im, np.eye(5)))
    x_ref, _ = nnls(stacked, np.concatenate((-np.ones(5), np.zeros(5))))
    basis = rbf_kernels.rbf_eval("Gaussian", np.log(result.out_tau)[:, None] - np.log(tau_vec)[None, :], epsilon)
    budget = dict(dimension=10, condition_number=np.linalg.cond(stacked))
    assert_roundoff_equal(result.z_imag_fit, result.A_im @ x_ref, **budget)
    assert_roundoff_equal(result.gamma, basis @ x_ref, **budget)


def test_forward_quadrature_failures_and_extremes_are_reported():
    one = np.array([1.0])
    with pytest.raises(ValueError):
        rbf_kernels.assemble_A_im(one, one, 5e-324, "Gaussian")
    with pytest.raises(ValueError):
        rbf_kernels.assemble_A_re(np.array([0.0]), one, 1.0, "Gaussian")
    with pytest.raises(ValueError):
        rbf_kernels.assemble_A_im(np.array([-1.0]), one, 1.0, "Gaussian")
    # log(2 pi f tau) ~ 692 underflows the Debye kernel; no overflow warning may leak.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert 0.0 <= -rbf_kernels.assemble_A_im(np.array([1e150]), np.array([1e150]), 1.0, "Gaussian")[0, 0] < 1e-290


def test_non_finite_forward_quadrature_raises_solver_error(monkeypatch):
    monkeypatch.setitem(rbf_kernels.RBF_FUNCTIONS, "Gaussian", lambda u: np.full_like(u, np.nan))
    with pytest.raises(SolverError, match="forward_quadrature_not_finite"):
        rbf_kernels.assemble_A_im(np.array([1.0]), np.array([1.0]), 1e-5, "Gaussian")


# ---------------------------------------------------------------------------
# Basis interpolation and shape control
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rbf_type", ALL_RBFS)
def test_x_to_gamma_superposes_basis_functions_off_the_collocation_grid(rbf_type):
    epsilon, tau_vec = 0.8, np.exp(np.array([-1.0, 0.5, 2.0]))
    x_vec = np.array([[0.7, 1.0], [-0.2, 0.0], [1.1, 3.0]])
    tau_map = np.exp(np.linspace(-3.0, 4.0, 9))

    def phi(u):  # phi(0) = 1 plus the integral of the hand-written derivative
        return 1.0 + integrate.quad(lambda s: _scaled_derivative(rbf_type, s, 1), 0.0, u, epsabs=1e-14, epsrel=1e-12)[0]

    basis = np.vectorize(phi)(epsilon * (np.log(tau_map)[:, None] - np.log(tau_vec)[None, :]))
    out_tau, gamma = rbf_kernels.x_to_gamma(x_vec, tau_map, tau_vec, epsilon, rbf_type)
    np.testing.assert_array_equal(out_tau, tau_map)
    np.testing.assert_allclose(gamma, basis @ x_vec, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("order", [1, -1], ids=["ascending", "descending"])
def test_pwl_x_to_gamma_interpolates_hats_in_log_tau(order):
    log_tau = np.array([-3.0, -1.0, -0.5, 1.0, 2.5])
    tau_vec = np.exp(log_tau)[::order]
    x_vec = np.column_stack((np.array([1.0, -2.0, 0.5, 3.0, 1.5]), np.arange(5.0)))[::order]
    tau_map = np.exp(np.linspace(-4.0, 3.0, 29))
    out_tau, gamma = rbf_kernels.x_to_gamma(x_vec, tau_map, tau_vec, EPSILON, "PWL")
    np.testing.assert_array_equal(out_tau, tau_map)
    inside = (tau_map >= tau_vec.min()) & (tau_map <= tau_vec.max())
    for column in range(2):
        expected = np.interp(np.log(tau_map), log_tau, x_vec[::order, column])
        np.testing.assert_allclose(gamma[inside, column], expected[inside], rtol=1e-14, atol=1e-14)
        np.testing.assert_array_equal(gamma[~inside, column], 0.0)
        # A 1-D coefficient vector gives the same column.
        np.testing.assert_allclose(
            rbf_kernels.x_to_gamma(x_vec[:, column], tau_map, tau_vec, EPSILON, "PWL")[1], gamma[:, column], atol=1e-14
        )
    # On the collocation grid itself the hats reproduce the coefficients.
    np.testing.assert_allclose(rbf_kernels.x_to_gamma(x_vec, tau_vec, tau_vec, EPSILON, "PWL")[1], x_vec, atol=1e-15)


@pytest.mark.parametrize(
    "call",
    [
        lambda m: rbf_kernels.x_to_gamma(np.ones(6), np.logspace(-3, 2, 6), m, EPSILON, "Gaussian"),
        lambda m: rbf_kernels.x_to_gamma(np.ones(6), m, np.logspace(-3, 2, 6), EPSILON, "Gaussian"),
        lambda m: rbf_kernels.assemble_A_re(m, np.logspace(-3, 2, 6), EPSILON, "Gaussian"),
    ],
)
def test_rank_two_vectors_are_rejected(call):
    with pytest.raises(ValueError):
        call(np.ones((2, 3)))


@pytest.mark.parametrize(
    "frequency",
    [np.geomspace(1.0, 1000.0, 7), np.geomspace(1000.0, 1.0, 7), np.array([1.0, 2.5, 12.0, 90.0, 1000.0])],
    ids=["uniform-ascending", "uniform-descending", "nonuniform"],
)
def test_fwhm_shape_control_formula_and_inverse(frequency):
    spacing = abs(np.mean(np.diff(np.log(1.0 / frequency))))
    expected = 0.5 * 2.0 * np.sqrt(np.log(2.0)) / spacing
    epsilon = rbf_kernels.compute_epsilon(frequency, 0.5, "Gaussian", "FWHM Coefficient")
    assert epsilon == pytest.approx(expected)
    assert rbf_kernels.shape_control_value_from_epsilon(
        frequency, epsilon, "Gaussian", "FWHM Coefficient"
    ) == pytest.approx(0.5)
    assert rbf_kernels.compute_epsilon(frequency, 0.5, "Gaussian", "Shape Factor") == 0.5
    assert rbf_kernels.shape_control_value_from_epsilon(frequency, 0.5, "Gaussian", "Shape Factor") == 0.5


def test_compute_epsilon_for_every_basis_and_pwl():
    freq_vec = np.logspace(-1, 3, 17)
    for rbf_type in rbf_kernels.RBF_FUNCTIONS:
        epsilon = rbf_kernels.compute_epsilon(freq_vec, 0.5, rbf_type, "FWHM Coefficient")
        if rbf_type == "PWL":
            assert epsilon == 0
        else:
            # FWHM = spacing / coeff in log tau, so phi is at half height at u = epsilon * spacing / (2 coeff).
            u_half = epsilon * abs(np.mean(np.diff(np.log(freq_vec)))) / (2 * 0.5)
            assert rbf_kernels.rbf_eval(rbf_type, u_half) == pytest.approx(0.5, rel=1e-9)
    assert rbf_kernels.compute_epsilon(freq_vec, 0.75, "PWL", "Shape Factor") == 0


@pytest.mark.parametrize(
    "freq, coeff, shape_control",
    [
        (np.array([10.0]), 0.5, "FWHM Coefficient"),
        *[(np.logspace(-1, 3, 17), 0.5, bad) for bad in ("FWHM", "shape factor", "", None)],
        *[(np.logspace(-1, 3, 17), bad, "FWHM Coefficient") for bad in (0.0, -0.5, np.nan, np.inf, [0.5, 0.6], None)],
    ],
)
def test_compute_epsilon_rejects_invalid_inputs(freq, coeff, shape_control):
    with pytest.raises(ValueError):
        rbf_kernels.compute_epsilon(freq, coeff, "Gaussian", shape_control)


def test_direct_shape_factor_is_the_effective_epsilon_of_a_public_run():
    frequency = np.array([1e4, 1000.0, 100.0, 10.0, 1.0])
    impedance = 5.0 + 20.0 / (1.0 + 1j * 2.0 * np.pi * frequency * 0.1)
    result = api.run_simple(
        api.EIS_object(frequency, impedance.real, impedance.imag),
        cv_type="custom",
        reg_param=1e-3,
        shape_control="Shape Factor",
        coeff=0.5,
    )
    assert result.epsilon == 0.5


def _single_rc():
    freq = np.logspace(6.0, -2.0, 61)
    Z = 10.0 + 50.0 / (1 + 1j * 2 * np.pi * freq * 0.1)
    return api.EIS_object(freq, Z.real, Z.imag)


@pytest.mark.parametrize("density", [3, 10, 50])
def test_the_returned_drt_of_a_narrow_basis_does_not_depend_on_the_output_density(density):
    """coeff=20 makes the Gaussian 1/20 of the grid spacing wide; at 10 points per frequency it would be
    undersampled (23.3 of the 50.08 Ohm area), so the output grid resolves each FWHM."""
    result = api.run_simple(
        _single_rc(),
        rbf_type="Gaussian",
        coeff=20,
        cv_type="custom",
        reg_param=1e-8,
        der_used="0th order",
        induct_used=0,
        output_tau_density=density,
    )
    assert integrate.trapezoid(result.gamma, np.log(result.out_tau)) == pytest.approx(50.08, rel=2e-3)
    spacing = np.diff(np.log(result.out_tau)).max()
    fwhm = spectrum._rbf_fwhm("Gaussian") / result.epsilon
    assert spacing <= fwhm / spectrum.MIN_POINTS_PER_FWHM * (1 + 1e-9)


def test_the_default_basis_keeps_density_points_per_frequency():
    tau = np.logspace(-6.0, 2.0, 81)
    epsilon = rbf_kernels.compute_epsilon(tau, 0.5, "Gaussian", "FWHM Coefficient")
    grid = spectrum.fine_tau_grid(tau, 10, rbf_type="Gaussian", epsilon=epsilon)
    assert grid.size == 810 and grid[0] == pytest.approx(10**-6.5) and grid[-1] == pytest.approx(10**2.5)


def test_an_output_grid_beyond_the_cap_is_capped_with_a_warning():
    tau = np.logspace(-6.0, 2.0, 81)
    with pytest.warns(RuntimeWarning, match="output grid stops at 100000"):
        grid = spectrum.fine_tau_grid(tau, 10, rbf_type="Gaussian", epsilon=1e5)
    assert grid.size == spectrum.MAX_OUTPUT_TAU_POINTS
