"""
RBF kernels and discretization matrices shared by the simple, Bayesian and BHT DRT methods.

References
----------
[1] T. H. Wan, M. Saccoccio, C. Chen, F. Ciucci, Influence of the discretization methods on the distribution of relaxation times deconvolution: Implementing radial basis functions with DRTtools, Electrochimica Acta. 184 (2015) 483-499.
[2] M. Saccoccio, T. H. Wan, C. Chen, F. Ciucci, Optimal regularization in distribution of relaxation times applied to electrochemical impedance spectroscopy: Ridge and lasso regression methods - A theoretical and experimental study, Electrochimica Acta. 147 (2014) 470-482.
[3] J. Liu, T. H. Wan, F. Ciucci, A Bayesian view on the Hilbert transform and the Kramers-Kronig transform of electrochemical impedance data: Probabilistic estimates and quality scores, Electrochimica Acta. 357 (2020) 136864.
[4] A. Maradesa, B. Py, T.H. Wan, M.B. Effat, F. Ciucci, Selecting the regularization parameter in the distribution of relaxation times, Journal of the Electrochemical Society. 170 (2023) 030502.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import root_scalar

from .exceptions import SolverError
from .options import (
    COEFFICIENT_IDENTITY,
    SHAPE_CONTROL_OPTIONS,
    ZEROTH_ORDER,
    DerivativeOrder,
    RBFType,
    ShapeControl,
)
from .validation import (
    _as_positive_finite_vector,
    _validate_choice,
    _validate_positive_scalar,
)

# Radial basis functions phi(u) evaluated at u = epsilon*x.
# This dictionary is the single source of truth for the RBF dispatch.
RBF_FUNCTIONS = {
    "Gaussian": lambda u: np.exp(-(u**2)),
    "C0 Matern": lambda u: np.exp(-np.abs(u)),
    "C2 Matern": lambda u: np.exp(-np.abs(u)) * (1 + np.abs(u)),
    "C4 Matern": lambda u: 1 / 3 * np.exp(-np.abs(u)) * (3 + 3 * np.abs(u) + np.abs(u) ** 2),
    "C6 Matern": lambda u: 1 / 15 * np.exp(-np.abs(u)) * (15 + 15 * np.abs(u) + 6 * np.abs(u) ** 2 + np.abs(u) ** 3),
    "Inverse Quadratic": lambda u: 1 / (1 + u**2),
}

SECOND_DERIVATIVE_UNDEFINED_RBFS = frozenset({"C0 Matern"})


def penalty_problem(rbf_type: RBFType, der_used: DerivativeOrder) -> str:
    """Return why the ``der_used`` penalty is undefined for this basis, or ``""`` when it is defined."""
    if rbf_type == "PWL":
        return ""
    _check_rbf(rbf_type)
    if der_used == "2nd order" and rbf_type in SECOND_DERIVATIVE_UNDEFINED_RBFS:
        return (
            f"The second-derivative penalty is undefined for rbf_type={rbf_type!r}: "
            "its distributional second derivative is not square-integrable. "
            "Use der_used='1st order' or choose a smoother kernel."
        )
    return ""


def _check_rbf(rbf_type, allow_pwl=False) -> None:
    _validate_choice("RBF type", rbf_type, tuple(RBF_FUNCTIONS) + (("PWL",) if allow_pwl else ()))


def rbf_eval(rbf_type: RBFType, x: float | np.ndarray, epsilon: float = 1.0) -> np.ndarray:
    """Evaluate the basis ``rbf_type`` of :data:`RBF_FUNCTIONS` at ``epsilon * x`` (``ValueError`` if unknown)."""
    _check_rbf(rbf_type)
    return RBF_FUNCTIONS[rbf_type](epsilon * x)


@cache
def _rbf_fwhm_coefficient(rbf_type: RBFType) -> float:
    """Return the full-width-at-half-maximum coefficient of a validated RBF (every one is at half height below 4)."""

    def half_height(x):
        return float(rbf_eval(rbf_type, x) - 0.5)

    upper = 1.0
    while half_height(upper) > 0.0:
        upper *= 2.0
    return 2.0 * float(root_scalar(half_height, bracket=(0.0, upper), xtol=1e-12, rtol=1e-12).root)


def _fwhm_log_grid_spacing(grid_vec: np.ndarray) -> float:
    """Return the positive mean ``|diff(ln(grid_vec))|``, the log spacing of a collocation (or frequency) grid.

    ``|diff(ln(tau))|`` equals ``|diff(ln(1/tau))|``, so a grid of frequencies ``f`` and its timescales ``1/f``
    give the same spacing.
    """
    try:
        grid_vec = _as_positive_finite_vector("grid_vec", grid_vec, min_size=2, require_unique=True)
    except ValueError as exc:
        raise ValueError(
            f"RBF FWHM discretization needs at least two distinct positive finite grid values: {exc}"
        ) from None

    delta = np.mean(np.abs(np.diff(np.log(grid_vec))))
    if not np.isfinite(delta) or delta <= 0.0:
        raise ValueError("At least two distinct grid values are required for RBF FWHM discretization.")
    return float(delta)


def compute_epsilon(grid_vec: np.ndarray, coeff: float, rbf_type: RBFType, shape_control: ShapeControl) -> float:
    """Return the radial-basis-function shape factor epsilon (0 for PWL).

    With ``shape_control="Shape Factor"``, ``coeff`` is epsilon. With ``"FWHM Coefficient"``, the
    basis's full width at half maximum is ``1 / coeff`` times ``mean(|diff(ln(grid_vec))|)``, the mean log
    spacing of the collocation grid ``grid_vec`` (a run passes its ``tau``; on the grids of ``tau_mode``, extended
    or not, the frequencies give the same value).
    """
    shape_control = _validate_choice("shape_control option", shape_control, SHAPE_CONTROL_OPTIONS)
    coeff = _validate_positive_scalar("coeff", coeff)
    if rbf_type == "PWL":
        return 0
    _check_rbf(rbf_type)
    if shape_control == "Shape Factor":
        return coeff
    # The 'FWHM Coefficient' option of the MATLAB code; see (13) in [1].
    return coeff * _rbf_fwhm_coefficient(rbf_type) / _fwhm_log_grid_spacing(grid_vec)


def shape_control_value_from_epsilon(
    grid_vec: np.ndarray,
    epsilon: float,
    rbf_type: RBFType,
    shape_control: ShapeControl,
) -> float:
    """Invert :func:`compute_epsilon`: the shape-control value giving ``epsilon`` for a non-PWL RBF on ``grid_vec``.

    The GUI uses it so that switching the interpretation mode keeps the prepared basis.
    """
    shape_control = _validate_choice("shape_control option", shape_control, SHAPE_CONTROL_OPTIONS)
    epsilon = _validate_positive_scalar("epsilon", epsilon)
    _check_rbf(rbf_type)
    if shape_control == "Shape Factor":
        return epsilon
    return epsilon * _fwhm_log_grid_spacing(grid_vec) / _rbf_fwhm_coefficient(rbf_type)


def _inner_product_kernel(a, epsilon: float, rbf_type: RBFType, derivative_order: int):
    """Closed-form inner product of the RBF derivatives at the float array ``a = epsilon * delta log tau``.

    Order 0 is the L2 inner product ``int phi(epsilon x) phi(epsilon x - a) dx`` of the bases themselves.
    Second order reaches here only for the bases that define it (:func:`penalty_problem` returns ``""``).
    """
    abs_a = np.abs(a)
    if derivative_order == 0:
        rbf_switch = {
            "Gaussian": lambda: np.sqrt(np.pi / 2) * np.exp(-(a**2 / 2)) / epsilon,
            "C0 Matern": lambda: (1 + abs_a) * np.exp(-abs_a) / epsilon,
            "C2 Matern": lambda: (15 + 15 * abs_a + 6 * abs_a**2 + abs_a**3) * np.exp(-abs_a) / (6 * epsilon),
            "C4 Matern": lambda: (
                (945 + 945 * abs_a + 420 * abs_a**2 + 105 * abs_a**3 + 15 * abs_a**4 + abs_a**5)
                * np.exp(-abs_a)
                / (270 * epsilon)
            ),
            "C6 Matern": lambda: (
                (
                    135135
                    + 135135 * abs_a
                    + 62370 * abs_a**2
                    + 17325 * abs_a**3
                    + 3150 * abs_a**4
                    + 378 * abs_a**5
                    + 28 * abs_a**6
                    + abs_a**7
                )
                * np.exp(-abs_a)
                / (31500 * epsilon)
            ),
            "Inverse Quadratic": lambda: 2 * np.pi / ((4 + a**2) * epsilon),
        }
    elif derivative_order == 1:
        rbf_switch = {
            "Gaussian": lambda: -epsilon * (-1 + a**2) * np.exp(-(a**2 / 2)) * np.sqrt(np.pi / 2),
            "C0 Matern": lambda: epsilon * (1 - abs_a) * np.exp(-abs_a),
            "C2 Matern": lambda: epsilon / 6 * (3 + 3 * abs_a - abs_a**3) * np.exp(-abs_a),
            "C4 Matern": lambda: (
                epsilon
                / 270
                * (105 + 105 * abs_a + 30 * abs_a**2 - 5 * abs_a**3 - 5 * abs_a**4 - abs_a**5)
                * np.exp(-abs_a)
            ),
            "C6 Matern": lambda: (
                epsilon
                / 31500
                * (
                    10395
                    + 10395 * abs_a
                    + 3780 * abs_a**2
                    + 315 * abs_a**3
                    - 210 * abs_a**4
                    - 84 * abs_a**5
                    - 14 * abs_a**6
                    - abs_a**7
                )
                * np.exp(-abs_a)
            ),
            "Inverse Quadratic": lambda: 4 * epsilon * (4 - 3 * a**2) * np.pi / ((4 + a**2) ** 3),
        }
    else:
        rbf_switch = {
            "Gaussian": lambda: epsilon**3 * (3 - 6 * a**2 + a**4) * np.exp(-(a**2 / 2)) * np.sqrt(np.pi / 2),
            "C2 Matern": lambda: epsilon**3 / 6 * (3 + 3 * abs_a - 6 * abs_a**2 + abs_a**3) * np.exp(-abs_a),
            "C4 Matern": lambda: (
                epsilon**3 / 270 * (45 + 45 * abs_a - 15 * abs_a**3 - 5 * abs_a**4 + abs_a**5) * np.exp(-abs_a)
            ),
            "C6 Matern": lambda: (
                epsilon**3
                / 31500
                * (2835 + 2835 * abs_a + 630 * abs_a**2 - 315 * abs_a**3 - 210 * abs_a**4 - 42 * abs_a**5 + abs_a**7)
                * np.exp(-abs_a)
            ),
            "Inverse Quadratic": lambda: 48 * (16 + 5 * a**2 * (-8 + a**2)) * np.pi * epsilon**3 / ((4 + a**2) ** 5),
        }
    return rbf_switch[rbf_type]()


def _pwl_basis_matrix(tau_map_vec: np.ndarray, tau_vec: np.ndarray) -> np.ndarray:
    """Continuous hat functions in ``ln(tau)`` centred on ``tau_vec``, evaluated at ``tau_map_vec``; 0 outside the grid.

    A single timescale has a zero-width hat: 1 at that timescale and 0 elsewhere.
    """
    if tau_vec.size == 1:
        return (tau_map_vec == tau_vec[0]).astype(float)[:, None]
    log_tau = _monotonic_log_grid(tau_vec, 2, "PWL interpolation")
    perm = np.argsort(log_tau)
    u = log_tau[perm]
    v = np.log(tau_map_vec)
    element = np.clip(np.searchsorted(u, v, side="right") - 1, 0, u.size - 2)
    right = (v - u[element]) / (u[element + 1] - u[element])
    inside = (v >= u[0]) & (v <= u[-1])
    rows = np.arange(v.size)
    B = np.zeros((v.size, u.size))
    B[rows, perm[element]] = np.where(inside, 1.0 - right, 0.0)
    B[rows, perm[element + 1]] = np.where(inside, right, 0.0)
    return B


def basis_matrix(tau_map_vec: np.ndarray, tau_vec: np.ndarray, epsilon: float, rbf_type: RBFType) -> np.ndarray:
    """Basis functions centred on ``tau_vec`` (columns) evaluated at ``tau_map_vec`` (rows)."""
    tau_vec = _as_positive_finite_vector("tau_vec", tau_vec)
    tau_map_vec = _as_positive_finite_vector("tau_map_vec", tau_map_vec)
    if rbf_type == "PWL":
        return _pwl_basis_matrix(tau_map_vec, tau_vec)
    _check_rbf(rbf_type)
    return rbf_eval(rbf_type, np.log(tau_map_vec)[:, None] - np.log(tau_vec)[None, :], epsilon)


def x_to_gamma(
    x_vec: np.ndarray, tau_map_vec: np.ndarray, tau_vec: np.ndarray, epsilon: float, rbf_type: RBFType
) -> tuple[np.ndarray, np.ndarray]:
    """Map basis coefficients (a vector, or one vector per column) on ``tau_vec`` to DRT values.

    Returns ``(tau_map_vec, B @ x_vec)``, ``B`` being :func:`basis_matrix` at ``tau_map_vec``. PWL
    interpolates the coefficients linearly in ``ln(tau)`` and is 0 outside ``[min(tau_vec), max(tau_vec)]``.
    """
    tau_vec = _as_positive_finite_vector("tau_vec", tau_vec)
    x_vec = np.asarray(x_vec)
    if np.iscomplexobj(x_vec) or x_vec.ndim not in (1, 2) or x_vec.shape[0] != tau_vec.size:
        raise ValueError(
            f"x_vec must be a real 1-D or 2-D array with one row per tau_vec entry; got shape {x_vec.shape}."
        )
    x_vec = np.ascontiguousarray(x_vec, dtype=float)
    if not np.all(np.isfinite(x_vec)):
        raise ValueError("x_vec must contain only finite values.")

    tau_map_vec = _as_positive_finite_vector("tau_map_vec", tau_map_vec)
    return tau_map_vec, basis_matrix(tau_map_vec, tau_vec, epsilon, rbf_type) @ x_vec


_TOEPLITZ_SPACING_RTOL = 1e-10
_TOEPLITZ_SPACING_ATOL = 1e-12


def _log_spacing_is_uniform(log_diff):
    """Return True if every log spacing agrees within floating-point noise."""
    if log_diff.size == 0 or not (np.all(log_diff > 0.0) or np.all(log_diff < 0.0)):
        return False
    return bool(np.allclose(log_diff, log_diff[0], rtol=_TOEPLITZ_SPACING_RTOL, atol=_TOEPLITZ_SPACING_ATOL))


def _can_use_toeplitz(freq_vec, tau_vec):
    """Return True when the validated frequency and timescale grids are aligned for Toeplitz A.

    ``A[m, n]`` depends on ``ln f_m + ln tau_n`` only, so it is Toeplitz, square or not, when ``ln(1/f)`` and
    ``ln tau`` are uniform with one step in one direction, whatever their offset and lengths: the grids of
    ``tau_mode`` and their extensions, the default grid among them.
    """
    inv_freq_log_diff = np.diff(np.log(1 / freq_vec))
    tau_log_diff = np.diff(np.log(tau_vec))
    if not (_log_spacing_is_uniform(inv_freq_log_diff) and _log_spacing_is_uniform(tau_log_diff)):
        return False

    if np.signbit(inv_freq_log_diff[0]) != np.signbit(tau_log_diff[0]):
        return False

    shared = min(inv_freq_log_diff.size, tau_log_diff.size)
    return bool(
        np.allclose(
            inv_freq_log_diff[:shared],
            tau_log_diff[:shared],
            rtol=_TOEPLITZ_SPACING_RTOL,
            atol=_TOEPLITZ_SPACING_ATOL,
        )
    )


# Forward A quadrature. Every non-PWL entry integrates, over u = epsilon*ln(tau/tau_m), the
# product of the basis phi(u) (center 0, unit width) and the Debye kernel of (32)-(33) in [1]
# (center -epsilon*log_alpha, width epsilon, alpha = 2*pi*f*tau_m), divided by epsilon. The two
# features can differ in width by orders of magnitude, so each entry is split into sub-panels
# on which the integrand is smooth: fixed edges of the basis (with a split at u = 0, where the
# Matern bases have a derivative kink) and a geometric ladder around the Debye centre, whose
# poles lie pi*epsilon/2 off the real axis. Every panel takes the same fixed-order
# Gauss-Legendre rule, so all entries and panels are integrated together in a few vectorized
# array operations, and the Toeplitz and general assemblies use one rule.
_A_QUAD_ORDER = 24
_A_QUAD_NODES, _A_QUAD_WEIGHTS = np.polynomial.legendre.leggauss(_A_QUAD_ORDER)
_A_QUAD_NODES, _A_QUAD_WEIGHTS = 0.5 * (_A_QUAD_NODES + 1.0), 0.5 * _A_QUAD_WEIGHTS  # on t in [0, 1]


def _symmetric_edges(radii, centre=False) -> np.ndarray:
    """Edges at ``-radii`` and ``radii``, with one at 0 too when ``centre`` is set."""
    return np.array(tuple(-radius for radius in reversed(radii)) + (0.0,) * centre + tuple(radii))


# Basis panel edges in u. The outer edges of the exponentially decaying bases leave a tail
# below 1e-17 of the basis integral, beyond which the integrand (|kernel| <= 1) is dropped.
# The algebraically decaying basis keeps its ratio-four ladder out to 4096 and integrates the
# two tails beyond the outermost edges in s = edge / u.
_MATERN_EDGES = _symmetric_edges((2.0, 6.0, 16.0, 50.0), centre=True)
_A_QUAD_BASIS_EDGES = {
    "Gaussian": _symmetric_edges((2.0, 7.0)),
    "C0 Matern": _MATERN_EDGES,
    "C2 Matern": _MATERN_EDGES,
    "C4 Matern": _MATERN_EDGES,
    "C6 Matern": _MATERN_EDGES,
    "Inverse Quadratic": _symmetric_edges((1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0), centre=True),
}
_A_QUAD_ALGEBRAIC_BASIS_RBFS = frozenset({"Inverse Quadratic"})
# Debye panel edges around its centre, in units of epsilon (x = ln(tau/tau_m) units): a ratio of
# four keeps the kernel poles at least as far from a panel as its half width. Past the outermost
# edge the kernel is within exp(-96) of its limit.
_A_QUAD_DEBYE_OFFSETS = _symmetric_edges((1.5, 6.0, 24.0, 96.0))
# Bound on the quadrature node values per vectorized block of entries.
_A_QUAD_MAX_PANEL_VALUES = 2**20
_LOG_TWO_PI = np.log(2.0 * np.pi)


def _debye_factors(y):
    """Positive Debye kernels of (32) and (33) in [1] at ``y = log_alpha + x``: ``(expit(-2y), 1/(2 cosh y))``.

    Both come from ``exp(-|y|)``, which is at most 1, so no value overflows for any ``y``.
    """
    decay = np.exp(-np.abs(y))
    decay_squared = decay * decay
    denominator = 1.0 + decay_squared
    real = np.where(y > 0.0, decay_squared, 1.0) / denominator
    return real, decay / denominator


def _forward_A_panel_values(rbf, u, log_alpha, inv_epsilon, parts):
    """Integrand values ``phi(u) * kernel(log_alpha + u / epsilon)`` of each part at the nodes ``u``."""
    with np.errstate(over="ignore"):  # u / epsilon past the float range only saturates the kernel
        y = log_alpha + u * inv_epsilon
    basis = rbf(u)
    real, imag = _debye_factors(y)
    return [basis * (real if part == "re" else imag) for part in parts]


def _forward_A_quadrature(log_alpha, epsilon, rbf_type: RBFType, parts=("re",)):
    """Signed non-PWL A entries of each part in ``parts``, by Gauss-Legendre on smooth sub-panels in ``u``.

    ``log_alpha`` is a float array from validated grids (finite, not empty). Returns one array per part, of the
    shape of ``log_alpha``; ``SolverError`` if an entry is not finite.
    """
    rbf = RBF_FUNCTIONS[rbf_type]
    epsilon = _validate_positive_scalar("epsilon", epsilon)
    inv_epsilon = 1.0 / epsilon
    if not np.isfinite(inv_epsilon):
        raise ValueError(f"epsilon={epsilon:g} is too small for the forward A quadrature to be finite.")
    basis_edges = _A_QUAD_BASIS_EDGES[rbf_type]
    algebraic = rbf_type in _A_QUAD_ALGEBRAIC_BASIS_RBFS
    with np.errstate(over="ignore"):
        debye_offsets = epsilon * _A_QUAD_DEBYE_OFFSETS
    flat_log_alpha = log_alpha.ravel()
    totals = [np.empty(flat_log_alpha.size, dtype=float) for _ in parts]
    n_panels = basis_edges.size + debye_offsets.size - 1
    chunk = max(1, _A_QUAD_MAX_PANEL_VALUES // (n_panels * _A_QUAD_ORDER))

    for start in range(0, flat_log_alpha.size, chunk):
        stop = min(start + chunk, flat_log_alpha.size)
        chunk_log_alpha = flat_log_alpha[start:stop]
        with np.errstate(over="ignore", invalid="ignore"):
            debye_edges = (-epsilon * chunk_log_alpha)[:, None] + debye_offsets[None, :]
        edges = np.concatenate((np.broadcast_to(basis_edges, (chunk_log_alpha.size, basis_edges.size)), debye_edges), 1)
        if algebraic:
            if not np.all(np.isfinite(edges)):
                raise ValueError(f"epsilon={epsilon:g} is too large for the forward A quadrature panels to be finite.")
        else:
            # Outside the basis support the integrand is negligible: those edges collapse onto its ends.
            np.clip(edges, basis_edges[0], basis_edges[-1], out=edges)
        edges.sort(axis=1)
        widths = np.diff(edges, axis=1)
        rows, columns = np.nonzero(widths > 0.0)
        panel_width = widths[rows, columns][:, None]
        u = edges[rows, columns][:, None] + panel_width * _A_QUAD_NODES
        values = _forward_A_panel_values(rbf, u, chunk_log_alpha[rows][:, None], inv_epsilon, parts)
        chunk_totals = [
            np.bincount(rows, (value @ _A_QUAD_WEIGHTS) * panel_width[:, 0], minlength=chunk_log_alpha.size)
            for value in values
        ]

        if algebraic:
            # The tails beyond the outermost edges e, in s = e / u on (0, 1]: the basis tail becomes the bounded
            # smooth |e| / (s**2 + e**2) and the kernel is at its limit there.
            outer = np.stack((edges[:, 0], edges[:, -1]), axis=1)[:, :, None]
            u = outer / _A_QUAD_NODES
            values = _forward_A_panel_values(rbf, u, chunk_log_alpha[:, None, None], inv_epsilon, parts)
            jacobian = np.abs(outer) / _A_QUAD_NODES**2
            for total, value in zip(chunk_totals, values):
                total += ((value * jacobian) @ _A_QUAD_WEIGHTS).sum(axis=1)

        for total, chunk_total in zip(totals, chunk_totals):
            total[start:stop] = chunk_total * inv_epsilon

    for part, total in zip(parts, totals):
        if not np.all(np.isfinite(total)):
            raise SolverError(
                "[forward_quadrature_not_finite] The forward A quadrature produced non-finite entries for "
                f"rbf_type={rbf_type!r}, epsilon={epsilon:g}, part={part!r}.",
                details={"reason_code": "forward_quadrature_not_finite"},
            )
    return [(total if part == "re" else -total).reshape(log_alpha.shape) for part, total in zip(parts, totals)]


def _assemble_A_brute_force(freq_vec, tau_vec, epsilon, rbf_type: RBFType, parts):
    """Integrate a general (non-Toeplitz) A matrix of each part, every entry together."""
    log_alpha = _LOG_TWO_PI + np.log(freq_vec)[:, None] + np.log(tau_vec)[None, :]
    return _forward_A_quadrature(log_alpha, epsilon, rbf_type, parts)


# PWL forward A: the hat functions are continuous and piecewise linear in u = ln(tau), so each element
# [u_e, u_{e+1}] integrates its two hats against the Debye kernel of (32)-(33) in [1] by Gauss-Legendre.
# An element wider than _A_PWL_MAX_PANEL_WIDTH is split into equal sub-panels: the kernel poles lie pi/2
# off the real axis, so on panels this narrow the rule is exact to rounding.
_A_PWL_QUAD_ORDER = 16
_A_PWL_QUAD_NODES, _A_PWL_QUAD_WEIGHTS = np.polynomial.legendre.leggauss(_A_PWL_QUAD_ORDER)
_A_PWL_QUAD_NODES, _A_PWL_QUAD_WEIGHTS = 0.5 * (_A_PWL_QUAD_NODES + 1.0), 0.5 * _A_PWL_QUAD_WEIGHTS  # on [0, 1]
_A_PWL_MAX_PANEL_WIDTH = 1.0


def _assemble_A_pwl(freq_vec, tau_vec, parts) -> list[np.ndarray]:
    """Signed PWL A entries of each part in ``parts``: hat basis functions integrated exactly against the kernel."""
    log_tau = _monotonic_log_grid(tau_vec, 2, "PWL discretization")
    perm = np.argsort(log_tau)
    u = log_tau[perm]
    h = np.diff(u)
    # Sub-panels of every element, with their element, start and width.
    n_sub = np.maximum(1, np.ceil(h / _A_PWL_MAX_PANEL_WIDTH).astype(int))
    element = np.repeat(np.arange(h.size), n_sub)
    first = np.concatenate(([0], np.cumsum(n_sub)[:-1]))
    index = np.arange(element.size) - first[element]
    width = h[element] / n_sub[element]
    nodes = u[element][:, None] + (index[:, None] + _A_PWL_QUAD_NODES[None, :]) * width[:, None]
    right_hat = (nodes - u[element][:, None]) / h[element][:, None]
    weights = _A_PWL_QUAD_WEIGHTS[None, :] * width[:, None]
    # Sums the left and right hat contributions of every sub-panel into the columns of tau_vec.
    scatter_left = np.zeros((element.size, tau_vec.size))
    scatter_right = np.zeros((element.size, tau_vec.size))
    scatter_left[np.arange(element.size), perm[element]] = 1.0
    scatter_right[np.arange(element.size), perm[element + 1]] = 1.0

    log_omega = _LOG_TWO_PI + np.log(freq_vec)
    out = [np.empty((freq_vec.size, tau_vec.size)) for _ in parts]
    chunk = max(1, _A_QUAD_MAX_PANEL_VALUES // nodes.size)
    for start in range(0, freq_vec.size, chunk):
        stop = min(start + chunk, freq_vec.size)
        real, imag = _debye_factors(log_omega[start:stop, None, None] + nodes[None, :, :])
        for part, matrix in zip(parts, out):
            kernel = (real if part == "re" else -imag) * weights
            matrix[start:stop] = (kernel * (1.0 - right_hat)).sum(axis=2) @ scatter_left
            matrix[start:stop] += (kernel * right_hat).sum(axis=2) @ scatter_right
    return out


def _assemble_A_parts(freq_vec, tau_vec, epsilon, rbf_type: RBFType, parts) -> list[np.ndarray]:
    """Validate the grids and assemble the A matrix of each part in ``parts`` (``"re"``, ``"im"``)."""
    _check_rbf(rbf_type, allow_pwl=True)
    freq_vec = _as_positive_finite_vector("freq_vec", freq_vec)
    tau_vec = _as_positive_finite_vector("tau_vec", tau_vec)

    N_taus = tau_vec.size
    if rbf_type == "PWL":
        return _assemble_A_pwl(freq_vec, tau_vec, parts)

    if _can_use_toeplitz(freq_vec, tau_vec):  # use the Toeplitz trick
        log_R_alpha = _LOG_TWO_PI + np.log(freq_vec[0]) + np.log(tau_vec)
        log_C_alpha = _LOG_TWO_PI + np.log(freq_vec) + np.log(tau_vec[0])
        values = _forward_A_quadrature(np.concatenate((log_R_alpha, log_C_alpha)), epsilon, rbf_type, parts)
        return [toeplitz(value[N_taus:], value[:N_taus]) for value in values]

    return _assemble_A_brute_force(freq_vec, tau_vec, epsilon, rbf_type, parts)


def assemble_A(
    freq_vec: np.ndarray,
    tau_vec: np.ndarray,
    epsilon: float,
    rbf_type: RBFType,
    part: str = "re",
) -> np.ndarray:
    """Assemble the real (``part="re"``) or imaginary (``"im"``) DRT discretization matrix.

    Every non-PWL entry is integrated over the full line of ``x = ln(tau/tau_m)``.
    """
    if part not in ("re", "im"):
        raise ValueError(f"part must be 're' or 'im', got {part!r}")
    return _assemble_A_parts(freq_vec, tau_vec, epsilon, rbf_type, (part,))[0]


def assemble_A_re(freq_vec: np.ndarray, tau_vec: np.ndarray, epsilon: float, rbf_type: RBFType) -> np.ndarray:
    """Return the real-part discretization matrix ``A_re``; see :func:`assemble_A`."""
    return assemble_A(freq_vec, tau_vec, epsilon, rbf_type, part="re")


def assemble_A_im(freq_vec: np.ndarray, tau_vec: np.ndarray, epsilon: float, rbf_type: RBFType) -> np.ndarray:
    """Return the imaginary-part discretization matrix ``A_im``; see :func:`assemble_A`."""
    return assemble_A(freq_vec, tau_vec, epsilon, rbf_type, part="im")


def assemble_A_re_im(
    freq_vec: np.ndarray, tau_vec: np.ndarray, epsilon: float, rbf_type: RBFType
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(A_re, A_im)`` from one quadrature pass; equal to :func:`assemble_A_re` and :func:`assemble_A_im`."""
    A_re, A_im = _assemble_A_parts(freq_vec, tau_vec, epsilon, rbf_type, ("re", "im"))
    return A_re, A_im


def _monotonic_log_grid(tau_vec, minimum, what) -> np.ndarray:
    """Return ``log(tau_vec)`` after checking its size and strict monotonicity."""
    if tau_vec.size < minimum:
        raise ValueError(f"{what} requires at least {minimum} timescales")
    log_tau = np.log(tau_vec)
    spacing = np.diff(log_tau)
    if not (np.all(spacing > 0.0) or np.all(spacing < 0.0)):
        raise ValueError(f"{what} requires tau_vec to be strictly monotonic")
    return log_tau


def _pwl_first_derivative_operator(log_spacing: np.ndarray) -> np.ndarray:
    """Slope of the PWL interpolant on each element of an ascending log(tau) grid."""
    N_taus = log_spacing.size + 1
    rows = np.arange(N_taus - 1)
    out_L_temp = np.zeros((N_taus - 1, N_taus))
    inv_delta = 1.0 / log_spacing
    out_L_temp[rows, rows] = -inv_delta
    out_L_temp[rows, rows + 1] = inv_delta
    return out_L_temp


def _pwl_second_derivative_operator(log_spacing: np.ndarray) -> np.ndarray:
    """Three-point second derivative at the interior nodes of an ascending log(tau) grid."""
    N_taus = log_spacing.size + 1
    rows = np.arange(N_taus - 2)
    delta_left = log_spacing[:-1]
    delta_right = log_spacing[1:]

    out_L_temp = np.zeros((N_taus - 2, N_taus))
    out_L_temp[rows, rows] = 2.0 / (delta_left * (delta_left + delta_right))
    out_L_temp[rows, rows + 1] = -2.0 / (delta_left * delta_right)
    out_L_temp[rows, rows + 2] = 2.0 / (delta_right * (delta_left + delta_right))
    return out_L_temp


def _pwl_mass_matrix(log_spacing: np.ndarray) -> np.ndarray:
    """Mass matrix of the hats on an ascending log(tau) grid: ``(h_e/6) [[2, 1], [1, 2]]`` summed over the elements."""
    N_taus = log_spacing.size + 1
    M = np.zeros((N_taus, N_taus))
    rows = np.arange(N_taus - 1)
    M[rows, rows] += log_spacing / 3.0
    M[rows + 1, rows + 1] += log_spacing / 3.0
    M[rows, rows + 1] = M[rows + 1, rows] = log_spacing / 6.0
    return M


def _assemble_M_pwl(tau_vec, derivative_order) -> np.ndarray:
    """PWL penalty approximating ``int (gamma^(k)(u))**2 du`` over ``u = ln(tau)``, independently of the grid.

    0th order: the exact L2 norm of the PWL interpolant, the mass matrix ``(h_e/6) [[2, 1], [1, 2]]`` per element.
    1st order: the exact Dirichlet energy of the PWL interpolant, ``(1/h_e) [[1, -1], [-1, 1]]`` per element.
    2nd order: the three-point curvature at each interior node, weighted by its Voronoi cell ``(h_L + h_R) / 2``.
    """
    minimum = max(derivative_order + 1, 2)
    log_tau = _monotonic_log_grid(tau_vec, minimum, f"PWL M{derivative_order} discretization")
    perm = np.argsort(log_tau)
    h = np.diff(log_tau[perm])
    if derivative_order == 0:
        M_sorted = _pwl_mass_matrix(h)
    else:
        if derivative_order == 1:
            L, weights = _pwl_first_derivative_operator(h), h
        else:
            L, weights = _pwl_second_derivative_operator(h), 0.5 * (h[:-1] + h[1:])
        M_sorted = L.T @ (weights[:, None] * L)
    inverse = np.argsort(perm)
    return M_sorted[np.ix_(inverse, inverse)]


def _assemble_M_from_kernel(log_tau: np.ndarray, epsilon: float, rbf_type: RBFType, derivative_order: int):
    """Assemble M with one vectorised kernel evaluation (only the Toeplitz first row on a uniform grid)."""
    if _log_spacing_is_uniform(np.diff(log_tau)):
        first_row = _inner_product_kernel(epsilon * (log_tau - log_tau[0]), epsilon, rbf_type, derivative_order)
        return toeplitz(first_row)
    a = epsilon * (log_tau[:, None] - log_tau[None, :])
    return _inner_product_kernel(a, epsilon, rbf_type, derivative_order)


def _assemble_M(tau_vec, epsilon, rbf_type, derivative_order) -> np.ndarray:
    _check_rbf(rbf_type, allow_pwl=True)
    tau_vec = _as_positive_finite_vector("tau_vec", tau_vec)
    if problem := penalty_problem(rbf_type, (ZEROTH_ORDER, "1st order", "2nd order")[derivative_order]):
        raise ValueError(problem)
    if rbf_type == "PWL":
        return _assemble_M_pwl(tau_vec, derivative_order)
    epsilon = _validate_positive_scalar("epsilon", epsilon)
    return _assemble_M_from_kernel(np.log(tau_vec), epsilon, rbf_type, derivative_order)


def assemble_M_0(tau_vec: np.ndarray, epsilon: float | None = None, rbf_type: RBFType | None = None) -> np.ndarray:
    """Assemble the L2 Gram matrix ``int gamma(u)**2 du`` over ``u = ln(tau)`` (inner products of the bases).

    For PWL it is the exact mass matrix of the hat interpolant. Called with ``tau_vec`` alone (no ``epsilon`` and
    no ``rbf_type``) it returns the coefficient identity, the ``"coefficient identity"`` penalty of 2.3.9 and older.
    """
    if epsilon is None and rbf_type is None:
        return np.eye(_as_positive_finite_vector("tau_vec", tau_vec).size, dtype=float)
    return _assemble_M(tau_vec, epsilon, rbf_type, 0)


def assemble_M_1(tau_vec: np.ndarray, epsilon: float, rbf_type: RBFType) -> np.ndarray:  # see (38) in [1]
    """Assemble the first-derivative regularization matrix (inner products of first RBF derivatives).

    For PWL it is the exact ``int (gamma'(u))**2 du`` of the hat interpolant in ``u = ln(tau)``.
    """
    return _assemble_M(tau_vec, epsilon, rbf_type, 1)


def assemble_M_2(tau_vec: np.ndarray, epsilon: float, rbf_type: RBFType) -> np.ndarray:  # see (38) in [1]
    """Assemble the second-derivative regularization matrix; C0 Matern is rejected.

    For PWL it is the Voronoi-weighted three-point curvature in ``u = ln(tau)``, approximating
    ``int (gamma''(u))**2 du``.
    """
    return _assemble_M(tau_vec, epsilon, rbf_type, 2)


def assemble_regularization_M(
    tau_vec: np.ndarray,
    epsilon: float,
    rbf_type: RBFType,
    der_used: DerivativeOrder,
) -> np.ndarray:
    """Assemble the coefficient-identity, zeroth-, first- or second-order matrix of validated options."""
    if der_used == COEFFICIENT_IDENTITY:
        return np.eye(_as_positive_finite_vector("tau_vec", tau_vec).size, dtype=float)
    return _assemble_M(tau_vec, epsilon, rbf_type, {ZEROTH_ORDER: 0, "1st order": 1, "2nd order": 2}[der_used])


def pad_regularization_M(M_gamma: np.ndarray, nuisance_count: int) -> np.ndarray:
    """Pad a DRT regularizer with an unpenalized leading block of ``nuisance_count`` rows and columns."""
    n_coefficients = M_gamma.shape[0]
    M = np.zeros((nuisance_count + n_coefficients, nuisance_count + n_coefficients), dtype=float)
    M[nuisance_count:, nuisance_count:] = M_gamma
    return M
