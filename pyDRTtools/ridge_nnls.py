"""Exact nonnegative ridge solves: ``min ||A x - b||^2 + lambda x'Mx`` subject to ``x >= 0``.

With ``L'L = M`` the problem is the nonnegative least-squares problem
``min ||[A; sqrt(lambda) L] x - [b; 0]||``, which the Lawson-Hanson active-set
method solves exactly up to roundoff, with orthogonal transformations of the
stacked matrix rather than the normal equations, whose condition number is the
square of the stacked matrix's. Every solution is checked against the
optimality conditions; where SciPy's iteration stops short of them, the
iteration is continued from its passive set, and then the bounded-variable
solver is tried before the solve is reported as failed. Where SciPy's
iteration runs out of its 10 iterations per coefficient, it is run again with
100 per coefficient, and where it runs out of those too, the bounded-variable
solver takes over.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.linalg.lapack import dpstrf
from scipy.optimize import lsq_linear, nnls

from .exceptions import SolverError
from .linalg_utils import require_psd, symmetrize

logger = logging.getLogger(__name__)

EPS = float(np.finfo(float).eps)
# Lawson-Hanson adds or drops one coefficient per iteration and needs about one iteration per coefficient;
# ten times as many is rare: on noise-free spectra with lambda near 1e-14 it needs more.
NNLS_ITERATIONS_PER_COEFFICIENT = 10
# The second run of an iteration that ran out of the first limit; one that runs out of this one too cycles.
NNLS_RETRY_ITERATIONS_PER_COEFFICIENT = 100
# Multiple of the roundoff bound of the computed gradient that the KKT check of a solution tolerates.
KKT_ROUNDOFF_FACTOR = 1000.0
# Householder solves on the passive set: the first, and two more after dropping roundoff-positive coefficients.
PASSIVE_SET_RESOLVES = 3
# Coefficients that the continued active-set iteration may add, per coefficient, before it gives up.
COMPLETION_STEPS_PER_COEFFICIENT = 2


def penalty_root(M: np.ndarray) -> np.ndarray:
    """Return ``L`` with ``L'L = M`` up to roundoff, one row per pivot (or eigenvalue) of ``M`` above roundoff.

    A Cholesky factorization with complete pivoting (LAPACK ``dpstrf``) stops
    at the null space of the penalty, such as the R and L columns. Unlike an
    eigendecomposition, it gives the same bits wherever ``M`` sits in memory.
    Where LAPACK returns a factor that is not finite, or a rank or pivots that
    are not valid, ``L`` comes from a symmetric eigendecomposition instead.
    Raises ``ValueError`` unless ``M`` is positive semidefinite.
    """
    M = symmetrize(np.asarray(M, dtype=float))
    require_psd(M, name="M")
    n = M.shape[0]
    # The LAPACK default tolerance: pivots below n * eps/2 * max(diag M) are roundoff.
    factor, pivots, rank, _ = dpstrf(M, tol=-1.0, lower=0)
    # Stopped at rank r < n, dpstrf defines only the first r rows of U on and above the diagonal; the trailing
    # (n - r) x (n - r) block is its workspace and the strictly lower triangle is the input, unpermuted.
    if 0 <= rank <= n and np.array_equal(np.sort(pivots), np.arange(1, n + 1)):
        root = np.zeros((rank, n))
        root[:, pivots - 1] = np.triu(factor[:rank])
        if np.all(np.isfinite(root)):
            return root
    logger.info("LAPACK dpstrf gave no valid finite factor of the %d x %d penalty; using its eigendecomposition.", n, n)
    return _eigen_root(M)


def _eigen_root(M):
    """Return ``sqrt(w) V'`` of ``M = V diag(w) V'``, one row per eigenvalue above roundoff.

    Eigenvalues up to ``n * eps * max(w)``, negative roundoff included, count as zero, which changes ``L'L``
    by no more than the roundoff of the decomposition. A zero column of ``M``, such as R or L, stays zero.
    """
    w, V = np.linalg.eigh(M)
    kept = w > M.shape[0] * EPS * max(float(w[-1]), 0.0)
    root = np.sqrt(w[kept])[:, None] * V[:, kept].T
    root[:, ~np.any(M != 0.0, axis=0)] = 0.0
    return root


def solve_nnls(C: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Return the minimizer of ``||C y - d||`` subject to ``y >= 0``.

    The result of SciPy's Lawson-Hanson iteration is solved again by
    Householder QR on its passive set and checked against the optimality
    conditions. Where it falls short of them, the active-set iteration is
    continued from that passive set until they hold; failing that, the
    bounded-variable solver is tried. An iteration that runs out of
    ``NNLS_ITERATIONS_PER_COEFFICIENT`` iterations per coefficient is run again
    with ``NNLS_RETRY_ITERATIONS_PER_COEFFICIENT``; where it runs out of those
    too, the bounded-variable solver starts from scratch. Raises
    ``SolverError``, naming the steps tried, when none of these results
    satisfies the optimality conditions up to roundoff.
    """
    C = np.asarray(C, dtype=float)
    d = np.asarray(d, dtype=float).reshape(-1)
    if not (np.all(np.isfinite(C)) and np.all(np.isfinite(d))):
        raise SolverError("The nonnegative least-squares problem has non-finite entries.")
    y = np.zeros(C.shape[1])
    norms = np.linalg.norm(C, axis=0)
    # A zero column leaves the objective unchanged, so its coefficient stays 0.
    used = np.flatnonzero(norms > 0.0)
    if not used.size or not np.any(d):
        return y
    # Unit columns make the entering choice and the column-independence test of Lawson-Hanson scale free.
    scaled = C[:, used] / norms[used]
    steps, cause, z = [], None, None
    for per_coefficient in (NNLS_ITERATIONS_PER_COEFFICIENT, NNLS_RETRY_ITERATIONS_PER_COEFFICIENT):
        maxiter = per_coefficient * used.size
        try:
            z = nnls(scaled, d, maxiter=maxiter)[0]
        except RuntimeError as exc:
            # On noise-free spectra with a very small lambda the iteration can need more than the first limit.
            steps.append(f"Lawson-Hanson did not converge in {maxiter} iterations ({exc})")
            cause = exc
            continue
        steps.append(f"Lawson-Hanson in at most {maxiter} iterations")
        break
    problem = "No Lawson-Hanson iteration converged."
    if z is not None:
        z = _polished(scaled, d, z)
        problem = _kkt_violation(scaled, d, z)
    if problem is not None and z is not None:
        # SciPy's Lawson-Hanson can stop at a passive set that is not the optimal one: it admits a coefficient
        # whose descent is positive to roundoff only (a column orthogonal to d), or ends where the exact solve on
        # its set puts coefficients at -1e-16 and a coefficient outside it still descends. The iteration is
        # continued from the passive set of its result.
        z = _completed(scaled, d, z)
        problem = _kkt_violation(scaled, d, z)
        steps.append("the continued active-set iteration")
    if problem is not None:
        # The bounded-variable solver reaches the minimum from another sequence of active sets, and from scratch
        # where Lawson-Hanson did not terminate; it is checked like the first result.
        z = _polished(scaled, d, lsq_linear(scaled, d, bounds=(0.0, np.inf), method="bvls").x)
        problem = _kkt_violation(scaled, d, z)
        steps.append("the bounded-variable solver")
        if problem is not None:
            raise SolverError(f"{problem} Tried: {'; '.join(steps)}.") from cause
    y[used] = z / norms[used]
    return y


def _polished(C, d, z):
    """Return the Householder solution on the passive set of the iterate ``z``, or ``z`` when that set is ambiguous.

    The last bits of an iteration depend on where its buffers sit in memory (MKL chooses kernels by
    alignment); one Householder solve on its passive set gives the same bits on every call. A solve that
    had to shrink the passive set replaces the iterate only if it is optimal too.
    """
    resolved = _resolve_passive_set(C, d, np.flatnonzero(z > 0.0))
    if resolved is not None and (resolved.passive_kept or _kkt_violation(C, d, resolved.z) is None):
        return resolved.z
    return z


def _completed(C, d, z):
    """Continue the active-set iteration from the passive set of ``z`` until the optimality conditions hold.

    Each step solves on the passive set by Householder QR, dropping the coefficients that come out at or below
    zero, and adds the coefficient outside it whose descent exceeds the roundoff bound of the optimality check
    by most. Returns the first point that passes the check, or the last one after
    ``COMPLETION_STEPS_PER_COEFFICIENT`` steps per coefficient or when no coefficient outside the set descends.
    """
    passive = np.flatnonzero(z > 0.0)
    for _ in range(COMPLETION_STEPS_PER_COEFFICIENT * C.shape[1]):
        # Every solve but the last drops a coefficient, so |P| + 1 solves always settle the set.
        resolved = _resolve_passive_set(C, d, passive, resolves=passive.size + 1)
        if resolved is None:
            break
        z = resolved.z
        if _kkt_violation(C, d, z) is None:
            break
        excess = np.where(z > 0.0, -np.inf, _kkt_excess(C, d, z)[1])
        entering = int(np.argmax(excess))
        if not excess[entering] > 0.0:
            break
        passive = np.union1d(np.flatnonzero(z > 0.0), entering)
    return z


class _Resolved(NamedTuple):
    """Householder solution ``z`` on a passive set; ``passive_kept`` when that is the iteration's whole set."""

    z: np.ndarray
    passive_kept: bool


def _resolve_passive_set(C, d, passive, resolves=PASSIVE_SET_RESOLVES):
    """Solve ``min ||C_P z_P - d||`` by Householder QR on the passive set ``P``, with ``z = 0`` elsewhere.

    A coefficient that the solve puts at or below zero was positive in the iteration to roundoff only: it
    leaves the passive set and the rest is solved again, at most ``resolves`` solves in all. A set that
    empties gives ``z = 0``, the minimizer when no coefficient can lower the residual. Returns ``None`` when
    the set is still ambiguous after the allowed solves.
    """
    kept = True
    for _ in range(resolves):
        z = np.zeros(C.shape[1])
        if passive.size:
            # The triangular factor of [C_P, d] holds Q'd in its last column.
            k = passive.size
            r = qr(np.column_stack([C[:, passive], d]), mode="r", check_finite=False)[0]
            exact = solve_triangular(r[:k, :k], r[:k, k], check_finite=False)
            positive = exact > 0.0
            if not np.all(positive):
                passive, kept = passive[positive], False
                continue
            z[passive] = exact
        return _Resolved(z, kept)
    return None


def _kkt_excess(C, d, y):
    """Return ``(descent, violation, roundoff)`` of ``y`` for ``min ||C y - d||, y >= 0``.

    ``descent`` is minus half the gradient, positive where increasing ``y`` lowers the residual; ``violation``
    is by how much the KKT conditions fail beyond ``KKT_ROUNDOFF_FACTOR`` times the roundoff bound
    ``roundoff`` of the computed descent (positive where they fail).
    """
    with np.errstate(over="ignore", invalid="ignore"):
        descent = C.T @ (d - C @ y)
        # A backward-stable least-squares solve is exact for C and d perturbed, column by column, by a relative
        # roundoff, which moves ``descent[j]`` by up to ||C_j|| (||d|| + || |C| y ||). The componentwise product
        # |C_j|' (|d| + |C| y) is smaller where column j misses the large rows, and then rejects a solution
        # whose small coefficient is as accurate as its large ones allow.
        scale = np.linalg.norm(d) + np.linalg.norm(np.abs(C) @ y)
        roundoff = (sum(C.shape) + 2) * EPS * np.linalg.norm(C, axis=0) * scale
    violation = np.where(y > 0.0, np.abs(descent), descent) - KKT_ROUNDOFF_FACTOR * roundoff
    return descent, violation, roundoff


def _kkt_violation(C, d, y) -> str | None:
    """Return why ``y`` violates the KKT conditions of ``min ||C y - d||, y >= 0`` beyond roundoff, or ``None``."""
    descent, violation, roundoff = _kkt_excess(C, d, y)
    if not (np.all(np.isfinite(y)) and np.all(y >= 0.0) and np.all(np.isfinite(violation))):
        return "The nonnegative least-squares solve returned non-finite or negative coefficients."
    if np.any(violation > 0.0):
        worst = int(np.argmax(violation / np.where(roundoff > 0.0, roundoff, 1.0)))
        return (
            "The nonnegative least-squares solution violates its optimality conditions beyond roundoff "
            f"(coefficient {worst}: {descent[worst]:.3e}, roundoff bound {roundoff[worst]:.3e})."
        )
    return None


def hat_factors(A: np.ndarray, root: np.ndarray, lambda_value: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(B, P)`` of the unconstrained ridge fit from the stacked system ``[A; sqrt(lambda) root]``.

    With ``U`` the left singular vectors of the stacked matrix (columns scaled to unit norm, singular values
    above roundoff), ``B`` holds their data rows and ``P`` is the Gram of their penalty rows. The hat matrix
    is ``B B'`` and its trace ``||B||_F^2``. The Gram ``A'A + lambda M`` is never formed: its condition number
    is the square of this matrix's, and where it still has a Cholesky factor the hat matrix from that factor
    can be wrong in its second digit.
    """
    stacked = np.vstack([A, np.sqrt(lambda_value) * root])
    norms = np.linalg.norm(stacked, axis=0)
    U, s, _ = np.linalg.svd(stacked / np.where(norms > 0.0, norms, 1.0), full_matrices=False)
    kept = s > max(stacked.shape) * EPS * s[0]
    penalty_rows = U[A.shape[0] :, kept]
    return U[: A.shape[0], kept], penalty_rows.T @ penalty_rows


def solve_ridge(A: np.ndarray, b: np.ndarray, root: np.ndarray, lambda_value: float) -> np.ndarray:
    """Return the minimizer of ``||A x - b||^2 + lambda ||root x||^2`` subject to ``x >= 0``.

    ``root`` is :func:`penalty_root` of the penalty matrix ``M``.
    """
    stacked = np.vstack([A, np.sqrt(lambda_value) * root])
    return solve_nnls(stacked, np.concatenate([b, np.zeros(root.shape[0])]))
