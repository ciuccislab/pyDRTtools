"""Independent rejection sampling of a Gaussian truncated to the positive orthant.

Port of MATLAB DRTtools 2.1.3 (``orthant_envelope.m``, ``orthant_proposals.m``
and ``sample_orthant_rejection.m``). The target is ``exp(-x' P x / 2 + r' x)``
on ``x >= 0``.

In units of ``1/sqrt(P_ii)``, the coefficients positive at the MAP (above
``1e-8`` times its largest entry) form a Gaussian block ``a``; the others,
``u``, get independent exponential proposals with rates ``v = grad phi(t)``,
where ``phi`` is the negative log marginal density of ``u`` (before imposing
``a >= 0``), whose Hessian is ``C'C`` from one block Cholesky factor of the
scaled precision. A proposal draws ``u``, then ``a`` from its unconstrained
Gaussian conditional given ``u``, and is accepted when ``a >= 0`` and
``U < exp(-|C (u - t)|^2 / 2)``. From the exact identity
``phi(u) = phi(t) + v'(u - t) + |C (u - t)|^2 / 2`` the accepted vectors are
exact, independent draws of the target. The tangent point ``t`` only sets the
efficiency; damped Newton steers it to ``t_j v_j = 1``, where each exponential's
mean is its point of tangency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from .hmc import HMCSamplingError

# Coefficients above this fraction of the largest MAP coefficient are in the Gaussian block.
GAUSSIAN_BLOCK_RTOL = 1e-8
# Proposals per batch, and the consecutive misses after which a rejection chain stops.
BATCH = 1024
MIN_BATCH = 32
MAX_CONSECUTIVE_MISSES = 65536
# Newton iterations and residual tolerance of the tangent point.
_NEWTON_ITERATIONS = 80
_NEWTON_TOL = 1e-7


class RejectionNumericalError(HMCSamplingError):
    """A proposal or an accepted draw is out of the floating-point range."""


class RejectionStuckError(HMCSamplingError):
    """No proposal was accepted in ``misses`` consecutive proposals."""

    def __init__(self, misses):
        super().__init__(f"The rejection sampler obtained no draw in {misses} consecutive proposals.")
        self.misses = misses

    def __reduce__(self):
        return type(self), (self.misses,)


@dataclass(frozen=True)
class OrthantEnvelope:
    """The proposal of :func:`orthant_proposals`; see the module docstring.

    ``scale`` is ``1/sqrt(diag(P))``; ``gaussian`` and ``exponential`` index
    the two blocks; ``R`` (upper triangular), ``cross`` and ``C`` (upper
    triangular) are the blocks of the Cholesky factor ``U'U`` of the scaled
    precision in the order (gaussian, exponential); ``mean0`` is the
    conditional mean of the Gaussian block at ``u = u0`` (the scaled MAP),
    ``t`` the tangent point and ``rates`` the exponential rates.
    """

    scale: np.ndarray
    gaussian: np.ndarray
    exponential: np.ndarray
    R: np.ndarray
    cross: np.ndarray
    C: np.ndarray
    u0: np.ndarray
    mean0: np.ndarray
    t: np.ndarray
    rates: np.ndarray


def _tangent_point(C, u0, slope):
    """Damped Newton on ``phi(t) - sum(log t)``, whose minimum has ``t * rates = 1``; return ``(t, rates)``.

    An approximate minimum is enough: acceptance uses the exact tangent at the returned ``t``.
    """
    n = u0.size
    curvature = np.sqrt(np.sum(C * C, axis=0))
    with np.errstate(divide="ignore"):
        t = 1.0 / np.maximum(curvature, slope)
    for _ in range(_NEWTON_ITERATIONS):
        rates = slope + C.T @ (C @ (t - u0))
        residual = t * rates - 1.0
        if np.max(np.abs(residual), initial=0.0) < _NEWTON_TOL:
            return t, rates
        scaled = C * t[None, :]
        relative = np.linalg.solve(np.eye(n) + scaled.T @ scaled, residual)
        direction = t * relative
        # Fraction to the boundary keeps t > 0; Armijo on objective differences, never on two large values.
        peak = float(np.max(relative))
        step = min(1.0, 0.99 / peak) if peak > 0.0 else 1.0
        linear = float(rates @ direction)
        quadratic = float(np.sum((C @ direction) ** 2)) / 2.0
        descent = float(residual @ relative)
        while step > np.finfo(float).eps:
            change = -step * linear + step * step * quadratic - float(np.sum(np.log1p(-step * relative)))
            if change <= -1e-4 * step * descent:
                break
            step /= 2.0
        if step <= np.finfo(float).eps:
            return t, rates
        t = t - step * direction
    return t, slope + C.T @ (C @ (t - u0))


def orthant_envelope(P, r, x_map):
    """Return the :class:`OrthantEnvelope` of ``exp(-x'Px/2 + r'x)`` on ``x >= 0`` around ``x_map``, or ``None``.

    ``None`` when the inputs are not finite, a diagonal entry of ``P`` is not positive, the scaled precision does
    not factor, or no tangent point with positive finite rates is found. ``x_map`` only centres the expansion and
    splits the blocks; the accepted draws follow the target whatever it is.
    """
    P = np.asarray(P, dtype=float)
    r = np.asarray(r, dtype=float).reshape(-1)
    x_map = np.asarray(x_map, dtype=float).reshape(-1)
    diag = np.diagonal(P)
    if not (np.all(np.isfinite(P)) and np.all(diag > 0.0) and np.all(np.isfinite(r)) and np.all(np.isfinite(x_map))):
        return None
    scale = 1.0 / np.sqrt(diag)
    Q = scale[:, None] * P * scale[None, :]
    largest = float(np.max(x_map, initial=0.0))
    positive = x_map > largest * GAUSSIAN_BLOCK_RTOL
    gaussian, exponential = np.flatnonzero(positive), np.flatnonzero(~positive)
    order = np.concatenate((gaussian, exponential))
    try:
        U = np.linalg.cholesky(Q[np.ix_(order, order)]).T
    except np.linalg.LinAlgError:
        return None
    a = gaussian.size
    R, cross, C = U[:a, :a], U[:a, a:], U[a:, a:]
    # Centred at the MAP, which keeps the expansion accurate even when the unconstrained centre lies far outside.
    u0 = x_map[exponential] / scale[exponential]
    derivative = scale * (P @ x_map - r)
    mean0 = x_map[gaussian] / scale[gaussian]
    slope = derivative[exponential]
    if not (np.all(np.isfinite(u0)) and np.all(np.isfinite(derivative))):
        return None
    if a > 0:
        grad = solve_triangular(R, derivative[gaussian], trans="T", lower=False)
        mean0 = mean0 - solve_triangular(R, grad, lower=False)
        slope = slope - cross.T @ grad
    t, rates = np.zeros(u0.size), np.zeros(u0.size)
    if u0.size:
        with np.errstate(all="ignore"):
            t, rates = _tangent_point(C, u0, slope)
        if not (np.all(np.isfinite(rates)) and np.all(rates > 0.0) and np.all(np.isfinite(t))):
            return None
    if not np.all(np.isfinite(mean0)):
        return None
    return OrthantEnvelope(scale, gaussian, exponential, R, cross, C, u0, mean0, t, rates)


def orthant_proposals(model, count, rng):
    """Draw ``count`` proposals; return the accepted ones ``(d, k)`` and their positions among the ``count``.

    Raises
    ------
    RejectionNumericalError
        If a proposal or an accepted draw is not finite.
    """
    rng = np.random.default_rng(rng)
    count = int(count)
    u = rng.standard_exponential((model.rates.size, count)) / model.rates[:, None]
    a = model.gaussian.size
    y = np.zeros((a, count))
    if a:
        # The unconstrained Gaussian conditional of the block given u; a negative coordinate rejects the vector.
        z = rng.standard_normal((a, count)) - model.cross @ (u - model.u0[:, None])
        y = model.mean0[:, None] + solve_triangular(model.R, z, lower=False)
    # A Cholesky squared norm keeps the log weight nonpositive even for an ill-conditioned precision.
    log_weight = -0.5 * np.sum((model.C @ (u - model.t[:, None])) ** 2, axis=0)
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(y)) and not np.any(np.isnan(log_weight))):
        raise RejectionNumericalError("An orthant proposal exceeds the numerical range in scaled coordinates.")
    with np.errstate(divide="ignore"):
        accept = np.all(y >= 0.0, axis=0) & (np.log(rng.random(count)) < log_weight)
    indices = np.flatnonzero(accept)
    X = np.zeros((model.scale.size, indices.size))
    X[model.gaussian] = y[:, indices]
    X[model.exponential] = u[:, indices]
    X *= model.scale[:, None]
    if not np.all(np.isfinite(X)):
        raise RejectionNumericalError("An accepted draw exceeds the numerical range in physical coordinates.")
    return X, indices


def sample_orthant_rejection(model, count, rng, callback=None):
    """Return ``count`` independent draws ``(d, count)`` and the number of proposals that produced them.

    ``callback(i, count)`` is called about 20 times as draws accumulate, and once at the end; raising from it stops
    sampling.

    Raises
    ------
    RejectionStuckError
        After ``MAX_CONSECUTIVE_MISSES`` consecutive proposals without a draw.
    RejectionNumericalError
        As :func:`orthant_proposals`.
    """
    rng = np.random.default_rng(rng)
    count = int(count)
    X = np.zeros((model.scale.size, count))
    kept = proposed = misses = 0
    step = max(1, math.ceil(count / 20))
    while kept < count:
        batch = min(BATCH, max(MIN_BATCH, count - kept), MAX_CONSECUTIVE_MISSES - misses)
        draws, indices = orthant_proposals(model, batch, rng)
        take = min(indices.size, count - kept)
        if take == 0:
            misses += batch
            proposed += batch
            if misses >= MAX_CONSECUTIVE_MISSES:
                raise RejectionStuckError(misses)
            continue
        misses = batch - 1 - int(indices[-1])
        X[:, kept : kept + take] = draws[:, :take]
        before, kept = kept, kept + take
        # Up to the proposal of the last draw kept, in the batch that completes the chain.
        proposed += int(indices[take - 1]) + 1 if kept == count else batch
        if callback is not None:
            for i in range((before // step + 1) * step, kept + 1, step):
                callback(i, count)
            if kept == count and count % step:
                callback(count, count)
    return X, proposed
