"""Exact Hamiltonian Monte Carlo for Gaussians truncated to the positive orthant.

Reference: A. Pakman, L. Paninski, Exact Hamiltonian Monte Carlo for truncated
multivariate Gaussians, J. Comput. Graph. Stat. 23 (2014) 518-542
(https://doi.org/10.48550/arXiv.1208.4118). The loop follows the authors'
MATLAB ``HMC_exact.m``; it runs in the original coordinates, as explained below.

In the whitened frame the flow is the rotation ``X(t) = a sin t + b cos t`` and
the walls are the hyperplanes ``X_k = 0``. With a factor ``S`` of the
covariance (``S @ S.T = Sigma``) the whitened wall products equal ``S a``, so
the particle is moved in the original coordinates (relative to the mean)
instead: a reflection off wall ``k`` becomes ``v - 2 v_k / Sigma_kk Sigma[k]``.
The constraint values then never pass through ``S^-1``, which keeps the badly
conditioned DRT posteriors (condition numbers up to about 1e10) feasible to
roundoff.
"""

import math

import numpy as np
from scipy.linalg import solve_triangular

from .exceptions import SolverError
from .linalg_utils import cholesky
from .options import DEFAULT_MAX_BOUNCES, DEFAULT_TRAJECTORY_TIME

# Relative tolerance for a constraint value at a wall event; a trajectory that
# drifts below it is rejected (a self-transition), never a silently accepted state.
_CONSTRAINT_TOL = 1e-10

# A sampler that accepts at least half its trajectories rejects 20 in a row
# with probability <= 0.5**20 < 1e-6, so 20 straight rejections from the start
# mean the chain cannot move. At ~0.14 s per capped trajectory this fails in
# ~3 s rather than after minutes of capped trajectories.
STUCK_AFTER = 20

# Warmup halves the trajectory time after this many consecutive rejections, down to MIN_TRAJECTORY_TIME.
ADAPT_AFTER = 10
MIN_TRAJECTORY_TIME = math.pi / 64.0

# The mixing check of a chain (``mixing_check``): after its first MIXING_CHECK_AFTER trajectories (all of them in a
# shorter chain), a chain of which more than half reached the reflection cap, or fewer than MIXING_MIN_MOVES per 100
# moved, stops. Such a chain would hardly mix, at the full cost of the cap for most transitions: on a sharp single-RC
# spectrum at a small lambda, 4 x 750 such transitions (cap 10 000) give R-hat 2.56 and a bulk ESS of 5. MATLAB
# DRTtools checks after 100 as well.
MIXING_CHECK_AFTER = 100
MIXING_MIN_MOVES = 5


def minimum_moves(trajectories):
    """Number of moves the mixing check requires, including for a short chain."""
    return max(1, math.ceil(MIXING_MIN_MOVES * trajectories / MIXING_CHECK_AFTER))


class HMCSamplingError(SolverError):
    """The exact HMC sampler failed."""


class HMCStuckError(HMCSamplingError):
    """The first ``trajectories`` trajectories were all rejected, at the shortest trajectory time warmup allows."""

    def __init__(self, trajectories, max_bounces, capped=0):
        super().__init__(
            f"The first {trajectories} HMC trajectories were all rejected: each needed more than {max_bounces} "
            "reflections or was carried through a wall by roundoff."
        )
        self.trajectories, self.max_bounces = trajectories, max_bounces
        self.capped = capped

    def __reduce__(self):
        # Rebuild from the attributes so the error survives a worker process.
        return type(self), (self.trajectories, self.max_bounces, self.capped)


class HMCMixingError(HMCStuckError):
    """Of the first ``trajectories`` trajectories, more than half reached the reflection cap or too few moved."""

    def __init__(self, trajectories, max_bounces, capped, accepted):
        HMCSamplingError.__init__(
            self,
            f"Of the first {trajectories} HMC trajectories, {capped} needed more than {max_bounces} reflections "
            f"and {accepted} moved the chain.",
        )
        self.trajectories, self.max_bounces, self.capped, self.accepted = trajectories, max_bounces, capped, accepted

    def __reduce__(self):
        return type(self), (self.trajectories, self.max_bounces, self.capped, self.accepted)


def _factor(Q):
    """Return ``(S, Sigma, factorization)`` with ``S @ S.T = Sigma = Q^-1``."""
    fac = cholesky(Q, name="HMC precision", equilibrate=True)
    L, d = fac.factor, fac.scale  # D Q D = L L', D = diag(d)
    S = d[:, None] * solve_triangular(L, np.eye(d.size), lower=True).T
    return S, S @ S.T, fac


def _trajectory(Sigma, Sigma_kk, g, b, a, T, max_bounces):
    """Move deviation ``b`` with velocity ``a`` for time ``T``; return ``(b_end, bounces)``.

    The walls are ``b + g >= 0``: the wall products of ``a`` and ``b`` are their components. ``b_end`` is
    None at the bounce cap and when roundoff has carried the particle through a wall; the caller then
    keeps the current state (a self-transition). Retrying with a fresh momentum instead would bias the chain.
    """
    abs_g = np.abs(g)
    tt, bounces = 0.0, 0
    while True:
        U = np.hypot(a, b)
        c = b + g
        if c.min() < 0.0 and np.any(c < -_CONSTRAINT_TOL * (U + abs_g)):
            return None, bounces
        mt, j = T - tt, -1
        # c(t) = a sin t + b cos t + g = U cos(t - phi) + g, phi = atan2(a, b),
        # reaches zero only if |g| < U. Of its two roots the exit, where c
        # decreases, is t = phi + acos(-g/U), in [0, 2 pi] for a >= 0. A wall
        # being left (a < 0) is exited within [0, pi), so a negative value means
        # it is already reached: clamp to 0, never wrap it to 2 pi.
        k = np.flatnonzero(abs_g < U)
        while k.size:
            ak, bk = a[k], b[k]
            roots = np.maximum(np.arctan2(ak, bk) + np.arccos(-g[k] / U[k]), 0.0)
            p = int(np.argmin(roots))
            if roots[p] >= mt:
                break
            # Confirm the exit direction; a roundoff-level tangent is no hit.
            if ak[p] * math.cos(roots[p]) - bk[p] * math.sin(roots[p]) < 0.0:
                mt, j = float(roots[p]), int(k[p])
                break
            k = np.delete(k, p)
        cos_t, sin_t = math.cos(mt), math.sin(mt)
        a, b = a * cos_t - b * sin_t, a * sin_t + b * cos_t
        tt += mt
        if j < 0:
            return b, bounces
        if bounces == max_bounces:
            return None, bounces
        a = a - (2.0 * a[j] / Sigma_kk[j]) * Sigma[j]
        bounces += 1


def generate_tmg(
    Q,
    r,
    initial_X,
    L=1,
    *,
    rng=None,
    trajectory_time=DEFAULT_TRAJECTORY_TIME,
    max_bounces=DEFAULT_MAX_BOUNCES,
    callback=None,
    stuck_after=None,
    burn_in: int = 0,
    random_time: bool = False,
    mixing_check: bool = False,
):
    """Sample the Gaussian ``exp(-X' Q X / 2 + r' X)`` truncated to ``X >= 0`` with exact HMC.

    Parameters
    ----------
    Q : (d, d) array_like
        Precision. A bounded diagonal jitter is added when it is not
        numerically positive definite.
    r : (d,) array_like
        Linear term of the log-density; the untruncated mean is ``Q^-1 r``.
    initial_X : (d,) array_like
        Strictly positive starting point.
    L : int, default=1
        Number of stored states, one per trajectory; the start is not stored.
    rng : numpy.random.Generator or int, optional
        Random source.
    trajectory_time : float, default=pi/2
        Travel time of each trajectory; warmup may shorten it (``burn_in``).
        With ``random_time`` it is the upper end of the drawn times.
    max_bounces : int, default=10000
        Reflections allowed per trajectory. A trajectory needing more, or one
        that roundoff carries through a wall, is rejected and the current state
        is stored again. The reflection count is invariant under time reversal,
        so this Metropolis self-transition keeps the target exact.
    callback : callable, optional
        Called as ``callback(i, L)`` after the ``i``-th stored state; raising
        from it stops sampling.
    stuck_after : int, optional
        Raise :class:`HMCStuckError` when no trajectory was accepted and the
        last ``stuck_after`` were rejected at the shortest trajectory time that
        warmup allows.
    burn_in : int, default=0
        Warmup trajectories. During warmup, every ``ADAPT_AFTER`` consecutive
        rejections halve the trajectory time, down to ``MIN_TRAJECTORY_TIME``.
        From draw ``burn_in`` on the time is frozen, so the retained draws come
        from a time-homogeneous reversible chain.
    random_time : {False, True, "auto"}, default=False
        ``True`` draws the travel time of each trajectory uniformly from
        ``(0, trajectory_time]``, independently of the state, so the target is
        unchanged. Shorter trajectories reflect less: on posteriors whose mean
        lies outside the orthant, with many nearly parallel walls, this about
        halves the reflections and moves chains that the fixed time leaves
        stuck; on an ordinary posterior it correlates successive draws more
        than the fixed pi/2. ``"auto"`` keeps the fixed time until a warmup
        trajectory reaches ``max_bounces``, and draws it from then on; the
        choice is frozen with the time after ``burn_in``. The time is drawn
        after the momentum, from the same ``rng``.
    mixing_check : bool, default=False
        After the first ``MIXING_CHECK_AFTER`` trajectories (after all ``L``
        if there are fewer), raise :class:`HMCMixingError` when more than half
        of them reached ``max_bounces`` or fewer than ``MIXING_MIN_MOVES`` per
        100 (at least one) moved the chain.

    Returns
    -------
    Xs : (d, L) numpy.ndarray
        Samples, one per column.
    stats : dict
        ``accepted``, ``self_transitions`` (of which ``drift_rejections`` were
        rejected for roundoff through a wall and ``capped`` reached
        ``max_bounces``), ``total_bounces``,
        ``relative_jitter``, the post-warmup ``trajectory_time`` and
        ``random_time``, whether the retained draws drew their travel time.

    Raises
    ------
    ValueError
        If the inputs are inconsistent or ``initial_X`` is not strictly positive.
    HMCStuckError
        If the chain cannot move (``stuck_after``).
    HMCMixingError
        If the chain hardly moves (``mixing_check``); a subclass of :class:`HMCStuckError`.
    """
    rng = np.random.default_rng(rng)
    x0 = np.asarray(initial_X, dtype=float).reshape(-1)
    d = x0.size
    if np.shape(Q) != (d, d) or np.size(r) != d:
        raise ValueError("generate_tmg: Q, r and initial_X have inconsistent shapes.")
    if not (np.isfinite(trajectory_time) and trajectory_time > 0.0):
        raise ValueError(f"trajectory_time must be positive and finite; got {trajectory_time!r}.")
    if not np.all(x0 > 0.0):
        raise ValueError("Inconsistent initial condition: initial_X is not strictly positive.")

    S, Sigma, fac = _factor(Q)
    mu = fac.solve(np.asarray(r, dtype=float).reshape(-1))
    g = mu  # the walls X >= 0 on the deviation b = X - mu are b + mu >= 0
    Sigma_kk = np.diagonal(Sigma).copy()  # squared norms of the whitened wall normals
    b = x0 - mu
    Xs = np.empty((d, int(L)))
    stats = {
        "accepted": 0,
        "self_transitions": 0,
        "drift_rejections": 0,
        "capped": 0,
        "total_bounces": 0,
        "relative_jitter": float(fac.repair),
    }
    T = float(trajectory_time)
    # The mixing check looks at the first MIXING_CHECK_AFTER trajectories, or at all of a shorter chain.
    check_at = min(MIXING_CHECK_AFTER, int(L))
    min_moves = minimum_moves(check_at)
    # Consecutive rejections since the last acceptance or change of T.
    rejected = 0
    if random_time not in (False, True, "auto"):
        raise ValueError(f"random_time must be False, True or 'auto'; got {random_time!r}.")
    drawn = not isinstance(random_time, str) and bool(random_time)
    for i in range(int(L)):
        velocity = S @ rng.standard_normal(d)
        # 1 - U lies in (0, 1]: a zero time would be a self-transition that costs a draw.
        travel = T * (1.0 - rng.random()) if drawn else T
        end, bounces = _trajectory(Sigma, Sigma_kk, g, b, velocity, travel, max_bounces)
        stats["total_bounces"] += bounces
        if end is not None and np.any(end + g < -_CONSTRAINT_TOL * (np.abs(end) + np.abs(g))):
            end = None
            stats["drift_rejections"] += 1
        elif end is None and bounces < max_bounces:
            stats["drift_rejections"] += 1
        elif end is None:
            stats["capped"] += 1
            # "auto": the first capped warmup trajectory switches to drawn times, for good.
            drawn = drawn or (random_time == "auto" and i < burn_in)
        if end is None:
            stats["self_transitions"] += 1
            rejected += 1
        else:
            b = end
            stats["accepted"] += 1
            rejected = 0
        Xs[:, i] = b
        if callback is not None:
            callback(i + 1, int(L))
        adaptable = i < burn_in and T > MIN_TRAJECTORY_TIME
        if adaptable and rejected == ADAPT_AFTER:
            T, rejected = max(0.5 * T, MIN_TRAJECTORY_TIME), 0
        elif not adaptable and stuck_after is not None and stats["accepted"] == 0 and rejected >= stuck_after:
            raise HMCStuckError(i + 1, max_bounces, stats["capped"])
        if mixing_check and i + 1 == check_at and (2 * stats["capped"] > check_at or stats["accepted"] < min_moves):
            raise HMCMixingError(i + 1, max_bounces, stats["capped"], stats["accepted"])
    stats["trajectory_time"], stats["random_time"] = T, drawn
    # Accepted states may sit up to _CONSTRAINT_TOL below a wall; no sample is negative.
    return np.maximum(Xs + mu[:, None], 0.0), stats
