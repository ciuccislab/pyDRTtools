"""Coordinate-wise Gibbs sampler for a Gaussian truncated to the positive orthant."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri

from pyDRTtools.linalg_utils import symmetrize

MAX_DRAW_ATTEMPTS = 10_000


def _draw_lower_truncated_standard_normal(a, rng):
    """Draw N(0, 1) truncated to ``[a, inf)``: inverse survival function, Robert (1995) rejection for ``a >= 8``.

    Returns ``(x, excess)``. Below 8, ``x`` is the draw and ``excess`` is None. In the deep tail
    ``excess = x - a >= 0`` is drawn directly, since ``a + excess`` loses it to rounding once
    ``a`` is about 1e8; ``x`` is then ``a + excess``.
    """
    if a < 8.0:
        u = rng.uniform(0.0, ndtr(-a))
        return -ndtri(max(u, np.finfo(float).tiny)), None
    root = np.hypot(a, 2.0)
    alpha = 0.5 * (a + root)
    # alpha - a, without the cancellation of the difference
    alpha_minus_a = 2.0 / (root + a)
    for _ in range(MAX_DRAW_ATTEMPTS):
        excess = rng.exponential(1.0 / alpha)
        if rng.uniform() <= np.exp(-0.5 * (excess - alpha_minus_a) ** 2):
            return float(a + excess), float(excess)
    raise FloatingPointError(f"deep-tail truncated-normal sampler exhausted {MAX_DRAW_ATTEMPTS} attempts.")


def sample_positive_gibbs(Q, r, x0, n_samples, *, rng, callback=None):
    """Sample ``N(Q^-1 r, Q^-1)`` truncated to ``x >= 0`` by random-scan Gibbs sweeps.

    The full conditional of ``x_i`` is a normal with variance ``1/Q_ii`` and
    mean ``(r_i - Q_i,-i x_-i) / Q_ii``, truncated to ``[0, inf)``.

    Parameters
    ----------
    Q : (d, d) array_like
        Precision matrix with a positive diagonal.
    r : (d,) array_like
        Natural parameter ``Q @ mean``.
    x0 : (d,) array_like
        Starting point; negative entries are clipped to zero.
    n_samples : int
        Number of stored sweeps.
    rng : numpy.random.Generator
        Random source.
    callback : callable, optional
        Called as ``callback(i, n_samples)`` after each stored sweep; raising
        from it stops sampling.

    Returns
    -------
    numpy.ndarray
        Samples with shape ``(d, n_samples)``.
    """
    Q = np.ascontiguousarray(symmetrize(Q))
    q_diag = np.diag(Q)
    if not np.all(np.isfinite(q_diag)) or np.any(q_diag <= 0.0):
        raise ValueError("Gibbs sampling requires a strictly positive, finite precision diagonal.")
    r = np.asarray(r, dtype=float)
    x = np.maximum(np.asarray(x0, dtype=float), 0.0)
    d = x.size
    Qx = Q @ x
    sd = np.sqrt(1.0 / q_diag)
    kept = np.empty((d, int(n_samples)))
    for sample in range(int(n_samples)):
        for i in rng.permutation(d):
            old = x[i]
            mean_i = (r[i] - (Qx[i] - q_diag[i] * old)) / q_diag[i]
            z, excess = _draw_lower_truncated_standard_normal(-mean_i / sd[i], rng)
            # mean_i + sd_i * (a + excess) is sd_i * excess; the clip absorbs rounding only.
            new = max(mean_i + sd[i] * z if excess is None else sd[i] * excess, 0.0)
            x[i] = new
            # Q is symmetric, so row i is column i and is contiguous.
            Qx += Q[i] * (new - old)
        kept[:, sample] = x
        if callback is not None:
            callback(sample + 1, int(n_samples))
    return kept
