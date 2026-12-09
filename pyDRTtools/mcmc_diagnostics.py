"""Multi-chain MCMC convergence diagnostics.

Rank-normalised split R-hat, bulk and tail effective sample sizes and the
Monte Carlo standard error of quantiles, following A. Vehtari, A. Gelman,
D. Simpson, B. Carpenter, P.-C. Buerkner, Rank-normalization, folding, and
localization: an improved R-hat for assessing convergence of MCMC, Bayesian
Analysis 16 (2021) 667-718.

Every function takes draws shaped ``(chain, coordinate, draw)`` and returns one
value per coordinate.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri


def _split(draws):
    """Return split chains shaped ``(coordinate, 2 * chain, draw // 2)``."""
    draws = np.asarray(draws, dtype=float)
    half = draws.shape[2] // 2
    split = np.concatenate((draws[:, :, :half], draws[:, :, draws.shape[2] - half :]), axis=0)
    return split.transpose(1, 0, 2)


def _rank_normalize(z):
    """Blom rank-to-normal transform over all chains of each coordinate."""
    from scipy.stats import rankdata  # scipy.stats takes about 0.3 s to import

    ranks = rankdata(z.reshape(z.shape[0], -1), method="average", axis=1)
    return ndtri((ranks - 0.375) / (ranks.shape[1] + 0.25)).reshape(z.shape)


def _variances(z):
    """Return the within-chain variance and the pooled variance estimate."""
    n = z.shape[2]
    within = z.var(axis=2, ddof=1).mean(axis=1)
    between_over_n = z.mean(axis=2).var(axis=1, ddof=1)
    return within, (n - 1) / n * within + between_over_n


def _rhat(z):
    with np.errstate(divide="ignore", invalid="ignore"):
        within, pooled = _variances(z)
        out = np.sqrt(pooled / within)
    out[~(within > 0.0)] = np.inf
    return out


def _ess(z):
    """Geyer initial-monotone-sequence ESS of split chains ``z``, as in Vehtari et al. (2021), capped at the draw count."""
    n_coord, m, n = z.shape
    out = np.zeros(n_coord)
    with np.errstate(divide="ignore", invalid="ignore"):
        within, pooled = _variances(z)
    valid = np.isfinite(pooled) & (pooled > 0.0)
    if n < 3 or not valid.any():
        return out
    zv = z[valid]
    centered = zv - zv.mean(axis=2, keepdims=True)
    size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=size, axis=2)
    acov = np.fft.irfft(spectrum * spectrum.conj(), n=size, axis=2)[:, :, :n] / n
    rho = 1.0 - (within[valid, None] - acov.mean(axis=1)) / pooled[valid, None]
    rho[:, 0] = 1.0
    pairs = rho[:, : 2 * (n // 2)].reshape(rho.shape[0], -1, 2).sum(axis=2)
    positive = np.logical_and.accumulate(pairs > 0.0, axis=1)
    monotone = np.minimum.accumulate(np.where(positive, pairs, 0.0), axis=1)
    tau = -1.0 + 2.0 * np.sum(np.where(positive, monotone, 0.0), axis=1)
    total = float(m * n)
    out[valid] = np.where(tau > 0.0, np.minimum(total / np.where(tau > 0.0, tau, 1.0), total), total)
    return out


def rhat(draws):
    """Rank-normalised split R-hat, the larger of the bulk and folded values; ``inf`` if a coordinate never moves."""
    z = _split(draws)
    folded = np.abs(z - np.median(z, axis=(1, 2), keepdims=True))
    return np.maximum(_rhat(_rank_normalize(z)), _rhat(_rank_normalize(folded)))


def ess_bulk(draws):
    """Bulk effective sample size of rank-normalised split chains."""
    return _ess(_rank_normalize(_split(draws)))


def _indicator_ess(draws, prob):
    """ESS of the indicator ``draw <= quantile(prob)`` and the pooled draws of each coordinate."""
    draws = np.asarray(draws, dtype=float)
    pooled = np.moveaxis(draws, 1, 0).reshape(draws.shape[1], -1)
    q = np.quantile(pooled, prob, axis=1)
    return _ess(_split(draws <= q[None, :, None])), pooled


def ess_tail(draws, probs=(0.05, 0.95)):
    """Tail effective sample size: the smallest indicator ESS at the ``probs`` quantiles (Vehtari's 5% and 95%)."""
    return np.min([_indicator_ess(draws, prob)[0] for prob in probs], axis=0)


def quantile_mcse(draws, prob):
    """Monte Carlo standard error of the ``prob`` quantile of each coordinate; ``inf`` where the ESS is zero.

    The probability-scale error ``sqrt(p (1 - p) / ESS)`` of the indicator at
    the quantile is mapped back through the empirical quantile function.
    """
    ess, pooled = _indicator_ess(draws, prob)
    with np.errstate(divide="ignore"):
        se = np.sqrt(prob * (1.0 - prob) / ess)
    out = np.full(ess.shape, np.inf)
    for i in np.flatnonzero(np.isfinite(se)):
        lo, hi = np.quantile(pooled[i], (max(prob - se[i], 0.0), min(prob + se[i], 1.0)))
        out[i] = 0.5 * (hi - lo)
    return out
