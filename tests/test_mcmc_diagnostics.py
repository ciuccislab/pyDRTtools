"""Rank-normalised split R-hat, bulk/tail ESS and quantile MCSE on chains with known answers."""

import numpy as np
import pytest
from scipy.stats import norm

from pyDRTtools import mcmc_diagnostics as mc


def _ar1(rho, chains=4, coords=16, n=8000, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((chains, coords, n))
    x = np.empty_like(e)
    x[..., 0] = e[..., 0]
    for t in range(1, n):
        x[..., t] = rho * x[..., t - 1] + np.sqrt(1 - rho**2) * e[..., t]
    return x


def test_independent_chains_converge_with_full_ess():
    draws = np.random.default_rng(1).standard_normal((4, 5, 2000))
    assert np.all(mc.rhat(draws) < 1.01)
    np.testing.assert_allclose(mc.ess_bulk(draws), 8000, rtol=0.15)
    np.testing.assert_allclose(mc.ess_tail(draws), 8000, rtol=0.25)


@pytest.mark.parametrize("rho", [0.5, 0.9])
def test_ar1_ess_matches_the_integrated_autocorrelation_time(rho):
    draws = _ar1(rho)
    expected = draws.shape[0] * draws.shape[2] * (1 - rho) / (1 + rho)
    assert np.median(mc.ess_bulk(draws)) == pytest.approx(expected, rel=0.15)
    assert np.all(mc.rhat(draws) < 1.01)


def test_disagreeing_or_stuck_chains_are_flagged():
    draws = np.random.default_rng(2).standard_normal((4, 2, 1000))
    draws[0, 0] += 3.0
    draws[:, 1] = 1.0
    r = mc.rhat(draws)
    assert r[0] > 1.1
    assert np.isinf(r[1])


def test_a_trend_shared_by_every_chain_is_caught_only_by_splitting():
    n = 1000
    draws = np.random.default_rng(4).standard_normal((4, 3, n)) + np.linspace(-2.0, 2.0, n)
    within = draws.var(axis=2, ddof=1).mean(axis=0)
    between_over_n = draws.mean(axis=2).var(axis=0, ddof=1)
    unsplit = np.sqrt(((n - 1) / n * within + between_over_n) / within)
    assert np.all(unsplit < 1.01)
    assert np.all(mc.rhat(draws) > 1.1)


def test_tail_ess_is_the_smallest_indicator_ess_of_the_requested_quantiles():
    draws = _ar1(0.5, coords=4, n=2000)
    single = {p: mc.ess_tail(draws, (p,)) for p in (0.005, 0.05, 0.95, 0.995)}
    np.testing.assert_array_equal(mc.ess_tail(draws), np.minimum(single[0.05], single[0.95]))
    np.testing.assert_array_equal(mc.ess_tail(draws, tuple(single)), np.min(list(single.values()), axis=0))


@pytest.mark.parametrize("p", [0.005, 0.5, 0.995])
def test_quantile_mcse_matches_iid_theory(p):
    draws = np.random.default_rng(3).standard_normal((4, 16, 25_000))
    expected = np.sqrt(p * (1 - p) / (4 * 25_000)) / norm.pdf(norm.ppf(p))
    assert np.median(mc.quantile_mcse(draws, p)) == pytest.approx(expected, rel=0.15)
