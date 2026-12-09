"""Coordinate Gibbs sampler for the positive-orthant truncated Gaussian."""

import gibbs
import numpy as np
import pytest
from scipy.stats import truncnorm


@pytest.mark.parametrize("a", [-3.0, 0.5, 9.0, 30.0])
def test_one_dimensional_draws_match_the_truncated_normal(a):
    # N(-a, 1) restricted to x >= 0 is z - a with z a standard normal truncated to z >= a
    draws = (
        gibbs.sample_positive_gibbs(np.eye(1), np.array([-a]), np.ones(1), 20_000, rng=np.random.default_rng(0))[0] + a
    )
    reference = truncnorm(a, np.inf)
    assert draws.min() >= a
    assert abs(draws.mean() - reference.mean()) < 5 * reference.std() / np.sqrt(draws.size)
    assert draws.std() == pytest.approx(reference.std(), rel=0.05)


def test_two_dimensional_moments_match_rejection_sampling():
    cov = np.array([[1.0, 0.6], [0.6, 2.0]])
    mean = np.array([0.2, -0.5])
    Q = np.linalg.inv(cov)
    draws = gibbs.sample_positive_gibbs(Q, Q @ mean, np.ones(2), 40_000, rng=np.random.default_rng(1)).T
    ref = np.random.default_rng(2).multivariate_normal(mean, cov, size=1_000_000)
    ref = ref[np.all(ref >= 0.0, axis=1)]
    assert np.all(draws >= 0.0)
    np.testing.assert_allclose(draws.mean(axis=0), ref.mean(axis=0), rtol=0.03)
    np.testing.assert_allclose(np.cov(draws.T), np.cov(ref.T), rtol=0.06, atol=0.01)


def test_seeded_runs_repeat_and_callback_stops():
    Q, r = np.eye(3), np.zeros(3)
    a = gibbs.sample_positive_gibbs(Q, r, np.ones(3), 50, rng=np.random.default_rng(4))
    b = gibbs.sample_positive_gibbs(Q, r, np.ones(3), 50, rng=np.random.default_rng(4))
    assert np.array_equal(a, b)

    def stop(i, n):
        if i == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        gibbs.sample_positive_gibbs(Q, r, np.ones(3), 50, rng=np.random.default_rng(4), callback=stop)


def test_nonpositive_precision_diagonal_raises():
    with pytest.raises(ValueError):
        gibbs.sample_positive_gibbs(np.diag([1.0, 0.0]), np.zeros(2), np.ones(2), 5, rng=np.random.default_rng(0))


@pytest.mark.parametrize("a", [1e8, 3.3e8])
def test_the_deep_tail_keeps_the_excess_over_a_far_bound(a):
    # The excess over a is Exp(alpha) up to the rejection step; a + excess loses it to rounding at these a.
    rng = np.random.default_rng(5)
    excess = np.array([gibbs._draw_lower_truncated_standard_normal(a, rng)[1] for _ in range(4000)])
    alpha = 0.5 * (a + np.hypot(a, 2.0))
    assert np.all(excess >= 0.0)
    assert abs(excess.mean() - 1.0 / alpha) < 5 * excess.std() / np.sqrt(excess.size)


def test_a_far_positive_bound_gives_nonnegative_moving_draws():
    sd, mean = 3e-9, -1.0
    Q = np.array([[1.0 / sd**2]])
    draws = gibbs.sample_positive_gibbs(Q, Q @ np.array([mean]), np.zeros(1), 200, rng=np.random.default_rng(1))[0]
    assert np.all(draws >= 0.0) and np.ptp(draws) > 0.0
