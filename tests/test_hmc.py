"""Exact positive-orthant HMC: correctness against rejection sampling and sampler semantics."""

import numpy as np
import pytest

from pyDRTtools import hmc

COV = np.array([[1.0, 0.8], [0.8, 1.5]])
MEAN = np.array([-0.3, 0.4])
Q = np.linalg.inv(COV)
R = np.linalg.solve(COV, MEAN)
X0 = np.array([0.5, 0.5])


def _rejection_reference(mean, cov, n=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.multivariate_normal(mean, cov, size=n)
    return x[np.all(x >= 0.0, axis=1)]


def _check_moments(draws, ref):
    # Exact HMC draws are close to independent here, so a 5-sigma iid bound is generous.
    se = ref.std(axis=0) / np.sqrt(draws.shape[0])
    np.testing.assert_array_less(np.abs(draws.mean(axis=0) - ref.mean(axis=0)), 5 * se)
    np.testing.assert_allclose(np.cov(draws.T), np.cov(ref.T), rtol=0.05, atol=0.01)


def test_two_dimensional_moments_match_rejection_sampling():
    Xs, stats = hmc.generate_tmg(Q, R, X0, L=20_000, rng=1)
    assert Xs.shape == (2, 20_000)
    assert np.all(Xs >= 0.0)
    assert stats["accepted"] == 20_000 and stats["self_transitions"] == 0
    _check_moments(Xs.T, _rejection_reference(MEAN, COV))


def test_three_dimensional_moments_match_rejection_sampling_with_a_mean_outside_the_orthant():
    cov = np.array([[1.0, -0.5, 0.2], [-0.5, 2.0, 0.6], [0.2, 0.6, 0.8]])
    mean = np.array([0.5, -0.8, 0.3])
    Xs, stats = hmc.generate_tmg(np.linalg.inv(cov), np.linalg.solve(cov, mean), np.ones(3), L=20_000, rng=2)
    assert np.all(Xs >= 0.0) and stats["total_bounces"] > 0
    _check_moments(Xs.T, _rejection_reference(mean, cov))


def test_infeasible_start_and_bad_shapes_raise():
    with pytest.raises(ValueError):
        hmc.generate_tmg(Q, R, np.array([-0.1, 0.5]))
    with pytest.raises(ValueError):
        hmc.generate_tmg(Q, R, np.array([0.0, 0.5]))
    with pytest.raises(ValueError):
        hmc.generate_tmg(Q, R, np.array([0.5, 0.5, 0.5]))
    with pytest.raises(ValueError):
        hmc.generate_tmg(Q, R[:1], X0)
    with pytest.raises(ValueError):
        hmc.generate_tmg(Q, R, X0, trajectory_time=0.0)


def test_bounce_cap_is_a_self_transition():
    # A deep negative mean makes nearly every trajectory hit a wall; with no
    # reflections allowed each such trajectory must leave the state unchanged.
    Xs, stats = hmc.generate_tmg(np.eye(2), np.array([-3.0, -3.0]), X0, L=50, rng=0, max_bounces=0)
    assert stats["accepted"] + stats["self_transitions"] == 50
    assert stats["self_transitions"] > 40 and stats["total_bounces"] == 0
    previous = np.column_stack([X0, Xs[:, :-1]])
    repeats = np.all(Xs == previous, axis=0)
    assert repeats.sum() == stats["self_transitions"]
    assert np.all(Xs > 0.0)


def test_seeded_runs_repeat_and_generator_is_used():
    a, _ = hmc.generate_tmg(Q, R, X0, L=100, rng=np.random.default_rng(5))
    b, _ = hmc.generate_tmg(Q, R, X0, L=100, rng=5)
    c, _ = hmc.generate_tmg(Q, R, X0, L=100, rng=6)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_callback_stops_sampling():
    calls = []

    def callback(i, n):
        calls.append(i)
        if i == 3:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        hmc.generate_tmg(Q, R, X0, L=100, rng=0, callback=callback)
    assert calls == [1, 2, 3]


def test_a_chain_that_rejects_its_first_trajectories_stops_early():
    # A mean far outside the orthant makes every trajectory need more than one reflection.
    calls = []

    def callback(i, n):
        calls.append(i)

    with pytest.raises(hmc.HMCSamplingError) as info:
        hmc.generate_tmg(
            np.eye(2),
            np.array([-50.0, -50.0]),
            X0,
            L=100,
            rng=0,
            max_bounces=1,
            callback=callback,
            stuck_after=5,
        )
    assert isinstance(info.value, hmc.HMCStuckError)
    assert calls == [1, 2, 3, 4, 5]
    assert info.value.trajectories == 5 and info.value.max_bounces == 1


def test_roundoff_through_a_wall_is_a_self_transition_not_an_error():
    # A deviation 1e-6 past its wall is far beyond the constraint tolerance: the trajectory is rejected.
    end, bounces = hmc._trajectory(np.eye(1), np.ones(1), np.ones(1), np.array([-1.0 - 1e-6]), np.ones(1), 1.0, 10)
    assert end is None and bounces == 0


def test_a_trajectory_ending_past_a_wall_keeps_the_current_state(monkeypatch):
    trajectory = hmc._trajectory
    calls = []

    def drifting(Sigma, Sigma_kk, g, b, a, T, max_bounces):
        calls.append(None)
        end, bounces = trajectory(Sigma, Sigma_kk, g, b, a, T, max_bounces)
        return (end if len(calls) % 2 else -g - 1e-3), bounces  # every second end lies 1e-3 past all walls

    monkeypatch.setattr(hmc, "_trajectory", drifting)
    Xs, stats = hmc.generate_tmg(Q, R, X0, L=40, rng=0)
    assert stats["self_transitions"] == stats["drift_rejections"] == 20 and stats["accepted"] == 20
    np.testing.assert_array_equal(Xs[:, 1::2], Xs[:, 0::2])
    assert np.all(Xs >= 0.0)


def test_samples_are_never_negative_even_within_the_constraint_tolerance(monkeypatch):
    trajectory = hmc._trajectory

    def at_the_tolerance(Sigma, Sigma_kk, g, b, a, T, max_bounces):
        end, bounces = trajectory(Sigma, Sigma_kk, g, b, a, T, max_bounces)
        if end is not None:
            end[0] = -g[0] - 1e-14  # roundoff just below the first wall, within the tolerance
        return end, bounces

    monkeypatch.setattr(hmc, "_trajectory", at_the_tolerance)
    Xs, stats = hmc.generate_tmg(Q, R, X0, L=50, rng=0)
    assert stats["accepted"] == 50 and stats["drift_rejections"] == 0
    assert np.all(Xs >= 0.0) and np.all(Xs[0] == 0.0)


def test_warmup_shortens_the_trajectory_time_and_then_freezes_it():
    # A deep negative mean and one reflection per trajectory: pi/2 trajectories are rejected, shorter ones move.
    kwargs = dict(Q=np.eye(2), r=np.array([-50.0, -50.0]), initial_X=X0, rng=3, max_bounces=1, burn_in=100)
    warm, warm_stats = hmc.generate_tmg(L=100, **kwargs)
    full, full_stats = hmc.generate_tmg(L=300, **kwargs)
    assert hmc.MIN_TRAJECTORY_TIME <= warm_stats["trajectory_time"] < np.pi / 2
    assert full_stats["trajectory_time"] == warm_stats["trajectory_time"]  # no change after warmup
    np.testing.assert_array_equal(full[:, :100], warm)
    assert full_stats["accepted"] > 0 and np.all(full >= 0.0)


def test_without_warmup_the_trajectory_time_is_fixed():
    _, stats = hmc.generate_tmg(np.eye(2), np.array([-50.0, -50.0]), X0, L=60, rng=3, max_bounces=1)
    assert stats["trajectory_time"] == np.pi / 2


def test_a_chain_stuck_at_the_shortest_trajectory_time_stops():
    # No reflection allowed and a start next to both walls of a deep negative mean: every trajectory is rejected.
    calls = []
    with pytest.raises(hmc.HMCStuckError) as info:
        hmc.generate_tmg(
            np.eye(2), np.array([-1e4, -1e4]), np.array([1e-9, 1e-9]), L=500, rng=0, max_bounces=0,
            burn_in=400, stuck_after=20, callback=lambda i, n: calls.append(i),
        )  # fmt: skip
    # Five halvings from pi/2 to pi/64, ten rejections each, then the stuck window of 20 at pi/64.
    halvings = round(np.log2((np.pi / 2) / hmc.MIN_TRAJECTORY_TIME))
    assert info.value.trajectories == len(calls) == halvings * hmc.ADAPT_AFTER + 20


def test_nearly_singular_precision_gets_bounded_jitter():
    Q_singular = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-17]])
    Xs, stats = hmc.generate_tmg(Q_singular, np.zeros(2), np.array([0.1, 0.1]), L=5, rng=0)
    assert 0.0 < stats["relative_jitter"] < 1e-3
    assert np.all(np.isfinite(Xs)) and np.all(Xs >= 0.0)


# --------------------------------------------------------------------------- random travel time and mixing check


def test_random_travel_time_keeps_the_moments_of_the_truncated_gaussian():
    """A travel time drawn independently of the state leaves the target unchanged (MATLAB DRTtools too)."""
    cov = np.array([[1.0, -0.5, 0.2], [-0.5, 2.0, 0.6], [0.2, 0.6, 0.8]])
    mean = np.array([0.5, -0.8, 0.3])
    Xs, stats = hmc.generate_tmg(np.linalg.inv(cov), np.linalg.solve(cov, mean), np.ones(3), L=20_000, rng=2,
                                 random_time=True)  # fmt: skip
    assert np.all(Xs >= 0.0) and stats["accepted"] == 20_000 and stats["capped"] == 0
    # Short trajectories correlate successive draws more: compare at a thinning that makes them close to independent.
    _check_moments(Xs[:, ::4].T, _rejection_reference(mean, cov))


def test_random_travel_time_is_drawn_per_trajectory_up_to_the_trajectory_time(monkeypatch):
    trajectory, times = hmc._trajectory, []

    def recording(Sigma, Sigma_kk, g, b, a, T, max_bounces):
        times.append(T)
        return trajectory(Sigma, Sigma_kk, g, b, a, T, max_bounces)

    monkeypatch.setattr(hmc, "_trajectory", recording)
    hmc.generate_tmg(Q, R, X0, L=400, rng=0, trajectory_time=1.0, random_time=True)
    drawn = np.array(times)
    assert np.all((drawn > 0.0) & (drawn <= 1.0)) and np.unique(drawn).size == drawn.size
    assert 0.4 < drawn.mean() < 0.6
    times.clear()
    hmc.generate_tmg(Q, R, X0, L=20, rng=0, trajectory_time=1.0)
    assert times == [1.0] * 20


def test_random_travel_time_reflects_less_on_a_mean_outside_the_orthant():
    """Ten nearly parallel walls and a mean far outside them, as on a sharp DRT whose MAP lies on many walls."""
    d = 10
    corr = 0.95 ** np.abs(np.subtract.outer(np.arange(d), np.arange(d)))
    Qc, rc = np.linalg.inv(corr), np.linalg.solve(corr, np.full(d, -2.0))
    _, fixed = hmc.generate_tmg(Qc, rc, np.full(d, 0.1), L=300, rng=1)
    _, drawn = hmc.generate_tmg(Qc, rc, np.full(d, 0.1), L=300, rng=1, random_time=True)
    assert drawn["total_bounces"] < 0.75 * fixed["total_bounces"]


def test_the_mixing_check_stops_a_chain_whose_trajectories_reach_the_cap():
    calls = []
    with pytest.raises(hmc.HMCMixingError) as info:
        hmc.generate_tmg(np.eye(2), np.array([-3.0, -3.0]), X0, L=500, rng=0, max_bounces=0, mixing_check=True,
                         callback=lambda i, n: calls.append(i))  # fmt: skip
    err = info.value
    assert isinstance(err, hmc.HMCStuckError) and len(calls) == err.trajectories == hmc.MIXING_CHECK_AFTER
    assert 2 * err.capped > hmc.MIXING_CHECK_AFTER and err.max_bounces == 0
    assert f"{err.capped} needed more than 0 reflections and {err.accepted} moved the chain" in str(err)
    # The error survives a worker process.
    import pickle

    again = pickle.loads(pickle.dumps(err))
    assert (type(again), again.trajectories, again.capped, again.accepted) == (
        hmc.HMCMixingError, err.trajectories, err.capped, err.accepted,
    )  # fmt: skip


def test_the_mixing_check_stops_a_chain_that_rarely_moves(monkeypatch):
    # Every trajectory but the first three is carried through a wall by roundoff: none capped, three moves.
    trajectory, calls = hmc._trajectory, []

    def drifting(Sigma, Sigma_kk, g, b, a, T, max_bounces):
        calls.append(None)
        end, bounces = trajectory(Sigma, Sigma_kk, g, b, a, T, max_bounces)
        return (end if len(calls) <= 3 else -g - 1e-3), bounces

    monkeypatch.setattr(hmc, "_trajectory", drifting)
    with pytest.raises(hmc.HMCMixingError) as info:
        hmc.generate_tmg(Q, R, X0, L=200, rng=0, mixing_check=True)
    assert (info.value.capped, info.value.accepted) == (0, 3)


@pytest.mark.parametrize("caps", [50, 51])
def test_mixing_stop_requires_strictly_more_than_half_capped(monkeypatch, caps):
    # Characterization. Interleave moves so that this isolates the per-chain mixing check.
    capped = iter([True, False] * 49 + [True, caps == 51])

    def trajectory(sigma, diagonal, g, b, velocity, travel, limit):
        return (None, limit) if next(capped) else (b, 0)

    monkeypatch.setattr(hmc, "_trajectory", trajectory)
    if caps == 51:
        with pytest.raises(hmc.HMCMixingError) as info:
            hmc.generate_tmg(Q, R, X0, L=100, rng=0, mixing_check=True)
        assert info.value.capped == 51 and info.value.accepted == 49
    else:
        _, stats = hmc.generate_tmg(Q, R, X0, L=100, rng=0, mixing_check=True)
        assert stats["capped"] == stats["accepted"] == 50


def test_the_mixing_check_passes_a_mixing_chain_and_is_off_by_default():
    Xs, stats = hmc.generate_tmg(Q, R, X0, L=300, rng=0, mixing_check=True, random_time=True)
    assert Xs.shape == (2, 300) and stats["capped"] == 0
    _, stats = hmc.generate_tmg(np.eye(2), np.array([-3.0, -3.0]), X0, L=150, rng=0, max_bounces=0)
    assert stats["capped"] + stats["accepted"] == 150 and stats["capped"] > 100


def test_auto_travel_time_keeps_the_fixed_time_while_no_trajectory_reaches_the_cap():
    fixed, fixed_stats = hmc.generate_tmg(Q, R, X0, L=200, rng=4, burn_in=100)
    auto, auto_stats = hmc.generate_tmg(Q, R, X0, L=200, rng=4, burn_in=100, random_time="auto")
    np.testing.assert_array_equal(auto, fixed)  # no time is drawn, so the random stream is the same
    assert auto_stats["capped"] == 0 and not auto_stats["random_time"] and not fixed_stats["random_time"]


def test_auto_travel_time_switches_at_the_first_capped_warmup_trajectory(monkeypatch):
    trajectory, times = hmc._trajectory, []

    def recording(Sigma, Sigma_kk, g, b, a, T, max_bounces):
        times.append(T)
        return trajectory(Sigma, Sigma_kk, g, b, a, T, max_bounces)

    monkeypatch.setattr(hmc, "_trajectory", recording)
    # A deep negative mean and one reflection allowed: the first trajectories reach the cap.
    kwargs = dict(Q=np.eye(2), r=np.array([-50.0, -50.0]), initial_X=X0, L=60, rng=3, max_bounces=1)
    _, stats = hmc.generate_tmg(**kwargs, burn_in=30, random_time="auto")
    assert stats["random_time"] and stats["capped"] > 0
    first = times.index(next(t for t in times if t != np.pi / 2))
    assert first >= 1 and all(t == np.pi / 2 for t in times[:first])
    assert np.unique(times[first:]).size > 0.9 * len(times[first:])
    # A cap after warmup does not switch: the retained chain keeps one kernel.
    times.clear()
    _, stats = hmc.generate_tmg(**kwargs, burn_in=0, random_time="auto")
    assert not stats["random_time"] and stats["capped"] > 0 and set(times) == {np.pi / 2}
    with pytest.raises(ValueError, match="random_time"):
        hmc.generate_tmg(Q, R, X0, L=2, random_time="always")
