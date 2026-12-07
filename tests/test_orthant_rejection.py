"""Orthant rejection sampler: analytic truncated-Gaussian moments, seeding, the auto pilot and the HMC fallback.

The analytic checks follow MATLAB DRTtools 2.1.3 ``tests/test_bayesian_rejection.m``.
"""

import math
import warnings

import numpy as np
import pytest
from conftest import ROOT, example_subset
from scipy.special import erfc, erfcx

from pyDRTtools import api, bayesian, io, orthant_rejection
from pyDRTtools.exceptions import SolverError
from pyDRTtools.options import LEGACY_GRID

SHARP_RC = ROOT / "tests" / "fixtures" / "A_RC_Ohm_Ohm.csv"
SHARP_RC_OPTIONS = {
    "rbf_type": "Gaussian", "shape_control": "FWHM Coefficient", "coeff": 0.5, "der_used": "1st order",
    "data_used": "Combined Re-Im Data", "induct_used": 0, "cv_type": "custom", "n_chains": 4,
}  # fmt: skip
SMALL = {"NMC_sample": 30, "burn_in": 10, "n_chains": 2, "seed": 3}


def _sample(cov, mu, x_map, count, seed):
    P = np.linalg.inv(np.asarray(cov, dtype=float))
    envelope = orthant_rejection.orthant_envelope(P, P @ np.asarray(mu, dtype=float), np.asarray(x_map, dtype=float))
    assert envelope is not None
    return orthant_rejection.sample_orthant_rejection(envelope, count, seed)


@pytest.mark.parametrize("rho", [-0.7, 0.65])
def test_correlated_quadrant_moments_match_the_closed_form(rho):
    """A centred bivariate normal on the positive quadrant: P = 1/4 + asin(rho)/(2 pi), and integration by parts gives
    the first and second moments of the standardized coordinates. The MAP is at the corner, so both coordinates take
    exponential proposals."""
    scales = np.array([0.25, 3.0])
    cov = np.outer(scales, scales) * np.array([[1.0, rho], [rho, 1.0]])
    X, proposed = _sample(cov, np.zeros(2), np.zeros(2), 20_000, 37)
    assert X.shape == (2, 20_000) and np.all(np.isfinite(X) & (X >= 0.0)) and 0 < 20_000 / proposed <= 1
    Z = X / scales[:, None]
    p = 0.25 + math.asin(rho) / (2 * math.pi)
    mean = (1 + rho) / (2 * math.sqrt(2 * math.pi) * p)
    k = math.sqrt(1 - rho**2) / (2 * math.pi * p)
    expected = np.array([mean, mean, 1 + rho * k, 1 + rho * k, rho + k])
    observed = np.vstack((Z, Z**2, Z[0] * Z[1]))
    se = observed.std(axis=1) / math.sqrt(Z.shape[1])
    np.testing.assert_array_less(np.abs(observed.mean(axis=1) - expected), 6 * se)


def test_a_gaussian_and_an_exponential_coordinate_give_uniform_conditional_survival():
    """Given its partner, each coordinate is a univariate truncated normal, whose conditional survival probability at
    the draw is uniform. With this MAP the two coordinates are in different blocks."""
    rho, mu = 0.65, np.array([-2.0, 0.0])
    cov = np.array([[1.0, rho], [rho, 1.0]])
    P = np.linalg.inv(cov)
    envelope = orthant_rejection.orthant_envelope(P, P @ mu, np.array([0.0, 2 * rho]))
    assert envelope.gaussian.tolist() == [1] and envelope.exponential.tolist() == [0]
    X, _ = orthant_rejection.sample_orthant_rejection(envelope, 20_000, 23)
    conditional_mean = mu[:, None] + rho * (X[[1, 0]] - mu[[1, 0], None])
    denominator = math.sqrt(2 * (1 - rho**2))
    u = erfc((X - conditional_mean) / denominator) / erfc(-conditional_mean / denominator)
    np.testing.assert_array_less(np.abs(u.mean(axis=1) - 0.5), 6 / math.sqrt(12 * X.shape[1]))


def test_a_mean_forty_standard_deviations_below_the_wall():
    """For N(-a, 1) on x >= 0, P(x > t) = Phi(-a-t)/Phi(-a), which is 0/0 directly at a = 40; scaled erfc is exact."""
    a = 40.0
    X, _ = _sample(np.eye(1), [-a], [0.0], 20_000, 52)
    x = X[0]
    assert np.all(np.isfinite(x) & (x > 0.0))
    t = 1 / a
    p = math.exp(-a * t - t * t / 2) * erfcx((a + t) / math.sqrt(2)) / erfcx(a / math.sqrt(2))
    assert abs(np.mean(x > t) - p) <= 6 * math.sqrt(p * (1 - p) / x.size)


def test_three_dimensional_moments_with_the_map_on_a_wall_match_numerical_integration():
    cov = np.array([[1.0, -0.5, 0.2], [-0.5, 2.0, 0.6], [0.2, 0.6, 0.8]])
    mu = np.array([0.5, -0.8, 0.3])
    P = np.linalg.inv(cov)
    x_map = np.array([0.3, 0.0, 0.54])  # about the constrained mode; the draws do not depend on its accuracy
    envelope = orthant_rejection.orthant_envelope(P, P @ mu, x_map)
    assert envelope.gaussian.tolist() == [0, 2] and envelope.exponential.tolist() == [1]
    X, _ = orthant_rejection.sample_orthant_rejection(envelope, 50_000, 5)
    grid = np.linspace(0.0, 8.0, 121)
    points = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)
    weight = np.exp(-0.5 * np.einsum("ij,jk,ik->i", points - mu, P, points - mu))
    weight *= np.prod(np.where((points == 0.0) | (points == 8.0), 0.5, 1.0), axis=1)  # trapezoid rule
    for power in (1, 2):
        reference = (points**power * weight[:, None]).sum(axis=0) / weight.sum()
        se = (X**power).std(axis=1) / math.sqrt(X.shape[1])
        np.testing.assert_array_less(np.abs((X**power).mean(axis=1) - reference), 6 * se)


def test_seeded_draws_repeat_and_the_numpy_global_state_is_untouched():
    P = np.array([[1.0, 0.65], [0.65, 1.0]])
    envelope = orthant_rejection.orthant_envelope(np.linalg.inv(P), np.linalg.solve(P, [-3.0, 4.0]), [0.0, 5.95])
    state = np.random.get_state()[1].copy()
    a, used_a = orthant_rejection.sample_orthant_rejection(envelope, 500, 29)
    b, used_b = orthant_rejection.sample_orthant_rejection(envelope, 500, np.random.default_rng(29))
    c, _ = orthant_rejection.sample_orthant_rejection(envelope, 500, 30)
    assert np.array_equal(a, b) and used_a == used_b and not np.array_equal(a, c)
    assert np.array_equal(np.random.get_state()[1], state)


def test_a_forced_rejection_stops_after_65536_consecutive_misses():
    """Twenty coordinates with a tiny positive mean: all in the Gaussian block, orthant probability about 2**-20."""
    d = 20
    envelope = orthant_rejection.orthant_envelope(np.eye(d), np.full(d, 1e-3), np.full(d, 1e-3))
    assert envelope.exponential.size == 0
    with pytest.raises(orthant_rejection.RejectionStuckError) as info:
        orthant_rejection.sample_orthant_rejection(envelope, 10, 0)
    assert info.value.misses == orthant_rejection.MAX_CONSECUTIVE_MISSES == 65536
    # And the pilot would not pick it.
    sampler, _, pilot = bayesian._choose_sampler(np.eye(d), np.full(d, 1e-3), np.full(d, 1e-3), "auto")
    assert sampler == "hmc" and pilot < bayesian.PILOT_MIN_ACCEPTED


def test_an_envelope_that_cannot_be_built_is_none():
    assert orthant_rejection.orthant_envelope(np.array([[1.0, 2.0], [2.0, 1.0]]), np.zeros(2), np.ones(2)) is None
    assert orthant_rejection.orthant_envelope(np.diag([1.0, 0.0]), np.zeros(2), np.ones(2)) is None
    assert orthant_rejection.orthant_envelope(np.eye(2), np.array([0.0, np.nan]), np.ones(2)) is None


def test_progress_reaches_the_count_and_a_raising_callback_stops():
    envelope = orthant_rejection.orthant_envelope(np.eye(2), np.zeros(2), np.zeros(2))
    calls = []
    orthant_rejection.sample_orthant_rejection(envelope, 45, 0, lambda i, n: calls.append((i, n)))
    assert calls[-1] == (45, 45) and [i for i, _ in calls] == sorted({i for i, _ in calls})

    def stop(i, n):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        orthant_rejection.sample_orthant_rejection(envelope, 45, 0, stop)


# --------------------------------------------------------------------------- Bayesian runs


def _sharp(reg_param, data=SHARP_RC, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return api.run_bayesian(data, reg_param=reg_param, **{**SHARP_RC_OPTIONS, **options})


def test_auto_picks_rejection_on_the_sharp_single_rc_and_reports_it():
    # MATLAB's grid, the legacy one, for its acceptance rate; the default grid is tested below.
    result = _sharp(1e-2, NMC_sample=400, seed=4, **LEGACY_GRID)
    d = result.diagnostics
    assert d["sampler"] == "rejection" and d["pilot_accepted"] >= bayesian.PILOT_MIN_ACCEPTED
    assert 0.5 < d["proposal_acceptance_rate"] <= 1.0  # MATLAB: 0.73 at this lambda
    assert d["capped_fraction"] == 0.0 and d["self_transition_fraction"] == 0.0
    assert result.Xs_gamma_chains.shape[0] == 4 and result.Xs_gamma_chains.shape[2] == 400
    assert np.all(result.Xs_gamma_chains >= 0.0) and d["rhat_max"] < 1.02
    assert result.message.startswith("Rejection sampling (independent draws")
    summary = io.bayesian_summary(d, result.warnings)
    assert summary["sampler"] == "rejection" and summary["proposal_acceptance_rate"] == d["proposal_acceptance_rate"]


def test_on_the_default_grid_a_doubled_node_on_the_peak_lowers_the_acceptance_of_exact_draws():
    # Dataset A has one frequency besides its ten per decade: 1/(2 pi tau_0) = 1.5915 Hz, 0.0018 decade from
    # 1.5849 Hz. Every node rule that follows the frequencies doubles that node. On 1/f the pair lies at 0.63 s,
    # where the DRT is zero; on the default grid it lies on tau_0 = 0.1 s, where both coefficients are positive and
    # their difference is nearly unconstrained: the Gaussian block of the envelope is then often negative.
    result = _sharp(1e-2, NMC_sample=400, seed=4)
    d = result.diagnostics
    assert result.ridge.tau.size == 71 and np.sum(np.abs(np.diff(np.log10(result.ridge.tau))) < 0.01) == 1
    assert d["sampler"] == "rejection" and d["pilot_accepted"] >= bayesian.PILOT_MIN_ACCEPTED
    assert 0.03 < d["proposal_acceptance_rate"] < 0.15  # measured 0.065; 0.71 on the legacy grid
    assert np.all(result.Xs_gamma_chains >= 0.0) and d["rhat_max"] < 1.02 and result.warnings == ()
    # Without the extra frequency the default grid accepts as the legacy grid does.
    data = np.loadtxt(SHARP_RC, delimiter=",", skiprows=1)
    single = api.EIS_object(*data[np.abs(data[:, 0] - 10.0 / (2.0 * np.pi)) > 1e-6].T, imaginary="Zpp")
    assert 0.5 < _sharp(1e-2, data=single, NMC_sample=400, seed=4).diagnostics["proposal_acceptance_rate"] <= 1.0


def test_rejection_runs_repeat_with_their_seed_and_the_choice_does_not_depend_on_it():
    a, b, c = (_sharp(1e-2, NMC_sample=60, burn_in=30, seed=seed) for seed in (5, 5, 6))
    assert np.array_equal(a.Xs_gamma_chains, b.Xs_gamma_chains) and not np.array_equal(
        a.Xs_gamma_chains, c.Xs_gamma_chains
    )
    assert a.diagnostics["pilot_accepted"] == c.diagnostics["pilot_accepted"]
    parallel = _sharp(1e-2, NMC_sample=60, burn_in=30, seed=5, parallel=True)
    assert np.array_equal(parallel.Xs_gamma_chains, a.Xs_gamma_chains)


def test_auto_falls_back_to_hmc_with_the_draws_of_an_explicit_hmc_run():
    """The pilot uses its own stream: an auto run that falls back draws exactly what sampler='hmc' draws."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        auto = api.run_bayesian(example_subset(), **SMALL)
        explicit = api.run_bayesian(example_subset(), sampler="hmc", **SMALL)
    assert auto.diagnostics["sampler"] == explicit.diagnostics["sampler"] == "hmc"
    assert auto.diagnostics["pilot_accepted"] < bayesian.PILOT_MIN_ACCEPTED
    assert explicit.diagnostics["pilot_accepted"] is None
    assert np.isnan(auto.diagnostics["proposal_acceptance_rate"])
    np.testing.assert_array_equal(auto.Xs_gamma_chains, explicit.Xs_gamma_chains)
    assert auto.diagnostics["rhat_max"] == explicit.diagnostics["rhat_max"]


def test_a_forced_rejection_run_that_misses_stops_with_the_stuck_error(monkeypatch):
    def nothing(envelope, count, rng):
        return np.zeros((envelope.scale.size, 0)), np.zeros(0, dtype=int)

    monkeypatch.setattr(orthant_rejection, "orthant_proposals", nothing)
    with pytest.raises(SolverError, match="rejection sampler could not move: it obtained no draw in 65536") as info:
        api.run_bayesian(example_subset(), sampler="rejection", **SMALL)
    assert "sampler='auto' or 'hmc'" in str(info.value)
    assert info.value.details["simple_result"] is not None


def test_a_forced_rejection_run_without_an_envelope_names_the_other_samplers(monkeypatch):
    monkeypatch.setattr(orthant_rejection, "orthant_envelope", lambda *args: None)
    with pytest.raises(SolverError, match="Could not construct the orthant rejection envelope"):
        api.run_bayesian(example_subset(), sampler="rejection", **SMALL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert api.run_bayesian(example_subset(), **SMALL).diagnostics["sampler"] == "hmc"


@pytest.mark.slow
def test_the_sharp_single_rc_samples_at_lambda_1e_3_in_seconds():
    """Reviewer dataset A at lambda = 1e-3, where HMC stops after 100 trajectories (most at the reflection cap):
    the default sampler takes the rejection envelope, 4 x 5000 draws in about 10 s with the ridge fit and the bands
    (MATLAB DRTtools 2.1.3: R-hat <= 1.001, ESS about 9000, 2 s)."""
    result = _sharp(1e-3, NMC_sample=5000, seed=0)
    d = result.diagnostics
    assert d["sampler"] == "rejection" and d["draws_per_chain"] == 2500 and d["n_chains"] == 4
    assert np.all(np.isfinite(result.Xs_gamma_chains)) and np.all(result.Xs_gamma_chains >= 0.0)
    assert d["rhat_max"] <= 1.01 and d["ess_bulk_min"] >= 400
    assert d["runtime_s"] < 120
