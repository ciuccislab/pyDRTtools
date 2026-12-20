"""Bayesian runner: band, diagnostics, seeding, parallel chains, cancellation and the options it refuses."""

import concurrent.futures.process
import multiprocessing
import os
import re
import subprocess
import sys
import threading
import types
import warnings

import numpy as np
import pytest
from conftest import (
    EXAMPLE,
    FEW_DRAWS,
    ROOT,
    assert_roundoff_equal,
    example_subset,
    expected_warnings,
    refuse_worker_processes,
    run_python,
    zarc_entry,
)

from pyDRTtools import api, bayesian, hmc, rbf_kernels
from pyDRTtools.exceptions import CancelledByCallback, OptionError, SolverError
from pyDRTtools.grid_diagnostics import CollocationGridWarning
from pyDRTtools.options import LEGACY_GRID
from pyDRTtools.results import SimpleResult

SMALL = {"NMC_sample": 30, "burn_in": 10, "n_chains": 2, "seed": 3}
EXACT_ZARC = ROOT / "tutorial" / "data" / "1ZARC_exact.csv"


def _run(**options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return api.run_bayesian(example_subset(), **{**SMALL, **options})


@pytest.fixture(scope="module")
def hmc_result():
    return _run()


def test_band_is_returned_with_flat_diagnostics(hmc_result):
    result = hmc_result
    assert result.lower_bound.shape == result.upper_bound.shape == result.mean.shape == result.out_tau.shape
    assert np.all(result.lower_bound <= result.mean + 1e-12) and np.all(result.mean <= result.upper_bound + 1e-12)
    assert np.all(result.lower_bound >= 0.0)
    assert result.Xs_gamma_chains.shape[:1] == (2,) and result.Xs_gamma_chains.shape[2] == 30
    assert np.all(result.Xs_gamma_chains >= 0.0)
    d = result.diagnostics
    assert d["sampler"] == "hmc" and d["n_chains"] == 2 and d["draws_per_chain"] == 20 and d["seed"] == 3
    assert d["sigma_n_estimated"] and all(s > 0 for s in d["sigma_n"])
    # Twenty draws per chain cannot reach the ESS target, so the run warns but still returns the band.
    assert result.warnings and result.message


def test_the_result_docstring_names_every_diagnostics_key_and_hmc_its_default_cap(hmc_result):
    # Regression: seven keys of result.diagnostics were missing from the docstring of BayesianResult, and the
    # docstring of the sampler gave a default reflection cap of 5000 for the 10,000 of DEFAULT_MAX_BOUNCES.
    documented = type(hmc_result).__doc__
    assert not [key for key in hmc_result.diagnostics if f"``{key}``" not in documented]
    assert f"max_bounces : int, default={hmc.DEFAULT_MAX_BOUNCES}\n" in hmc.generate_tmg.__doc__


def test_a_short_run_that_misses_the_convergence_thresholds_says_so(hmc_result):
    """T3, fast part. The fast tests sample 2 x 20 draws on purpose; such a run misses the thresholds that the run
    checks (R-hat <= 1.01, bulk and tail ESS >= 100 per chain), and each miss is a warning of the result."""
    d = hmc_result.diagnostics
    ess_min = bayesian.ESS_MIN_PER_CHAIN * d["n_chains"]
    assert d["rhat_max"] > bayesian.RHAT_MAX and d["ess_bulk_min"] < ess_min and d["ess_tail_min"] < ess_min
    rhat, bulk, tail = (
        f"R-hat is {d['rhat_max']:.3f} (> {bayesian.RHAT_MAX})",
        f"Bulk ESS is {d['ess_bulk_min']:.0f} (< {ess_min:.0f})",
        f"Tail ESS is {d['ess_tail_min']:.0f} (< {ess_min:.0f})",
    )
    for start in (rhat, bulk, tail):
        assert [text for text in hmc_result.warnings if text.startswith(start)], start


@pytest.mark.slow
def test_the_default_run_on_the_bundled_example_meets_the_convergence_thresholds(worker_processes):
    """T3, slow part. The default Bayesian run of the bundled example (4 chains of 750 draws, half burn-in) meets the
    thresholds that the run checks, over seeds 1 to 5: every run has bulk and tail ESS >= 100 per chain, 400 here
    (the plan asks for 200), the median R-hat is <= 1.01, and a run whose R-hat exceeds 1.01 says so.

    R-hat of a converged run is itself random: one seed can land just above 1.01. The seed of the golden reference,
    20240601, gives 1.0078 on Windows and 1.0103 on Linux (same NumPy and SciPy, other last bits). Measured over
    seeds 1 to 5: R-hat 1.0040 to 1.0085 on Windows and 1.0051 to 1.0072 on Linux (median 1.0068 on both), ESS 621
    or more. Over seeds 1 to 12 the largest is 1.0075 on Linux and 1.0095 on Windows; over seeds 1 to 60 on Windows
    it is 1.0097, with 13 runs above 1.008 and none above 1.01. Independent draws of this length (4 x 375) give a
    largest R-hat of 1.0075 in the median over 890 rows, so the margin to 1.01 is the noise of R-hat itself: the
    test asserts the median, not every run."""
    entry = api.load_eis_file(EXAMPLE)
    rhats = []
    for seed in range(1, 6):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")  # a run above 1.01 warns; it is asserted below
            result = api.run_bayesian(entry, seed=seed, parallel=True)
        d = result.diagnostics
        assert (d["n_chains"], d["draws_per_chain"]) == (4, 375)
        ess_min = bayesian.ESS_MIN_PER_CHAIN * d["n_chains"]
        assert d["ess_bulk_min"] >= ess_min >= 200 and d["ess_tail_min"] >= ess_min, (seed, d)
        assert not [text for text in result.warnings if re.match(r"(Bulk ESS|Tail ESS) is ", text)], seed
        rhat_warned = any(text.startswith("R-hat is ") for text in result.warnings)
        assert rhat_warned == (not d["rhat_max"] <= bayesian.RHAT_MAX == 1.01), (seed, d["rhat_max"])
        rhats.append(d["rhat_max"])
    assert np.median(rhats) <= bayesian.RHAT_MAX, rhats


def test_convergence_warnings_show_which_side_of_the_cutoff_the_value_is_on():
    d = dict(
        n_chains=4,
        rhat_max=1.01,
        ess_bulk_min=400.0,
        ess_tail_min=400.0,
        self_transition_fraction=0.0,
        relative_jitter=0.0,
    )
    assert bayesian._convergence_warnings(d) == []
    d.update(rhat_max=1.01034798461, ess_bulk_min=399.98, ess_tail_min=np.nextafter(400.0, 0.0))
    rhat, bulk, tail = bayesian._convergence_warnings(d)
    assert float(rhat.split()[2]) > 1.01
    assert float(bulk.split()[3]) < 400
    assert float(tail.split()[3]) < 400


@pytest.mark.parametrize(
    ("key", "value", "warned"),
    [
        ("rhat_max", 1.0099, None),
        ("rhat_max", 1.0101, "R-hat is 1.0101 (> 1.01)"),
        ("ess_bulk_min", 400.5, None),
        ("ess_bulk_min", 399.5, "Bulk ESS is 399.5 (< 400)"),
        ("ess_tail_min", 400.5, None),
        ("ess_tail_min", 399.5, "Tail ESS is 399.5 (< 400)"),
    ],
)
def test_each_convergence_check_warns_alone_just_past_its_cut_and_not_just_inside_it(key, value, warned):
    # Constructed diagnostics, one quantity at a time on either side of its cut, the others well inside theirs.
    d = dict(n_chains=4, rhat_max=1.001, ess_bulk_min=1500.0, ess_tail_min=1500.0)
    d.update(self_transition_fraction=0.0, relative_jitter=0.0, **{key: value})
    found = bayesian._convergence_warnings(d)
    assert [text.split(":")[0] for text in found] == ([warned] if warned else [])


def test_nearby_custom_nodes_are_not_attributed_to_measurements():
    tau = [1e-8, 1.00001e-8, 1.001e-8, 1.002e-8, 1.003e-8]
    text = bayesian._nearly_equal_advice(tau, custom=True)
    assert "frequenc" not in text and "custom" in text
    assert "1e-08 s and 1e-08 s" not in text
    low, high, size = re.search(r"np.logspace\(([^,]+), ([^,]+), (\d+)\)", text).groups()
    grid = np.logspace(float(low), float(high), int(size))
    assert grid.size == len(tau) and np.all(np.diff(grid) > 0)
    np.testing.assert_allclose(grid[[0, -1]], [min(tau), max(tau)], rtol=1e-12, atol=0)


@pytest.mark.parametrize("one_move", [True, False])
def test_a_short_chain_stopped_by_roundoff_reports_the_actual_move_cutoff(monkeypatch, one_move):
    # One acceptance isolates the move-count check. With no moves, the consecutive rejection check fires first.
    accepted = iter([one_move] + [False] * 39)
    monkeypatch.setattr(hmc, "_trajectory", lambda *args: (args[3] if next(accepted) else None, 0))
    with pytest.raises(SolverError) as info, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        api.run_bayesian(
            _nearly_equal_frequencies(),
            NMC_sample=40,
            burn_in=20,
            seed=1,
            induct_used=0,
            cv_type="custom",
            reg_param=1e-2,
            sampler="hmc",
        )
    if one_move:
        assert "fewer than 2 moves" in str(info.value)
    else:
        assert "40 trajectories were all rejected" in str(info.value)
    assert "Two nearly equal" not in str(info.value)


def _nearly_equal_frequencies():
    """The reference example of the inductive-tail checks, its second frequency 0.01 % below the first."""
    freq = np.logspace(6.0, -2.0, 65)
    freq[1] = 0.9999 * freq[0]
    z = 0.8 + 3.0 / (1.0 + (2j * np.pi * freq * 0.02) ** 0.8) + 2j * np.pi * freq * 20e-6
    return api.EIS_object(freq, z.real, z.imag)


def test_a_stuck_run_on_nearly_equal_frequencies_names_them_and_a_regular_tau_grid():
    # Regression: two collocation times 0.01 % apart give two nearly equal basis functions, so the sampler's walls
    # gamma >= 0 are nearly parallel and most trajectories reach the reflection cap, with or without the inductance.
    # 2.5.3 advised only a larger lambda or a narrower basis; lambda = 0.1 and 1 did not move these chains either.
    with pytest.raises(SolverError) as info, warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the fit without inductance warns about the inductive tail
        api.run_bayesian(
            _nearly_equal_frequencies(),
            NMC_sample=100,
            burn_in=50,
            seed=1,
            induct_used=0,
            cv_type="custom",
            reg_param=1e-2,
        )
    text = str(info.value)
    # The default grid: 1/(2 pi f), extended by 0.8 decade at the slow end, 72 nodes.
    assert "Two nearly equal collocation times, 1.5915e-07 s and 1.5917e-07 s" in text
    assert "frequencies 0.01 % apart" in text and "tau_grid=np.logspace(-6.8, 2.08, 72)" in text
    # Three remedies, none ranked first: which changes the fit least depends on the spectrum. With the selected lambda,
    # on the sharp RC of tests/fixtures the regular grid moved the peak by 15 % of its height, the data without one of
    # the two frequencies by about 2 % and the grid without one node by 1.7 %; on this spectrum every remedy moved it by
    # less than 0.03 %, the regular grid least.
    assert "the same grid without one of the two times, as tau_grid" in text
    assert "the data without one of the two frequencies" in text
    assert "Each changes the fit" in text and "compare the fits" in text
    # Named right after the λ and basis of the run, before the remedies of 2.5.3, which stay.
    assert text.index("Two nearly equal") < text.index("What moves the chains") < text.index("max_bounces")


def test_a_run_that_does_not_converge_on_nearly_equal_frequencies_names_them():
    # Regression: with the inductance fitted the chains move but do not mix (R-hat 1.30, tail ESS 0); 2.5.3 only
    # advised more draws.
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        result = api.run_bayesian(
            _nearly_equal_frequencies(),
            NMC_sample=100,
            burn_in=50,
            seed=1,
            induct_used=1,
            cv_type="custom",
            reg_param=1e-2,
        )
    assert not result.diagnostics["rhat_max"] <= bayesian.RHAT_MAX
    named = [text for text in result.warnings if text.startswith("Two nearly equal collocation times")]
    assert len(named) == 1 and "tau_grid=np.logspace(-6.8, 2.08, 72)" in named[0]


def test_nearly_equal_times_that_do_not_stall_hmc_are_not_named():
    # Regression of the note itself: the sharp single RC has two collocation times 0.42 % apart on its peak, where
    # they do no harm. A short run there takes the rejection sampler and misses the thresholds; its warnings must not
    # blame reflections between walls that no trajectory met.
    sharp = ROOT / "tests" / "fixtures" / "A_RC_Ohm_Ohm.csv"
    options = {"rbf_type": "Gaussian", "der_used": "1st order", "shape_control": "FWHM Coefficient", "coeff": 0.5}
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        result = api.run_bayesian(
            sharp, cv_type="custom", reg_param=1e-2, NMC_sample=400, n_chains=2, seed=1, induct_used=1, **options
        )
    assert bayesian._nearly_equal_nodes(result.simple.tau) is not None and result.diagnostics["sampler"] == "rejection"
    assert any(text.startswith(("R-hat is ", "Tail ESS is ")) for text in result.warnings)
    assert not [text for text in result.warnings if text.startswith("Two nearly equal collocation times")]


def test_the_nearly_equal_times_are_found_only_where_they_are():
    tau = 1.0 / _nearly_equal_frequencies().freq
    assert bayesian._nearly_equal_nodes(tau) == pytest.approx((1e-6, 1e-6 / 0.9999), rel=1e-15)
    assert bayesian._nearly_equal_nodes(1.0 / np.logspace(6.0, -2.0, 65)) is None
    # A grid refined fourfold in one decade is not a near duplicate: only steps below a tenth of the median count.
    assert bayesian._nearly_equal_nodes(np.concatenate((np.logspace(-6, -5, 41), np.logspace(-4.9, 2, 70)))) is None


def test_the_regular_tau_grid_that_the_message_names_lets_the_chains_mix():
    # Characterization of the remedy: the same spectrum and options on the grid that the messages name. No trajectory
    # reaches the cap (17 % on the default grid); 3000 draws meet the thresholds (measured R-hat 1.001; the default
    # 750 gave 1.015, 1.008 and 1.006 for seeds 1 to 3).
    result = api.run_bayesian(
        _nearly_equal_frequencies(),
        induct_used=1,
        cv_type="custom",
        reg_param=1e-2,
        tau_grid=np.logspace(-6.8, 2.08, 72),
        seed=1,
        NMC_sample=3000,
        burn_in=500,
    )
    d = result.diagnostics
    assert d["capped_fraction"] == 0.0
    assert d["rhat_max"] <= bayesian.RHAT_MAX and d["ess_bulk_min"] >= 400 and d["ess_tail_min"] >= 400
    assert result.warnings == ()


def test_the_band_summarizes_exactly_the_draws_after_burn_in(hmc_result):
    result = hmc_result
    retained = result.Xs_gamma_chains[:, :, SMALL["burn_in"] :]
    assert retained.shape[2] == SMALL["NMC_sample"] - SMALL["burn_in"] == result.diagnostics["draws_per_chain"]
    flat = retained.transpose(1, 0, 2).reshape(retained.shape[1], -1)
    simple = result.simple
    gamma = rbf_kernels.x_to_gamma(flat, result.out_tau, simple.tau, simple.epsilon, result.options.rbf_type)[1]
    tail = (1.0 - result.options.credible_level) / 2.0
    lower, upper = np.quantile(gamma, (tail, 1.0 - tail), axis=1)
    atol = 1e-12 * np.max(np.abs(gamma))
    np.testing.assert_allclose(result.mean, gamma.mean(axis=1), rtol=1e-10, atol=atol)
    np.testing.assert_allclose(result.lower_bound, lower, rtol=1e-10, atol=atol)
    np.testing.assert_allclose(result.upper_bound, upper, rtol=1e-10, atol=atol)


def _summaries(draws, tail):
    """Mean, lower and upper band edge of ``draws`` (coefficients by draws), one row each."""
    return np.vstack([draws.mean(axis=1), *np.quantile(draws, (tail, 1.0 - tail), axis=1)])


def _batch_standard_error(batches, tail):
    """Standard error of ``_summaries`` of the pooled draws, from the spread of the summaries of equal batches."""
    values = np.array([_summaries(batch, tail) for batch in batches])
    return values.std(axis=0, ddof=1) / np.sqrt(len(batches))


def test_the_band_is_that_of_the_truncated_gaussian_posterior_built_from_the_ridge_system():
    """Mean and band against rejection sampling from a posterior that the test builds itself.

    Six PWL coefficients (the legacy grid 1/f) and R_inf, a fixed lambda and a known noise sigma. The joint
    posterior of (R_inf, gamma) is Gaussian with precision P = (A_re'A_re + A_im'A_im + lambda M) / sigma^2 and
    linear term A'b / sigma^2; the DRT posterior is its gamma conditional given R_inf at the MAP, restricted to gamma >= 0. The restriction
    matters: it rejects a sizeable share of the Gaussian's draws and moves the mean of the first coefficient.

    Tolerance: five standard errors of the difference, each error estimated from 40 batches of the draws (ten
    per chain; forty of the reference). The test also requires this tolerance to be below a quarter of the band
    width, so a band twice or half as wide, whose edges are off by at least that, cannot pass.
    """
    options = dict(rbf_type="PWL", induct_used=0, cv_type="custom", reg_param=1e-2, sigma_n=0.05, **LEGACY_GRID)
    entry = zarc_entry(np.logspace(-0.5, 2.0, 6), elements=((5.0, 5e-2, 0.6),), R_inf=1.0)
    draws, credible_level, chains, batches = 2500, 0.9, 4, 10
    tail = (1.0 - credible_level) / 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the chains converge: no R-hat or ESS warning
        warnings.simplefilter("ignore", CollocationGridWarning)  # six collocation times: the ZARC is near an end
        result = api.run_bayesian(
            entry, NMC_sample=draws, burn_in=draws // 5, n_chains=chains, seed=5,
            credible_level=credible_level, **options,
        )  # fmt: skip

    simple = result.simple
    precision = (simple.A_re.T @ simple.A_re + simple.A_im.T @ simple.A_im + 1e-2 * simple.M) / 0.05**2
    linear = (simple.A_re.T @ simple.b_re + simple.A_im.T @ simple.b_im) / 0.05**2
    assert simple.N_RL == 1  # R_inf leads the coefficients and is held at its MAP value
    R_map = simple.x_map[0]
    assert R_map == pytest.approx(simple.resistance)
    mean = np.linalg.solve(precision[1:, 1:], linear[1:] - precision[1:, 0] * R_map)
    covariance = np.linalg.inv(precision[1:, 1:])
    proposals = np.random.default_rng(0).multivariate_normal(mean, covariance, size=400_000)
    accepted = proposals[np.all(proposals >= 0.0, axis=1)]
    assert 0.3 < accepted.shape[0] / proposals.shape[0] < 0.9
    assert abs(accepted[:, 0].mean() - mean[0]) > 0.3 * accepted[:, 0].std()
    # The band is reported on the hat interpolant over the collocation range; outside it gamma is 0.
    basis = rbf_kernels.basis_matrix(result.out_tau, simple.tau, simple.epsilon, "PWL")
    inside = basis.max(axis=1) > 0.0
    assert np.all(result.mean[~inside] == 0.0)
    basis = basis[inside]
    reference = _summaries(basis @ accepted.T, tail)
    reference_se = _batch_standard_error(np.array_split(basis @ accepted.T, 40, axis=1), tail)

    retained = result.Xs_gamma_chains[:, :, result.options.burn_in :]
    run_se = _batch_standard_error(
        [basis @ part for chain in retained for part in np.split(chain, batches, axis=1)], tail
    )
    tolerance = 5.0 * np.hypot(run_se, reference_se)
    assert np.all(tolerance[1:] < 0.25 * (reference[2] - reference[1]))
    actual = np.vstack([result.mean, result.lower_bound, result.upper_bound])[:, inside]
    np.testing.assert_array_less(np.abs(actual - reference), tolerance)


@pytest.mark.parametrize("credible_level", [0.95, 0.99])
def test_the_tail_ess_covers_the_band_edges(monkeypatch, credible_level):
    # The tail-ESS warning says the band is imprecise, so it must look at the quantiles the band reports.
    asked = set()
    ess_tail = bayesian.mcmc_diagnostics.ess_tail

    def recording(draws, probs=(0.05, 0.95)):
        asked.update(probs)
        return ess_tail(draws, probs)

    monkeypatch.setattr(bayesian.mcmc_diagnostics, "ess_tail", recording)
    _run(credible_level=credible_level)
    edge = (1.0 - credible_level) / 2.0
    assert {0.05, 0.95} <= asked and any(np.isclose(p, edge) for p in asked)
    assert any(np.isclose(p, 1.0 - edge) for p in asked)


def test_convergence_problems_warn_without_hiding_the_band():
    with pytest.warns(RuntimeWarning):
        result = api.run_bayesian(example_subset(), **SMALL)
    assert np.all(np.isfinite(result.lower_bound)) and np.all(np.isfinite(result.upper_bound))


def test_map_equals_the_simple_run(hmc_result):
    simple = api.run_simple(example_subset())
    np.testing.assert_array_equal(hmc_result.simple.gamma, simple.gamma)
    assert hmc_result.simple.lambda_value == simple.lambda_value


def test_supplied_sigma_is_recorded():
    d = _run(sigma_n=0.05).diagnostics
    assert not d["sigma_n_estimated"]
    assert d["sigma_n"] == (0.05, 0.05)


def test_seeded_runs_repeat_and_an_unseeded_run_records_a_replayable_seed(hmc_result):
    again = _run()
    assert np.array_equal(again.Xs_gamma_chains, hmc_result.Xs_gamma_chains)
    unseeded = _run(seed=None)
    replay = _run(seed=unseeded.diagnostics["seed"])
    assert np.array_equal(unseeded.Xs_gamma_chains, replay.Xs_gamma_chains)
    assert not np.array_equal(_run(seed=4).Xs_gamma_chains, hmc_result.Xs_gamma_chains)


def test_seeded_run_repeats_bit_identically_in_a_fresh_process(hmc_result, tmp_path):
    out = tmp_path / "draws.npy"
    code = (
        "import warnings, numpy as np; warnings.simplefilter('ignore');"
        "from pyDRTtools import api;"
        f"f = api.load_eis_file({str(EXAMPLE)!r});"
        "e = api.EIS_object(f.freq[::3], f.Z_prime[::3], f.Z_double_prime[::3]);"
        f"np.save({str(out)!r}, api.run_bayesian(e, **{SMALL!r}).Xs_gamma_chains)"
    )
    run_python(code, check=True)
    assert np.array_equal(np.load(out), hmc_result.Xs_gamma_chains)


MKL_WARNING = (
    "Intel MKL runs without conditional numerical reproducibility, so the same seed can give other draws in "
    "another process. Set the environment variable MKL_CBWR=AUTO before Python starts, or import pyDRTtools "
    "before NumPy."
)


@pytest.mark.parametrize("repeatable", [False, True])
def test_a_run_says_when_its_blas_cannot_repeat_the_seed(monkeypatch, repeatable):
    description = "Intel MKL 2026.2-Product, MKL_CBWR " + ("AUTO" if repeatable else "OFF")
    monkeypatch.setattr(bayesian, "blas_repeatability", lambda: (repeatable, description))
    result = _run()
    assert result.diagnostics["blas_repeatable"] is repeatable and result.diagnostics["blas"] == description
    assert (MKL_WARNING in result.warnings) is not repeatable
    assert result.warnings.count(MKL_WARNING) <= 1


def test_parallel_chains_give_the_sequential_draws(hmc_result, worker_processes, monkeypatch):
    in_this_process = []

    def counted(*args, **kwargs):
        in_this_process.append(1)
        return generate_tmg(*args, **kwargs)

    generate_tmg = hmc.generate_tmg
    monkeypatch.setattr(hmc, "generate_tmg", counted)  # workers import the module afresh, without this patch
    parallel = _run(parallel=True)
    assert np.array_equal(parallel.Xs_gamma_chains, hmc_result.Xs_gamma_chains)
    np.testing.assert_array_equal(parallel.lower_bound, hmc_result.lower_bound)
    assert in_this_process == []  # every chain ran in a worker process, none here


def test_cancellation_stops_within_one_trajectory(hmc_result):
    draws = []

    def callback(event):
        if event.phase == "sampler_progress":
            draws.append(event.current)
            return len(draws) < 5

    with pytest.raises(CancelledByCallback):
        api.run_bayesian(example_subset(), **SMALL, progress_callback=callback)
    assert draws == [1, 2, 3, 4, 5]


def test_parallel_cancellation_does_not_wait_for_a_chain_to_finish(worker_processes):
    events, workers, before = [], set(), set(multiprocessing.active_children())

    def callback(event):
        if event.phase.startswith("sampler_"):
            events.append(event.phase)
            workers.update(set(multiprocessing.active_children()) - before)
            return False

    # Chains of 20000 draws take minutes: the cancel is asked for while they run, twice a second.
    long_chains = {**SMALL, "NMC_sample": 20000, "n_chains": 3}
    with pytest.raises(CancelledByCallback):
        api.run_bayesian(example_subset(), **long_chains, parallel=True, progress_callback=callback)
    assert events == ["sampler_waiting"]
    assert len(workers) == min(3, os.cpu_count()) and os.getpid() not in {worker.pid for worker in workers}
    for worker in workers:  # the cancel stopped them: none is left running, nor waited for at exit
        worker.join(timeout=30)
    assert not [worker for worker in workers if worker.is_alive()]


@pytest.mark.parametrize("source", ["file", "stdin"])
def test_parallel_chains_that_cannot_start_their_processes_run_sequentially_and_say_so(
    tmp_path, worker_processes, source
):
    # A script without the __main__ guard would run again, whole, in every worker, and one read from standard
    # input would fail with a SolverError about a terminated process pool: the chains run sequentially instead.
    out = tmp_path / "draws.npy"
    code = (
        "import numpy as np\nfrom pyDRTtools import api\n"
        f"f = api.load_eis_file({str(EXAMPLE)!r})\n"
        "e = api.EIS_object(f.freq[::3], f.Z_prime[::3], f.Z_double_prime[::3])\n"
        f"result = api.run_bayesian(e, **{SMALL!r}, parallel=True)\n"
        f"np.save({str(out)!r}, result.Xs_gamma_chains)\nprint('finished')\n"
    )
    script = tmp_path / "unguarded.py"
    script.write_text(code, encoding="utf-8")
    command = [sys.executable, str(script)] if source == "file" else [sys.executable, "-"]
    # Python reads a script from standard input as UTF-8; text=True alone would encode it with the locale's code
    # page (cp1252 on Windows), which breaks on a path with a non-ASCII letter.
    done = subprocess.run(
        command,
        input=code if source == "stdin" else None,
        capture_output=True,
        encoding="utf-8",
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1"},
    )
    assert done.returncode == 0 and done.stdout.count("finished") == 1, done.stderr
    assert "could not start its worker processes" in done.stderr
    assert ('under `if __name__ == "__main__":`' in done.stderr) == (source == "file")  # what each worker said
    assert np.array_equal(np.load(out), _run().Xs_gamma_chains)


def test_parallel_chains_the_host_refuses_run_sequentially_with_the_serial_draws(monkeypatch, hmc_result):
    # A sandbox that forbids the fork server's AF_UNIX socket (the 2.5.1 audit) or a denied CreateProcess (Windows).
    error = refuse_worker_processes(monkeypatch)
    fallback = (
        "parallel=True could not start its worker processes, so the chains ran one after the other, "
        f"with the same draws. ({error})"
    )
    with expected_warnings(f"^{re.escape(fallback)}$", *FEW_DRAWS["required"], allowed=FEW_DRAWS["allowed"]):
        result = api.run_bayesian(example_subset(), **SMALL, parallel=True)
    assert error.startswith("PermissionError: ")
    assert np.array_equal(result.Xs_gamma_chains, hmc_result.Xs_gamma_chains)
    np.testing.assert_array_equal(result.lower_bound, hmc_result.lower_bound)


def test_on_a_host_that_refuses_worker_processes_the_tests_that_need_them_skip_and_say_why():
    tests = [
        "test_parallel_chains_give_the_sequential_draws",
        "test_parallel_cancellation_does_not_wait_for_a_chain_to_finish",
        "test_parallel_chains_that_cannot_start_their_processes_run_sequentially_and_say_so",
    ]
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "--refuse-worker-processes", "-p", "no:cacheprovider", "-rs", "-q"]
        + [f"tests/test_bayesian.py::{test}" for test in tests],
        capture_output=True,
        encoding="utf-8",
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1"},
    )
    assert done.returncode == 0 and re.search(r"^4 skipped in ", done.stdout, re.M), done.stdout
    # -rs lists each reason with the number of tests it skipped: the reason and the error of the host.
    reason = r"this host refuses the worker processes of parallel chains \(PermissionError: \S.*\)"
    skipped = re.findall(rf"^SKIPPED \[(\d+)\] .*?: {reason}", done.stdout, re.M)
    assert sum(map(int, skipped)) == 4, done.stdout


@pytest.mark.parametrize(
    ("stage", "error"),
    [
        ("submit", OSError("AF_UNIX path too long")),
        ("__init__", NotImplementedError("This Python build lacks multiprocessing.synchronize")),
    ],
)
def test_parallel_chains_whose_processes_the_system_refuses_run_sequentially_and_name_the_error(
    monkeypatch, hmc_result, stage, error
):
    # With a temporary folder whose path is longer than a socket address, the first worker process fails to
    # start with an OSError; the chains then run sequentially, so the GUI and `pyDRTtools batch` still sample.
    def refused(*args, **kwargs):
        raise error

    monkeypatch.setattr(concurrent.futures.process.ProcessPoolExecutor, stage, refused)
    fallback = rf"could not start its worker processes, .*\({type(error).__name__}: {error}\)"
    with expected_warnings(fallback, *FEW_DRAWS["required"], allowed=FEW_DRAWS["allowed"]):
        result = api.run_bayesian(example_subset(), **SMALL, parallel=True)
    assert np.array_equal(result.Xs_gamma_chains, hmc_result.Xs_gamma_chains)


def test_a_pool_that_breaks_after_a_chain_finished_is_not_reported_as_one_that_could_not_start(monkeypatch, hmc_result):
    # A pool whose processes started and finished a chain, and then lost one (killed by the system, out of memory):
    # the chains run again sequentially, with the same draws, and the warning says what happened.
    class PoolThatBreaks:
        def __init__(self, *args, **kwargs):
            self._processes = {}

        def submit(self, function, task):
            future = concurrent.futures.Future()
            if task[6] == 0:
                future.set_result(function(task))
            else:
                broken = concurrent.futures.process.BrokenProcessPool("a process was terminated abruptly")
                threading.Timer(0.1, future.set_exception, [broken]).start()
            return future

        def shutdown(self, wait=True, cancel_futures=False):
            pass

    monkeypatch.setattr(bayesian, "ProcessPoolExecutor", PoolThatBreaks)
    fallback = (
        "^parallel=True lost its worker processes after 1 of 2 chains had finished, so the chains ran again one "
        "after the other, with the same draws. A worker process ended abruptly, as when the system stops it for lack "
        "of memory.$"
    )
    with expected_warnings(fallback, *FEW_DRAWS["required"], allowed=FEW_DRAWS["allowed"]):
        result = api.run_bayesian(example_subset(), **SMALL, parallel=True)
    assert np.array_equal(result.Xs_gamma_chains, hmc_result.Xs_gamma_chains)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_chain_that_cannot_move_fails_fast_and_keeps_the_map():
    # On the legacy grid 1/f noiseless data select a tiny lambda through the blocked-kf-1se fallback; most HMC
    # trajectories then hit the bounce cap (1000 here, to keep the test short), and the mixing check stops the run
    # after the first 100 of chain 0. (At the default cap only 11 of the first 30 do, as the chain leaves its
    # interior start: a 30-draw run samples, with R-hat 2.8 and a warning.)
    events = []

    def callback(event):
        if event.phase == "sampler_progress":
            events.append(event.current)

    draws = {**SMALL, "NMC_sample": 150, "burn_in": 50, "max_bounces_per_trajectory": 1000}
    with pytest.raises(SolverError) as info:
        api.run_bayesian(
            api.load_eis_file(EXACT_ZARC), **draws, **LEGACY_GRID, fallback_on_boundary=True, progress_callback=callback
        )
    assert len(events) == hmc.MIXING_CHECK_AFTER
    assert re.search(STUCK, str(info.value))
    assert isinstance(info.value.details["simple_result"], SimpleResult)
    assert "cv_type='custom'" in str(info.value)
    assert "tiny" in str(info.value)


LIB = ROOT / "tutorial" / "data" / "measured" / "LIB_data.txt"
# The two errors of a sampler that does not mix: no trajectory moved (the stall check of chain 0), or more than half
# reached the reflection cap or too few moved (the mixing check of every chain).
STUCK = "could not move|hardly moves"


LIB_FALLBACK = (
    "mGCV selected lambda=1e-08, the lower end of the search interval [1e-08, 100]; blocked-kf-1se was used instead."
)


def test_a_tiny_lower_end_selection_falls_back_to_blocked_kf_1se_in_one_pass_and_samples(monkeypatch):
    # On the legacy grid 1/f mGCV has no interior minimum on LIB_data.txt and selects 1e-8, where every HMC
    # trajectory hit the bounce cap.
    # fallback_on_boundary="auto" selects with blocked-kf-1se in the one Simple run, which warns once.
    calls = []
    real = bayesian.simple_run.execute_simple_run
    monkeypatch.setattr(
        bayesian.simple_run, "execute_simple_run", lambda *args, **kwargs: calls.append(1) or real(*args, **kwargs)
    )
    # The final fit peaks at the fast end, so the fallback also advises to select lambda again on an extended grid.
    allowed = (
        *FEW_DRAWS["required"],
        *FEW_DRAWS["allowed"],
        r"The DRT peaks at tau = ",
        r"The credible band past",
        r"The lambda selection fell back, or refused its fallback",
    )
    with expected_warnings(re.escape(LIB_FALLBACK), allowed=allowed) as caught:
        result = api.run_bayesian(LIB, NMC_sample=60, burn_in=30, n_chains=2, seed=1, **LEGACY_GRID)
    assert len(calls) == 1 and [str(record.message) for record in caught].count(LIB_FALLBACK) == 1
    selection = result.simple.lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "blocked-kf-1se")
    assert result.options.cv_type == "mGCV" and result.options.fallback_on_boundary == "auto"
    assert result.simple.lambda_value == pytest.approx(10.0**-3.6, rel=1e-12) and not selection.at_boundary
    assert selection.fallback_reason == LIB_FALLBACK and result.warnings.count(LIB_FALLBACK) == 1
    assert np.all(np.isfinite(result.upper_bound)) and result.diagnostics["ess_bulk_min"] > 0.0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_an_explicit_opt_out_of_the_fallback_keeps_the_lower_end_and_reports_the_stuck_sampler():
    # fallback_on_boundary=False is respected, as cv_type='custom' is: the run keeps mGCV's 1e-8 (legacy grid 1/f).
    # 100 draws, so that the mixing check counts 100 trajectories: with 60 the run completed for up to 2 of seeds 1
    # to 20 on each stack, with 100 it stopped for all 20 on Windows and Linux, both stacks each.
    with pytest.raises(SolverError, match=STUCK) as info:
        api.run_bayesian(LIB, NMC_sample=100, burn_in=50, n_chains=2, seed=1, fallback_on_boundary=False, **LEGACY_GRID)
    selection = info.value.details["simple_result"].lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "mGCV")
    assert selection.at_boundary and selection.lambda_ < 1.1e-8 and selection.fallback_reason == ""
    assert "tiny" in str(info.value) and "cv_type='custom'" in str(info.value)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_custom_tiny_lambda_is_kept_and_reports_the_stuck_sampler():
    # The legacy grid 1/f, on which HMC cannot move at 1e-8 on this spectrum. 100 draws, as in the test above.
    with pytest.raises(SolverError, match=STUCK) as info:
        api.run_bayesian(
            LIB, NMC_sample=100, burn_in=50, n_chains=2, seed=1, cv_type="custom", reg_param=1e-8, **LEGACY_GRID
        )
    simple = info.value.details["simple_result"]
    assert isinstance(simple, SimpleResult) and simple.lambda_value == 1e-8
    assert simple.lambda_selection.effective_method == "custom"


def test_a_fallback_lambda_no_larger_than_the_boundary_lambda_is_not_used():
    # On noise-free 1ZARC_exact.csv blocked-kf-1se widens its grid below 1e-8 and selects about 6e-12, where HMC
    # cannot move (see the stuck test above), while it samples at the boundary 1e-8: "auto" keeps the boundary.
    with expected_warnings(
        r"mGCV selected lambda=\S+ on the lower end of the search interval",
        # Many trajectories still need more reflections than allowed at this lambda; the chains move.
        allowed=(*FEW_DRAWS["required"], *FEW_DRAWS["allowed"], r"of the HMC trajectories needed more than"),
    ):
        result = api.run_bayesian(api.load_eis_file(EXACT_ZARC), **SMALL)
    selection = result.simple.lambda_selection
    assert (selection.requested_method, selection.effective_method) == ("mGCV", "mGCV")
    assert selection.at_boundary and selection.lambda_ < 1.1e-8 and selection.fallback_reason == ""
    assert np.all(np.isfinite(result.upper_bound)) and result.diagnostics["ess_bulk_min"] > 0.0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_broad_basis_at_an_ordinary_lambda_is_named_as_the_cause():
    # FWHM Coefficient 0.3 (epsilon 2.17): mGCV selects about 5e-4, as in the default run, and HMC is stuck.
    with pytest.raises(SolverError) as info:
        api.run_bayesian(EXAMPLE, coeff=0.3, NMC_sample=300, burn_in=150, seed=3)
    simple = info.value.details["simple_result"]
    text = str(info.value)
    assert 1e-4 < simple.lambda_value < 1e-3
    assert f"ε = {simple.epsilon:.3g}" in text and "coeff = 0.3" in text and "narrower basis" in text
    assert "tiny" not in text and "1e-6" not in text


def _dense_example():
    # coeff 3.5 gives epsilon 25.3 on the example: the Gaussian basis is exactly 0 on the end rows of out_tau.
    simple = api.run_simple(EXAMPLE, coeff=3.5)
    B = rbf_kernels.rbf_eval("Gaussian", np.log(simple.out_tau)[:, None] - np.log(simple.tau)[None, :], simple.epsilon)
    return simple, np.all(B == 0.0, axis=1)


def test_rows_where_the_basis_is_zero_are_left_out_of_r_hat_and_ess():
    simple, zero = _dense_example()
    # The zero rows are the first and the last rows of out_tau, beyond the reach of the end bases.
    rows = np.flatnonzero(zero)
    head = rows[rows < zero.size // 2]
    tail = rows[rows >= zero.size // 2]
    assert head.size >= 3 and tail.size >= 3
    assert head.tolist() == list(range(head.size)) and tail.tolist() == list(range(zero.size - tail.size, zero.size))
    options = api.BayesianOptions(coeff=3.5, NMC_sample=60, burn_in=30, n_chains=2)
    chains = np.random.default_rng(0).uniform(0.5, 1.5, size=(2, simple.tau.size, 60)) * np.max(simple.x)
    _, band = bayesian._bands(simple, chains, options)
    assert np.all(band["lower"][zero] == 0.0) and np.all(band["upper"][zero] == 0.0)
    assert np.all(np.isinf(band["rhat"][zero]))
    assert np.isfinite(band["rhat_max"]) and band["rhat_max"] == np.max(band["rhat"][~zero])
    assert band["ess_bulk_min"] > 0.0 and band["ess_tail_min"] > 0.0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_dense_grid_with_zero_basis_rows_samples():
    _, zero = _dense_example()
    result = api.run_bayesian(EXAMPLE, coeff=3.5, NMC_sample=60, burn_in=30, n_chains=2, seed=11)
    assert np.all(result.lower_bound[zero] == 0.0) and np.all(result.upper_bound[zero] == 0.0)
    assert np.isfinite(result.diagnostics["rhat_max"]) and result.diagnostics["ess_bulk_min"] > 0.0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_fixed_lambda_lets_the_noiseless_spectrum_sample():
    result = api.run_bayesian(api.load_eis_file(EXACT_ZARC), **SMALL, cv_type="custom", reg_param=1e-4)
    assert result.method == "bayesian" and np.all(np.isfinite(result.upper_bound))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_holding_r_and_l_at_the_map_conditions_the_gaussian_and_keeps_the_map():
    ridge = {"rbf_type": "PWL", "induct_used": 1, "cv_type": "custom", "reg_param": 1e-3}
    entry = zarc_entry(np.logspace(-2.0, 6.0, 8), elements=((1.0, 5e-2, 0.8),), R_inf=0.4, L=2e-6)
    simple = api.run_simple(entry, **ridge)
    names = ("gamma", "mu", "residual_real", "residual_imag", "resistance", "inductance")
    before = {name: np.array(getattr(simple, name)) for name in names}

    result = api.run_bayesian(entry, NMC_sample=30, burn_in=10, n_chains=2, seed=123, **ridge)

    # Exact Gaussian conditioning on (L, R_inf) = x_MAP[:2]: precision P_SS, linear term mu_numerator_S - P_SF x_F.
    s = result.simple
    assert s.N_RL == 2 and s.x_map[0] == pytest.approx(s.inductance) and s.x_map[1] == pytest.approx(s.resistance)
    P, F, S = s.Sigma_inv, slice(0, 2), slice(2, None)
    np.testing.assert_array_equal(result.Sigma_inv_gamma, 0.5 * P[S, S] + 0.5 * P[S, S].T)
    conditional_mean = np.linalg.solve(P[S, S], s.mu_numerator[S] - P[S, F] @ s.x_map[F])
    np.testing.assert_allclose(
        result.mu_gamma, conditional_mean, rtol=1e-8, atol=1e-10 * np.abs(conditional_mean).max()
    )
    for name, value in before.items():
        assert_roundoff_equal(getattr(result.simple, name), value, dimension=result.simple.gamma.size)


def _scaled_example(scale=1e-4):
    # The example at 1 mΩ polarisation: at coeff 3.5 some rows of the Gaussian basis are subnormal, not zero.
    entry = api.load_eis_file(EXAMPLE)
    return api.EIS_object(entry.freq, entry.Z_prime * scale, entry.Z_double_prime * scale)


def test_negligible_rows_are_those_below_rounding_of_the_largest_basis_value():
    row_max = np.array([1.0, 0.5, 1e-10, 3e-16, 2e-16, 1e-322, 0.0])
    assert bayesian._negligible_rows(row_max).tolist() == [False, False, False, False, True, True, True]


def test_rows_with_a_subnormal_basis_are_left_out_of_r_hat_and_ess():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simple = api.run_simple(_scaled_example(), coeff=3.5)
    B = rbf_kernels.rbf_eval("Gaussian", np.log(simple.out_tau)[:, None] - np.log(simple.tau)[None, :], simple.epsilon)
    subnormal = np.any(B != 0.0, axis=1) & (np.max(B, axis=1) < np.finfo(float).tiny)
    assert subnormal.any()
    options = api.BayesianOptions(coeff=3.5, NMC_sample=60, burn_in=30, n_chains=2)
    chains = np.random.default_rng(0).uniform(0.5, 1.5, size=(2, simple.tau.size, 60)) * np.max(simple.x)
    _, band = bayesian._bands(simple, chains, options)
    # Subnormal rows are negligible next to the largest basis value, so R-hat and ESS leave them out, whatever
    # R-hat their rounding-level draws give.
    row_max = np.max(rbf_kernels.basis_matrix(simple.out_tau, simple.tau, simple.epsilon, "Gaussian"), axis=1)
    negligible = bayesian._negligible_rows(row_max)
    assert negligible[subnormal].all()
    assert band["rhat_max"] == np.max(band["rhat"][~negligible])
    assert np.isfinite(band["rhat_max"]) and band["ess_bulk_min"] > 0.0 and band["ess_tail_min"] > 0.0
    assert band["negligible_rows"] >= np.count_nonzero(subnormal) + np.count_nonzero(np.all(B == 0.0, axis=1))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_example_at_one_milliohm_samples_with_a_narrow_basis():
    # The subnormal rows must not make the run report "The chains did not move: R-hat inf, bulk ESS 0".
    result = api.run_bayesian(_scaled_example(), coeff=3.5, NMC_sample=60, burn_in=30, n_chains=2, seed=11)
    d = result.diagnostics
    assert np.isfinite(d["rhat_max"]) and d["ess_bulk_min"] > 0.0 and d["negligible_rows"] > 6
    assert np.all(result.lower_bound >= 0.0)


def test_the_stuck_advice_does_not_point_to_a_gibbs_sampler():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simple = api.run_simple(EXAMPLE, coeff=0.3)
    text = bayesian._stuck_advice(simple, api.BayesianOptions(coeff=0.3))
    assert "gibbs" not in text.lower() and "does not mix" not in text


def test_the_gibbs_sampler_is_refused_and_the_others_are_accepted():
    for build in (api.BayesianOptions, api.BayesianOptions.build):
        with pytest.raises(OptionError, match="sampler='gibbs' is not available:"):
            build(sampler="gibbs")
        assert [build(sampler=name).sampler for name in ("auto", "rejection", "hmc")] == ["auto", "rejection", "hmc"]
    with pytest.raises(OptionError, match="sampler='gibbs' is not available:"):
        api.run_bayesian(example_subset(), sampler="gibbs", **SMALL)
    assert api.BayesianOptions().sampler == "auto"


@pytest.mark.parametrize("chunk_size", [1, 64])
def test_passing_chunk_size_is_refused(chunk_size):
    message = "chunk_size is not available: the band quantiles are evaluated in fixed chunks of 64"
    for build in (api.BayesianOptions, api.BayesianOptions.build):
        with pytest.raises(OptionError, match=message):
            build(chunk_size=chunk_size)
    with pytest.raises(OptionError, match=message):
        api.run_bayesian(example_subset(), chunk_size=chunk_size, **SMALL)


def test_the_stuck_advice_does_not_narrow_a_basis_narrower_than_the_default():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simple = api.run_simple(EXAMPLE, coeff=3.5)
    text = bayesian._stuck_advice(simple, api.BayesianOptions(coeff=3.5))
    assert "narrower basis" not in text and "reg_param" in text


# Two RC elements on 51 frequencies from 10 kHz to 0.1 Hz, collocated on a grid nine decades wide, so that
# the fastest basis functions respond like a series resistance; 1 mOhm of seeded noise.
FAST_TAIL_FREQ = np.logspace(4.0, -1.0, 51)
FAST_TAIL_GRID = tuple(np.logspace(-7.0, 2.0, 91))


def _two_rc_entry(R_inf, elements):
    omega = 2.0 * np.pi * FAST_TAIL_FREQ
    Z = R_inf + sum(R / (1.0 + 1j * omega * tau) for R, tau in elements)
    rng = np.random.default_rng(0)
    Z = Z + 1e-3 * (rng.standard_normal(Z.size) + 1j * rng.standard_normal(Z.size))
    return api.EIS_object(FAST_TAIL_FREQ, Z.real, Z.imag)


def _two_rc_band(entry, **ridge):
    # Without the smoothing bias in sigma the posterior presses on many walls; short trajectories keep moving.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return api.run_bayesian(
            entry, tau_grid=FAST_TAIL_GRID, cv_type="custom", NMC_sample=600, burn_in=300, n_chains=2, seed=1,
            trajectory_time=np.pi / 32, **ridge,
        )  # fmt: skip


def test_holding_r_inf_at_the_map_keeps_the_band_out_of_the_fast_tail():
    # Integrating out an unconstrained R_inf lets it go negative and trade with a ~10 Ohm plateau of the
    # fastest basis functions, which respond like a resistance (an upper bound of 10.7 Ohm there).
    # The default sampler takes the rejection envelope here: independent draws, 0.04 Ohm. (HMC with these 2 x 300
    # draws does not converge, R-hat about 3, and its bound depends on the starts: 0.05 to 1.2 Ohm.)
    entry = _two_rc_entry(10.0, ((20.0, 1e-3), (10.0, 1e-1)))
    result = _two_rc_band(entry, reg_param=1e-2, induct_used=1)
    assert result.simple.N_RL == 2 and result.diagnostics["sampler"] == "rejection"
    assert np.max(result.upper_bound[result.out_tau < 1e-4]) < 0.35
    peak = np.argmax(result.simple.gamma)
    assert result.lower_bound[peak] <= result.simple.gamma[peak] <= result.upper_bound[peak]


def test_the_band_is_conditioned_on_the_map_r_inf_and_contains_a_fast_map_peak():
    # The 20 Ohm arc at 2e-5 s: conditioning on R_inf_MAP (not on the unconstrained mean) is exact.
    entry = _two_rc_entry(5.0, ((20.0, 2e-5), (8.0, 0.2)))
    result = _two_rc_band(entry, reg_param=1e-3, induct_used=0)
    simple = result.simple
    fast = np.flatnonzero((simple.out_tau > 2e-6) & (simple.out_tau < 2e-4))
    peak = fast[np.argmax(simple.gamma[fast])]
    assert simple.out_tau[peak] == pytest.approx(2e-5, rel=0.1) and simple.gamma[peak] == pytest.approx(18.4, abs=0.5)
    assert result.lower_bound[peak] < simple.gamma[peak] < result.upper_bound[peak]


def test_the_slow_tail_band_is_not_inflated_by_a_smoothing_bias_noise_estimate():
    # 0.05 Ohm noise; at lambda = 1e-2 the residual SD of the MAP fit is mostly smoothing bias, and the band
    # past the slowest data scales as sigma / sqrt(lambda): a noise estimate that took in that bias would lift the
    # upper bound above 5 Ohm for tau > 10 s.
    omega = 2.0 * np.pi * FAST_TAIL_FREQ
    Z = 5.0 + 20.0 / (1.0 + 1j * omega * 2e-3) + 8.0 / (1.0 + 1j * omega * 0.2)
    rng = np.random.default_rng(42)
    Z = Z + 0.05 * (rng.standard_normal(Z.size) + 1j * rng.standard_normal(Z.size))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = api.run_bayesian(
            api.EIS_object(FAST_TAIL_FREQ, Z.real, Z.imag), tau_grid=np.logspace(-7.0, 2.0, 91), cv_type="custom",
            reg_param=1e-2, induct_used=1, NMC_sample=400, burn_in=200, n_chains=2, seed=1,
            trajectory_time=np.pi / 8,
        )  # fmt: skip
    assert 0.03 < result.simple.noise_diagnostics["sigma_re"] < 0.1
    assert np.max(result.upper_bound[result.out_tau > 10.0]) < 1.5


def test_the_default_burn_in_is_half_of_the_draws():
    assert api.BayesianOptions(NMC_sample=200).burn_in == 100
    assert api.BayesianOptions(NMC_sample=2000).burn_in == 1000
    assert api.BayesianOptions(NMC_sample=11).burn_in == 5
    assert api.BayesianOptions(NMC_sample=200, burn_in=20).burn_in == 20
    with pytest.raises(OptionError, match="at least 6 draws"):
        api.BayesianOptions(NMC_sample=10)


def test_an_nmc_sample_override_on_an_options_object_keeps_the_default_half_burn_in():
    """``BayesianOptions`` stores the resolved burn-in (375 of 750). An override of ``NMC_sample`` alone carried that
    number over: 2000 draws kept a burn-in of 375, and 300 draws were refused for a ``burn_in`` the user never set."""
    options = api.BayesianOptions()
    assert (options.NMC_sample, options.burn_in) == (750, 375)
    assert (
        api.build_options("bayesian", options, NMC_sample=2000).burn_in == api.BayesianOptions(NMC_sample=2000).burn_in
    )
    assert api.build_options("bayesian", options, NMC_sample=300).burn_in == 150
    assert api.build_options("bayesian", options, NMC_sample=11).burn_in == 5
    # A burn-in that is not the half of the draws was chosen, and stays; so does one given with the override.
    assert api.build_options("bayesian", api.BayesianOptions(burn_in=100), NMC_sample=2000).burn_in == 100
    assert api.build_options("bayesian", options, NMC_sample=2000, burn_in=375).burn_in == 375
    assert api.build_options("bayesian", options, seed=3).burn_in == 375  # another override leaves it alone
    # Without an options object there is no stored burn-in to look at.
    assert api.build_options("bayesian", NMC_sample=100).burn_in == 50
    assert api.build_options("bayesian", NMC_sample=100, burn_in=10).burn_in == 10


def test_the_start_is_interior_although_most_map_coefficients_are_zero():
    """The MAP raised by 0.1 marginal sd, bounded by the largest MAP coefficient: strictly inside gamma >= 0, off the
    walls where most NNLS coefficients sit."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simple = api.run_simple(_noisy_two_rc_entry(), cv_type="mGCV")
    assert np.median(simple.x) == 0.0
    Q, _, x0 = bayesian._sampling_target(simple)
    sd = np.sqrt(np.diagonal(np.linalg.inv(Q)))
    spread = np.minimum(sd, np.max(simple.x))
    assert np.all(x0 > 0.0)
    np.testing.assert_allclose(x0 - simple.x, bayesian.START_SD_FRACTION * spread, rtol=1e-6)


def test_the_chains_after_the_first_start_higher_and_apart(monkeypatch):
    starts = []
    generate = hmc.generate_tmg

    def recording(Q, r, initial_X, *args, **kwargs):
        starts.append(np.array(initial_X))
        return generate(Q, r, initial_X, *args, **kwargs)

    monkeypatch.setattr(hmc, "generate_tmg", recording)
    _run(n_chains=3)
    simple = api.run_simple(example_subset())
    _, _, x0 = bayesian._sampling_target(simple)
    scale = bayesian._sampling_scale(simple)
    np.testing.assert_allclose(starts[0], x0 / scale, rtol=1e-12)
    for start in starts[1:]:
        assert np.all(start >= starts[0]) and np.any(start > starts[0])
    assert not np.array_equal(starts[1], starts[2])


def _noisy_two_rc_entry():
    omega = 2.0 * np.pi * FAST_TAIL_FREQ
    Z = 5.0 + 20.0 / (1.0 + 1j * omega * 2e-3) + 8.0 / (1.0 + 1j * omega * 0.2)
    rng = np.random.default_rng(42)
    Z = Z + 0.05 * (rng.standard_normal(Z.size) + 1j * rng.standard_normal(Z.size))
    return api.EIS_object(FAST_TAIL_FREQ, Z.real, Z.imag)


def test_a_noisy_two_rc_spectrum_at_the_mgcv_lambda_samples_with_pwl():
    # mGCV selects lambda ~5e-6. From the MAP, on the walls, pi/2 trajectories would exceed the bounce cap; from
    # the interior start none reaches the cap. (sampler="auto" takes the rejection envelope on this spectrum; the
    # HMC diagnostics are checked here.)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = api.run_bayesian(
            _noisy_two_rc_entry(), rbf_type="PWL", cv_type="mGCV", NMC_sample=200, n_chains=2, seed=1, sampler="hmc"
        )
    simple, d = result.simple, result.diagnostics
    assert result.options.burn_in == 100 and d["draws_per_chain"] == 100
    assert all(hmc.MIN_TRAJECTORY_TIME <= t <= np.pi / 2 for t in d["trajectory_time"])
    assert d["capped_fraction"] < 0.05 and len(d["random_trajectory_time"]) == 2
    assert np.isfinite(d["rhat_max"]) and d["ess_bulk_min"] > 0.0
    assert np.all(result.Xs_gamma_chains >= 0.0) and np.all(result.lower_bound >= 0.0)
    # The PWL band is pointwise on the fine output grid, not on the collocation coefficients.
    assert result.out_tau.size > simple.tau.size
    retained = result.Xs_gamma_chains[:, :, result.options.burn_in :]
    flat = retained.transpose(1, 0, 2).reshape(retained.shape[1], -1)
    gamma = rbf_kernels.x_to_gamma(flat, result.out_tau, simple.tau, simple.epsilon, "PWL")[1]
    tail = (1.0 - result.options.credible_level) / 2.0
    lower, upper = np.quantile(gamma, (tail, 1.0 - tail), axis=1)
    atol = 1e-12 * np.max(np.abs(gamma))
    np.testing.assert_allclose(result.lower_bound, lower, rtol=1e-10, atol=atol)
    np.testing.assert_allclose(result.upper_bound, upper, rtol=1e-10, atol=atol)


def test_a_band_much_wider_past_the_measured_timescales_warns():
    simple = types.SimpleNamespace(frequency=np.array([1e3, 1.0]))
    out_tau = np.logspace(-6.0, 1.0, 8)  # the measured window is [1.6e-4, 0.16] s
    inside = (out_tau >= 1.0 / (2e3 * np.pi)) & (out_tau <= 1.0 / (2.0 * np.pi))
    band = {"lower": np.zeros(8), "upper": np.where(inside, 1.0, 1.4)}
    assert bayesian._tail_warning(simple, out_tau, band) is None
    band["upper"] = np.where(inside, 1.0, 1.6)
    assert "past the measured timescales" in bayesian._tail_warning(simple, out_tau, band)
    assert bayesian._tail_warning(simple, out_tau[inside], {k: v[inside] for k, v in band.items()}) is None


def test_the_bayesian_prior_is_a_function_space_penalty_not_the_coefficient_identity():
    with pytest.raises(OptionError, match="function-space prior"):
        api.BayesianOptions(der_used="coefficient identity")
    with pytest.raises(OptionError, match="function-space prior"):
        api.run_bayesian(example_subset(), der_used="coefficient identity", **SMALL)
    assert api.RidgeOptions(der_used="coefficient identity").der_used == "coefficient identity"
    # "0th order" is the L2 Gram matrix int gamma(u)**2 du, a function norm the prior may take.
    for spelling in ("0th order", "zeroth order"):
        assert api.BayesianOptions(der_used=spelling).der_used == "0th order"


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("exponent", [-20, -10, 10])
def test_the_draws_scale_exactly_with_the_data_by_a_power_of_two(exponent):
    """The sampler runs on x / scale with a power-of-two scale, and its start has no absolute floor: the same
    spectrum at a power of two times its impedance gives the same draws times that power."""
    entry = api.load_eis_file(EXAMPLE)
    factor = 2.0**exponent
    scaled = api.EIS_object(entry.freq, entry.Z_prime * factor, entry.Z_double_prime * factor)
    run = dict(cv_type="custom", reg_param=1e-3, NMC_sample=40, burn_in=20, n_chains=1, seed=5, parallel=False)
    reference, result = api.run_bayesian(entry, **run), api.run_bayesian(scaled, **run)
    np.testing.assert_array_equal(result.Xs_gamma_chains, factor * reference.Xs_gamma_chains)
    np.testing.assert_array_equal(result.upper_bound, factor * reference.upper_bound)
    assert result.diagnostics["sampling_scale"] == factor * reference.diagnostics["sampling_scale"]
    assert result.diagnostics["rhat_max"] == reference.diagnostics["rhat_max"]


def test_the_sampling_scale_is_the_power_of_two_nearest_the_rms_impedance():
    simple = types.SimpleNamespace(b_re=np.full(4, 3.0), b_im=np.full(4, -4.0))  # RMS 5/sqrt(2) = 3.54
    assert bayesian._sampling_scale(simple) == 4.0
    assert bayesian._sampling_scale(types.SimpleNamespace(b_re=np.zeros(3), b_im=np.zeros(3))) == 1.0


# --------------------------------------------------------------------------- the sharp single RC

# Dataset A: a noise-free single RC; Gaussian basis at FWHM Coefficient 0.5 (epsilon 3.676), 1st order,
# combined data, no L. Most MAP coefficients sit on gamma = 0. Besides ten frequencies per decade the file has
# 1/(2 pi tau_0) = 1.5915 Hz, 0.0018 decade from 1.5849 Hz, so either node rule doubles one node. On tau = 1/f, the
# grid of MATLAB and of the first two tests, the pair lies at 0.63 s, where the DRT is zero, and its two walls are
# nearly parallel; on the default grid it lies on tau_0, where both coefficients are positive.
SHARP_RC = ROOT / "tests" / "fixtures" / "A_RC_Ohm_Ohm.csv"
SHARP_RC_OPTIONS = {
    "rbf_type": "Gaussian", "shape_control": "FWHM Coefficient", "coeff": 0.5, "der_used": "1st order",
    "data_used": "Combined Re-Im Data", "induct_used": 0, "cv_type": "custom", "n_chains": 4, "seed": 20261122,
    "parallel": True,
}  # fmt: skip


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_sharp_single_rc_mixes_at_lambda_0_1():
    """4 x 1000 draws. With the defaults, interior starts, travel times drawn after the first capped warmup
    trajectory and a cap of 10 000: R-hat 1.022, ESS 253 (MATLAB DRTtools: R-hat 1.022, ESS 241). About
    2.5 minutes on four cores."""
    result = api.run_bayesian(
        SHARP_RC, reg_param=0.1, NMC_sample=1000, sampler="hmc", **SHARP_RC_OPTIONS, **LEGACY_GRID
    )
    d = result.diagnostics
    assert d["rhat_max"] < 1.05 and d["ess_bulk_min"] > 100 and d["capped_fraction"] < 0.2
    assert all(d["random_trajectory_time"])


@pytest.mark.slow
def test_the_sharp_single_rc_stops_early_at_lambda_0_01():
    """At lambda 1e-2 most HMC trajectories reach the cap: the run stops after the first 100 of a chain, in seconds,
    instead of running 4 x 1000 capped transitions to an R-hat above 2. (The default sampler takes the rejection
    envelope here; see test_orthant_rejection.py.)"""
    with pytest.raises(SolverError, match="hardly moves") as info:
        api.run_bayesian(SHARP_RC, reg_param=1e-2, NMC_sample=1000, sampler="hmc", **SHARP_RC_OPTIONS, **LEGACY_GRID)
    text = str(info.value)
    assert "of the first 100 trajectories of a chain" in text and "max_bounces_per_trajectory" in text
    assert "λ = 0.01" in text and isinstance(info.value.details["simple_result"], SimpleResult)


@pytest.mark.slow
def test_on_the_default_grid_hmc_mixes_on_the_sharp_single_rc_at_lambda_0_01():
    """The doubled node lies on the peak, away from the walls: no trajectory reaches the cap, and the run completes
    without a warning (measured R-hat 1.006, bulk ESS 1259; at lambda 0.1 R-hat 1.005, ESS 916). About two minutes
    on four cores."""
    result = api.run_bayesian(SHARP_RC, reg_param=1e-2, NMC_sample=1000, sampler="hmc", **SHARP_RC_OPTIONS)
    d = result.diagnostics
    assert d["sampler"] == "hmc" and d["capped_fraction"] == 0.0 and result.warnings == ()
    assert d["rhat_max"] < 1.05 and d["ess_bulk_min"] > 400
