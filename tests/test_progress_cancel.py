"""Progress events, cooperative cancellation, and the guarantee that an interrupted run changes nothing."""

import dataclasses
import warnings

import gibbs
import numpy as np
import pytest

import pyDRTtools
from pyDRTtools import api, hmc
from pyDRTtools.exceptions import CancelledByCallback, OptionError, ProgressCallbackError, PyDRTtoolsError
from pyDRTtools.lambda_scores import LambdaScorer
from pyDRTtools.lambda_selection import select_lambda
from pyDRTtools.options import LEGACY_GRID
from pyDRTtools.progress import ProgressEvent, emit_progress

FAST_BAYES = dict(NMC_sample=8, burn_in=2, n_chains=2, seed=7)


def _event(phase="test", current=1, total=2):
    return ProgressEvent(phase, current, total, "testing", {"safe": True})


def _entry(n=40):
    frequencies = np.logspace(-2.0, 3.0, n)
    impedance = 2.0 + 5.0 / (1.0 + 2j * np.pi * frequencies * 0.1)
    return api.EIS_object(frequencies, impedance.real, impedance.imag)


def test_progress_types_are_public_and_events_frozen():
    assert issubclass(CancelledByCallback, PyDRTtoolsError) and issubclass(ProgressCallbackError, PyDRTtoolsError)
    assert pyDRTtools.ProgressEvent is ProgressEvent
    with pytest.raises(dataclasses.FrozenInstanceError):
        _event().current = 2


def test_emit_progress_return_and_exception_semantics():
    calls = []
    emit_progress(None, _event())
    emit_progress(calls.append, _event())
    emit_progress(lambda event: 0, _event())
    emit_progress(lambda event: np.bool_(False), _event())
    assert len(calls) == 1
    with pytest.raises(CancelledByCallback):
        emit_progress(lambda event: False, _event())

    original = ValueError("callback bug")

    def fail(event):
        raise original

    with pytest.raises(ProgressCallbackError) as caught:
        emit_progress(fail, _event())
    assert caught.value.__cause__ is original


@pytest.mark.parametrize("exception", [CancelledByCallback("stop"), ProgressCallbackError("bad"), KeyboardInterrupt()])
def test_emit_progress_reraises_control_exceptions_unchanged(exception):
    def fail(event):
        raise exception

    with pytest.raises(type(exception)) as caught:
        emit_progress(fail, _event())
    assert caught.value is exception


@pytest.mark.parametrize("runner", [api.run_simple, api.run_bht_consistency])
def test_noncallable_callback_is_an_option_error(runner):
    with pytest.raises(OptionError):
        runner(_entry(), progress_callback="not callable")


@pytest.mark.parametrize("cv_type", ["GCV", "LC", "blocked-kf-1se", "kf", "re-im"])
def test_cancelling_lambda_selection_stops_before_the_solve(cv_type):
    phases = []

    def callback(event):
        phases.append(event.phase)
        return not (event.phase == "lambda_selection_candidate" and event.current == 2)

    with pytest.raises(CancelledByCallback):
        api.run_simple(_entry(40), rbf_type="PWL", induct_used=2, cv_type=cv_type, progress_callback=callback)
    assert "simple_lambda_complete" not in phases


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_api_cancellation_after_the_map_carries_the_ridge_result():
    entry = _entry()

    with pytest.raises(CancelledByCallback) as caught:
        api.run_bayesian(
            entry,
            rbf_type="PWL",
            cv_type="custom",
            progress_callback=lambda event: event.phase != "sampler_progress",
            **LEGACY_GRID,
            **FAST_BAYES,
        )

    assert caught.value.details["method"] == "bayesian"
    simple = caught.value.details["simple_result"]
    assert simple.gamma.size == simple.out_tau.size == 10 * entry.freq.size


def test_compare_grids_reports_both_runs_and_cancels_either():
    events = []
    api.compare_grids(_entry(), cv_type="custom", progress_callback=events.append)
    phases = [event.phase for event in events]
    # The events of the first run, then those of the second, whose counters start again.
    first = phases[: phases.index("simple_complete") + 1]
    assert phases == first + first and first[0] == "simple_start"
    assert all(event.current == 1 for event in events)

    starts = []

    def stop_at_the_second_run(event):
        starts.append(event.phase == "simple_start")
        return sum(starts) < 2

    with pytest.raises(CancelledByCallback) as caught:
        api.compare_grids(_entry(), cv_type="custom", progress_callback=stop_at_the_second_run)
    assert caught.value.details["method"] == "simple" and sum(starts) == 2
    with pytest.raises(OptionError):
        api.compare_grids(_entry(), cv_type="custom", progress_callback="not callable")


@pytest.mark.parametrize("runner", [api.run_simple, api.run_bht_consistency])
def test_api_cancellation_names_the_method(runner):
    with pytest.raises(CancelledByCallback) as caught:
        runner(_entry(), rbf_type="PWL", progress_callback=lambda event: False)
    assert caught.value.details["method"] in ("simple", "bht_consistency")


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_bayesian_noop_callback_preserves_draws_and_reports_ordered_phases():
    options = dict(rbf_type="PWL", induct_used=2, cv_type="custom", **FAST_BAYES)
    reference = api.run_bayesian(_entry(), **options)
    events = []
    observed = api.run_bayesian(_entry(), progress_callback=events.append, **options)

    for name in ("Xs_gamma_chains", "mean", "lower_bound", "upper_bound"):
        np.testing.assert_array_equal(getattr(observed, name), getattr(reference, name))
    phases = [event.phase for event in events]
    assert phases[0] == "bayesian_start" and phases[-1] == "bayesian_complete"
    assert phases.index("simple_start") < phases.index("sampler_progress") < phases.index("credible_band_start")
    sampler_events = [event for event in events if event.phase == "sampler_progress"]
    assert [event.current for event in sampler_events] == list(range(1, 17))
    assert all(event.total == 16 for event in sampler_events)


def test_sampler_callbacks_do_not_change_draws_and_report_every_stored_draw():
    args = (np.eye(2), np.array([1.0, 1.5]), np.array([1.0, 1.5]))
    calls = []
    reference = hmc.generate_tmg(*args, L=11, rng=np.random.default_rng(42))[0]
    observed = hmc.generate_tmg(*args, L=11, rng=np.random.default_rng(42), callback=lambda i, n: calls.append((i, n)))
    np.testing.assert_array_equal(observed[0], reference)
    assert calls == [(i, 11) for i in range(1, 12)]

    args = (np.eye(2), np.array([1.0, 2.0]), np.array([0.5, 0.7]), 7)
    calls = []
    reference = gibbs.sample_positive_gibbs(*args, rng=np.random.default_rng(51))[0]
    observed = gibbs.sample_positive_gibbs(*args, rng=np.random.default_rng(51), callback=lambda i, n: calls.append(i))
    np.testing.assert_array_equal(observed[0], reference)
    assert calls == list(range(1, 8))


@pytest.mark.parametrize("cv_type", ["GCV", "mGCV", "rGCV", "LC", "kf", "re-im"])
def test_noop_progress_callback_preserves_exact_selection(cv_type):
    rng = np.random.default_rng(427)
    A_re, A_im = rng.uniform(0.1, 1.0, (20, 3)), rng.uniform(0.1, 1.0, (20, 3))
    coefficients = np.array([1.2, 0.8, 0.4])
    Z_re = A_re @ coefficients + rng.normal(0.0, 0.01, 20)
    Z_im = A_im @ coefficients + rng.normal(0.0, 0.01, 20)
    events = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        reference = select_lambda(cv_type, LambdaScorer(A_re, A_im, Z_re, Z_im, np.eye(3)), (1e-5, 1.0))
        observed = select_lambda(
            cv_type, LambdaScorer(A_re, A_im, Z_re, Z_im, np.eye(3), progress_callback=events.append), (1e-5, 1.0)
        )
    assert observed.lambda_ == reference.lambda_
    np.testing.assert_array_equal(observed.scores, reference.scores)
    assert [event.current for event in events] == list(range(1, len(events) + 1)) and len(events) > 1
    assert all(event.total is None and event.metadata["cv_type"] == cv_type for event in events)
