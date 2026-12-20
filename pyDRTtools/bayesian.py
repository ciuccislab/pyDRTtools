"""Bayesian DRT: posterior sampling around the ridge MAP and credible bands.

The ridge run supplies the Gaussian posterior of the coefficients (precision
``Sigma_inv`` and linear term ``mu_numerator``) at the selected lambda. The
series L/R are held at their nonnegative MAP values and the gamma coefficients
are sampled from the exact Gaussian conditional given them, truncated to
gamma >= 0, with exact HMC. Integrating the unconstrained series R/L out
instead would let R_inf go negative and trade it against a spurious fast-tau
plateau on extended grids. The prior is the non-hierarchical derivative
penalty only.

References
----------
F. Ciucci, C. Chen, Analysis of electrochemical impedance spectroscopy data using the distribution of relaxation times: A Bayesian and hierarchical Bayesian approach, Electrochimica Acta 167 (2015) 439-454.
M. B. Effat, F. Ciucci, Bayesian and hierarchical Bayesian based regularization for deconvolving the distribution of relaxation times from electrochemical impedance spectroscopy data, Electrochimica Acta 247 (2017) 1117-1129.
"""

from __future__ import annotations

import multiprocessing
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from . import hmc, mcmc_diagnostics, orthant_rejection, rbf_kernels, simple_run
from .exceptions import SolverError
from .linalg_utils import blas_repeatability, cholesky, symmetrize
from .progress import report_progress
from .results import BayesianResult
from .run_warnings import warn

BLAS_NOT_REPEATABLE = (
    "Intel MKL runs without conditional numerical reproducibility, so the same seed can give other draws in "
    "another process. Set the environment variable MKL_CBWR=AUTO before Python starts, or import pyDRTtools "
    "before NumPy."
)
RHAT_MAX = 1.01
ESS_MIN_PER_CHAIN = 100.0
SELF_TRANSITION_WARNING_FRACTION = 0.05
# Band width outside the measured timescales, relative to the widest band inside them, above which the run warns.
TAIL_WIDTH_WARNING_RATIO = 1.5
# Below this λ a stuck run is blamed on λ itself.
TINY_LAMBDA = 1e-6
# Two neighbouring collocation times whose step in ln(tau) is below this fraction of the median step are nearly equal:
# their basis functions are nearly the same, the posterior is nearly flat along their difference and, where the DRT
# is near zero, the walls gamma >= 0 of the two are nearly parallel, so HMC trajectories reflect between them. Two
# frequencies 0.01 % apart below a 20 uH tail: up to 95 of 100 trajectories capped at λ = 1e-2, and λ = 0.1 and 1 did
# not move the chains either; on a regular grid of the same span and size, none capped. The HMC stall messages, and
# the convergence warnings of an HMC run whose trajectories reached the cap, then name the two times and the remedies
# (that grid, the grid without one of the two times, the data without one of the two frequencies), unranked: which
# changes the fit least depends on the spectrum and on lambda.
NEARLY_EQUAL_NODE_FRACTION = 0.1
# The chains start strictly inside gamma >= 0, at the MAP raised by this fraction of the unconstrained marginal sd
# (bounded by the largest MAP coefficient, see _starts): the MAP lies on the wall gamma = 0 of most coefficients,
# where trajectories reflect the most. Chains after the first start a further |N(0, 1)| spread higher, so that chains
# that do not mix disagree and R-hat shows it. As in MATLAB DRTtools, which does not bound the sd.
START_SD_FRACTION = 0.1
# sampler="auto": the orthant rejection envelope is used when at least PILOT_MIN_ACCEPTED of PILOT_PROPOSALS pilot
# proposals are accepted. The pilot draws from its own fixed stream, so the choice depends on the fit only and the
# stream of the run's seed is left untouched; its draws are discarded. As in MATLAB DRTtools.
PILOT_PROPOSALS = 256
PILOT_MIN_ACCEPTED = 8
PILOT_SEED = 0
# Seconds between two looks at the worker processes of parallel chains: how long a cancel can take.
PARALLEL_POLL_SECONDS = 0.5
# Output-tau rows whose band quantiles are evaluated at once; the rows are independent, so it bounds memory only.
_BAND_CHUNK_ROWS = 64


def _sampling_scale(simple):
    """Return the power of two nearest the RMS of the measured impedance (1.0 when that is not positive and finite).

    The sampler runs on ``x / scale``: its numbers stay of order one whatever the impedance unit, and since a power
    of two scales floating-point numbers exactly, data multiplied by any power of two give the same draws, scaled.
    """
    b = np.concatenate((np.ravel(simple.b_re), np.ravel(simple.b_im))).astype(float)
    with np.errstate(over="ignore", invalid="ignore"):
        rms = float(np.sqrt(np.mean(b * b))) if b.size else 0.0
    if not (np.isfinite(rms) and rms > 0.0):
        return 1.0
    return float(np.ldexp(1.0, int(np.round(np.log2(rms)))))


def _sampling_problem(simple):
    """Return the gamma precision and linear term given the MAP series L/R, the gamma MAP and its marginal sd.

    The series columns ``F`` are held at ``x_MAP[F]``: the conditional Gaussian
    of the DRT columns ``S`` has precision ``Sigma_inv[S, S]`` and linear term
    ``mu_numerator[S] - Sigma_inv[S, F] @ x_MAP[F]``. ``sd`` is the standard
    deviation of each coefficient under that Gaussian without the constraint.
    All are in the units of the data; :func:`_sample` divides them by
    :func:`_sampling_scale`.
    """
    fixed, sampled = slice(0, simple.N_RL), slice(simple.N_RL, None)
    Sigma_inv = np.asarray(simple.Sigma_inv, dtype=float)
    Q = symmetrize(Sigma_inv[sampled, sampled])
    x_fixed = np.asarray(simple.x_map, dtype=float)[fixed]
    r = np.asarray(simple.mu_numerator, dtype=float)[sampled] - Sigma_inv[sampled, fixed] @ x_fixed
    x = np.maximum(np.asarray(simple.x, dtype=float), 0.0)
    # Equilibrated like the sampler's factor of Q, so a precision the sampler uses always factors here.
    factor = cholesky(Q, name="Bayesian gamma precision", equilibrate=True)
    sd = np.sqrt(np.diagonal(factor.solve(np.eye(x.size))))
    return Q, r, x, sd


def _starts(x, sd):
    """Return the start of the first chain and the scale ``spread`` of the extra |N(0, 1)| offsets of the others.

    ``spread`` is the marginal sd, but no more than the largest MAP coefficient: where the data do not constrain the
    DRT (past the measured timescales) the unconstrained sd can be a hundred times the whole DRT, and a start that far
    out would spend the burn-in coming back. The first start is the MAP raised by ``START_SD_FRACTION * spread``,
    strictly inside gamma >= 0.
    """
    largest = float(np.max(x)) if x.size else 0.0
    spread = np.minimum(sd, largest) if largest > 0.0 else sd
    return x + START_SD_FRACTION * spread, spread


def _sampling_target(simple):
    """Return the gamma precision and linear term given the MAP series L/R, and the start of the first chain.

    The start lies strictly inside gamma >= 0, off the wall gamma = 0 on which most MAP coefficients lie and where
    the trajectories reflect the most; see :func:`_starts`.
    """
    Q, r, x, sd = _sampling_problem(simple)
    return Q, r, _starts(x, sd)[0]


def _run_chain(task):
    """Sample one chain; module level so worker processes can import it."""
    Q, r, x0, spread, options, seed, chain, callback = task
    rng = np.random.default_rng(seed)
    if chain > 0:
        # Overdispersed starts, drawn from the chain's own generator so that parallel and sequential runs agree.
        x0 = x0 + spread * np.abs(rng.standard_normal(x0.size))
    return hmc.generate_tmg(
        Q,
        r,
        x0,
        L=options.NMC_sample,
        rng=rng,
        trajectory_time=options.trajectory_time,
        max_bounces=options.max_bounces_per_trajectory,
        callback=callback,
        # One stuck chain already decides the run; checking chain 0 only keeps
        # parallel and sequential runs identical.
        stuck_after=hmc.STUCK_AFTER if chain == 0 else None,
        burn_in=options.burn_in,
        random_time=options.random_trajectory_time,
        # Every chain: one that hardly moves would cost the cap on most of its trajectories and not mix.
        mixing_check=True,
    )


def importing_script_in_worker():
    """Whether this process is a worker that is importing the script of the process that started it.

    The workers of parallel chains import that script, like every multiprocessing worker. Code at its top level,
    outside ``if __name__ == "__main__":``, then runs again in each of them.
    """
    return bool(getattr(multiprocessing.current_process(), "_inheriting", False))


def _sample_parallel(tasks, n_draws, progress_callback):
    """Run one chain per worker process and return ``(results, None)``.

    When the processes could not start or died, the result is ``(None, why)``; ``why`` is the warning that says
    so, with the error of the operating system that kept them from starting.
    """
    n_chains, total = len(tasks), len(tasks) * n_draws
    # forkserver/spawn never inherit BLAS thread pools.
    method = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
    context = multiprocessing.get_context(method)
    if method == "forkserver":
        context.set_forkserver_preload([])
    pool, started, finished = None, False, 0
    could_not_start = "parallel=True could not start its worker processes, so the chains ran one after the other, with the same draws."
    try:
        pool = ProcessPoolExecutor(max_workers=min(n_chains, os.cpu_count() or 1), mp_context=context)
        # A process starts with each submission; an error of the operating system up to here is theirs, not a chain's.
        futures = [pool.submit(_run_chain, task) for task in tasks]
        started = True
        pending = set(futures)
        while pending:
            done, pending = wait(pending, timeout=PARALLEL_POLL_SECONDS, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()  # a chain's error, or BrokenProcessPool, ends the run here
            finished += len(done)
            # Between two finished chains the callback is still asked, so that a cancel takes effect.
            report_progress(
                progress_callback,
                "sampler_progress" if done else "sampler_waiting",
                f"Sampling {n_chains} chains in parallel: {finished} finished.",
                finished * n_draws if done else finished,
                total if done else None,
            )
        results = [future.result() for future in futures]
    except BaseException as exc:
        # After a cancellation, an error or a stuck chain the running chains are stopped: the interpreter
        # would wait for them at exit.
        if pool is not None:
            for process in list((pool._processes or {}).values()):
                process.terminate()
            pool.shutdown(wait=False, cancel_futures=True)
        if isinstance(exc, BrokenProcessPool) and finished:
            return None, (
                f"parallel=True lost its worker processes after {finished} of {n_chains} chains had finished, so the "
                "chains ran again one after the other, with the same draws. A worker process ended abruptly, as when "
                "the system stops it for lack of memory."
            )
        if isinstance(exc, BrokenProcessPool):
            return None, (
                f"{could_not_start} The usual causes: the script starts the run outside "
                '`if __name__ == "__main__":`, or it was read from standard input.'
            )
        # No semaphores, no room for another process, a socket path that is too long: the chains can still
        # be sampled in this process.
        if not started and isinstance(exc, (OSError, NotImplementedError)):
            return None, f"{could_not_start} ({type(exc).__name__}: {exc})"
        raise
    pool.shutdown()
    return results, None


def _sample_chains(Q, r, x0, spread, options, seed, progress_callback):
    """Return chain draws ``(chain, coordinate, draw)`` and the per-chain sampler stats."""
    n_chains, n_draws = options.n_chains, options.NMC_sample
    seeds = np.random.SeedSequence(seed).spawn(n_chains)
    results = None
    if options.parallel and n_chains > 1:
        if importing_script_in_worker():
            raise RuntimeError(
                "This process is a worker of parallel chains, and it is running the script that started them "
                'again: put the code that starts the run under `if __name__ == "__main__":`.'
            )
        # In a worker of another pool a pool of its own would multiply the processes: such runs are sequential.
        if multiprocessing.parent_process() is None:
            tasks = [(Q, r, x0, spread, options, seed, chain, None) for chain, seed in enumerate(seeds)]
            results, why = _sample_parallel(tasks, n_draws, progress_callback)
            if results is None:
                warn(why, RuntimeWarning)
    if results is None:
        results = []
        for chain, seed in enumerate(seeds):

            def callback(i, n, chain=chain):
                report_progress(
                    progress_callback,
                    "sampler_progress",
                    f"Chain {chain + 1} of {n_chains}: draw {i} of {n}.",
                    chain * n_draws + i,
                    n_chains * n_draws,
                    chain=chain,
                )

            results.append(_run_chain((Q, r, x0, spread, options, seed, chain, callback)))
    return np.stack([draws for draws, _ in results]), [stats for _, stats in results]


def _choose_sampler(Q, r, x, requested):
    """Return ``(sampler, envelope, pilot_accepted)`` for the requested sampler.

    ``"hmc"`` builds no envelope. ``"rejection"`` raises a ``SolverError`` when the envelope cannot be built.
    ``"auto"`` falls back to HMC when it cannot be built, when a pilot proposal is out of range, or when fewer than
    ``PILOT_MIN_ACCEPTED`` of ``PILOT_PROPOSALS`` pilot proposals are accepted. ``pilot_accepted`` is ``None``
    without a pilot.
    """
    if requested == "hmc":
        return "hmc", None, None
    envelope = orthant_rejection.orthant_envelope(Q, r, x)
    if requested == "rejection":
        if envelope is None:
            raise SolverError(
                "Could not construct the orthant rejection envelope for this posterior. Use sampler='auto' or 'hmc'."
            )
        return "rejection", envelope, None
    if envelope is None:
        return "hmc", None, None
    try:
        draws, _ = orthant_rejection.orthant_proposals(envelope, PILOT_PROPOSALS, np.random.default_rng(PILOT_SEED))
    except orthant_rejection.RejectionNumericalError:
        return "hmc", None, None
    accepted = int(draws.shape[1])
    return ("rejection" if accepted >= PILOT_MIN_ACCEPTED else "hmc"), envelope, accepted


def _sample_rejection_chains(envelope, x_map, options, seed, progress_callback):
    """Fill ``n_chains`` chains of ``NMC_sample`` independent draws; return them and the proposals used.

    Each chain draws from its own child of ``SeedSequence(seed)``, as the HMC chains do. As in MATLAB, a chain whose
    draws repeat at numerical precision (fewer than 5 of its first 100 differ from the one before, or none of the
    retained ones) stops the run.
    """
    n_chains, n_draws = options.n_chains, options.NMC_sample
    chains, proposed = [], 0
    for chain, child in enumerate(np.random.SeedSequence(seed).spawn(n_chains)):

        def callback(i, n, chain=chain):
            report_progress(
                progress_callback,
                "sampler_progress",
                f"Chain {chain + 1} of {n_chains}: draw {i} of {n} (rejection sampling).",
                chain * n_draws + i,
                n_chains * n_draws,
                chain=chain,
            )

        draws, used = orthant_rejection.sample_orthant_rejection(
            envelope, n_draws, np.random.default_rng(child), callback
        )
        moved = np.any(np.diff(np.column_stack((x_map, draws)), axis=1) != 0.0, axis=0)
        if np.count_nonzero(moved[:100]) < min(5, moved[:100].size) or not moved[options.burn_in :].any():
            raise SolverError(f"Rejection chain {chain + 1} produced repeated draws at numerical precision.")
        chains.append(draws)
        proposed += used
    return np.stack(chains), proposed


def _negligible_rows(row_max):
    """Return the rows whose basis cannot change the DRT by more than rounding.

    A row is negligible when its largest basis value is at most ``eps`` times the
    largest over all rows; a row where the basis is exactly zero is one of them.
    """
    return row_max <= np.finfo(float).eps * np.max(row_max, initial=0.0)


def _bands(simple, chains, options):
    """Return the output grid, band, mean, convergence summaries and edge MCSE, chunk by chunk.

    On rows of ``out_tau`` where the basis is negligible (:func:`_negligible_rows`)
    gamma is rounding or 0 in every draw; R-hat (inf) and ESS (0) mean nothing
    there, so ``rhat_max``, ``ess_bulk_min`` and ``ess_tail_min`` leave them out and
    ``negligible_rows`` counts them. Their band and MCSE are kept.
    """
    retained = chains[:, :, options.burn_in :]
    n_chains, n_coef, n_draws = retained.shape
    flat = retained.transpose(1, 0, 2).reshape(n_coef, -1)
    rbf_type, tau, out_tau = options.rbf_type, simple.tau, simple.out_tau
    lower_p = 0.5 * (1.0 - options.credible_level)
    probs = (lower_p, 1.0 - lower_p)
    out = {key: np.empty(out_tau.size) for key in "lower upper mean lower_se upper_se rhat bulk tail".split()}
    row_max = np.ones(out_tau.size)
    for start in range(0, out_tau.size, _BAND_CHUNK_ROWS):
        rows = slice(start, min(start + _BAND_CHUNK_ROWS, out_tau.size))
        basis = rbf_kernels.basis_matrix(out_tau[rows], tau, simple.epsilon, rbf_type)
        gamma = basis @ flat
        row_max[rows] = np.max(np.abs(basis), axis=1)
        out["lower"][rows], out["upper"][rows] = np.quantile(gamma, probs, axis=1)
        out["mean"][rows] = gamma.mean(axis=1)
        draws = gamma.reshape(-1, n_chains, n_draws).transpose(1, 0, 2)
        out["rhat"][rows] = mcmc_diagnostics.rhat(draws)
        out["bulk"][rows] = mcmc_diagnostics.ess_bulk(draws)
        # The band's own edges as well as the standard 5%/95%: the tail ESS gates the band's precision.
        out["tail"][rows] = mcmc_diagnostics.ess_tail(draws, (0.05, 0.95, *probs))
        out["lower_se"][rows] = mcmc_diagnostics.quantile_mcse(draws, probs[0])
        out["upper_se"][rows] = mcmc_diagnostics.quantile_mcse(draws, probs[1])
    moving = ~_negligible_rows(row_max)
    out["negligible_rows"] = int(np.count_nonzero(~moving))
    # If the basis is zero on every row, inf and 0 make the run raise "The chains did not move".
    out["rhat_max"] = float(np.max(out["rhat"][moving])) if moving.any() else np.inf
    out["ess_bulk_min"] = float(np.min(out["bulk"][moving])) if moving.any() else 0.0
    out["ess_tail_min"] = float(np.min(out["tail"][moving])) if moving.any() else 0.0
    return out_tau, out


def _show_diagnostic(value, threshold, decimals):
    """Keep the usual precision unless rounding would put a failed check on its cutoff."""
    shown = f"{value:.{decimals}f}"
    if value != threshold and float(shown) == threshold:
        return str(float(value))
    return shown


def _convergence_warnings(diagnostics):
    """Turn the diagnostics into actionable warning strings."""
    found = []
    ess_min = ESS_MIN_PER_CHAIN * diagnostics["n_chains"]
    if not diagnostics["rhat_max"] <= RHAT_MAX:
        found.append(
            f"R-hat is {_show_diagnostic(diagnostics['rhat_max'], RHAT_MAX, 3)} (> {RHAT_MAX}): the chains disagree; "
            "increase NMC_sample and burn_in."
        )
    for key, label, part in (("ess_bulk_min", "Bulk", "mean"), ("ess_tail_min", "Tail", "band")):
        if not diagnostics[key] >= ess_min:
            found.append(
                f"{label} ESS is {_show_diagnostic(diagnostics[key], ess_min, 0)} (< {ess_min:.0f}): "
                f"the {part} is imprecise "
                "(see the bound MCSEs in diagnostics); increase NMC_sample."
            )
    if diagnostics["self_transition_fraction"] > SELF_TRANSITION_WARNING_FRACTION:
        found.append(
            f"{100 * diagnostics['self_transition_fraction']:.0f}% of the HMC trajectories needed more than "
            "max_bounces_per_trajectory reflections (or roundoff carried them through a wall) and were rejected; "
            "increase max_bounces_per_trajectory or shorten trajectory_time."
        )
    if diagnostics["relative_jitter"] > 0.0:
        found.append(
            f"The posterior precision needed a relative diagonal jitter of {diagnostics['relative_jitter']:.1e}."
        )
    return found


def _tail_warning(simple, out_tau, band):
    """Warn when the band past the measured timescales is much wider than within them, else return None.

    Outside ``[1/(2 pi f_max), 1/(2 pi f_min)]`` the data do not constrain gamma, and the band there reflects
    the prior only.
    """
    freq = np.asarray(simple.frequency, dtype=float)
    inside = (out_tau >= 1.0 / (2.0 * np.pi * freq.max())) & (out_tau <= 1.0 / (2.0 * np.pi * freq.min()))
    if inside.all() or not inside.any():
        return None
    width = band["upper"] - band["lower"]
    tail, measured = float(np.max(width[~inside])), float(np.max(width[inside]))
    if not tail > TAIL_WIDTH_WARNING_RATIO * measured:
        return None
    return (
        f"The credible band past the measured timescales [1/(2 pi f_max), 1/(2 pi f_min)] is up to "
        f"{tail / measured:.1f}x wider than inside them: there it reflects the prior, not the data; "
        "read it as unconstrained."
    )


def _nearly_equal_nodes(tau):
    """Return the closest two neighbouring collocation times ``(smaller, larger)`` when they are nearly equal (their
    step in ``ln(tau)`` below ``NEARLY_EQUAL_NODE_FRACTION`` of the median step), else ``None``."""
    t = np.sort(np.asarray(tau, dtype=float).ravel())
    if t.size < 3 or not np.all(np.isfinite(t) & (t > 0.0)):
        return None
    steps = np.diff(np.log(t))
    k = int(np.argmin(steps))
    if not steps[k] < NEARLY_EQUAL_NODE_FRACTION * float(np.median(steps)):
        return None
    return float(t[k]), float(t[k + 1])


def _nearly_equal_advice(tau, *, custom=False):
    """What moves chains that nearly equal collocation times keep from mixing, or ``None`` without such times."""
    pair = _nearly_equal_nodes(tau)
    if pair is None:
        return None
    t = np.asarray(tau, dtype=float)
    low, high = np.log10(t.min()), np.log10(t.max())
    first, second = (f"{value:.5g}" for value in pair)
    if first == second:
        first, second = map(str, pair)
    start, stop = f"{low:.3g}", f"{high:.3g}"
    if start == stop:
        start, stop = str(float(low)), str(float(high))
    regular = f"a regular grid of about the same span and size, tau_grid=np.logspace({start}, {stop}, {t.size})"
    if custom:
        origin = "are on the custom grid"
        remedies = f"Either of these can avoid it: {regular}, or the custom grid without one of the two times."
    else:
        origin = f"correspond to frequencies {100.0 * (pair[1] / pair[0] - 1.0):.2g} % apart"
        remedies = (
            f"Each of these can avoid it: {regular}; the same grid without one of the two times, as tau_grid; or the "
            "data without one of the two frequencies."
        )
    return (
        f"Two nearly equal collocation times, {first} s and {second} s, {origin}. "
        "Their basis functions are nearly the same. Where the DRT is near zero, trajectories can reflect between "
        f"the nearly parallel walls gamma >= 0. {remedies} Each changes the fit, by an amount that depends on the "
        "spectrum and on lambda: compare the fits."
    )


def _stuck_advice(simple, options, hmc_reflections=True):
    """Name the λ and basis of a run whose chains cannot move, and what moves them.

    ``hmc_reflections`` says that HMC trajectories reached the reflection cap; only then are nearly equal collocation
    times named as a cause.
    """
    selection = simple.lambda_selection
    lambda_ = selection.lambda_
    if options.rbf_type == "PWL":
        basis = "with the PWL basis"
    else:
        basis = (
            f"and the {options.rbf_type} basis has ε = {simple.epsilon:.3g} "
            f"(shape_control = '{options.shape_control}', coeff = {options.coeff:g})"
        )
    text = [f"Here λ = {lambda_:.3g}, selected by {selection.effective_method}, {basis}."]
    remedy = "What moves the chains: a larger fixed λ, with cv_type='custom' and reg_param"
    if lambda_ < TINY_LAMBDA:
        text += [
            "The ridge λ is tiny, so the posterior is nearly unregularized.",
            f"{remedy} (1e-6 or larger worked on a noiseless single ZARC).",
            "Supplying sigma_n or raising max_bounces_per_trajectory does not help.",
        ]
    elif options.rbf_type == "PWL":
        text.append(f"{remedy}.")
    elif simple.epsilon > rbf_kernels.compute_epsilon(simple.tau, 0.5, options.rbf_type, "FWHM Coefficient"):
        text.append(f"The basis is already narrower than the default (FWHM Coefficient 0.5). {remedy}.")
    else:
        text += [
            "At an ordinary λ the trajectories reflect more often the broader the basis (the smaller ε).",
            "What moves the chains: a narrower basis (a larger coeff; the default is FWHM Coefficient 0.5) "
            "or a larger fixed λ, with cv_type='custom' and reg_param (1e-2 worked on the bundled example "
            "at Shape Factor 3.0; a sharp, noise-free single arc can need 0.1 or more, far above what "
            "cross-validation selects there).",
        ]
    # Nearly equal collocation times come first: when they are the cause, the remedies above alone may not help.
    if hmc_reflections and (nearly_equal := _nearly_equal_advice(simple.tau, custom=options.tau_grid is not None)):
        text.insert(1, nearly_equal)
    return " ".join(text)


def bayesian_message(diagnostics, warning_texts=()):
    """Return a short user-facing summary of a Bayesian run.

    Parameters
    ----------
    diagnostics : mapping
        The ``diagnostics`` of a Bayesian result.
    warning_texts : sequence of str
        Its ``warnings``.

    Returns
    -------
    str
        One summary line followed by any convergence warnings.
    """
    d = diagnostics
    noise = "estimated from the residuals" if d["sigma_n_estimated"] else "supplied"
    sigma = ", ".join(f"{value:.3g}" for value in d["sigma_n"] if value is not None)
    if d.get("sampler") == "rejection":
        method = f"Rejection sampling (independent draws, {100 * d['proposal_acceptance_rate']:.1f}% of proposals)"
    else:
        method = "Exact HMC"
    ess_min = ESS_MIN_PER_CHAIN * d["n_chains"]
    lines = [
        f"{method}: {d['n_chains']} chain(s) x {d['draws_per_chain']} retained draws "
        f"(seed {d['seed']}), {d['runtime_s']:.1f} s. R-hat {_show_diagnostic(d['rhat_max'], RHAT_MAX, 3)}, "
        f"bulk ESS {_show_diagnostic(d['ess_bulk_min'], ess_min, 0)}, "
        f"tail ESS {_show_diagnostic(d['ess_tail_min'], ess_min, 0)}. "
        f"Noise sigma {sigma} ({noise})."
    ]
    lines += [f"Warning: {text}" for text in warning_texts]
    return "\n".join(lines)


def execute_bayesian_run(entry, options, progress_callback=None):
    """Run the simple MAP and sample the truncated posterior; ``entry`` is read, never modified.

    Parameters
    ----------
    entry : EIS_object
        Validated spectrum.
    options : BayesianOptions
        Validated options.
    progress_callback : callable, optional
        Progress hook; returning ``False`` cancels the run.

    Returns
    -------
    BayesianResult
        The credible band. An error raised after the MAP carries it in
        ``exc.details["simple_result"]``.

    Notes
    -----
    The MAP is that of a Simple run with ``options``. GCV, mGCV, rGCV and kf
    have no interior minimum on some measured spectra (a diffusion tail, an
    inductive end) and select the lower end of the search interval, a λ
    where the posterior is nearly unregularized and exact HMC cannot move;
    with the default ``fallback_on_boundary="auto"`` that selection falls
    back to blocked-kf-1se when it finds a larger λ, in the same pass. A
    noise-free spectrum, where blocked-kf-1se finds no larger λ, and
    ``fallback_on_boundary=False`` keep the lower end.
    """
    report_progress(progress_callback, "bayesian_start", "Bayesian run started.")
    simple = simple_run.execute_simple_run(entry, options, progress_callback, posterior=True)
    try:
        return _sample(simple, options, progress_callback)
    except Exception as exc:
        # The API keeps these details when it translates a plain numerical error into a SolverError.
        if not isinstance(getattr(exc, "details", None), dict):
            exc.details = {}
        exc.details["simple_result"] = simple
        raise


def _sample(simple, options, progress_callback):
    start = time.perf_counter()
    seed = np.random.SeedSequence(options.seed).entropy
    Q, r, x, sd = _sampling_problem(simple)
    # The chains sample y = x / scale, whose density has precision scale^2 Q and linear term scale r; the scale is a
    # power of two, so these products and the rescaled draws below are exact.
    scale = _sampling_scale(simple)
    Q_s, r_s = scale * scale * Q, scale * r
    sampler, envelope, pilot = _choose_sampler(Q_s, r_s, x / scale, options.sampler)
    proposed = None
    try:
        if sampler == "rejection":
            chains, proposed = _sample_rejection_chains(envelope, x / scale, options, seed, progress_callback)
            stats = [{} for _ in range(options.n_chains)]
        else:
            x0, spread = _starts(x, sd)
            chains, stats = _sample_chains(Q_s, r_s, x0 / scale, spread / scale, options, seed, progress_callback)
        chains = scale * chains
    except orthant_rejection.RejectionStuckError as exc:
        raise SolverError(
            f"The rejection sampler could not move: it obtained no draw in {exc.misses} consecutive proposals. "
            "Use sampler='auto' or 'hmc'."
        ) from exc
    except hmc.HMCMixingError as exc:
        cap = (
            ""
            if simple.lambda_selection.lambda_ < TINY_LAMBDA
            else f" A larger max_bounces_per_trajectory (now {exc.max_bounces}) can also let the chains mix, at "
            "the cost of time: every capped trajectory costs that many reflections."
        )
        raise SolverError(
            f"The exact HMC sampler hardly moves: of the first {exc.trajectories} trajectories of a chain, "
            f"{exc.capped} needed more than {exc.max_bounces} wall reflections and {exc.accepted} moved it, so the "
            f"mixing check stopped the run (more than half capped, or fewer than {hmc.minimum_moves(exc.trajectories)} "
            "moves). " + _stuck_advice(simple, options, exc.capped > 0) + cap
        ) from exc
    except hmc.HMCStuckError as exc:
        raise SolverError(
            f"The exact HMC sampler could not move: its first {exc.trajectories} trajectories were all rejected, "
            f"each needing more than {exc.max_bounces} wall reflections or carried through a wall by roundoff, "
            f"while warmup halved trajectory_time after every {hmc.ADAPT_AFTER} straight rejections, down to no "
            f"less than {hmc.MIN_TRAJECTORY_TIME:.3g}. " + _stuck_advice(simple, options, exc.capped > 0)
        ) from exc

    report_progress(progress_callback, "credible_band_start", "Computing credible bands.", 1, 1)
    out_tau, band = _bands(simple, chains, options)
    noise = simple.noise_diagnostics
    trajectories = options.n_chains * options.NMC_sample
    diagnostics = {
        "sampler": sampler,
        "proposal_acceptance_rate": np.nan if proposed is None else trajectories / proposed,
        "pilot_accepted": pilot,
        "n_chains": options.n_chains,
        "draws_per_chain": options.NMC_sample - options.burn_in,
        "seed": int(seed),
        **{key: band[key] for key in ("rhat_max", "ess_bulk_min", "ess_tail_min", "negligible_rows")},
        "lower_bound_mcse": band["lower_se"],
        "upper_bound_mcse": band["upper_se"],
        "self_transition_fraction": sum(s.get("self_transitions", 0) for s in stats) / trajectories,
        "capped_fraction": sum(s.get("capped", 0) for s in stats) / trajectories,
        "bounces_per_trajectory": sum(s.get("total_bounces", 0) for s in stats) / trajectories,
        "relative_jitter": max(s.get("relative_jitter", 0.0) for s in stats),
        "drift_rejection_fraction": sum(s.get("drift_rejections", 0) for s in stats) / trajectories,
        "trajectory_time": tuple(float(s.get("trajectory_time", np.nan)) for s in stats),
        "random_trajectory_time": tuple(bool(s.get("random_time", False)) for s in stats),
        "sigma_n": tuple(None if noise.get(k) is None else float(noise[k]) for k in ("sigma_re", "sigma_im")),
        "sigma_n_estimated": noise.get("source") != "supplied",
        "sampling_scale": scale,
    }
    diagnostics["blas_repeatable"], diagnostics["blas"] = blas_repeatability()
    if not np.isfinite(diagnostics["rhat_max"]) or diagnostics["ess_bulk_min"] == 0:
        raise SolverError(
            f"The chains did not move: R-hat {diagnostics['rhat_max']:.3g}, bulk ESS "
            f"{diagnostics['ess_bulk_min']:.0f}. "
            + _stuck_advice(simple, options, sampler == "hmc" and diagnostics["capped_fraction"] > 0.0)
        )
    found = _convergence_warnings(diagnostics)
    # Nearly equal collocation times are named only when HMC trajectories reached the cap: on a rejection run, or where
    # the two times lie on a peak, they are not the cause.
    capped = sampler == "hmc" and diagnostics["capped_fraction"] > 0.0
    if found and capped and (nearly_equal := _nearly_equal_advice(simple.tau, custom=options.tau_grid is not None)):
        found.append(nearly_equal)
    if not diagnostics["blas_repeatable"]:
        found.append(BLAS_NOT_REPEATABLE)
    if (tail := _tail_warning(simple, out_tau, band)) is not None:
        found.append(tail)
    diagnostics["runtime_s"] = time.perf_counter() - start
    for text in found:
        warn(text, RuntimeWarning)
    # The simple run already warned about a boundary lambda; keep the note with the band as well.
    found = list(simple.warnings) + found
    factor = cholesky(Q, name="Bayesian gamma precision", equilibrate=True)
    mu = factor.solve(r)
    result = BayesianResult(
        options=options,
        simple=simple,
        out_tau=out_tau,
        mean=band["mean"],
        lower_bound=band["lower"],
        upper_bound=band["upper"],
        mu_gamma=mu,
        Sigma_inv_gamma=Q,
        Sigma_gamma=factor.solve(np.eye(mu.size)),
        Xs_gamma_chains=chains,
        diagnostics=diagnostics,
        warnings=tuple(found),
        message=bayesian_message(diagnostics, found),
    )
    report_progress(progress_callback, "bayesian_complete", result.message, 1, 1)
    return result
