"""Regularization-parameter selection by a log-grid scan, a bounded refine and boundary handling."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.linalg
from scipy.integrate import trapezoid
from scipy.optimize import minimize_scalar
from scipy.special import ndtri

from . import rbf_kernels, ridge_core
from .exceptions import EISInputError, OptionError, SolverError
from .lambda_scores import MIN_FREQUENCIES, LambdaScorer
from .linalg_utils import NUMERICAL_ERRORS, cholesky, one_blas_thread, symmetrize
from .options import (
    COMBINED,
    DEFAULT_LAMBDA_EXPANSION_FACTOR,
    DEFAULT_LAMBDA_INTERVAL,
    DEFAULT_MAX_LAMBDA_INTERVAL_EXPANSIONS,
    DEFAULT_TAU_MODE,
    LEGACY_GRID,
    RE_DATA,
    BayesianOptions,
    RidgeOptions,
    _open_unit_interval,
    _validate_fallback_on_boundary,
)
from .pretreatment import discard_high_freq_inductive
from .progress import report_progress
from .run_warnings import silence_warnings, warn_in_run
from .validation import _as_positive_finite_vector, _validate_positive_scalar, readonly

# fallback_on_boundary decides whether these selectors fall back to blocked-kf-1se when they select the lower end.
FALLBACK_METHODS, FALLBACK_TARGET = ("GCV", "mGCV", "rGCV", "kf"), "blocked-kf-1se"
# The selectors that the legacy-grid test of "auto" on the grids tau = 1/(2 pi f) covers (FALLBACK_LEGACY_LOWER_END).
# On white-noise controls (288 runs on the default grid) GCV, mGCV and rGCV made it fire on 7 of 185 interior
# selections, all at noise SD 0.001 Ohm, and on none at 0.005 to 0.05 Ohm; kf, whose 41-point scan reaches the
# lower end of 1/f often, on 9 of its 21, six of them at SD 0.02 and 0.05 Ohm (the circuit of C01 at 0.05 Ohm:
# 1.04e-6 became 3.98e-6). kf keeps the rule of the lower end alone. The verdict of 1/f does not depend on the grid
# of the run; on extended grids (0, 1.8) and (0, 0) the test fired at SD 0.001 Ohm only as well.
LEGACY_LOWER_END_METHODS = ("GCV", "mGCV", "rGCV")
# What became of a triggered fallback (LambdaSelection.fallback): blocked-kf-1se selected lambda, "auto" refused its
# larger lambda, or blocked validation could not score the spectrum.
FALLBACK_USED, FALLBACK_REFUSED, FALLBACK_NOT_APPLICABLE = "used", "refused", "not applicable"
# What asked blocked-kf-1se (LambdaSelection.fallback_trigger): a selection on the lower end of its interval, or, under
# "auto" on a grid tau = 1/(2 pi f), an interior GCV, mGCV or rGCV selection whose counterpart on the legacy grid
# tau = 1/f lies on that end (LEGACY_LOWER_END_METHODS: these selectors are tested for the lower end on the grid
# whose nodes lie at tau = 1/f; see docs/methods/lambda-selection.md).
FALLBACK_LOWER_END, FALLBACK_LEGACY_LOWER_END = "lower_end", "legacy_lower_end"
SCAN_POINTS, QP_SCAN_POINTS, BLOCKED_POINTS_PER_DECADE = 201, 41, 5
BRENT_OPTIONS = {"maxiter": 2000, "xatol": 1e-8}
BOUNDARY_LOG_ATOL = 1e-6
# Cause and remedy of a blocked-kf-1se lambda that "auto" does not use, on the upper end of its grid or above the
# requested interval: the held-out loss is flat there.
UNUSED_FALLBACK_ADVICE = (
    "This happens when the model cannot describe the data, for example when the collocation grid stops short of "
    "a process or the spectrum has an inductive or diffusion end. Check the grid diagnostics, extend the grid "
    "(tau_extension) or fix lambda with cv_type='custom'."
)
DEFAULT_ENVELOPE_THRESHOLD, DEFAULT_ENVELOPE_GRID_POINTS = 0.3, 25
# Tail probability of each side of the supplied-noise check.
SIGMA_CHECK_TAIL = 1e-6
# Smallest curvature of the L-curve, in the plane of the two logarithms, that counts as a corner: below it the
# bend has a radius of more than ten units there, as on noise-free data, and LC determines no lambda.
LC_MIN_CORNER_CURVATURE = 0.1


@dataclass(frozen=True, eq=False)
class LambdaSelection:
    """Outcome of one regularization-parameter selection.

    Attributes
    ----------
    lambda_ : float
        Selected regularization parameter.
    effective_method : str
        Method that selected ``lambda_``.
    grid : numpy.ndarray
        Scanned lambda values; empty for ``custom``.
    scores : numpy.ndarray
        Score at every grid value (the mean held-out loss for
        ``blocked-kf-1se``); ``inf`` or ``nan`` where it is undefined.
    at_boundary : bool
        Whether ``lambda_`` lies on an end of the final search interval.
    n_local_minima : int
        Number of separate score valleys found on the grid.
    requested_method : str
        The ``cv_type`` asked for; differs from ``effective_method`` after a fallback.
    fallback_reason : str
        Why the requested method fell back, or why the fallback was not
        applicable or not used; empty when no fallback was triggered.
    requested_lambda : float
        Lambda that ``requested_method`` itself selected, before any
        fallback; ``lambda_`` when no fallback replaced the selection.
    fallback : str
        What became of the fallback that ``fallback_reason`` explains:
        ``"used"``, ``"refused"`` (``"auto"`` kept the selection) or
        ``"not applicable"``; empty when none was triggered, or when
        ``"auto"`` kept the selection because blocked-kf-1se found a smaller
        lambda.
    fallback_trigger : str
        What asked blocked-kf-1se: ``"lower_end"`` (the selection lies on
        the lower end of its interval), ``"legacy_lower_end"`` (under
        ``"auto"`` on a grid ``tau = 1/(2 pi f)``, the default grid or an
        extension of it, the same GCV, mGCV or rGCV selection
        on the legacy grid ``tau = 1/f`` does), or empty when it was not
        asked.
    note : str
        Why the legacy-grid test of ``"auto"`` could not be made, the
        selection being kept; empty otherwise. A Simple run adds it to its
        notes.
    """

    lambda_: float
    effective_method: str
    grid: np.ndarray = ()
    scores: np.ndarray = ()
    at_boundary: bool = False
    n_local_minima: int = 0
    requested_method: str = ""
    fallback_reason: str = ""
    requested_lambda: float | None = None
    fallback: str = ""
    fallback_trigger: str = ""
    note: str = ""

    def __post_init__(self):
        object.__setattr__(self, "lambda_", float(self.lambda_))
        requested_lambda = self.lambda_ if self.requested_lambda is None else self.requested_lambda
        object.__setattr__(self, "requested_lambda", float(requested_lambda))
        object.__setattr__(self, "requested_method", self.requested_method or self.effective_method)
        object.__setattr__(self, "grid", readonly(np.asarray(self.grid, dtype=float)))
        object.__setattr__(self, "scores", readonly(np.asarray(self.scores, dtype=float)))

    def summary(self) -> dict:
        """Return the JSON-native scalar fields."""
        return {
            "requested_method": self.requested_method,
            "effective_method": self.effective_method,
            "fallback_reason": self.fallback_reason,
            "lambda": self.lambda_,
            "requested_lambda": self.requested_lambda,
            "fallback": self.fallback,
            "fallback_trigger": self.fallback_trigger,
            "at_boundary": bool(self.at_boundary),
            "n_local_minima": int(self.n_local_minima),
        }

    def describe(self) -> str:
        """Return one line with lambda, the effective method, a boundary note and the fallback reason.

        A run that did not fall back names one method, as ``lambda = 0.00054 (mGCV).``. When a fallback
        replaced the requested method, the line says so and names both, with the lambda of the requested one:
        ``lambda = 1e-07 (blocked-kf-1se, by fallback from the requested mGCV, which selected 1e-08).``
        """
        method = self.effective_method
        if self.requested_method != self.effective_method:
            method += (
                f", by fallback from the requested {self.requested_method}, which selected {self.requested_lambda:.6g}"
            )
        text = f"lambda = {self.lambda_:.6g} ({method})"
        if self.at_boundary and self.grid.size:
            # The end nearer to lambda on the log scale; no interior minimum was found inside the interval.
            # Compared in logarithms: lambda**2 overflows above about 1e154.
            end = "lower" if 2.0 * np.log(self.lambda_) < np.log(self.grid[0]) + np.log(self.grid[-1]) else "upper"
            text += f" on the {end} end of the search interval [{self.grid[0]:.3g}, {self.grid[-1]:.3g}]."
        else:
            text += " on the search-interval boundary." if self.at_boundary else "."
        return f"{text} {self.fallback_reason}" if self.fallback_reason else text


def _compare(left, right):
    """Compare two finite scores with a roundoff dead band."""
    tol = 128.0 * np.finfo(float).eps * max(abs(float(left)), abs(float(right)), np.finfo(float).tiny)
    difference = float(left) - float(right)
    return -1 if difference < -tol else (1 if difference > tol else 0)


def local_minima(scores):
    """Return ``(index, first, last)`` for every score valley of each finite run.

    A run is a maximal stretch of finite scores; ``first`` and ``last`` bound
    it. A plateau yields one index.
    """
    scores = np.asarray(scores, dtype=float)
    finite = np.flatnonzero(np.isfinite(scores))
    runs = np.split(finite, np.flatnonzero(np.diff(finite) > 1) + 1) if finite.size else []
    minima = []
    for run in runs:
        groups = []
        for k, i in enumerate(map(int, run)):
            if (k > 0 and _compare(scores[i], scores[i - 1]) > 0) or (
                k < run.size - 1 and _compare(scores[i], scores[i + 1]) > 0
            ):
                continue
            if groups and i == groups[-1][-1] + 1 and _compare(scores[i], scores[groups[-1][-1]]) == 0:
                groups[-1].append(i)
            else:
                groups.append([i])
        minima += [(min(group, key=lambda j: (float(scores[j]), j)), int(run[0]), int(run[-1])) for group in groups]
    return minima


def _scan_and_refine(score, lower, upper, points):
    """Scan a log-lambda grid, refine every valley by bounded Brent inside its finite run; also return the argmin."""
    x = np.linspace(np.log(lower), np.log(upper), points)
    y = np.array([float(score(value)) for value in x], dtype=float)
    finite = np.flatnonzero(np.isfinite(y))
    best = argmin = None
    if finite.size:
        argmin = int(finite[np.argmin(y[finite])])
        best = (float(y[argmin]), float(x[argmin]))
    minima = local_minima(y)
    for index, first, last in minima:
        a, b = float(x[max(first, index - 1)]), float(x[min(last, index + 1)])
        if not a < b:
            continue
        crossed = []

        def restricted(value):
            result = float(score(value))
            if not np.isfinite(result):
                crossed.append(value)
                return np.inf
            return result

        result = minimize_scalar(restricted, bounds=(a, b), method="bounded", options=BRENT_OPTIONS)
        if not crossed and result.success and np.isfinite(result.fun):
            best = min(best, (float(result.fun), float(np.atleast_1d(result.x)[0])))
    return best, np.exp(x), y, len(minima), argmin


_SCORES = {"GCV": "gcv", "mGCV": "mgcv", "rGCV": "rgcv", "LC": "lc", "re-im": "re_im", "kf": "kfold"}


def _scanned(method, scorer, lower, upper):
    score = getattr(scorer, _SCORES[method])
    # Every kf and re-im score is a set of QP solves: scan fewer points.
    qp = method in ("kf", "re-im")
    with one_blas_thread():
        best, grid, scores, minima, argmin = _scan_and_refine(
            score, lower, upper, QP_SCAN_POINTS if qp else SCAN_POINTS
        )
        if method == "LC":
            # The L-curve corner can fall between grid cells; also keep one search over the whole interval.
            full = minimize_scalar(
                score, bounds=(np.log(lower), np.log(upper)), method="bounded", options=BRENT_OPTIONS
            )
            if full.success and np.isfinite(full.fun) and (best is None or float(full.fun) < best[0]):
                best = (float(full.fun), float(np.atleast_1d(full.x)[0]))
    if best is None:
        raise SolverError(f"{method} lambda selection found no finite score in [{lower:.3g}, {upper:.3g}].")
    lambda_value = float(np.exp(best[1]))
    if method in ("LC", "re-im"):
        return lambda_value, grid, scores, minima, _boundary_side(lambda_value, lower, upper), best[0]
    # A grid minimum on an end, refined into that end's grid cell, is still that end of the scan; a lower
    # score refined in another valley is an interior selection.
    cell = np.log(grid[1] / grid[0]) + BOUNDARY_LOG_ATOL
    side = None
    if argmin == 0 and np.log(lambda_value / grid[0]) <= cell:
        side = "lower"
    elif argmin == grid.size - 1 and np.log(grid[-1] / lambda_value) <= cell:
        side = "upper"
    # A refinement that ran into an end of the interval selected that end, wherever the grid minimum lies.
    return lambda_value, grid, scores, minima, side or _boundary_side(lambda_value, lower, upper), best[0]


def _one_se(mean, standard_error):
    """Return the minimum index, the largest index within one SE of it, and the admissible mask."""
    valid = np.isfinite(mean) & np.isfinite(standard_error) & (standard_error >= 0.0)
    if not np.any(valid):
        return None
    indices = np.flatnonzero(valid)
    minimum = int(indices[np.argmin(mean[valid])])
    admissible = valid & (mean <= mean[minimum] + standard_error[minimum])
    return minimum, int(np.flatnonzero(admissible)[-1]), admissible


def _blocked_kf_1se(scorer, lower, upper, expansion_factor, max_expansions):
    """Largest lambda within one SE of the minimum held-out loss on one log grid, extended at touched ends.

    Returns the first five values that :func:`_scanned` returns and the number of extensions.
    """
    step = 1.0 / BLOCKED_POINTS_PER_DECADE
    interval_ratio = upper / lower
    # Both ends can be representable even when their ratio overflows; the difference of the logarithms is used
    # only then, as it can differ from the logarithm of the ratio by roundoff and change the number of points.
    decades = np.log10(interval_ratio) if np.isfinite(interval_ratio) else np.log10(upper) - np.log10(lower)
    grid = np.geomspace(lower, upper, max(2, int(np.ceil(decades / step)) + 1))
    # Extend by expansion_factor, at the grid's own spacing, where the rule touches an end; the tolerance keeps a
    # factor that is a whole number of steps, such as 100 on the default grid, from gaining a step to roundoff.
    interval_ratio = float(grid[-1]) / float(grid[0])
    log_span = np.log(interval_ratio) if np.isfinite(interval_ratio) else np.log(grid[-1]) - np.log(grid[0])
    spacing = log_span / (grid.size - 1)
    added = max(1, int(np.ceil(np.log(expansion_factor) / spacing - 1e-9)))
    for expansion in range(max_expansions + 1):
        with one_blas_thread():
            mean, se = scorer.blocked_kfold_1se(grid)
        path = _one_se(mean, se)
        if path is None:
            raise SolverError("blocked-kf-1se: no lambda had a finite held-out loss and standard error.")
        minimum, selected, admissible = path
        below = minimum == 0 or admissible[0]
        above = minimum == grid.size - 1 or admissible[-1]
        if expansion == max_expansions or not (below or above):
            break
        interval_ratio = float(grid[-1]) / float(grid[0])
        ratio = (grid[-1] / grid[0]) ** (1.0 / (grid.size - 1)) if np.isfinite(interval_ratio) else np.exp(spacing)
        grid = np.concatenate(
            (
                grid[0] * ratio ** np.arange(-added, 0) if below else [],
                grid,
                grid[-1] * ratio ** np.arange(1, added + 1) if above else [],
            )
        )
    lambda_value = float(grid[selected])
    side = _boundary_side(lambda_value, grid[0], grid[-1])
    return lambda_value, grid, mean, len(local_minima(mean)), side, expansion


METHODS = (*_SCORES, FALLBACK_TARGET)


def _boundary_side(lambda_value, lower, upper):
    distance = np.log(lambda_value)
    if np.isclose(distance, np.log(lower), rtol=0.0, atol=BOUNDARY_LOG_ATOL):
        return "lower"
    if np.isclose(distance, np.log(upper), rtol=0.0, atol=BOUNDARY_LOG_ATOL):
        return "upper"
    return None


def select_lambda(
    method,
    scorer,
    interval=DEFAULT_LAMBDA_INTERVAL,
    adaptive=False,
    expansion_factor=DEFAULT_LAMBDA_EXPANSION_FACTOR,
    max_expansions=DEFAULT_MAX_LAMBDA_INTERVAL_EXPANSIONS,
    fallback_on_boundary="auto",
    legacy_grid_scorer=None,
) -> LambdaSelection:
    """Select the regularization parameter with one method.

    Parameters
    ----------
    method : str
        One of ``GCV``, ``mGCV``, ``rGCV``, ``LC``, ``re-im``, ``kf`` or
        ``blocked-kf-1se``.
    scorer : LambdaScorer
        Scores of the ridge problem.
    interval : tuple of float, optional
        ``(lambda_min, lambda_max)`` searched.
    adaptive : bool, optional
        Widen the interval by ``expansion_factor`` on the side where the
        optimum lies on the boundary and search again, at most
        ``max_expansions`` times. blocked-kf-1se ignores it: it always
        extends its grid, at the same spacing, by ``expansion_factor`` where
        its rule touches an end, at most ``max_expansions`` times.
    expansion_factor : float, optional
        Factor of each expansion.
    max_expansions : int, optional
        Largest number of expansions.
    fallback_on_boundary : {"auto", True, False}, optional
        What a lower-end selection of GCV, mGCV, rGCV or kf becomes. These
        scores can keep falling to the lower end on a measured spectrum whose
        inductive or diffusion end the model does not describe, and on a
        noise-free one. ``"auto"`` selects with blocked-kf-1se when it finds a
        larger lambda, and keeps the selection when blocked-kf-1se follows its
        widened grid below it, as on noise-free data; a spectrum too short for
        blocked validation keeps it as well. ``"auto"`` also keeps it, with a
        warning, when the blocked-kf-1se lambda lies on the upper end of its
        widened grid or above ``interval``: the held-out loss is then flat, as
        when the model cannot describe the data, and that lambda would erase
        the DRT. ``True`` always selects with blocked-kf-1se, which widens its
        grid beyond the interval where its rule touches an end. ``False`` keeps
        the selection.
    legacy_grid_scorer : callable, optional
        Returns the scores of the same spectrum and options on the legacy grid
        ``tau = 1/f``; a Simple run on a grid ``tau = 1/(2 pi f)`` passes it
        (:func:`tests_legacy_lower_end`). Under
        ``"auto"``, a selection of GCV, mGCV or rGCV
        (:data:`LEGACY_LOWER_END_METHODS`; not kf) that is not on the
        lower end is made again with it (same method and interval settings);
        when that selection lies on the lower end, blocked-kf-1se is asked as
        after a lower-end selection (:data:`FALLBACK_LEGACY_LOWER_END`). When
        the legacy scores cannot be made, the selection is kept and :attr:`LambdaSelection.note` says why.

    Returns
    -------
    LambdaSelection

    Raises
    ------
    ValueError
        If the method or ``fallback_on_boundary`` is unknown or the scores cannot be defined for this problem.
    SolverError
        If no lambda has a finite score.

    Warns
    -----
    RuntimeWarning
        When the selected lambda lies on the boundary of the final interval.
        For GCV, mGCV, rGCV and kf the end is the one holding the grid minimum,
        even when the refined lambda lies just inside the first or last grid
        cell; ``fallback_on_boundary`` decides whether a lower-end selection of
        these four falls back to blocked-kf-1se with the same interval
        settings, and the fallback warns with its reason, as does a fallback
        that ``"auto"`` does not use; so does a fallback that the legacy-grid
        test asks. Also when blocked-kf-1se selects a
        lambda outside ``interval`` after widening its grid, and when the
        L-curve of LC has no corner (largest curvature below
        :data:`LC_MIN_CORNER_CURVATURE`).
    """
    if method not in METHODS:
        raise ValueError(f"Unknown lambda selection method {method!r}; valid methods are {METHODS}.")
    fallback_on_boundary = _validate_fallback_on_boundary("fallback_on_boundary", fallback_on_boundary)
    requested = tuple(map(float, interval))
    searched = _search(method, scorer, requested, adaptive, expansion_factor, max_expansions)
    lambda_value, grid, scores, minima, side, expansions, score = searched
    fallback_reason = outcome = trigger = note = ""
    if fallback_on_boundary is not False and method in FALLBACK_METHODS and side == "lower":
        trigger = FALLBACK_LOWER_END
        reason = (
            f"{method} selected lambda={lambda_value:.3g}, the lower end of the search interval "
            f"[{grid[0]:.3g}, {grid[-1]:.3g}]; "
        )
    elif fallback_on_boundary == "auto" and method in LEGACY_LOWER_END_METHODS and legacy_grid_scorer is not None:
        legacy, note = _legacy_lower_end(
            method, legacy_grid_scorer, requested, adaptive, expansion_factor, max_expansions
        )
        if legacy is not None:
            trigger = FALLBACK_LEGACY_LOWER_END
            reason = (
                f"{method} selected lambda={lambda_value:.3g} on the collocation grid of the run and "
                f"lambda={legacy[0]:.3g}, the lower end of the search interval [{legacy[1]:.3g}, {legacy[2]:.3g}], "
                "on the grid tau = 1/f; "
            )
    if trigger:
        try:
            if fallback_on_boundary is True:
                unused = ""
                fallback = select_lambda(
                    FALLBACK_TARGET, scorer, interval, adaptive, expansion_factor, max_expansions, False
                )
            else:
                fallback, unused = _auto_fallback(scorer, requested, lambda_value, expansion_factor, max_expansions)
        except (ValueError, RuntimeError) as exc:
            # Too few frequencies for blocked validation, or no finite held-out loss: keep this selection.
            fallback_reason = f"{reason}the {FALLBACK_TARGET} fallback is not applicable ({exc})"
            outcome = FALLBACK_NOT_APPLICABLE
            warn_in_run(fallback_reason)
        else:
            if unused:
                fallback_reason = f"{reason}{unused}"
                outcome = FALLBACK_REFUSED
                warn_in_run(fallback_reason)
            elif fallback is not None:
                fallback_reason = f"{reason}{FALLBACK_TARGET} was used instead."
                warn_in_run(fallback_reason)
                return replace(
                    fallback,
                    requested_method=method,
                    requested_lambda=lambda_value,
                    fallback_reason=fallback_reason,
                    fallback=FALLBACK_USED,
                    fallback_trigger=trigger,
                )
    selection = _selection(method, lambda_value, grid, scores, minima, side, expansions, requested, adaptive, score)
    return replace(selection, fallback_reason=fallback_reason, fallback=outcome, fallback_trigger=trigger, note=note)


def _search(method, scorer, interval, adaptive, expansion_factor, max_expansions):
    """Search ``interval`` with ``method``, widened as :func:`select_lambda` describes; nothing warns.

    Returns ``(lambda, grid, scores, minima, side, expansions, score)``: ``side`` is ``"lower"``, ``"upper"`` or
    ``None``, and ``score`` is ``None`` for blocked-kf-1se.
    """
    lower, upper = interval
    expansions = 0
    while True:
        if method == FALLBACK_TARGET:
            # It extends its own grid, so it is never searched again on a wider interval.
            searched = _blocked_kf_1se(scorer, lower, upper, expansion_factor, max_expansions)
            lambda_value, grid, scores, minima, side, expansions = searched
            score = None
        else:
            lambda_value, grid, scores, minima, side, score = _scanned(method, scorer, lower, upper)
        if method == FALLBACK_TARGET or not adaptive or side is None or expansions >= max_expansions:
            break
        if side == "lower" and (widened := max(lower / expansion_factor, np.finfo(float).tiny)) < lower:
            lower = widened
        elif side == "upper" and np.isfinite(widened := upper * expansion_factor) and widened > upper:
            upper = widened
        else:
            break
        expansions += 1
    return lambda_value, grid, scores, minima, side, expansions, score


def _legacy_lower_end(method, legacy_grid_scorer, interval, adaptive, expansion_factor, max_expansions):
    """The legacy-grid test of ``fallback_on_boundary="auto"``: ``method`` searched again, with the same interval
    settings and no fallback, on the scores that ``legacy_grid_scorer()`` returns.

    Returns ``(lower_end, note)``. ``lower_end`` is ``(lambda, lower, upper)``, the selection and the ends of its
    final interval, when it lies on the lower end, else ``None``. ``note`` says why the test could not be made
    (the legacy system could not be assembled or scored), and the selection of the run is then kept; a
    cancelled run still stops.
    """
    try:
        # Its warnings belong to a selection that the run does not use.
        with silence_warnings():
            lambda_value, grid, _, _, side, _, _ = _search(
                method, legacy_grid_scorer(), interval, adaptive, expansion_factor, max_expansions
            )
    except NUMERICAL_ERRORS as exc:
        return None, (
            f"The {method} selection was not tested on the grid tau = 1/f ({exc}); fallback_on_boundary='auto' "
            f"kept it without asking {FALLBACK_TARGET}."
        )
    return ((lambda_value, float(grid[0]), float(grid[-1])) if side == "lower" else None), ""


def _auto_fallback(scorer, interval, lambda_value, expansion_factor, max_expansions):
    """The blocked-kf-1se selection that replaces a lower-end ``lambda_value`` under ``fallback_on_boundary="auto"``.

    Returns ``(selection, unused)``. ``selection`` is the selection of ``fallback_on_boundary=True``, made with
    its warnings only when it is used. It is ``None``, and the lower-end selection is kept, when it is smaller
    than ``lambda_value`` (by more than ``BOUNDARY_LOG_ATOL`` in ``ln lambda``; a selection of the lower end itself
    is used), or when the spectrum has no frequencies or too few of them for blocked validation.
    Its one-SE rule touches the lower end of its first grid on measured spectra as well as on noise-free ones;
    on a measured spectrum whose inductive or diffusion end GCV, mGCV, rGCV and kf chase it stays well inside
    the interval as its grid is widened below it, while on a noise-free spectrum it follows the widened grid
    down, below ``lambda_value``.

    ``unused`` is empty, or says why a larger blocked-kf-1se lambda is not used (``selection`` is then
    ``None``): it lies on the upper end of its widened grid or above ``interval``. The held-out loss is then
    flat, as when the model cannot describe the data, and the one-SE rule runs up through every widening; its
    lambda would erase the DRT.
    """
    # A stand-in scorer without the attribute is scored; it raises if it cannot be.
    frequencies = getattr(scorer, "frequencies", ())
    if frequencies is None or 0 < np.size(frequencies) < MIN_FREQUENCIES:
        return None, ""
    searched = _blocked_kf_1se(scorer, interval[0], interval[1], expansion_factor, max_expansions)
    fallback, grid, side = searched[0], searched[1], searched[4]
    # Larger, or the same to roundoff. A fallback that selects the lower end itself meets a scanned selection of
    # exp(log(lower)), a few units in the last place below or above it by the value of ``lower`` and by the
    # platform; compared as floats, the same tie was a fallback for one interval or platform and none for another.
    if not np.log(fallback) - np.log(lambda_value) > -BOUNDARY_LOG_ATOL:
        return None, ""
    above = np.log(fallback) - np.log(interval[1]) > BOUNDARY_LOG_ATOL
    if side == "upper" or above:
        ran = (
            "to the upper end of its grid"
            if side == "upper"
            else f"above the requested lambda_interval [{interval[0]:.3g}, {interval[1]:.3g}]"
        )
        return None, (
            f"the {FALLBACK_TARGET} fallback was not used: its one-SE rule ran {ran} (lambda={fallback:.3g} "
            f"on its grid [{grid[0]:.3g}, {grid[-1]:.3g}]), so the held-out loss does not determine lambda. "
            f"{UNUSED_FALLBACK_ADVICE}"
        )
    return _selection(FALLBACK_TARGET, *searched, interval, False, None), ""


def _selection(method, lambda_value, grid, scores, minima, side, expansions, requested, adaptive, score):
    """Warn about the final selection of ``method`` and return it."""
    if method == FALLBACK_TARGET and not requested[0] <= lambda_value <= requested[1]:
        warn_in_run(
            f"{method} selected lambda={lambda_value:.3g}, outside the requested lambda_interval "
            f"[{requested[0]:.3g}, {requested[1]:.3g}]: its search grid was widened beyond it."
        )
    if method == "LC" and side is None and -score < LC_MIN_CORNER_CURVATURE:
        warn_in_run(
            f"LC found no corner: the largest curvature of the L-curve is {-score:.2g}, below "
            f"{LC_MIN_CORNER_CURVATURE:g}, so lambda={lambda_value:.3g} is not determined by the data (a noise-free "
            "spectrum has no corner). Use another selector or fix lambda with cv_type='custom'."
        )
    if side is not None:
        widen = (
            "raise lambda_max_expansions"
            if adaptive or method == FALLBACK_TARGET
            else "set adaptive_lambda_interval=True"
        )
        warn_in_run(
            f"{method} selected lambda={lambda_value:.6e} on the {side} end of the search interval "
            f"[{grid[0]:.3g}, {grid[-1]:.3g}] after {expansions} expansion(s); the score has no interior "
            f"minimum there. Widen lambda_interval, {widen}, or fix lambda with cv_type='custom'."
        )
    return LambdaSelection(lambda_value, method, grid, scores, side is not None, minima, method)


def scorer_for(prepared, frequencies, options, progress_callback=None) -> LambdaScorer:
    """Return the scores that a Simple run with ``options`` minimizes for a prepared ridge system.

    The scores see the prepared system with its rows in ascending frequency and, on a grid derived from the
    frequencies, its collocation columns in the order that the sorted spectrum gives them, so the file order
    changes the selection by roundoff only (the shape factor and M of a reversed grid differ in their last
    digits); the final solve keeps the file order.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    rows = np.argsort(frequencies, kind="stable")
    A_re, A_im, b_re, b_im, M = prepared.A_re, prepared.A_im, prepared.b_re, prepared.b_im, prepared.M
    if np.any(rows != np.arange(rows.size)):
        A_re, A_im, b_re, b_im, frequencies = A_re[rows], A_im[rows], b_re[rows], b_im[rows], frequencies[rows]
        if options.tau_grid is None:
            # tau = 1/f, possibly extended, follows the frequencies: an ascending spectrum has descending tau.
            n_rl = prepared.N_RL
            columns = np.concatenate((np.arange(n_rl), n_rl + np.argsort(-np.asarray(prepared.tau), kind="stable")))
            A_re, A_im, M = A_re[:, columns], A_im[:, columns], M[np.ix_(columns, columns)]
    noise = ridge_core.ridge_noise_model(prepared.data_used, options.sigma_n)
    return LambdaScorer(
        A_re,
        A_im,
        b_re,
        b_im,
        M,
        prepared.data_used,
        weights=(noise.w_re, noise.w_im),
        frequencies=frequencies,
        progress_callback=progress_callback,
    )


def tests_legacy_lower_end(options, frequencies) -> bool:
    """Whether a run with ``options`` makes the legacy-grid test of ``fallback_on_boundary="auto"``.

    It does for GCV, mGCV and rGCV (:data:`LEGACY_LOWER_END_METHODS`; kf keeps the rule of the lower end alone)
    under ``"auto"`` on every grid of ``DEFAULT_TAU_MODE`` (``tau = 1/(2 pi f)``), the default grid and any
    other ``tau_extension`` of it, without a ``tau_grid``, on a spectrum long enough for blocked validation: on a
    shorter one, blocked-kf-1se would keep the selection anyway. The verdict of the legacy grid depends on the
    spectrum and the selector only, so an extension of the grid does not switch the test off: on
    ``LIB_data.txt`` mGCV selects 2.2e-6 on the default grid and 1.7e-5 with ``tau_extension=(0, 1.8)``, which
    the grid diagnostics may suggest, and both fall back. Grids of ``tau = 1/f``, the legacy grid included, keep
    the rule of the lower end alone.
    """
    return (
        options.cv_type in LEGACY_LOWER_END_METHODS
        and options.fallback_on_boundary == "auto"
        and options.tau_grid is None
        and options.tau_mode == DEFAULT_TAU_MODE
        and np.size(frequencies) >= MIN_FREQUENCIES
    )


def select_lambda_for(prepared, frequencies, options, progress_callback=None, *, entry=None) -> LambdaSelection:
    """Select lambda for a prepared ridge system as a Simple run with ``options`` does.

    Parameters
    ----------
    prepared : PreparedRidgeSystem
        Ridge system of the spectrum.
    frequencies : numpy.ndarray
        Frequencies of the spectrum.
    options : RidgeOptions
        Validated options; ``cv_type``, ``reg_param``, the interval settings and ``sigma_n`` (the branch weights) are used.
    progress_callback : callable, optional
        Progress hook; returning ``False`` cancels.
    entry : EIS_object, optional
        The spectrum of ``prepared``. Where :func:`tests_legacy_lower_end` holds, its system on the legacy grid is
        assembled and scored only if the selection is not on the lower end (``legacy_grid_scorer`` of
        :func:`select_lambda`); without ``entry`` that test is not made.

    Returns
    -------
    LambdaSelection
    """
    if options.cv_type == "custom":
        return LambdaSelection(options.reg_param, "custom")
    if options.cv_type == FALLBACK_TARGET and np.size(frequencies) < MIN_FREQUENCIES:
        # A property of the spectrum, like its other size limits, not a failure of the search.
        raise EISInputError(
            f"{FALLBACK_TARGET} needs at least {MIN_FREQUENCIES} frequencies; this spectrum has {np.size(frequencies)}."
        )
    legacy_grid_scorer = None
    if entry is not None and tests_legacy_lower_end(options, frequencies):

        def legacy_grid_scorer():
            legacy = replace(options, **LEGACY_GRID)
            return scorer_for(ridge_core.prepare_ridge_system(entry, legacy), frequencies, legacy, progress_callback)

    return select_lambda(
        options.cv_type,
        scorer_for(prepared, frequencies, options, progress_callback),
        options.lambda_interval,
        adaptive=options.adaptive_lambda_interval,
        expansion_factor=options.lambda_expansion_factor,
        max_expansions=options.lambda_max_expansions,
        fallback_on_boundary=options.fallback_on_boundary,
        legacy_grid_scorer=legacy_grid_scorer,
    )


@dataclass(frozen=True, eq=False)
class EnvelopeSuggestion:
    """Outcome of :func:`suggest_lambda_by_envelope`.

    Attributes
    ----------
    lambda_ : float or None
        Smallest scanned lambda whose ratio is at most ``threshold``.
    grid, ratios : numpy.ndarray
        Scanned lambdas and their envelope-to-DRT area ratios (``nan`` where
        the solve failed).
    threshold, credible_level : float
        Selection threshold and credible level of the envelope.
    noise_source : str
        ``"supplied"`` or ``"residual_rms_plugin"``.
    at_grid_minimum : bool
        Whether ``lambda_`` is the smallest scanned lambda: the end of the
        scan rather than a threshold crossing.
    sigma_ratio : tuple of float or None
        Residual scale (noise plus model misfit) of a default run without
        ``sigma_n`` divided by the supplied ``sigma_n``, one value per
        supplied component the fit uses; ``None`` when ``sigma_n`` is not
        supplied. On a sharp spectrum a ratio far above 1 indicates misfit.
    sigma_ratio_bounds : tuple of float or None
        ``(lower, upper)`` band that each ratio stays inside, with
        probability ``1 - 2e-6``, when ``sigma_n`` is right.
    """

    lambda_: float | None
    grid: np.ndarray
    ratios: np.ndarray
    threshold: float
    credible_level: float
    noise_source: str
    at_grid_minimum: bool = False
    sigma_ratio: tuple[float, ...] | None = None
    sigma_ratio_bounds: tuple[float, float] | None = None

    @property
    def sigma_mismatch(self) -> bool:
        """Whether a ratio of :attr:`sigma_ratio` lies outside :attr:`sigma_ratio_bounds`."""
        if self.sigma_ratio is None:
            return False
        lower, upper = self.sigma_ratio_bounds
        return any(not lower <= ratio <= upper for ratio in self.sigma_ratio)


def _supplied_noise_check(entry, prepared, options, ridge_options, progress_callback):
    """Return the plug-in-to-supplied noise ratios and their acceptance band.

    The plug-in noise comes from the lambda that a default run without
    ``sigma_n`` selects; the residuals at the envelope lambda would match a
    too-large ``sigma_n``, since the scan over-smooths until they do.
    """
    reference = RidgeOptions.build(**{**ridge_options, "sigma_n": None, "cv_type": RidgeOptions().cv_type})
    with silence_warnings():  # boundary and fallback warnings concern this reference selection, not the suggestion
        lambda_ref = select_lambda_for(prepared, entry.freq, reference, progress_callback, entry=entry).lambda_
    ref = ridge_core.solve_prepared_ridge(prepared, lambda_ref, None)
    data_used, sigma_n, trace = prepared.data_used, options.sigma_n, ref.hat_trace
    if data_used == COMBINED and isinstance(sigma_n, tuple):
        # Each branch estimate uses its own half of the rows and their share of the absorbed degrees of freedom: half of nu.
        n = ref.residual_real.size
        trace = ref.hat_trace * n / (ref.residual_real.size + ref.residual_imag.size)
        estimates = tuple(
            ridge_core._residual_sd_with_floor(res, b, trace)
            for res, b in ((ref.residual_real, prepared.b_re), (ref.residual_imag, prepared.b_im))
        )
        supplied = sigma_n
    elif data_used == COMBINED:
        n = ref.residual_real.size + ref.residual_imag.size
        estimates, supplied = (ref.noise.sigma_re,), (sigma_n,)
    else:
        real = data_used == RE_DATA
        n = ref.residual_real.size if real else ref.residual_imag.size
        estimates = (ref.noise.sigma_re if real else ref.noise.sigma_im,)
        supplied = (sigma_n[0 if real else 1] if isinstance(sigma_n, tuple) else sigma_n,)
    # If sigma_n is right, nu sigma_hat^2 / sigma_n^2 is about chi-square with nu degrees of freedom,
    # so a ratio outside this band has probability below 2 * SIGMA_CHECK_TAIL.
    from scipy.stats import chi2  # scipy.stats takes about 0.3 s to import

    nu = max(n - trace, 1.0)
    bounds = (
        float(np.sqrt(chi2.ppf(SIGMA_CHECK_TAIL, nu) / nu)),
        float(np.sqrt(chi2.isf(SIGMA_CHECK_TAIL, nu) / nu)),
    )
    return tuple(float(estimate / value) for estimate, value in zip(estimates, supplied)), bounds


def _envelope_ratio(prepared, solved, z_score):
    # Gamma posterior given the MAP series L/R, as in the Bayesian run; the band standard
    # deviation of B @ gamma is the column norm of L^-1 B^T for Q = L L^T.
    fixed, sampled = slice(0, prepared.N_RL), slice(prepared.N_RL, None)
    joint = np.asarray(solved.Sigma_inv, dtype=float)
    precision = symmetrize(joint[sampled, sampled])
    linear = solved.mu_numerator[sampled] - joint[sampled, fixed] @ solved.x_map[fixed]
    cho = cholesky(precision, name="envelope precision", nearest_pd=True)
    to_gamma = (prepared.tau_fine, prepared.tau, prepared.epsilon, prepared.rbf_type)
    tau, mean = rbf_kernels.x_to_gamma(cho.solve(linear), *to_gamma)
    _, basis = rbf_kernels.x_to_gamma(np.eye(precision.shape[0]), *to_gamma)
    sd = np.linalg.norm(scipy.linalg.solve_triangular(cho.factor, np.asarray(basis).T, lower=True), axis=0)
    log_tau = np.log(np.asarray(tau, dtype=float))
    order = np.argsort(log_tau)
    width = np.clip(mean + z_score * sd, 0.0, None) - np.clip(mean - z_score * sd, 0.0, None)
    area = float(trapezoid(np.clip(mean, 0.0, None)[order], log_tau[order]))
    return float(trapezoid(width[order], log_tau[order])) / area if area > 0.0 else np.nan


def suggest_lambda_by_envelope(
    entry,
    *,
    credible_level=BayesianOptions.credible_level,
    threshold=DEFAULT_ENVELOPE_THRESHOLD,
    lambda_grid=None,
    sigma_n=None,
    progress_callback=None,
    **ridge_options,
) -> EnvelopeSuggestion:
    """Suggest the least-regularized lambda whose credible envelope stays narrow.

    For every scanned lambda the pointwise band of the unconstrained Gaussian
    posterior (series L/R held at their MAP values, both edges clipped at zero) is
    integrated over ln(tau) and divided by the area of the clipped mean DRT.
    The suggestion is the smallest lambda whose ratio is at most
    ``threshold``. This is a heuristic, not a sampled credible band; noise
    from the residual plug-in can overstate near-zero noise and
    over-smooth.

    When the smallest scanned lambda already passes, the suggestion is the
    end of the scan, not a threshold crossing (``at_grid_minimum``). With a
    supplied ``sigma_n`` the residual scale (noise plus model misfit) of a default run without
    ``sigma_n`` (selector and plug-in noise of
    :class:`~pyDRTtools.options.RidgeOptions`) is compared with it:
    ``sigma_ratio`` holds that scale over the supplied noise, and
    ``sigma_mismatch`` is set when a ratio leaves the chi-square band of
    ``nu = n - 2 tr S + tr S'S`` degrees of freedom, those of the ridge fit
    on its free (``x > 0``) coefficients (half of them for each ratio of a
    ``(sigma_re, sigma_im)`` pair on combined data) whose tails hold ``1e-6``
    each. A flagged ``sigma_n`` is probably wrong; an unflagged one is only
    consistent with the residuals.

    With ``induct_used=2`` the scan and the noise check fit the points that a
    run keeps: :func:`~pyDRTtools.pretreatment.discard_high_freq_inductive`
    removes the inductive high-frequency points first, and raises
    :class:`~pyDRTtools.exceptions.EISInputError` as a run does when too
    few points remain.

    Parameters
    ----------
    entry : EIS_object
        Spectrum; it is not modified.
    credible_level : float, default=0.99
        Credible level of the envelope, strictly between 0 and 1; the default
        is that of :class:`~pyDRTtools.options.BayesianOptions` and of the GUI.
    threshold : float, optional
        Largest accepted envelope-to-DRT area ratio, finite and greater than 0.
    lambda_grid : array-like, optional
        Lambdas to scan: a one-dimensional sequence of at least two positive,
        finite values; 25 log-spaced values of the default interval by default.
    sigma_n : float or tuple of float, optional
        Known noise level; estimated from the residuals when omitted.
    progress_callback : callable, optional
        Receives one event per scanned lambda; returning ``False`` cancels.
    **ridge_options
        Ridge options of :class:`~pyDRTtools.options.RidgeOptions` (``rbf_type``, ``der_used``, ...).

    Returns
    -------
    EnvelopeSuggestion

    Raises
    ------
    OptionError
        If ``credible_level``, ``threshold``, ``lambda_grid`` or a ridge option is invalid.
    EISInputError
        If too few points remain after the inductive discard of ``induct_used=2``.
    """
    try:
        credible_level = _open_unit_interval("credible_level", credible_level)
        threshold = _validate_positive_scalar("threshold", threshold)
    except (TypeError, ValueError) as exc:
        raise OptionError(str(exc)) from exc
    if lambda_grid is None:
        lambda_grid = np.geomspace(*DEFAULT_LAMBDA_INTERVAL, DEFAULT_ENVELOPE_GRID_POINTS)
    try:
        grid = np.unique(_as_positive_finite_vector("lambda_grid", lambda_grid, min_size=2))
    except (TypeError, ValueError) as exc:
        raise OptionError(f"{str(exc).rstrip('.')}; got {lambda_grid!r}.") from exc
    options = RidgeOptions.build(sigma_n=sigma_n, **ridge_options)
    if options.induct_used == 2:
        entry = discard_high_freq_inductive(entry)
    prepared = ridge_core.prepare_ridge_system(entry, options)
    ridge_core.require_proper_posterior(prepared, options)
    z_score = float(ndtri(0.5 + credible_level / 2.0))
    ratios = np.full(grid.size, np.nan)
    for index, value in enumerate(grid):
        try:
            solved = ridge_core.solve_prepared_ridge(prepared, float(value), options.sigma_n)
            ratios[index] = _envelope_ratio(prepared, solved, z_score)
        except NUMERICAL_ERRORS:
            pass
        report_progress(
            progress_callback,
            "envelope_scan_candidate",
            f"Scanned lambda {value:.6g} ({index + 1}/{grid.size}).",
            index + 1,
            grid.size,
            lambda_value=float(value),
            ratio=None if np.isnan(ratios[index]) else float(ratios[index]),
        )
    meets = np.flatnonzero(ratios <= threshold)
    sigma_ratio = bounds = None
    if sigma_n is not None:
        sigma_ratio, bounds = _supplied_noise_check(entry, prepared, options, ridge_options, progress_callback)
    return EnvelopeSuggestion(
        float(grid[meets[0]]) if meets.size else None,
        readonly(grid),
        readonly(ratios),
        threshold,
        credible_level,
        "residual_rms_plugin" if sigma_n is None else "supplied",
        bool(meets.size and meets[0] == 0),
        sigma_ratio,
        bounds,
    )
