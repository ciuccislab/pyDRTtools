"""Regularization-parameter scores of one ridge DRT problem.

References
----------
[1] A. Maradesa, B. Py, T.H. Wan, M.B. Effat, F. Ciucci, Selecting the regularization parameter in the
    distribution of relaxation times, Journal of the Electrochemical Society 170 (2023) 030502.
[2] P.C. Hansen, D.P. O'Leary, The use of the L-curve in the regularization of discrete ill-posed problems,
    SIAM J. Sci. Comput. 14 (1993) 1487-1503.
"""

from __future__ import annotations

from functools import cached_property
from math import ceil

import numpy as np
import scipy.linalg
from numpy.linalg import norm

from . import ridge_core, ridge_nnls
from .linalg_utils import NUMERICAL_ERRORS
from .options import COMBINED, IM_DATA, RE_DATA, data_parts
from .progress import report_progress

EPS = np.finfo(float).eps
_potrf, _pocon, _potrs = scipy.linalg.lapack.get_lapack_funcs(("potrf", "pocon", "potrs"), (np.zeros(1),))
# Smallest reciprocal condition number of a passive-set Gram whose normal equations guide a warm-started fold
# solve: a relative error of about eps / rcond, at most 1e-6, in the intermediate iterates.
GRAM_RCOND_MIN = 1e-10
KF_SPLITS = 5
# blocked-kf-1se: validation blocks of a tenth of the spectrum, between MIN_BLOCK and MAX_BLOCK frequencies, so a
# held-out block is a short interpolation gap rather than an extrapolated end of the spectrum; the fewest
# frequencies; the number of fold layouts and the seed of their cut shifts.
MIN_BLOCK, MAX_BLOCK, MIN_FREQUENCIES = 4, 8, 40
BLOCK_LAYOUTS, BLOCK_SEED = 10, 34054


def gcv_score(misfit, trace, n, max_dof, *, rho=1.0, mu_2=None, xi=None):
    """Return the GCV (rho=1), mGCV (rho>1) or rGCV (mu_2, xi) score of [1], eqs. (13)-(16).

    Parameters
    ----------
    misfit : float
        Mean squared residual.
    trace : float
        Trace of the hat matrix.
    n : int
        Number of observations.
    max_dof : int
        Largest admissible trace of the hat matrix.
    rho : float, optional
        mGCV degree-of-freedom inflation.
    mu_2, xi : float, optional
        rGCV ``tr(K^T K) / n`` and the convex correction weight.

    Returns
    -------
    float
        The score, or ``inf`` outside the valid degree-of-freedom domain. That
        includes every lambda where ``n - rho * trace <= 0`` (mGCV with
        ``rho = 2`` beyond half the degrees of freedom), where the dense
        formula would return a meaningless finite value.
    """
    edf = float(trace)
    if not (np.isfinite(misfit) and np.isfinite(edf)) or misfit < 0.0:
        return np.inf
    rdf, ddf = n - edf, n - rho * edf
    tol = 100.0 * EPS * max(1.0, float(n), abs(edf), abs(rdf), abs(ddf), float(max_dof))
    if edf < -tol or edf > n + tol or edf > max_dof + tol or rdf <= tol or ddf <= tol:
        return np.inf
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        score = misfit / (ddf / float(n)) ** 2
        if mu_2 is not None:
            score = (xi + (1.0 - xi) * mu_2) * score
    return float(score) if np.isfinite(score) else np.inf


def _least_squares(C, d, passive):
    """Minimize ``||C_P z - d||`` on the columns ``P = passive`` as ``ridge_nnls._resolve_passive_set`` does.

    The same Householder QR of ``[C_P, d]`` gives the same result to roundoff (bit for bit where the BLAS gives the
    same bits for the same input).
    """
    k = passive.size
    if not k:
        return np.zeros(0)
    r = scipy.linalg.qr(np.column_stack([C[:, passive], d]), mode="r", check_finite=False)[0]
    return scipy.linalg.solve_triangular(r[:k, :k], r[:k, k], check_finite=False)


def _feasible_step(solve, z, passive, target):
    """The inner loop of Lawson-Hanson: move ``z``, positive on ``passive``, towards ``target``, the least-squares
    solution on ``passive``, until a coefficient reaches 0, drop it, and repeat until ``target`` is positive.

    ``solve(passive)`` is the least-squares solution on ``passive``. The residual never grows, so the iteration
    cannot cycle. Returns the new ``(z, passive)``.
    """
    while not np.all(target > 0.0):
        current = z[passive]
        blocking = np.flatnonzero(target <= 0.0)
        ratios = current[blocking] / (current[blocking] - target[blocking])
        first = int(np.argmin(ratios))
        current = current + ratios[first] * (target - current)
        current[blocking[first]] = 0.0
        z[passive] = np.where(current > 0.0, current, 0.0)
        passive = passive[current > 0.0]
        target = solve(passive)
    z[:] = 0.0
    z[passive] = target
    return z, passive


class _FoldSystem:
    """The stacked system ``[A; sqrt(lambda) root] x = [b / max|b|; 0]`` of one training fold, for every lambda.

    What does not depend on lambda is formed once: the response scale, the right-hand side, the buffer of the
    stacked matrix with its data rows, and the Gram ``A'A`` and moment ``A'd`` of the data rows. ``gram_root``
    is ``root'root``, shared by every fold.
    """

    def __init__(self, A, b, root, gram_root=None):
        m = A.shape[0]
        scale = float(np.max(np.abs(b)))
        self.scale = scale if np.isfinite(scale) and scale != 0.0 else 1.0
        self.d = np.concatenate([b / self.scale, np.zeros(root.shape[0])])
        self.C = np.empty((m + root.shape[0], A.shape[1]))
        self.C[:m] = A
        self.m, self.root = m, root
        self.finite = bool(np.all(np.isfinite(A)) and np.all(np.isfinite(self.d)))
        self.gram_A = A.T @ A
        self.gram_root = root.T @ root if gram_root is None else gram_root
        self.moment = A.T @ self.d[:m]

    def stacked(self, lambda_value):
        """The stacked matrix at lambda, in the buffer: the same bits as ``np.vstack([A, sqrt(lambda) * root])``."""
        np.multiply(np.sqrt(lambda_value), self.root, out=self.C[self.m :])
        return self.C


def _warm_ridge_nnls(A, b, root, lambda_value, start, fold=None):
    """:func:`pyDRTtools.ridge_core.solve_ridge_nnls` of the stacked data ``A, b``, started from a nearby solution.

    The problem is that of :func:`pyDRTtools.ridge_nnls.solve_ridge`, in units of ``max|b| = 1`` and on unit
    columns as :func:`pyDRTtools.ridge_nnls.solve_nnls` solves it. ``start``, the solution at a neighboring
    lambda, is feasible here as well, so the Lawson-Hanson iteration of ``solve_nnls`` continues from it rather
    than from 0: the column of steepest positive descent enters, a column whose coefficient comes out
    nonpositive is passed over, and it ends when no column descends. The iterates on the way solve the normal
    equations of their passive sets, a factor of the small Gram ``(A'A + lambda root'root)[P, P]``, much cheaper
    than a Householder QR of the tall ``[C_P, d]``; the end point is the Householder solution on its passive set,
    which is how ``solve_nnls`` polishes its result: when the two passive sets agree the result is the same to
    roundoff, and it must pass the same optimality check. Without ``start``, after as many entering columns as a
    cold solve admits (about one per coefficient), or when the Householder solution leaves the passive set or
    fails the check, it is solved cold, by ``solve_nnls``. ``fold`` is the :class:`_FoldSystem` of ``A, b`` and
    ``root``, formed here when omitted.
    """
    fold = _FoldSystem(A, b, root) if fold is None else fold
    C, d, scale = fold.stacked(lambda_value), fold.d, fold.scale
    norms = np.linalg.norm(C, axis=0)
    used = np.flatnonzero(norms > 0.0)
    if start is not None and used.size and np.any(d) and fold.finite and np.all(np.isfinite(C)):
        whole = used.size == C.shape[1]
        scaled = C / norms if whole else C[:, used] / norms[used]
        inverse = 1.0 / norms[used]
        gram = fold.gram_A + lambda_value * fold.gram_root
        gram = (gram if whole else gram[np.ix_(used, used)]) * inverse[:, None] * inverse[None, :]
        moment = fold.moment[used] * inverse

        def solve(passive):
            # The normal equations of the passive set; the Householder solve where their Cholesky factor is
            # missing or too ill-conditioned to tell the signs of the coefficients.
            if not passive.size:
                return np.zeros(0)
            block = gram[passive][:, passive]
            norm_1 = float(np.max(np.sum(np.abs(block), axis=0)))
            factor, info = _potrf(block, clean=0, overwrite_a=1)
            if info == 0 and _pocon(factor, norm_1)[0] >= GRAM_RCOND_MIN:
                solution, info = _potrs(factor, moment[passive])
                if info == 0 and np.all(np.isfinite(solution)):
                    return solution
            return _least_squares(scaled, d, passive)

        z = np.where(start[used] > 0.0, start[used] * norms[used] / scale, 0.0)
        passive = np.flatnonzero(z > 0.0)
        z, passive = _feasible_step(solve, z, passive, solve(passive))
        passed, steps, polished = np.zeros(used.size, dtype=bool), 0, False
        while True:
            descent = scaled.T @ (d - scaled @ z)
            candidates = (z <= 0.0) & ~passed & (descent > 0.0)
            if not np.any(candidates):
                if not polished:
                    # The end point: the Householder solution on the passive set, checked again for descent.
                    target = _least_squares(scaled, d, passive)
                    if not np.all(target > 0.0):
                        break
                    z[:] = 0.0
                    z[passive], polished = target, True
                    continue
                if ridge_nnls._kkt_violation(scaled, d, z) is not None:
                    break
                x = np.zeros(C.shape[1])
                x[used] = z / norms[used]
                return scale * x
            if steps == used.size:
                break
            entering = int(np.argmax(np.where(candidates, descent, -np.inf)))
            trial = np.union1d(passive, entering)
            target = solve(trial)
            if target[np.searchsorted(trial, entering)] > 0.0:
                z, passive = _feasible_step(solve, z, trial, target)
                passed[:], steps, polished = False, steps + 1, False
            else:
                passed[entering] = True
    return scale * ridge_nnls.solve_nnls(C, d)


class LambdaScorer:
    """Every lambda-selection score of one ridge problem.

    Parameters
    ----------
    A_re, A_im : numpy.ndarray
        Padded discretization matrices.
    Z_re, Z_im : numpy.ndarray
        Real and imaginary impedance.
    M : numpy.ndarray
        Padded regularization matrix.
    data_used : str, optional
        Impedance part fitted and scored.
    weights : tuple of float, optional
        Normalized likelihood weights ``(w_re, w_im)`` of the two branches.
    frequencies : numpy.ndarray, optional
        Frequencies; required by :meth:`blocked_kfold_1se`.
    progress_callback : callable, optional
        Receives one event per evaluated lambda; returning ``False`` cancels.
    """

    def __init__(
        self,
        A_re,
        A_im,
        Z_re,
        Z_im,
        M,
        data_used=COMBINED,
        *,
        weights=(1.0, 1.0),
        frequencies=None,
        progress_callback=None,
    ):
        self.raw = tuple(np.asarray(value, dtype=float) for value in (A_re, A_im, Z_re, Z_im))
        self.weights = (float(weights[0]), float(weights[1]))
        root_re, root_im = np.sqrt(self.weights[0]), np.sqrt(self.weights[1])
        self.A_re, self.A_im = root_re * self.raw[0], root_im * self.raw[1]
        self.Z_re, self.Z_im = root_re * self.raw[2], root_im * self.raw[3]
        self.M = np.asarray(M, dtype=float)
        self.data_used = data_used
        self.A = np.vstack(data_parts(data_used, self.A_re, self.A_im))
        self.Z = np.hstack(data_parts(data_used, self.Z_re, self.Z_im))
        self.n = self.Z.shape[0]
        self.frequencies = None if frequencies is None else np.asarray(frequencies, dtype=float)
        self.progress_callback = progress_callback
        self.evaluations = 0
        self._blocked = self._fold_losses = None

    def _tick(self, method, lambda_value):
        self.evaluations += 1
        report_progress(
            self.progress_callback,
            "lambda_selection_candidate",
            "Evaluating a regularization candidate.",
            self.evaluations,
            None,
            cv_type=method,
            lambda_value=float(lambda_value),
        )

    # ------------------------------------------------------------------ GCV family

    @cached_property
    def _spectrum(self):
        """One generalized SVD of the scored system, shared by every lambda of GCV, mGCV, rGCV and LC.

        The unpenalized leading columns (series R/L) span ``Q0``, found by a pivoted QR. On the complement the
        pair ``(A_perp, L_S)``, with ``L_S`` the penalized columns of :attr:`M_root`, has an orthonormal basis
        ``[Q_A; Q_R]`` of its stacked range (unit columns, the rank cut of
        :func:`pyDRTtools.ridge_nnls.hat_factors`). With ``Q_A = U diag(c) W'`` and ``s_i = ||Q_R w_i||`` the
        stacked matrix at lambda has the orthogonal columns ``[c_i u_i; sqrt(lambda) s_i v_i]``, so the hat
        matrix is ``Q0 Q0' + sum_i c_i^2 / (c_i^2 + lambda s_i^2) u_i u_i'``. A rank-deficient penalty (PWL)
        gives ``s_i = 0``, a direction that every lambda fits. Returns ``(k0, c^2, s^2, U'Z, rss0)``, ``rss0``
        being the squared residual outside the span of ``Q0`` and ``U``.
        """
        A, Z, n = self.A, self.Z, self.n
        penalized = np.flatnonzero(np.any(self.M != 0.0, axis=1))
        n_rl = int(penalized[0]) if penalized.size else A.shape[1]
        Q0 = np.zeros((n, 0))
        if n_rl:
            Q, R, _ = scipy.linalg.qr(A[:, :n_rl], mode="economic", pivoting=True)
            diagonal = np.abs(np.diag(R))
            Q0 = Q[:, : int(np.count_nonzero(diagonal > max(A.shape) * EPS * diagonal[0]))] if diagonal[0] else Q0
        A_perp = A[:, n_rl:] - Q0 @ (Q0.T @ A[:, n_rl:])
        residual = Z - Q0 @ (Q0.T @ Z)
        stacked = np.vstack([A_perp, self.M_root[:, n_rl:]])
        norms = np.linalg.norm(stacked, axis=0)
        U, s, _ = np.linalg.svd(stacked / np.where(norms > 0.0, norms, 1.0), full_matrices=False)
        basis = U[:, s > max(stacked.shape) * EPS * s[0]] if s.size and s[0] > 0.0 else U[:, :0]
        u, c, Wt = np.linalg.svd(basis[:n], full_matrices=False)
        s2 = np.sum(np.square(basis[n:] @ Wt.T), axis=0)
        beta = u.T @ residual
        rss0 = float(norm(residual - u @ beta) ** 2)
        return Q0.shape[1], c**2, s2, beta, rss0

    def _filtered(self, lambda_value):
        """Filter factors ``f`` of the hat matrix at lambda, ``U'Z`` and ``1 - f`` (computed without cancellation)."""
        _, c2, s2, beta, _ = self._spectrum
        denominator = c2 + lambda_value * s2
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(denominator > 0.0, c2 / denominator, 0.0)
            g = np.where(denominator > 0.0, lambda_value * s2 / denominator, 1.0)
        return f, beta, g

    def _gcv_family(self, log_lambda, method):
        """Score of :func:`gcv_score`; ``inf`` when the hat matrix cannot be computed."""
        lambda_value = float(np.exp(float(log_lambda)))
        self._tick(method, lambda_value)
        n, robust = self.n, method == "rGCV"
        try:
            k0, *_, rss0 = self._spectrum
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return np.inf
        f, beta, g = self._filtered(lambda_value)
        misfit = (rss0 + float(np.sum(np.square(g * beta)))) / n
        # gcv_score returns inf for a non-finite misfit, trace or mu_2.
        return gcv_score(
            float(misfit),
            k0 + float(np.sum(f)),
            n,
            min(n, self.A.shape[1]),
            rho=(1.3 if n < 50 else 2.0) if method == "mGCV" else 1.0,
            mu_2=(k0 + float(np.sum(f * f))) / n if robust else None,  # tr(K'K) / n; K is a sum of orthogonal parts
            xi=(0.2 if n < 100 else 0.3) if robust else None,
        )

    def gcv(self, log_lambda):
        """GCV score, eq. (13) of [1]."""
        return self._gcv_family(log_lambda, "GCV")

    def mgcv(self, log_lambda):
        """Modified GCV score, eqs. (14)-(15) of [1]."""
        return self._gcv_family(log_lambda, "mGCV")

    def rgcv(self, log_lambda):
        """Robust GCV score, eq. (16) of [1]."""
        return self._gcv_family(log_lambda, "rGCV")

    def lc(self, log_lambda):
        """Minus the signed curvature of ``(log ||A x - Z||^2, log x^T M x)`` [2], valid for any M.

        The L-corner is the point of maximum curvature, so minimizing this
        score selects it rather than a concave bend of the curve.
        """
        lam = float(np.exp(float(log_lambda)))
        self._tick("LC", lam)
        try:
            rss0 = self._spectrum[-1]
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return np.inf
        # With the filter factors f and g = 1 - f of _spectrum, and S_k = sum f g^k beta^2:
        # eta = rss0 + sum g^2 beta^2, theta = S_1 / lam, lam d eta/d lam = 2 S_2, lam d theta/d lam = -2 S_2 / lam,
        # lam^2 d2 eta/d lam^2 = sum (2 f^2 g^2 - 4 f g^3) beta^2 and lam^2 d2 theta/d lam^2 = 6 S_3 / lam.
        f, beta, g = self._filtered(lam)
        weight = f * beta**2
        S1, S2, S3 = (float(np.sum(weight * g**k)) for k in (1, 2, 3))
        eta = rss0 + float(np.sum(np.square(g * beta)))
        eta2 = float(np.sum(weight * (2.0 * f * g**2 - 4.0 * g**3)))
        if not np.all(np.isfinite((eta, S1, S2, S3, eta2))) or eta <= 0.0 or S1 <= 0.0:
            return np.inf
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            # derivatives of (log eta, log theta) with respect to s = log lambda
            e1 = 2.0 * S2 / eta
            t1 = -2.0 * S2 / S1
            e2 = (2.0 * S2 + eta2) / eta - e1**2
            t2 = (6.0 * S3 - 2.0 * S2) / S1 - t1**2
            denominator = (e1**2 + t1**2) ** 1.5
            curvature = (e1 * t2 - t1 * e2) / denominator
        return float(-curvature) if np.isfinite(curvature) and denominator > 0.0 else np.inf

    # ------------------------------------------------------------------ QP cross-validation

    @cached_property
    def M_root(self):
        """``L`` with ``L'L = M``, factored once for every nonnegative solve."""
        return ridge_nnls.penalty_root(self.M)

    def _ridge_nnls(self, lambda_value, data_used, rows=slice(None)):
        """Nonnegative ridge solution on ``rows`` of the weighted data, or ``None`` when the QP fails."""
        try:
            x = ridge_core.solve_ridge_nnls(
                self.A_re[rows], self.A_im[rows], self.Z_re[rows], self.Z_im[rows], self.M_root, lambda_value, data_used
            )
        except NUMERICAL_ERRORS:
            return None
        return x if np.all(np.isfinite(x)) else None

    def re_im(self, log_lambda):
        """Re-im cross-validation score, eq. (17) of [1], for combined data; ``inf`` when a QP fails."""
        lambda_value = float(np.exp(float(log_lambda)))
        self._tick("re-im", lambda_value)
        gamma_re = self._ridge_nnls(lambda_value, RE_DATA)
        gamma_im = None if gamma_re is None else self._ridge_nnls(lambda_value, IM_DATA)
        if gamma_im is None:
            return np.inf
        # Each branch keeps its own series R/L (the unpenalized leading block of M) and borrows the other's DRT.
        penalized = np.flatnonzero(np.any(self.M != 0.0, axis=1))
        n_rl = int(penalized[0]) if penalized.size else 0
        gamma_re_cv = np.hstack((gamma_re[:n_rl], gamma_im[n_rl:]))
        gamma_im_cv = np.hstack((gamma_im[:n_rl], gamma_re[n_rl:]))
        return norm(self.Z_re - self.A_re @ gamma_re_cv) ** 2 + norm(self.Z_im - self.A_im @ gamma_im_cv) ** 2

    def kfold(self, log_lambda):
        """Interleaved 5-fold cross-validation score (section 1.2 of the SI of [1]); ``inf`` when a QP fails.

        Fold ``k`` holds out every fifth frequency from the ``k``-th in ascending order, so each fold spans the
        whole spectrum. A training fit on ``N_train`` of the ``N`` frequencies is solved at
        ``lambda * N_train / N``: the misfit is a sum over the fitted rows and the penalty is not.
        """
        lambda_value = float(np.exp(float(log_lambda)))
        self._tick("kf", lambda_value)
        A_re, A_im, Z_re, Z_im = self.A_re, self.A_im, self.Z_re, self.Z_im
        n = Z_re.shape[0]
        splits = min(KF_SPLITS, n)
        order = np.arange(n) if self.frequencies is None else np.argsort(self.frequencies, kind="stable")
        score = 0
        for fold in range(splits):
            test_mask = np.zeros(n, dtype=bool)
            test_mask[order[np.arange(fold, n, splits)]] = True
            train, test = np.flatnonzero(~test_mask), np.flatnonzero(test_mask)
            gamma = self._ridge_nnls(lambda_value * train.size / n, self.data_used, train)
            if gamma is None:
                return np.inf
            loss = 0.0
            if self.data_used in (COMBINED, RE_DATA):
                loss += norm(Z_re[test] - A_re[test] @ gamma) ** 2
            if self.data_used in (COMBINED, IM_DATA):
                loss += norm(Z_im[test] - A_im[test] @ gamma) ** 2
            score += 1 / test.size * loss
        return score / splits

    # ------------------------------------------------------------------ blocked held-out validation

    def _blocked_geometry(self):
        """Seeded contiguous log-frequency fold layouts with h-block guards, scaled with the spectrum length."""
        if self.frequencies is None:
            raise ValueError("blocked-kf-1se requires the measurement frequencies.")
        n = int(self.frequencies.size)
        if n < MIN_FREQUENCIES:
            raise ValueError(f"blocked-kf-1se needs at least {MIN_FREQUENCIES} frequencies; this spectrum has {n}.")
        order = np.argsort(np.log(self.frequencies), kind="stable")
        block = min(MAX_BLOCK, max(MIN_BLOCK, n // 10))
        # h-block guard of 3/8 block on each side (3 frequencies for 8-frequency blocks).
        guard, n_folds = 3 * block // 8, ceil(n / block)
        # Each inner cut moves by a quarter of the mean block (at least one frequency), so no block is empty and
        # every training set keeps at least n - 1.5 * block - 2 * guard frequencies.
        jitter = max(1, n // (4 * n_folds))
        rng = np.random.default_rng(np.random.SeedSequence(BLOCK_SEED))
        shifts = rng.integers(-jitter, jitter + 1, size=(BLOCK_LAYOUTS, n_folds - 1))
        labels = np.empty((BLOCK_LAYOUTS, n), dtype=int)
        folds = []
        for layout, shift in enumerate(shifts):
            cuts = np.concatenate(([0], np.round(np.arange(1, n_folds) * n / n_folds).astype(int) + shift, [n]))
            for fold, (start, stop) in enumerate(zip(cuts[:-1], cuts[1:])):
                labels[layout, order[start:stop]] = fold
                low, high = max(0, start - guard), min(n, stop + guard)
                folds.append((layout, np.concatenate((order[:low], order[high:])), order[start:stop].copy()))
        w_re, w_im = self.weights
        mass = sum(data_parts(self.data_used, w_re, w_im))
        self._blocked = folds, labels, np.full(n, mass, dtype=float)
        # Per fold, the solution at every solved lambda: the start of the solves at its neighbors.
        self._fold_losses, self._fold_solutions = {}, [{} for _ in folds]

    def blocked_kfold_1se(self, lambdas):
        """Held-out loss on contiguous guarded frequency blocks, averaged over seeded fold layouts.

        For layout ``k`` with ``F`` folds, ``CV_k`` is the weighted mean
        squared validation loss over all frequencies and ``SE_k`` is the
        standard deviation of the ``F`` fold-mean losses divided by
        ``sqrt(F)``. The layouts reuse the same data, so they are not
        independent: the standard error is the mean ``SE_k``, never divided by
        ``sqrt(K)``.

        Parameters
        ----------
        lambdas : array-like
            Regularization parameters.

        Returns
        -------
        mean, standard_error : numpy.ndarray
            ``mean_k CV_k`` and ``mean_k SE_k`` over the layouts; ``nan``
            where a fold QP failed.
        """
        if self._blocked is None:
            self._blocked_geometry()
        folds, labels, group_mass = self._blocked
        full_mass = float(np.sum(group_mass))
        w_re, w_im = self.weights
        A_re, A_im, Z_re, Z_im = self.raw
        values = [float(value) for value in lambdas]
        # Descending: a solve started from a larger lambda mostly drops coefficients, which costs fewer steps.
        missing = sorted({value for value in values if value not in self._fold_losses}, reverse=True)
        for value in missing:
            self._fold_losses[value] = np.full((BLOCK_LAYOUTS, group_mass.size), np.nan)
        previous = {}
        gram_root = self.M_root.T @ self.M_root if missing else None
        for (layout, train, valid), solved in zip(folds, self._fold_solutions):
            if not missing:
                break
            # The residual term is a sum, so a training fit scales lambda by its share of the weight mass.
            share = float(np.sum(group_mass[train])) / full_mass
            # The weighted training system, stacked as solve_ridge_nnls stacks it, once for every lambda.
            A_train = np.vstack(data_parts(self.data_used, self.A_re[train], self.A_im[train]))
            b_train = np.concatenate(data_parts(self.data_used, self.Z_re[train], self.Z_im[train]))
            system = _FoldSystem(A_train, b_train, self.M_root, gram_root)
            for value in missing:
                self._tick("blocked-kf-1se", value)
                # The nearest lambda of this fold, or at its first solve the same lambda of the previous fold.
                nearest = min(solved, key=lambda known: abs(np.log(known / value)), default=None)
                start = previous.get(value) if nearest is None else solved[nearest]
                try:
                    x = _warm_ridge_nnls(A_train, b_train, self.M_root, float(value * share), start, system)
                except NUMERICAL_ERRORS:
                    continue
                if not np.all(np.isfinite(x)):
                    continue
                solved[value] = x
                loss = np.zeros(valid.size, dtype=float)
                if self.data_used in (COMBINED, RE_DATA):
                    loss += w_re * (Z_re[valid] - A_re[valid] @ x) ** 2
                if self.data_used in (COMBINED, IM_DATA):
                    loss += w_im * (Z_im[valid] - A_im[valid] @ x) ** 2
                self._fold_losses[value][layout, valid] = loss
            previous = solved
        losses = np.stack([self._fold_losses[value] for value in values], axis=2)
        member = labels[:, None, :] == np.arange(labels.max() + 1)[None, :, None]
        fold_means = np.einsum("kfi,kil->kfl", member, losses) / (member @ group_mass)[:, :, None]
        layout_se = np.std(fold_means, axis=1, ddof=1) / np.sqrt(member.shape[1])
        # A non-finite loss anywhere in a column propagates to nan in both curves.
        return np.mean(np.sum(losses, axis=1) / full_mass, axis=0), np.mean(layout_se, axis=0)
