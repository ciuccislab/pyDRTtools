"""Cholesky factorisation with bounded repair, and the solves built on it."""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass

import numpy as np
import scipy.linalg
import threadpoolctl
from threadpoolctl import threadpool_limits

from .run_warnings import warn_in_run

# Numerical failures of the solvers (SolverError is a RuntimeError); programming errors are not caught.
NUMERICAL_ERRORS = (RuntimeError, ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError)

MAX_RELATIVE_CHOLESKY_REPAIR = 1e-6
"""Largest accepted Frobenius-norm change relative to the requested matrix."""


def one_blas_thread():
    """Keep BLAS on one thread: the ridge systems are small, and more threads only add overhead.

    One thread also keeps the last bits of a result independent of the thread count.
    """
    return threadpool_limits(limits=1, user_api="blas")


# Values of MKL_CBWR_Get(MKL_CBWR_BRANCH) (mkl_service.h); 1 is the default, without reproducibility.
_MKL_CBWR_MODES = {
    1: "OFF",
    2: "AUTO",
    3: "COMPATIBLE",
    4: "SSE2",
    6: "SSSE3",
    7: "SSE4_1",
    8: "SSE4_2",
    9: "AVX",
    10: "AVX2",
    11: "AVX512_MIC",
    12: "AVX512",
    13: "AVX512_MIC_E1",
    14: "AVX512_E1",
}


def _mkl_cbwr_mode(filepath) -> int:
    """Return ``MKL_CBWR_Get(MKL_CBWR_BRANCH)`` of the MKL library at ``filepath`` (already loaded by NumPy)."""
    get = ctypes.CDLL(filepath).MKL_CBWR_Get
    get.argtypes, get.restype = [ctypes.c_int], ctypes.c_int
    return int(get(1))


def blas_repeatability() -> tuple[bool, str]:
    """Return ``(repeatable, description)``: whether the BLAS gives the same last bits in every process.

    Intel MKL chooses its kernels by the memory alignment of the arrays unless its conditional numerical
    reproducibility (``MKL_CBWR``, read when NumPy loads MKL) is on; then a seeded Bayesian run can differ
    from process to process. Any other BLAS, and a query that fails, count as repeatable.
    """
    try:
        pools = [pool for pool in threadpoolctl.threadpool_info() if pool.get("user_api") == "blas"]
    except Exception:
        return True, "BLAS unknown (threadpoolctl could not list it)"
    if not pools:
        return True, "BLAS unknown (threadpoolctl found none)"
    repeatable, descriptions = True, []
    for pool in pools:
        name, version = pool.get("internal_api", "BLAS"), pool.get("version") or "of unknown version"
        if name != "mkl":
            descriptions.append(f"{name} {version}")
            continue
        try:
            mode = _mkl_cbwr_mode(pool["filepath"])
        except Exception:
            descriptions.append(f"Intel MKL {version}, MKL_CBWR mode unknown")
            continue
        repeatable = repeatable and mode != 1
        descriptions.append(f"Intel MKL {version}, MKL_CBWR {_MKL_CBWR_MODES.get(mode, mode)}")
    return repeatable, "; ".join(descriptions)


def symmetrize(matrix) -> np.ndarray:
    """Return ``0.5*A + 0.5*A.T`` for a finite square matrix (halving first cannot overflow)."""
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2 or array.shape[0] != array.shape[1] or array.shape[0] == 0:
        raise ValueError(f"matrix must be a non-empty finite square matrix; got shape {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError("matrix must contain only finite values.")
    return 0.5 * array + 0.5 * array.T


def is_PD(A) -> bool:
    """Return whether ``A`` is a finite, real, symmetric positive definite matrix."""
    try:
        if np.iscomplexobj(A):
            return False
        symmetrize(A)  # validates shape and finiteness
        A = np.asarray(A, dtype=float)
        if not np.allclose(A, A.T, rtol=1e-8, atol=1e-8):
            return False
        np.linalg.cholesky(A)
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return False
    return True


def nearest_PD(A, max_iter=100) -> np.ndarray:
    """Return the nearest symmetric positive definite matrix to ``A`` (D'Errico's nearestSPD).

    Parameters
    ----------
    A : array-like
        Finite square matrix; its symmetric part is used.
    max_iter : int, optional
        Largest number of diagonal shifts after the Higham projection.

    Returns
    -------
    numpy.ndarray

    References
    ----------
    N.J. Higham, Computing a nearest symmetric positive semidefinite matrix, Linear Algebra Appl. 103 (1988) 103-118.
    """
    B = symmetrize(A)
    _, s, Vh = np.linalg.svd(B)
    A_symm = symmetrize((B + Vh.T @ (np.diag(s) @ Vh)) / 2)
    k = 1
    # numpy's Cholesky rejects a zero eigenvalue that MATLAB's chol accepts, so
    # the diagonal is raised past the spacing of the matrix norm.
    while not is_PD(A_symm):
        if k > max_iter:
            raise RuntimeError(f"nearest_PD found no positive definite matrix within max_iter={max_iter}.")
        min_eig = min(0, np.min(np.linalg.eigvalsh(A_symm)))
        A_symm += np.eye(A_symm.shape[0]) * (-min_eig * k**2 + np.spacing(np.linalg.norm(A_symm)))
        k += 1
    return A_symm


def equilibrated(matrix):
    """Return ``(d, D @ matrix @ D)`` with ``d = 1 / sqrt(row max magnitude)`` (1 for zero rows)."""
    row_magnitudes = np.max(np.abs(matrix), axis=1)
    scale = np.ones(matrix.shape[0], dtype=float)
    nonzero_rows = row_magnitudes > 0.0
    scale[nonzero_rows] = 1.0 / np.sqrt(row_magnitudes[nonzero_rows])
    return scale, (scale[:, None] * matrix) * scale[None, :]


def _relative_change(original: np.ndarray, repaired: np.ndarray) -> float:
    """Return ``||repaired - original||_F / ||original||_F`` without overflow (``cholesky`` rejects a zero matrix)."""
    common = float(max(np.max(np.abs(original)), np.max(np.abs(repaired))))
    original_scaled, repaired_scaled = original / common, repaired / common
    return float(np.linalg.norm(repaired_scaled - original_scaled) / np.linalg.norm(original_scaled))


@dataclass(frozen=True)
class Cholesky:
    """Lower factor ``L`` of ``D @ matrix_used @ D`` (``D = diag(scale)``, identity when ``scale`` is None).

    ``repair`` is the relative Frobenius change from the requested matrix to
    ``matrix_used`` (0.0 when the matrix factorised as given).
    """

    factor: np.ndarray
    matrix_used: np.ndarray
    repair: float = 0.0
    scale: np.ndarray | None = None

    def solve(self, rhs) -> np.ndarray:
        """Return ``matrix_used^-1 @ rhs``."""
        rhs = np.asarray(rhs, dtype=float)
        if not np.all(np.isfinite(rhs)):
            raise ValueError("right-hand side of a Cholesky solve must contain only finite values.")
        if self.scale is None:
            return scipy.linalg.cho_solve((self.factor, True), rhs, check_finite=False)
        if rhs.ndim == 1:
            # LAPACK potrs reduces differently with the buffer alignment on
            # Accelerate, which would perturb the seeded HMC mean; the vector
            # BLAS solves are reproducible.
            y = scipy.linalg.blas.dtrsv(self.factor, self.scale * rhs, lower=1, overwrite_x=1)
            return self.scale * scipy.linalg.blas.dtrsv(self.factor, y, lower=1, trans=1, overwrite_x=1)
        scale = self.scale[:, None]
        return scale * scipy.linalg.cho_solve((self.factor, True), scale * rhs, check_finite=False)


def cholesky(
    matrix, *, name: str = "matrix", nearest_pd: bool = False, equilibrate: bool = False, report_repair: bool = False
) -> Cholesky:
    """Factorise a symmetric matrix: as given, else with bounded diagonal jitter, else after ``nearest_PD``.

    The matrix is symmetrized first (:func:`symmetrize`). The jitter grows as
    ``1e-12 * 10**k`` (k < 7) times the matrix infinity norm; ``equilibrate``
    scales rows and columns of the symmetrized matrix to unit magnitude, so
    ``scale`` is ``equilibrated(matrix_used)[0]`` of an unrepaired result and can
    differ in the last bit from that of an input whose mirror elements differ.
    Any repair may change the matrix by at most
    :data:`MAX_RELATIVE_CHOLESKY_REPAIR` in relative Frobenius norm, otherwise
    ``numpy.linalg.LinAlgError`` is raised. ``report_repair`` warns of a ``nearest_PD`` repair.
    """
    base = working = symmetrize(matrix)
    scale = None
    if equilibrate:
        scale, working = equilibrated(base)
        working = symmetrize(working)
    largest = float(np.max(np.abs(working)))
    norm = largest * float(np.max(np.sum(np.abs(working) / largest, axis=1))) if largest else 0.0
    if not np.isfinite(norm):
        norm = float(np.max(np.abs(np.diag(working)))) or largest
    if norm == 0.0:
        raise np.linalg.LinAlgError(f"{name} is exactly zero and has no positive-definite repair.")
    eye = np.eye(working.shape[0])

    def ladder(start, projected):
        for k in range(-1, 7):
            jitter = 0.0 if k < 0 else max(norm * (10.0**k * 1e-12), float(np.nextafter(0.0, 1.0)))
            candidate = start if k < 0 else start + jitter * eye
            if (k >= 0 or projected) and _relative_change(working, candidate) > MAX_RELATIVE_CHOLESKY_REPAIR:
                raise np.linalg.LinAlgError(
                    f"{name} needs a repair beyond the relative limit {MAX_RELATIVE_CHOLESKY_REPAIR:g} "
                    f"(nearest_PD used: {projected})."
                )
            with contextlib.suppress(np.linalg.LinAlgError):
                return np.linalg.cholesky(candidate), candidate
        return None, None

    failure = None
    try:
        factor, used = ladder(working, False)
    except np.linalg.LinAlgError as exc:
        factor, failure = None, exc
    if factor is None and nearest_pd:
        factor, used = ladder(symmetrize(nearest_PD(working)), True)
        if factor is not None and report_repair:
            warn_in_run(f"{name} required nearest_PD within the maximum relative repair.")
    if factor is None:
        raise failure or np.linalg.LinAlgError(f"{name} is not numerically positive definite after Cholesky jitter.")
    if used is working:
        return Cholesky(factor, base, 0.0, scale)
    if scale is not None:
        inverse = 1.0 / scale
        used = symmetrize((inverse[:, None] * used) * inverse[None, :])
    return Cholesky(factor, used, _relative_change(base, used), scale)


def require_psd(matrix, *, name: str = "matrix", equilibrate: bool = False) -> None:
    """Raise ``ValueError`` unless the scaled matrix has ``lambda_min >= -max(1e-12, 100 n eps)``."""
    working = np.asarray(matrix, dtype=float)
    if equilibrate:
        working = symmetrize(equilibrated(working)[1])
    largest = float(np.max(np.abs(working)))
    if largest == 0.0:
        return
    tolerance = max(1e-12, 100.0 * working.shape[0] * float(np.finfo(float).eps))
    scaled = working / largest
    with contextlib.suppress(np.linalg.LinAlgError):
        np.linalg.cholesky(scaled + tolerance * np.eye(scaled.shape[0]))
        return
    try:
        min_eig = float(np.linalg.eigvalsh(scaled)[0])
    except np.linalg.LinAlgError:
        raise ValueError(f"{name} positive-semidefinite validation did not converge.") from None
    if min_eig < -tolerance:
        raise ValueError(
            f"{name} must be positive semidefinite; scaled lambda_min={min_eig:.6e}, tolerance={tolerance:.6e}."
        )
