"""Cholesky with bounded repair, PSD checks, the joint-precision marginal and nearest_PD."""

import numpy as np
import pytest
import scipy.linalg
import threadpoolctl
from conftest import assert_roundoff_equal

from pyDRTtools import linalg_utils


def _spd(n, seed=0, spread=0.0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    scale = 10.0 ** rng.uniform(-spread, spread, n)
    return scale[:, None] * (A @ A.T + n * np.eye(n)) * scale[None, :]


@pytest.mark.parametrize(
    "matrix, equilibrate",
    [
        (_spd(6), False),
        (1e8 * np.diag([1.0, -1e-14]), False),  # roundoff-level negative eigenvalue after scaling
        (np.array([[1.0, 1.0], [1.0, 1.0]]), False),  # singular PSD
        (np.zeros((3, 3)), True),
        (_spd(5, seed=3, spread=9.0), True),
    ],
)
def test_require_psd_accepts_semidefinite_matrices(matrix, equilibrate):
    linalg_utils.require_psd(matrix, equilibrate=equilibrate)


@pytest.mark.parametrize("equilibrate", [False, True])
def test_require_psd_rejects_a_materially_indefinite_matrix(equilibrate):
    with pytest.raises(ValueError):
        linalg_utils.require_psd(np.diag([1.0, -1e-3]), equilibrate=equilibrate)


@pytest.mark.parametrize("bad", [np.ones((2, 3)), np.array([[np.nan]]), np.empty((0, 0))])
def test_symmetrize_rejects_invalid_matrices(bad):
    with pytest.raises(ValueError):
        linalg_utils.symmetrize(bad)


def test_equilibrated_cholesky_solves_badly_scaled_spd_without_repair():
    matrix = _spd(7, seed=5, spread=3.0)
    factorization = linalg_utils.cholesky(matrix, equilibrate=True)
    assert factorization.repair == 0.0
    np.testing.assert_array_equal(factorization.matrix_used, 0.5 * matrix + 0.5 * matrix.T)
    # The scale is that of the symmetrized matrix: mirror elements of _spd differ by an ulp, and a row
    # maximum on one of them moves the scale of the raw matrix by an ulp (seen with OpenBLAS on Windows).
    scale = linalg_utils.equilibrated(factorization.matrix_used)[0]
    np.testing.assert_array_equal(factorization.scale, scale)
    equilibrated = (scale[:, None] * matrix) * scale[None, :]
    assert_roundoff_equal(factorization.factor @ factorization.factor.T, equilibrated, dimension=7)
    rhs = np.arange(1.0, 8.0)
    for b in (rhs, np.column_stack([rhs, -rhs, rhs**2])):
        solution = factorization.solve(b)
        assert solution.shape == b.shape
        residual = np.linalg.norm(scale[:, None] * (matrix @ solution.reshape(7, -1) - b.reshape(7, -1)))
        assert residual < 1e-10 * np.linalg.norm(scale[:, None] * b.reshape(7, -1))
    with pytest.raises(ValueError):
        factorization.solve(np.full(7, np.nan))


@pytest.mark.parametrize("equilibrate", [False, True])
def test_cholesky_repairs_only_roundoff_level_indefiniteness(equilibrate):
    tiny_negative = np.array([[1.0, 1.0], [1.0, 1.0 - 1e-11]])
    factorization = linalg_utils.cholesky(tiny_negative, equilibrate=equilibrate)
    assert 0.0 < factorization.repair <= linalg_utils.MAX_RELATIVE_CHOLESKY_REPAIR
    assert np.all(np.diag(factorization.matrix_used) >= np.diag(tiny_negative))
    assert linalg_utils.is_PD(factorization.matrix_used)
    with pytest.raises(np.linalg.LinAlgError):
        linalg_utils.cholesky(np.diag([1.0, -1e-3]), nearest_pd=True, equilibrate=equilibrate)
    with pytest.raises(np.linalg.LinAlgError):
        linalg_utils.cholesky(np.zeros((2, 2)), equilibrate=equilibrate)


def _at_alignment(array, offset, order="F"):
    """Copy ``array`` into storage at an exact address modulo 256 bytes."""
    storage = np.empty(array.nbytes + 512, dtype=np.uint8)
    start = (-storage.ctypes.data) % 256 + offset
    result = np.ndarray(array.shape, dtype=array.dtype, buffer=storage, offset=start, order=order)
    result[...] = array
    return result


def test_vector_solve_is_bitwise_reproducible_across_workspace_alignments(monkeypatch):
    # Seeded Bayesian runs must not depend on allocator addresses.
    rng = np.random.default_rng(5)
    n = 82
    factor = np.tril(rng.standard_normal((n, n)) / n)
    factor[np.diag_indices(n)] = 1.0 + rng.uniform(size=n)
    scale = np.geomspace(0.5, 2.0, n)
    matrix = (factor @ factor.T) / scale[:, None] / scale[None, :]
    rhs = rng.standard_normal(n)
    native_dtrsv, offsets = scipy.linalg.blas.dtrsv, {"factor": 0, "rhs": 0}

    def aligned_dtrsv(a, x, **kwargs):
        kwargs["overwrite_x"] = True
        return native_dtrsv(_at_alignment(a, offsets["factor"]), _at_alignment(x, offsets["rhs"]), **kwargs)

    monkeypatch.setattr(scipy.linalg.blas, "dtrsv", aligned_dtrsv)
    solutions = []
    for factor_offset in (0, 16, 128):
        for rhs_offset in (0, 16, 64, 240):
            offsets.update(factor=factor_offset, rhs=rhs_offset)
            chol = linalg_utils.Cholesky(_at_alignment(factor, factor_offset, "C"), matrix, 0.0, scale)
            solutions.append(chol.solve(_at_alignment(rhs, rhs_offset)))
    for solution in solutions[1:]:
        np.testing.assert_array_equal(solution, solutions[0])
    np.testing.assert_allclose(matrix @ solutions[0], rhs, rtol=0.0, atol=1e-10 * np.max(np.abs(rhs)))


def test_blas_repeatability_answers_for_the_blas_of_this_process():
    repeatable, description = linalg_utils.blas_repeatability()
    assert isinstance(repeatable, bool) and isinstance(description, str) and description


@pytest.mark.parametrize("mode, repeatable, name", [(1, False, "OFF"), (2, True, "AUTO")])
def test_blas_repeatability_reads_the_conditional_reproducibility_mode_of_mkl(monkeypatch, mode, repeatable, name):
    pool = {"user_api": "blas", "internal_api": "mkl", "filepath": "mkl_rt.dll", "version": "2026.2-Product"}
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: [pool])
    monkeypatch.setattr(linalg_utils, "_mkl_cbwr_mode", lambda filepath: mode)
    found, description = linalg_utils.blas_repeatability()
    assert found is repeatable
    assert "Intel MKL" in description and f"MKL_CBWR {name}" in description


def test_blas_repeatability_counts_other_blas_and_failed_queries_as_repeatable(monkeypatch):
    pool = {"user_api": "blas", "internal_api": "openblas", "filepath": "libopenblas.dll", "version": "0.3.30"}
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: [pool])
    assert linalg_utils.blas_repeatability() == (True, "openblas 0.3.30")

    def refused(filepath):
        raise OSError("cannot load")

    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: [{**pool, "internal_api": "mkl"}])
    monkeypatch.setattr(linalg_utils, "_mkl_cbwr_mode", refused)
    assert linalg_utils.blas_repeatability()[0] is True


@pytest.mark.parametrize(
    "matrix, expected",
    [
        (np.eye(4), True),
        (np.diag([1.0, -1.0, 2.0]), False),
        (np.array([[1.0, 100.0], [0.0, 1.0]]), False),  # non-symmetric
        (np.array([[np.nan, 0.0], [0.0, 1.0]]), False),
    ],
)
def test_is_PD(matrix, expected):
    assert linalg_utils.is_PD(matrix) is expected


@pytest.mark.parametrize(
    "matrix",
    [
        _spd(6, seed=42) - 12.0 * np.eye(6),  # symmetric indefinite
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        np.array([[1.0, 100.0], [0.0, 1.0]]),
    ],
)
def test_nearest_PD_returns_a_symmetric_positive_definite_matrix(matrix):
    repaired = linalg_utils.nearest_PD(matrix)
    np.testing.assert_allclose(repaired, repaired.T)
    assert linalg_utils.is_PD(repaired)


def test_nearest_PD_keeps_a_positive_definite_matrix_and_validates_input(monkeypatch):
    A = np.diag([1.0, 2.0, 3.0]) + 0.1 * np.ones((3, 3))
    np.testing.assert_allclose(linalg_utils.nearest_PD(A), A, rtol=1e-8, atol=1e-8)
    for bad in (np.ones((2, 3)), np.array([[1.0, np.inf], [0.0, 1.0]])):
        with pytest.raises(ValueError):
            linalg_utils.nearest_PD(bad)
    monkeypatch.setattr(linalg_utils, "is_PD", lambda matrix: False)
    with pytest.raises(RuntimeError):
        linalg_utils.nearest_PD(np.eye(2), max_iter=2)
