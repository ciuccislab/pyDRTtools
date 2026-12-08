"""Bayesian Hilbert transform (BHT) run: optimizer starts, scoring and publication."""

from __future__ import annotations

import numpy as np

from . import BHT, rbf_kernels
from .linalg_utils import NUMERICAL_ERRORS
from .pretreatment import discard_high_freq_inductive
from .progress import report_progress
from .results import BHTConsistencyResult
from .run_warnings import collect_run_warnings, warn_in_run
from .spectrum import fine_tau_grid, resolve_collocation_tau

BHT_SCORE_KEYS = ("s_res_re", "s_res_im", "s_mu_re", "s_mu_im", "s_HD_re", "s_HD_im", "s_JSD_re", "s_JSD_im")
# Lower bound on the BHT noise level: relative to the RMS of the projected branch, or with the legacy prior
# to the median |Z| of the spectrum.
NOISE_FLOOR = BHT.NOISE_FLOOR


def _unavailable_scores() -> dict:
    """Return the score mapping of a failed run: NaN everywhere."""
    return {key: np.full(3, np.nan) if key.startswith("s_res") else np.nan for key in BHT_SCORE_KEYS}


def _variance(covariance):
    return np.maximum(np.diag(covariance), 0.0)


def _published_arrays(entry, tau, real, imag, options, epsilon):
    """Published BHT arrays from the two branch fits on the collocation grid ``tau``, or NaN arrays when a branch is missing."""
    rbf_type = options.rbf_type
    tau_fine = fine_tau_grid(tau, options.output_tau_density, rbf_type=rbf_type, epsilon=epsilon)
    if real is None or imag is None:
        names = (
            "z_real_fit z_imag_fit cov_Z_re cov_Z_im mu_Z_DRT_re mu_Z_DRT_im cov_Z_DRT_re cov_Z_DRT_im mu_Z_H_re "
            "mu_Z_H_im cov_Z_H_re cov_Z_H_im mu_Z_H_re_agm mu_Z_H_im_agm band_re_agm band_im_agm res_H_re res_H_im"
        ).split()
        arrays = {name: np.full(entry.freq.size, np.nan) for name in names}
        series = ("resistance", "resistance_var", "inductance", "inductance_var", "sigma_n_re", "sigma_n_im")
        arrays.update(dict.fromkeys(series, np.nan))
        arrays["theta_re"] = arrays["theta_im"] = np.full(3, np.nan)
        arrays["out_tau"] = np.array(tau_fine, dtype=float)
        for suffix in ("re", "im"):
            arrays[f"mu_gamma_{suffix}"] = np.full(tau.size + 1, np.nan)
            arrays[f"mu_gamma_fine_{suffix}"] = np.full(arrays["out_tau"].shape, np.nan)
        return arrays
    # The real branch carries R_inf and predicts the imaginary Hilbert transform; the imaginary branch the reverse.
    a = {}
    for suffix, part, fit, other, head in (
        ("re", "real", real, "im", "resistance"),
        ("im", "imag", imag, "re", "inductance"),
    ):
        a[f"z_{part}_fit"] = fit["mu_Z"]
        a[f"cov_Z_{suffix}"] = _variance(fit["Sigma_Z"])
        a[head] = fit["mu_gamma"][0]
        a[f"{head}_var"] = _variance(fit["Sigma_gamma"])[0]
        a[f"mu_Z_DRT_{suffix}"] = fit["mu_Z_DRT"]
        a[f"cov_Z_DRT_{suffix}"] = _variance(fit["Sigma_Z_DRT"])
        a[f"mu_Z_H_{other}"] = fit["mu_Z_H"]
        a[f"cov_Z_H_{other}"] = _variance(fit["Sigma_Z_H"])
        a[f"sigma_n_{suffix}"] = fit["theta"][0]
        a[f"theta_{suffix}"] = fit["theta"]
        a[f"mu_gamma_{suffix}"] = fit["mu_gamma"]
        a["out_tau"], a[f"mu_gamma_fine_{suffix}"] = rbf_kernels.x_to_gamma(
            fit["mu_gamma"][1:], tau_fine, tau, epsilon, rbf_type
        )
    a.update(BHT.hilbert_fit(entry.freq, entry.Z_exp, real, imag, options.legacy_prior))
    return a


def _matrices(entry, tau, options):
    """Branch design matrices, their Hilbert counterparts and the padded regularization matrix, keyed as on the result."""
    rbf_type = options.rbf_type
    # The kernels are assembled on unit-free frequencies and times, both scaled by the one factor f_0, the
    # geometric mean of the frequencies, so that every product f * tau of a default, extended or custom grid is kept.
    f_0 = float(np.exp(np.mean(np.log(entry.freq))))
    freq_s, tau_s = entry.freq / f_0, tau * f_0
    epsilon = rbf_kernels.compute_epsilon(tau_s, options.coeff, rbf_type, options.shape_control)
    A_H_re, A_H_im = rbf_kernels.assemble_A_re_im(freq_s, tau_s, epsilon, rbf_type)
    M_temp = rbf_kernels.assemble_regularization_M(tau_s, epsilon, rbf_type, options.der_used)
    return {
        "epsilon": epsilon,
        # Leading resistance column in A_re and inductance column in A_im. Every BHT run fits L_0, as the published
        # 2020 method does: without it, the imaginary branch fits an inductive tail with a negative DRT at short tau,
        # whose Hilbert transform shifts the predicted real part by ohms. With the flat prior L_0 is projected out, so
        # fitting it on a spectrum without inductance costs one degree of freedom and returns L_0 close to 0.
        "A_re": np.column_stack((np.ones(entry.freq.size), A_H_re)),
        "A_im": np.column_stack((2 * np.pi * entry.freq, A_H_im)),
        "A_H_re": A_H_re,
        "A_H_im": A_H_im,
        "M_temp": M_temp,
        "M": rbf_kernels.pad_regularization_M(M_temp, 1),
    }


def _fit_branches(entry, m, options, progress_callback):
    """Fit both branches; return the fits, the errors and the message."""
    if options.legacy_prior:
        floors = {"noise_floor": NOISE_FLOOR * float(np.median(np.abs(entry.Z_exp)))}
    else:
        floors = {"relative_noise_floor": NOISE_FLOOR}
    nuisance = {"A_re": m["A_re"][:, :1], "A_im": m["A_im"][:, :1]}

    def fit(Z, A, A_DRT, A_H, branch):
        return BHT.HT_single_est(
            Z,
            nuisance[A],
            m[A_DRT],
            m[A_H],
            m["M_temp"],
            progress_callback,
            {"branch": branch},
            legacy_prior=options.legacy_prior,
            **floors,
        )

    branch = "real"
    try:
        real = fit(entry.Z_exp.real, "A_re", "A_H_re", "A_H_im", branch)
        branch = "imaginary"
        imag = fit(entry.Z_exp.imag, "A_im", "A_H_im", "A_H_re", branch)
    except NUMERICAL_ERRORS as exc:
        error = f"{branch}: {type(exc).__name__}: {exc}"
        message = f"BHT HT estimation failed; {error}"
        warn_in_run(message)
        return None, None, [error], message
    return real, imag, [], ""


def _score(entry, real, imag, options, progress_callback):
    """BHT scores of the two branch fits."""
    report_progress(progress_callback, "bht_scoring_start", "Computing BHT scores.")
    scores = BHT.EIS_score(entry.freq, entry.Z_exp, real, imag, options.legacy_prior)
    with_signal = BHT.shape_signal_parts(entry.Z_exp, real, imag)
    if missing := [name for part, name in (("re", "real"), ("im", "imaginary")) if part not in with_signal]:
        warn_in_run(
            f"The {' and the '.join(missing)} part{'s' if len(missing) > 1 else ''} of the spectrum carr"
            f"{'y' if len(missing) > 1 else 'ies'} no relaxation signal (the DRT and Hilbert-transform means are below "
            f"{BHT.NO_SIGNAL_RTOL:g} of |Z|): s_mu, s_HD and s_JSD of that part are unavailable (NaN). "
            "Its residual scores are kept."
        )
    report_progress(progress_callback, "bht_scoring_complete", "BHT scores computed.")
    return scores


def execute_bht_run(entry, options, progress_callback=None):
    """Fit both BHT branches and score them; ``entry`` is read, never modified.

    Parameters
    ----------
    entry : EIS_object
        Validated spectrum.
    options : BHTOptions
        Validated options.
    progress_callback : callable, optional
        Progress hook; returning ``False`` cancels the run.

    Returns
    -------
    BHTConsistencyResult
        Optimizer failures give ``status="failed"`` with NaN scores and a
        ``RuntimeWarning`` rather than an error.
    """
    report_progress(progress_callback, "bht_start", "Starting BHT / KK consistency run.")
    measured = entry.freq.size
    if options.induct_used == 2:
        entry = discard_high_freq_inductive(entry)
    discarded = measured - entry.freq.size
    tau = resolve_collocation_tau(entry, options)
    m = _matrices(entry, tau, options)
    scores = _unavailable_scores()
    # The run's own warnings, such as a repaired posterior precision of a fit, stay with the result.
    with collect_run_warnings() as run_warnings:
        real, imag, errors, message = _fit_branches(entry, m, options, progress_callback)
        if imag is not None:
            scores = _score(entry, real, imag, options, progress_callback)

    result = BHTConsistencyResult(
        status="failed" if imag is None else "ok",
        message=message,
        options=options,
        frequency=entry.freq,
        tau=tau,
        errors=tuple(errors),
        scores=scores,
        optimizer_diagnostics={
            "discarded_inductive_points": discarded,
            "real": None if real is None else real["optimizer_diagnostics"],
            "imag": None if imag is None else imag["optimizer_diagnostics"],
        },
        b_re=entry.Z_exp.real,
        b_im=entry.Z_exp.imag,
        warnings=tuple(run_warnings),
        **m,
        **_published_arrays(entry, tau, real, imag, options, m["epsilon"]),
    )
    report_progress(progress_callback, "bht_complete", message or "BHT / KK consistency computation complete.")
    return result
