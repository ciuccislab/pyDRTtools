#!/usr/bin/env python3
"""Golden-output harness for every bundled EIS dataset.

Usage::

    python scripts/golden.py --update            # record tests/golden/ (3 repeats)
    python scripts/golden.py --check             # recompute once and compare
    python scripts/golden.py --check --dataset LIB --group bht   # restrict
    python scripts/golden.py --update --dataset LIB --case "simple|api|re-im|"   # only these cases
    python scripts/golden.py --check --strict           # recorded classes in any environment
    python scripts/golden.py --check --cross-machine    # the other-environment rules here too

Each dataset gets ``tests/golden/<name>.npz`` (arrays) and ``<name>.json``
(case options, scalars, tolerance class, and for every array its key in the
npz file). An array equal to an earlier one of the dataset, such as the shared
tau grid, is stored once.
Datasets whose file bytes equal an earlier dataset are computed once and
listed as aliases in ``index.json``.

Every (dataset, group) task runs in its own fresh worker process, with all
BLAS/OpenMP pools pinned to one thread. Groups: ``simple`` (ridge runs through
``api.run_simple``), ``bayesian``, ``bht``, ``peak``.

Tolerance classes
-----------------
exact
    ``|a - b| <= atol + rtol * |b|`` elementwise, ``rtol = 1e-9`` and
    ``atol = 1e-12 * max|b|`` (max over the reference array). Strings,
    booleans, integers and error types must be equal.
loose
    The same rule with ``rtol = 1e-5`` and ``atol = 1e-8 * max|b|``.
statistical
    Monte Carlo estimates (Bayesian band quantiles, posterior mean, R-hat,
    ESS): ``|a - b| <= max(3 * mcse, 0.05 * |b|)`` elementwise -- within three
    Monte Carlo standard errors or 5 % relative, whichever is looser -- plus
    the exact-class ``atol`` floor so numerically-zero tails compare equal.
    ``mcse`` is the reference run's quantile-edge standard error for the band
    edges; for the mean it is ``(upper - lower) / (2 z) / sqrt(ESS)`` with
    ``z`` the normal quantile of the credible level and ``ESS`` the minimum
    bulk ESS. R-hat and ESS use the 5 % rule alone.
unstable
    Only the field set, numeric shapes, non-finite patterns and non-float values
    (flags, method names, error types) are compared. Used for cases that are
    not reproducible run to run on this machine (see below).
info
    Recorded, never compared (runtimes).

Why some cases are not exact
----------------------------
Seeds are fixed everywhere, but some results are still not bit-reproducible
between processes: a BLAS library such as Apple Accelerate can return
last-bit-different results for identical input, depending on where the
arrays sit in memory. Intel MKL does so too unless its conditional numerical
reproducibility is on; this script sets ``MKL_CBWR=AUTO`` (unless it is set)
before NumPy loads MKL, as pyDRTtools does when it is imported first.
Well-conditioned results absorb this;
flat or multimodal objectives (L-curve and re-im lambda searches, HMC
trajectories) amplify it. ``--update`` therefore
computes every task ``--repeats`` times (varying case order between repeats)
and gives each case the tightest class that all repeats satisfy with a 10x
safety margin (``statistical`` cases need a 2x margin); otherwise the case
becomes ``unstable``. Families that drift too rarely for three repeats to
catch reliably start from a fixed minimum class (``CLASS_FLOORS``): L-curve
and re-im lambda searches (``loose``; about 1e-7 relative drift). BHT
hyperparameter fits are deterministic, so their cases are classified like any
other.
``--check`` never reclassifies.

Other machines
--------------
The classes are fitted to repeat runs in the recording environment, which
a full ``--update`` writes to ``index.json`` as ``recorded_on``: the
platform with its version, the CPU, Python, NumPy with its BLAS, and SciPy
(:func:`machine`). With another BLAS, libm or CPU the same code differs from
the goldens far beyond those classes wherever a search or a sampler
amplifies roundoff: two Apple Silicon Macs with different NumPy and macOS
versions differ by 3e-6 in a searched lambda. ``--check`` therefore has two
modes and prints which one it uses and, in another environment, which parts
of ``recorded_on`` differ (an upgrade of NumPy alone is another environment):

recording-machine mode (``recorded_on`` equals this environment, or ``--strict``)
    The recorded classes, as above.
cross-machine mode (any other environment, or ``--cross-machine``)
    1. Every case: the rule of class ``unstable`` (field set, numeric shapes,
       non-finite patterns, equal non-float values).
    2. ``simple`` cases with ``cv_type="custom"``: every float within the
       roundoff budget ``10 * n * eps * kappa * S`` derived below, and within
       ``1e-8`` of the largest magnitude of its golden field
       (``CROSS_MACHINE_RTOL``), whichever is smaller: the budget is a worst
       case in ``kappa`` and reaches percents of a field where ``kappa`` is
       1e10, three orders or more above the differences seen between
       machines. A case that exceeds the tolerance is a mismatch; it is
       never widened to fit one.
    3. ``simple`` cases whose lambda a score selected here (GCV, mGCV, rGCV,
       LC, re-im or kf, without the lower-end fallback) and whose recorded
       class is ``exact`` or ``loose``: the golden lambda must be a minimum
       of that score in this environment too. With ``S`` the score computed
       here, ``|S(golden lambda) - S(lambda selected here)|`` is at most
       ``1e-6 |S(lambda selected here)|`` (``CROSS_MACHINE_SCORE_RTOL``; for
       LC, whose score is a curvature that can be near zero, ``1e-6 max(1,
       |S|)``). Two environments minimize one function: its values agree to
       about 1e-8 (singular vectors of the stacked system, exact nonnegative
       solves), and near a minimum the score does not see the last digits
       of lambda, so the lambdas may differ while the scores may not. A
       scorer that changed, or a search that missed its minimum, fails.
    4. Regardless of platform, time grids are positive and strictly increasing,
       BHT scales are positive, BHT scores are in [0, 1] and the lower credible
       limit never exceeds the upper one. These checks do not compare magnitudes.
    5. All other floats (the value of a searched lambda and what follows
       from it, lambdas of the lower-end fallback and of blocked-kf-1se, BHT
       fits, peak fits, sampled bands) are not gated. The check prints their
       largest absolute and relative difference per group and quantity.

A restricted ``--update`` (``--dataset``, ``--group``, ``--case``) keeps
``recorded_on`` and is therefore refused in any other environment: goldens
recorded in two environments satisfy the recorded classes in neither.

Budget of rule 2. With lambda fixed the result is one constrained linear
solve: ``ridge_nnls`` finds the active set of the nonnegative least-squares
problem on ``[B; sqrt(lambda) L]`` (``L'L = M``) and solves its free
coordinates ``F`` by Householder QR, with ``B`` and ``b`` the ``m`` active
rows of ``[A_re; A_im]`` and of the data. That solution exactly solves the
normal equations ``(D H D)_FF y_F = -(D c)_F`` perturbed by relative
amounts of about ``n * eps`` with ``n = m + N``, as forming them from dot
products of ``m`` terms would perturb them, with ``H = 2 (B'B + lambda M)``,
``c = -2 B'b``, ``D = diag(d)``, ``d = 1 / sqrt(row max |H|)`` and ``x = D y``
(a common scale of ``y`` cancels below). The perturbation bound
of a linear system then gives ``|dy|_2 <= kappa * n * eps * (|y|_2 + |b|_2 /
|B D|_2)`` with ``kappa = cond_2(D H D)``: the condition number of a principal
submatrix of a symmetric positive definite matrix is at most that of the
matrix, so the bound holds for every ``F``, and the second term is the
perturbation of ``D c`` (it uses ``|D H D|_2 >= 2 |B D|_2**2``). An output
``v = T x = (T D) y`` moves by ``|dv_i| <= |row i of T D|_2 * |dy|_2``, so its
element ``i`` has the scale ``S_i = |row i of T D|_2 * (|x / d|_2 + |b|_2 /
|B D|_2)``, where ``T`` is a unit row for ``R`` and ``L``, the basis
evaluation matrix for ``gamma`` and ``A_re``, ``A_im`` for the fits. The
factor 10 covers the constants left out, the roundoff of ``T x`` and the
last-bit differences of libm in ``A``, ``M`` and ``T``. ``kappa`` is computed
in the worker at check time and is not stored. The other floats of such a
case do not come from the solve: ``lambda_value`` is the input (``n = 1``,
``kappa = 1``, ``S = |lambda|``), and ``tau`` is ``10**e`` with ``e`` from
four rounded operations (``log10``, the half-decade shift, the ``linspace``
point, the power), so ``n = 4``, ``kappa = max(1, |ln tau_i|)`` (the
condition of ``10**e`` in ``e``) and ``S = |tau_i|``.
"""

from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"
# Intel MKL repeats its last bits from process to process only in a reproducibility mode, read when NumPy loads it.
os.environ.setdefault("MKL_CBWR", "AUTO")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
# Verify this tree, never an installed copy; spawned workers inherit sys.path.
sys.path.insert(0, str(ROOT))

TOLERANCES = {"exact": (1e-9, 1e-12), "loose": (1e-5, 1e-8)}  # (rtol, atol factor of max|ref|)
STAT_RTOL = 0.05
STAT_NSE = 3.0
CLASSIFY_MARGIN = {"exact": 10.0, "loose": 10.0, "statistical": 2.0, "unstable": 1.0}
# (case-id prefix, minimum class); the first match wins.
CLASS_FLOORS = (("simple|api|re-im|", "loose"), ("simple|api|LC|", "loose"))

COMBINED, RE, IM = "Combined Re-Im Data", "Re Data", "Im Data"
CV_TYPES = (
    "custom",
    "GCV",
    "mGCV",
    "rGCV",
    "LC",
    "re-im",
    "kf",
    "blocked-kf-1se",
)
RBF_TYPES = ("Gaussian", "C2 Matern", "Inverse Quadratic", "PWL")
GROUPS = ("simple", "bayesian", "bht", "peak")

EPS = float(np.finfo(float).eps)
CROSS_MACHINE_RULE = "fields, shapes, non-floats"
BUDGET_RULE = "roundoff budget"
SELECTION_RULE = "selection optimality"
# Selectors that minimize a score, and how far the score of the golden lambda may lie from the minimum found here.
SCORE_SELECTORS = ("GCV", "mGCV", "rGCV", "LC", "re-im", "kf")
CROSS_MACHINE_SCORE_RTOL = 1e-6
# Cap of the fixed-lambda tolerance on another machine, relative to the largest magnitude of the golden field.
# The roundoff budget is a worst case in the condition number: on the bundled example (kappa = 1.3e10) it allows
# 5 % of R and up to 39 % of the gamma peak, while the Mac goldens and a Windows machine with MKL differ by at
# most 3.7e-12 of the largest gamma there (8e-12 over three datasets). The cap is three orders above that.
CROSS_MACHINE_RTOL = 1e-8

SEED = 20240601
BAYES_SMALL = {"NMC_sample": 300, "burn_in": 100, "seed": SEED}
BAYES_DEFAULT = {"seed": SEED}
BAYES_DEFAULT_DATASETS = ("example__1ZARC",)


def dataset_paths():
    """Return (name, path) for every bundled EIS spectrum."""
    data, measured = ROOT / "tutorial" / "data", ROOT / "tutorial" / "data" / "measured"
    named = [("example", ROOT / "pyDRTtools" / "example_data" / "1ZARC.csv")]
    named += [("tutorial", p) for p in sorted(data.rglob("*.csv")) if measured not in p.parents]
    named += [("eisdata", p) for p in sorted(measured.glob("*.txt")) + sorted(measured.glob("*.csv"))]
    return [(f"{prefix}__{p.stem}", p) for prefix, p in named]


def unique_datasets():
    seen, unique, aliases = {}, [], {}
    for name, path in dataset_paths():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            aliases[name] = seen[digest]
        else:
            seen[digest] = name
            unique.append((name, path))
    return unique, aliases


def simple_cases():
    """Representative subset: every lambda selector, data choice and derivative order, and four bases."""
    cases = [("api", cv, "Gaussian", "1st order", COMBINED) for cv in CV_TYPES]
    for cv in ("custom", "GCV"):
        cases.append(("api", cv, "Gaussian", "2nd order", COMBINED))
        cases += [("api", cv, "Gaussian", "1st order", data_used) for data_used in (RE, IM)]
    for rbf in RBF_TYPES[1:]:
        cases += [("api", "custom", rbf, "1st order", COMBINED), ("api", "GCV", rbf, "2nd order", COMBINED)]
    return cases


def machine():
    """Return the string that identifies a recording environment in ``index.json``.

    It names what decides the last bits of a result: the platform with its version (the system BLAS and libm),
    the CPU (BLAS libraries choose their kernels by it), Python, NumPy with its BLAS, and SciPy.
    """
    if sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
    elif sys.platform.startswith("linux"):
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        cpu = next((line.split(":", 1)[1] for line in lines if line.startswith("model name")), "")
    else:
        cpu = platform.processor()
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    return (
        f"{platform.platform()}, {cpu.strip() or platform.machine()}, Python {platform.python_version()}, "
        f"NumPy {np.__version__} ({blas['name']} {blas['version']}), SciPy {scipy.__version__}"
    ).replace(" unknown)", ")")


FINGERPRINT = re.compile(
    r"(?P<platform>.*?), (?P<CPU>.*), Python (?P<Python>\S+), NumPy (?P<NumPy>.*), SciPy (?P<SciPy>\S+)"
)


def fingerprint_differences(recorded, here):
    """Return ``(part, recorded, here)`` for every part of two :func:`machine` strings that differs."""
    a, b = FINGERPRINT.fullmatch(recorded or ""), FINGERPRINT.fullmatch(here)
    if a is None or b is None:
        return [] if recorded == here else [("environment", recorded, here)]
    return [(part, a[part], b[part]) for part in FINGERPRINT.groupindex if a[part] != b[part]]


def n_peaks_for(name):
    return 1 if "1ZARC" in name else 2


# --------------------------------------------------------------------------- compute


def _record(case_class="exact", **values):
    return {"class": case_class, "values": values}


def _custom_budget(r):
    """Return ``(budget of every value, kappa)`` for a fixed-lambda SimpleResult (docstring, "Other machines")."""
    from pyDRTtools import rbf_kernels
    from pyDRTtools.linalg_utils import equilibrated, symmetrize

    data_used = r.options.data_used
    A = {COMBINED: (r.A_re, r.A_im), RE: (r.A_re,), IM: (r.A_im,)}[data_used]
    b = {COMBINED: (r.b_re, r.b_im), RE: (r.b_re,), IM: (r.b_im,)}[data_used]
    B, b = np.vstack(A), np.concatenate(b)
    m, N = B.shape
    d, H_eq = equilibrated(symmetrize(2 * (B.T @ B + r.lambda_value * r.M)))
    kappa = float(np.linalg.cond(H_eq))
    # The series terms lead x: (L, R), or the one that the active data determine.
    series = {2: ("L", "R"), 1: ("L" if data_used == IM else "R",), 0: ()}[r.N_RL]
    x = np.concatenate([[{"L": r.inductance, "R": r.resistance}[key] for key in series], r.x])
    unit = 10 * (m + N) * EPS * kappa * (np.linalg.norm(x / d) + np.linalg.norm(b) / np.linalg.norm(B * d, 2))
    basis = np.zeros((np.size(r.gamma), N))
    basis[:, r.N_RL :] = rbf_kernels.x_to_gamma(np.eye(N - r.N_RL), r.out_tau, r.tau, r.epsilon, r.options.rbf_type)[1]
    tau = np.asarray(r.out_tau, float)
    budget = {
        "lambda_value": 10 * EPS * abs(float(r.lambda_value)),
        "tau": 10 * 4 * EPS * np.maximum(1.0, np.abs(np.log(tau))) * np.abs(tau),
        "gamma": unit * np.linalg.norm(basis * d, axis=1),
        "z_real_fit": unit * np.linalg.norm(r.A_re * d, axis=1),
        "z_imag_fit": unit * np.linalg.norm(r.A_im * d, axis=1),
        # A series term that the model does not have is a literal zero; one the fitted part does not determine is NaN.
        "L": 0.0,
        "R": 0.0,
    }
    budget.update({key: float(unit * d[i]) for i, key in enumerate(series)})
    return budget, kappa


def _selection_excess(data, r, golden_lambda):
    """Return ``(S(golden lambda) - S(lambda of r)) / scale`` for the score ``S`` that selected the lambda of ``r``.

    ``scale`` is ``|S(lambda of r)|``, and at least 1 for LC (docstring, "Other machines", rule 3).
    """
    from pyDRTtools import lambda_selection, ridge_core

    options = r.options
    prepared = ridge_core.prepare_ridge_system(data, options)
    scorer = lambda_selection.scorer_for(prepared, data.freq, options)
    score = getattr(scorer, lambda_selection._SCORES[options.cv_type])
    here, golden = (float(score(np.log(value))) for value in (r.lambda_value, golden_lambda))
    return (golden - here) / max(abs(here), 1.0 if options.cv_type == "LC" else 0.0)


def _simple_case(data, cv, rbf, der, data_used, budgets=False, golden_lambda=None):
    from pyDRTtools import api

    kwargs = dict(rbf_type=rbf, der_used=der, data_used=data_used, cv_type=cv)
    if cv == "custom":  # the other selectors ignore reg_param, and the API rejects it with them
        kwargs["reg_param"] = 1e-3
    r = api.run_simple(data, **kwargs)
    record = _record(
        lambda_value=float(r.lambda_value),
        gamma=np.asarray(r.gamma),
        tau=np.asarray(r.out_tau),
        R=float(r.resistance),
        L=float(r.inductance),
        z_real_fit=np.asarray(r.z_real_fit),
        z_imag_fit=np.asarray(r.z_imag_fit),
    )
    if budgets and cv == "custom":
        record["budget"], record["kappa"] = _custom_budget(r)
    if golden_lambda is not None and cv in SCORE_SELECTORS and r.lambda_selection.effective_method == cv:
        record["selection_excess"] = _selection_excess(data, r, golden_lambda)
    return record


def _bayesian_case(data, options):
    """Return the exact, statistical and info records of one seeded Bayesian run."""
    from scipy.stats import norm

    from pyDRTtools import api

    start = time.perf_counter()
    r = api.run_bayesian(data, **options)
    runtime = time.perf_counter() - start
    d = r.diagnostics
    lower, upper = np.asarray(r.lower_bound), np.asarray(r.upper_bound)
    z = float(norm.ppf(0.5 + options.get("credible_level", 0.99) / 2))
    mean_se = (upper - lower) / (2 * z) / np.sqrt(max(float(d["ess_bulk_min"]), 1.0))
    exact = _record(
        gamma_map=np.asarray(r.simple.gamma),
        tau=np.asarray(r.out_tau),
        lambda_sampling=float(r.simple.lambda_value),
        sampler_mode=str(d["sampler"]),
        draw_count=int(d["draws_per_chain"]) * int(d["n_chains"]),
        chain_count=int(d["n_chains"]),
    )
    stat = _record(
        "statistical",
        lower_bound=lower,
        upper_bound=upper,
        mean=np.asarray(r.mean),
        rhat_max=float(d["rhat_max"]),
        bulk_ess_min=float(d["ess_bulk_min"]),
        tail_ess_min=float(d["ess_tail_min"]),
    )
    stat["mcse"] = {
        "lower_bound": np.asarray(d["lower_bound_mcse"], float),
        "upper_bound": np.asarray(d["upper_bound_mcse"], float),
        "mean": mean_se,
    }
    return {"exact": exact, "statistical": stat, "info": _record("info", runtime_s=runtime)}


def _bht_case(data):
    from pyDRTtools import api

    res = api.run_bht_consistency(data)
    values = {"success": res.status == "ok"}
    for key, value in dict(res.scores).items():
        values[f"score_{key}"] = np.asarray(value, float)
    if res.status == "ok":
        values["theta_real"] = np.asarray(res.theta_re, float)
        values["theta_imag"] = np.asarray(res.theta_im, float)
    return _record(**values)


def _peak_case(data, n_peaks, method):
    from pyDRTtools import api

    p = api.run_peak_analysis(data, N_peaks=n_peaks, peak_method=method, rng=np.random.default_rng(0))
    return _record(
        peak_count=int(p.options.N_peaks),
        centers_tau=np.exp(np.asarray(p.component_centers_log_tau, float)),
        heights=np.asarray(p.component_amplitudes, float),
        widths_log_tau=np.asarray(p.component_widths_log_tau, float),
        gamma_fit_tot=np.asarray(p.gamma_fit_tot, float),
    )


def _golden_lambda(stored, cid):
    """The stored lambda of a case that the recording environment reproduces (class exact or loose), else ``None``."""
    case = stored.get(cid)
    if case is None or case["class"] not in ("exact", "loose"):
        return None
    value = case["values"].get("lambda_value")
    return value if isinstance(value, float) and np.isfinite(value) and value > 0.0 else None


def _group_cases(name, group, budgets=False, stored=None):
    """Return ``[(case_id, options, thunk)]`` for one dataset group.

    ``budgets`` adds the cross-machine budgets, and ``stored``, the goldens of the dataset, the score of each
    golden lambda (rules 2 and 3 of "Other machines").
    """
    if group == "simple":
        cases = []
        for k, cv, rbf, der, du in simple_cases():
            cid = f"simple|{k}|{cv}|{rbf}|{der}|{du}"
            options = dict(path=k, cv_type=cv, rbf_type=rbf, der_used=der, data_used=du)
            arguments = dict(budgets=budgets, golden_lambda=_golden_lambda(stored or {}, cid))
            cases.append((cid, options, lambda data, a=(cv, rbf, der, du), kw=arguments: _simple_case(data, *a, **kw)))
        return cases
    if group == "bayesian":
        runs_ = [("bayesian|small", BAYES_SMALL)]
        if name in BAYES_DEFAULT_DATASETS:
            runs_.append(("bayesian|default", BAYES_DEFAULT))
        return [(cid, dict(o), lambda data, o=o: _bayesian_case(data, o)) for cid, o in runs_]
    if group == "bht":
        return [("bht", {}, _bht_case)]
    n_peaks = n_peaks_for(name)
    return [
        (f"peak|{m}|N{n_peaks}", dict(peak_method=m, N_peaks=n_peaks), lambda data, m=m: _peak_case(data, n_peaks, m))
        for m in ("separate", "combine")
    ]


def _require_source_tree():
    import pyDRTtools

    imported = Path(pyDRTtools.__file__).resolve().parent
    if imported != ROOT / "pyDRTtools":
        raise RuntimeError(f"golden.py imported {imported}, not {ROOT / 'pyDRTtools'}")


def compute_task(name, path, group, repeat=0, golden_dir=None):
    """Compute one dataset group; ``repeat`` rotates the case order to vary process state.

    ``golden_dir`` is the folder of the goldens for a cross-machine check, which adds to each case what its
    rules need, and ``None`` otherwise.
    """
    warnings.simplefilter("ignore")
    _require_source_tree()
    from pyDRTtools import api

    data = api.load_eis_file(path)
    stored = {}
    if golden_dir is not None and (Path(golden_dir) / f"{name}.json").exists():
        stored = load(name, Path(golden_dir))
    specs = _group_cases(name, group, golden_dir is not None, stored)
    shift = (repeat * len(specs)) // 3
    order = specs[shift:] + specs[:shift]
    if repeat % 2:
        order.reverse()
    cases = {}
    for cid, options, thunk in order:
        try:
            out = thunk(data)
        except Exception as exc:  # recorded so a changed failure mode is caught
            out = _record(error=type(exc).__name__)
        parts = {"": out} if "class" in out else {f"|{k}": v for k, v in out.items()}
        for suffix, rec in parts.items():
            rec["options"] = options
            cases[cid + suffix] = rec
    return {cid: cases[cid] for cid in sorted(cases)}


def _worker(task):
    name, path, group, repeat, golden_dir = task
    start = time.perf_counter()
    try:
        return task, compute_task(name, path, group, repeat, golden_dir), time.perf_counter() - start, None
    except Exception:
        return task, None, time.perf_counter() - start, traceback.format_exc()


def run_tasks(tasks, jobs):
    """Run every task in a fresh process; return ``{(name, group, repeat): cases}`` and errors."""
    results, errors, timings = {}, [], {}
    # The measured LIB/fuel-cell spectra and Bayesian groups are slowest; start them first.
    tasks = sorted(tasks, key=lambda t: (t[2] != "bayesian", not t[0].startswith("eisdata")))
    with ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=1) as pool:
        for (name, _path, group, repeat, _golden_dir), cases, seconds, error in pool.map(_worker, tasks):
            timings[name] = timings.get(name, 0.0) + seconds
            if error is not None:
                errors.append(f"{name}/{group}: crashed\n{error}")
            else:
                results[(name, group, repeat)] = cases
    return results, errors, timings


# --------------------------------------------------------------------------- comparison


def _nonfinite_differs(actual, ref):
    """Why the NaN or infinity entries of two arrays of one shape differ, or ``""``: those must match exactly."""
    if not np.array_equal(np.isnan(actual), np.isnan(ref)):
        return "NaN pattern differs"
    if not (
        np.array_equal(np.isposinf(actual), np.isposinf(ref)) and np.array_equal(np.isneginf(actual), np.isneginf(ref))
    ):
        return "infinity pattern differs"
    return ""


def _close(actual, ref, rtol, atol_factor):
    actual, ref = np.asarray(actual, float), np.asarray(ref, float)
    if actual.shape != ref.shape:
        return False, f"shape {actual.shape} != {ref.shape}"
    if ref.size == 0:
        return True, ""
    if why := _nonfinite_differs(actual, ref):
        return False, why
    keep = np.isfinite(ref)
    a, b = actual[keep], ref[keep]
    scale = float(np.max(np.abs(b))) if b.size else 0.0
    err = np.abs(a - b)
    tol = atol_factor * scale + rtol * np.abs(b)
    if np.all(err <= tol):
        return True, ""
    return False, f"max |diff|={float(err.max()):.3e} ({float(np.max(err / np.maximum(tol, 1e-300))):.2e}x tolerance)"


def _stat_close(actual, ref, mcse, margin=1.0):
    actual, ref = np.asarray(actual, float), np.asarray(ref, float)
    if actual.shape != ref.shape:
        return False, f"shape {actual.shape} != {ref.shape}"
    if why := _nonfinite_differs(actual, ref):
        return False, why
    keep = np.isfinite(ref)
    a, b = actual[keep], ref[keep]
    se = np.zeros_like(ref) if mcse is None else np.broadcast_to(np.asarray(mcse, float), ref.shape)
    scale = float(np.max(np.abs(b))) if b.size else 0.0
    tol = (np.maximum(STAT_NSE * se[keep], STAT_RTOL * np.abs(b)) + TOLERANCES["exact"][1] * scale) / margin
    err = np.abs(a - b)
    if np.all(err <= tol):
        return True, ""
    return False, f"max |diff|={float(err.max()):.3e} beyond 3 MCSE / 5 %"


def compare_case(cls, ref, rec, margin=1.0):
    """Return mismatch strings for one case under tolerance class ``cls``."""
    if cls == "info":
        return []
    ref_v, rec_v = ref["values"], rec["values"]
    if set(ref_v) != set(rec_v):
        return [f"fields {sorted(rec_v)} != {sorted(ref_v)}"]
    problems = []
    for key, expected in ref_v.items():
        actual = rec_v[key]
        is_array = isinstance(expected, np.ndarray)
        if cls == "unstable":
            if is_array or isinstance(expected, float):
                actual = np.asarray(actual, float)  # as _close does: None becomes NaN, a mismatch, not a crash
                if np.shape(actual) != np.shape(expected):
                    problems.append(f"{key}: shape {np.shape(actual)} != {np.shape(expected)}")
                elif not np.array_equal(np.isnan(actual), np.isnan(expected)):
                    problems.append(f"{key}: NaN pattern differs")
                elif not np.array_equal(np.isposinf(actual), np.isposinf(expected)) or not np.array_equal(
                    np.isneginf(actual), np.isneginf(expected)
                ):
                    problems.append(f"{key}: infinity pattern differs")
            elif actual != expected:
                problems.append(f"{key}: {actual!r} != {expected!r}")
            continue
        if is_array or isinstance(expected, float):
            if cls == "statistical":
                ok, why = _stat_close(actual, expected, ref.get("mcse", {}).get(key), margin)
            else:
                rtol, atol = TOLERANCES[cls]
                ok, why = _close(actual, expected, rtol / margin, atol / margin)
        else:
            ok, why = actual == expected, f"{actual!r} != {expected!r}"
        if not ok:
            problems.append(f"{key}: {why}")
    return problems


def compare_cross_machine(ref, rec):
    """Compare one case on a machine other than the recording one.

    Returns ``(problems, differences)``: ``[(rule, mismatch)]`` and, for every
    float value of the recorded shape, ``(key, max |diff|, max |diff| / max
    |ref|, largest diff / tolerance or None)``, the tolerance of a fixed-lambda
    value being its roundoff budget capped at ``CROSS_MACHINE_RTOL * max |ref|``.
    A searched lambda whose score ``rec`` carries (``selection_excess``) must be
    a minimum of that score here.
    """
    if ref["class"] == "info":
        return [], []
    problems = [(CROSS_MACHINE_RULE, p) for p in compare_case("unstable", ref, rec)]
    differences = []
    if set(ref["values"]) != set(rec["values"]):
        return problems, differences
    values = rec["values"]
    if "lower_bound" in values and "upper_bound" in values:
        lower, upper = np.asarray(values["lower_bound"]), np.asarray(values["upper_bound"])
        if lower.shape == upper.shape and np.any(lower > upper):
            problems.append((CROSS_MACHINE_RULE, "lower_bound exceeds upper_bound"))
    budget = rec.get("budget")
    for key, expected in ref["values"].items():
        if not isinstance(expected, (float, np.ndarray)):
            continue
        actual, expected = np.asarray(rec["values"][key], float), np.asarray(expected, float)
        keep = ~np.isnan(expected)
        if actual.shape != expected.shape or not np.array_equal(np.isnan(actual), ~keep) or not keep.any():
            continue
        if key == "tau" and (np.any(actual <= 0) or np.any(np.diff(actual) <= 0)):
            problems.append((CROSS_MACHINE_RULE, "tau must be positive and strictly increasing"))
        if key in ("theta_real", "theta_imag") and np.any(actual <= 0):
            problems.append((CROSS_MACHINE_RULE, f"{key} must be positive"))
        if key.startswith("score_") and np.any((actual < 0) | (actual > 1)):
            problems.append((CROSS_MACHINE_RULE, f"{key} must be in [0, 1]"))
        err = np.abs(actual[keep] - expected[keep])
        scale = float(np.max(np.abs(expected[keep])))
        relative = float(err.max()) / scale if scale > 0.0 else (0.0 if err.max() == 0.0 else float("inf"))
        ratio = None
        if budget is not None:
            allowed = np.broadcast_to(np.asarray(budget[key], float), expected.shape)[keep]
            allowed = np.minimum(allowed, CROSS_MACHINE_RTOL * scale)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = float(np.max(np.where(err > 0.0, err / allowed, 0.0)))
            if ratio > 1.0:
                problems.append(
                    (
                        BUDGET_RULE,
                        f"{key}: max |diff|={float(err.max()):.3e} ({ratio:.2e}x the tolerance "
                        f"min(10*n*eps*kappa*S, {CROSS_MACHINE_RTOL:g}*max|golden|), "
                        f"kappa={rec['kappa']:.3e}, largest tolerance {float(allowed.max()):.3e})",
                    )
                )
        differences.append((key, float(err.max()), relative, ratio))
    excess = rec.get("selection_excess")
    if excess is not None and not abs(excess) <= CROSS_MACHINE_SCORE_RTOL:
        problems.append(
            (
                SELECTION_RULE,
                f"lambda_value: the score of the golden lambda {float(ref['values']['lambda_value']):.6e} differs by "
                f"{excess:+.3e} of the score of the lambda selected here, {float(rec['values']['lambda_value']):.6e} "
                f"(tolerance {CROSS_MACHINE_SCORE_RTOL:g})",
            )
        )
    return problems, differences


def _print_cross_machine_report(report, selections):
    """Print the largest difference over tolerance of the gated cases and the table of the ungated floats."""
    if selections:
        name, cid, excess = max(selections, key=lambda row: abs(row[2]) if np.isfinite(row[2]) else np.inf)
        print(
            f"searched lambda: {len(selections)} cases, largest |score of the golden lambda - score of the lambda "
            f"selected here| / score {abs(excess):.3e} ({name} {cid})"
        )
    gated = [row for row in report if row[5] is not None]
    if gated:
        print(f"cv_type='custom': {len({row[:2] for row in gated})} cases, largest difference / tolerance")
    # tau and lambda_value do not come from the solve, so kappa says nothing about them.
    for title, rows in (
        ("solve", [row for row in gated if row[2] not in ("tau", "lambda_value")]),
        ("grid ", [row for row in gated if row[2] in ("tau", "lambda_value")]),
    ):
        if rows:
            name, cid, key, _err, _relative, ratio, kappa = max(rows, key=lambda row: row[5])
            detail = f"{key}, kappa={kappa:.3e}" if title == "solve" else key
            print(f"{title} {ratio:.3e} ({detail}, {name} {cid})")
    free = {}
    for row in report:
        if row[5] is None:
            free.setdefault((row[1].split("|")[0], row[2]), []).append(row)
    if free:
        print("information, not gated: largest |difference| and largest |difference| / max |golden| of one value")
    for (group, key), rows in sorted(free.items()):
        by_abs, by_rel = max(rows, key=lambda row: row[3]), max(rows, key=lambda row: row[4])
        print(
            f"{group:9s}{key:17s} n={len(rows):<4d} abs {by_abs[3]:.3e} ({by_abs[0]} {by_abs[1]}) "
            f"rel {by_rel[4]:.3e} ({by_rel[0]} {by_rel[1]})"
        )


def classify(cid, base, reference, repeats):
    """Tightest class at or above the family floor that every repeat satisfies (``info`` if none)."""
    if base == "info":
        return "info"
    candidates = ["statistical", "unstable"] if base == "statistical" else ["exact", "loose", "unstable"]
    floor = next((cls for prefix, cls in CLASS_FLOORS if cid.startswith(prefix)), candidates[0])
    for cls in candidates[candidates.index(floor) :]:
        if all(not compare_case(cls, reference, rec, CLASSIFY_MARGIN[cls]) for rec in repeats):
            return cls
    return "info"


# --------------------------------------------------------------------------- storage


def save(name, cases, directory=None):
    """Write the goldens of one dataset; an array equal to an earlier one is stored once and named by its key."""
    directory = GOLDEN if directory is None else directory
    arrays, keys, meta = {}, {}, {}

    def store(key, value):
        digest = (value.dtype.str, value.shape, hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest())
        if digest not in keys:
            keys[digest], arrays[key] = key, value
        return keys[digest]

    for cid, rec in cases.items():
        entry = {"class": rec["class"], "options": rec.get("options", {}), "scalars": {}, "arrays": {}}
        for key, value in rec["values"].items():
            if isinstance(value, np.ndarray):
                entry["arrays"][key] = store(f"{cid}::{key}", value)
            else:
                entry["scalars"][key] = value
        if rec.get("mcse"):
            entry["mcse"] = {
                key: store(f"{cid}::mcse::{key}", np.asarray(value, float)) for key, value in rec["mcse"].items()
            }
        meta[cid] = entry
    np.savez_compressed(directory / f"{name}.npz", **arrays)
    # LF on every platform, as .gitattributes asks: the goldens must not change with the recording OS.
    (directory / f"{name}.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", newline="\n")


def load(name, directory=None):
    """Read the goldens of one dataset; arrays are read-only, since cases may share one."""
    directory = GOLDEN if directory is None else directory
    meta = json.loads((directory / f"{name}.json").read_text())
    with np.load(directory / f"{name}.npz") as stored:
        arrays = {k: stored[k] for k in stored.files}
    for value in arrays.values():
        value.setflags(write=False)
    cases = {}
    for cid, entry in meta.items():
        values = dict(entry["scalars"])
        values.update({key: arrays[ref] for key, ref in entry["arrays"].items()})
        mcse = {key: arrays[ref] for key, ref in entry.get("mcse", {}).items()}
        cases[cid] = {"class": entry["class"], "options": entry["options"], "values": values, "mcse": mcse}
    return cases


# --------------------------------------------------------------------------- main


def main(argv=None) -> int:
    global GOLDEN
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--update", action="store_true", help="recompute and overwrite tests/golden/")
    mode.add_argument("--check", action="store_true", help="recompute and compare against tests/golden/")
    parser.add_argument("--dataset", action="append", default=[], help="only datasets whose name contains this")
    parser.add_argument("--group", action="append", choices=GROUPS, default=[], help="only these groups")
    parser.add_argument("--case", action="append", default=[], help="--update only the cases whose id starts with this")
    parser.add_argument("--repeats", type=int, default=3, help="--update repeats used to classify cases")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--golden-dir", type=Path, default=GOLDEN, help="directory of the goldens")
    rules = parser.add_mutually_exclusive_group()
    rules.add_argument("--strict", action="store_true", help="--check with the recorded classes in any environment")
    rules.add_argument("--cross-machine", action="store_true", help="--check with the other-environment rules here too")
    args = parser.parse_args(argv)
    if args.case and not args.update:
        parser.error("--case needs --update")
    _require_source_tree()
    GOLDEN = args.golden_dir.resolve()

    unique, aliases = unique_datasets()
    if args.dataset:
        unique = [(n, p) for n, p in unique if any(s in n for s in args.dataset)]
    groups = args.group or [
        g for g in GROUPS if not args.case or any(g.startswith(c) or c.startswith(g + "|") for c in args.case)
    ]
    repeats = max(1, args.repeats) if args.update else 1
    GOLDEN.mkdir(parents=True, exist_ok=True)

    cross_machine = False
    index_path = GOLDEN / "index.json"
    recorded_on = json.loads(index_path.read_text()).get("recorded_on") if index_path.exists() else None
    full_update = args.update and not args.dataset and not args.group and not args.case
    if args.update and not full_update and recorded_on not in (None, machine()):
        parser.error(
            f"a restricted --update keeps recorded_on, and the goldens were recorded on {recorded_on}, not on "
            f"{machine()}: run it there, or re-record every case here with a plain --update"
        )
    if args.check:
        cross_machine = not args.strict and (args.cross_machine or recorded_on not in (None, machine()))
        if cross_machine:
            mode = "cross-machine mode"
            rule = (
                "fields, shapes and non-float values of every case, cv_type='custom' floats within the roundoff "
                f"budget and {CROSS_MACHINE_RTOL:g} of each field, a searched lambda within "
                f"{CROSS_MACHINE_SCORE_RTOL:g} of the score minimum found here"
            )
        else:
            mode = "strict mode" if recorded_on not in (None, machine()) else "recording-machine mode"
            rule = "the recorded tolerance classes"
        print(f"golden check: {mode} (goldens recorded on {recorded_on}, this machine is {machine()}): {rule}")
        if recorded_on not in (None, machine()):
            # A NumPy upgrade on the recording machine alone makes the check tolerant: say so.
            for part, then, now in fingerprint_differences(recorded_on, machine()):
                print(f"differs from the recording environment: {part} {then} -> {now}")
            if cross_machine:
                print("the recorded tolerance classes do not apply in this environment; --strict applies them")

    start = time.perf_counter()
    report, selections = [], []
    golden_dir = str(GOLDEN) if cross_machine else None
    tasks = [(n, p, g, r, golden_dir) for n, p in unique for g in groups for r in range(repeats)]
    results, failures, timings = run_tasks(tasks, args.jobs)
    for name, _path in unique:
        if not all((name, g, r) in results for g in groups for r in range(repeats)):
            continue
        fresh = {}
        for g in groups:
            fresh.update(results[(name, g, 0)])
        if args.update:
            stored = load(name) if (GOLDEN / f"{name}.json").exists() else {}
            if args.case:
                fresh = {cid: rec for cid, rec in fresh.items() if cid.startswith(tuple(args.case))}
            for cid, rec in fresh.items():
                group_of = cid.split("|")[0]
                rec["class"] = classify(
                    cid,
                    rec["class"],
                    rec,
                    [
                        results[(name, group_of, r)][cid]
                        for r in range(1, repeats)
                        if cid in results[(name, group_of, r)]
                    ],
                )
            # Groups not recomputed, and with --case the cases not selected, keep their stored cases.
            merged = {
                cid: rec
                for cid, rec in stored.items()
                if cid.split("|")[0] not in groups or (args.case and not cid.startswith(tuple(args.case)))
            }
            merged.update(fresh)
            save(name, dict(sorted(merged.items())))
            counts = {
                c: sum(r["class"] == c for r in fresh.values())
                for c in ("exact", "loose", "statistical", "unstable", "info")
            }
            print(f"updated {name}: {len(fresh)} cases {counts} ({timings[name]:.1f} s cpu)")
        else:
            stored = {cid: rec for cid, rec in load(name).items() if cid.split("|")[0] in groups}
            problems = []
            if set(stored) != set(fresh):
                problems.append(
                    f"{name}: case set differs: missing {sorted(set(stored) - set(fresh))}, "
                    f"extra {sorted(set(fresh) - set(stored))}"
                )
            for cid in sorted(set(stored) & set(fresh)):
                if cross_machine:
                    found, differences = compare_cross_machine(stored[cid], fresh[cid])
                    problems += [f"{name} {cid} [{broken}] {p}" for broken, p in found]
                    report += [(name, cid, *row, fresh[cid].get("kappa")) for row in differences]
                    if "selection_excess" in fresh[cid]:
                        selections.append((name, cid, fresh[cid]["selection_excess"]))
                    continue
                problems += [
                    f"{name} {cid} [{stored[cid]['class']}] {p}"
                    for p in compare_case(stored[cid]["class"], stored[cid], fresh[cid])
                ]
            failures += problems
            print(f"{'ok  ' if not problems else 'FAIL'} {name}: {len(fresh)} cases ({timings[name]:.1f} s cpu)")
    if full_update:
        index = {
            # POSIX separators, so that the index reads the same whichever OS recorded it.
            "datasets": {n: p.relative_to(ROOT).as_posix() for n, p in unique},
            "aliases": aliases,
            "tolerances": {
                "exact": TOLERANCES["exact"],
                "loose": TOLERANCES["loose"],
                "statistical": {"rtol": STAT_RTOL, "mcse_multiple": STAT_NSE},
            },
            "repeats": repeats,
            "recorded_on": machine(),
        }
        (GOLDEN / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True) + "\n", newline="\n")
    if cross_machine:
        _print_cross_machine_report(report, selections)
    print(
        f"golden {'update' if args.update else 'check'}: {len(unique)} datasets ({len(aliases)} aliases), "
        f"groups {','.join(groups)}, {time.perf_counter() - start:.1f} s"
    )
    if failures:
        print("\n".join(failures), file=sys.stderr)
        print(f"golden: {len(failures)} mismatch(es)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
