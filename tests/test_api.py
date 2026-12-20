"""The public API, the options and the results."""

import ast
import copy
import dataclasses
import json
import pickle
import threading
import warnings
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
from conftest import FEW_DRAWS, ROOT, brent_resolution, expected_warnings, run_python

import pyDRTtools
from pyDRTtools import BHT, api, rbf_kernels, ridge_core, run_warnings
from pyDRTtools.exceptions import CancelledByCallback, EISInputError, OptionError, PyDRTtoolsError, SolverError
from pyDRTtools.io import export_drt, export_metadata, json_safe
from pyDRTtools.lambda_selection import suggest_lambda_by_envelope
from pyDRTtools.options import (
    DATA_USED_OPTIONS,
    LEGACY_GRID,
    TAU_MODE_OPTIONS,
    BayesianOptions,
    BHTOptions,
    CVType,
    FallbackMode,
    PeakOptions,
    RidgeOptions,
    TauMode,
)
from pyDRTtools.results import (
    BayesianResult,
    BHTConsistencyResult,
    PeakAnalysisResult,
    SimpleResult,
    normalize_method,
)

RIDGE = {"rbf_type": "PWL", "induct_used": 2, "cv_type": "custom", "reg_param": 0.25}
# The five-point spectrum of the path tests under RIDGE peaks at 1/(2 pi f_max): the warning of that fast end.
BAND_LIMIT_PEAK = r"^The DRT peaks at the fast limit of the measured band, 1/\(2 pi f_max\) = 0\.0159 s"
FAST_BAYES = {"NMC_sample": 30, "burn_in": 10, "n_chains": 2, "seed": 7}
ALL_OPTIONS = [RidgeOptions, BayesianOptions, BHTOptions, PeakOptions]


def make_entry(n=12):
    freq = np.logspace(-1.0, 3.0, n)
    Z = 0.5 + 1.0 / (1.0 + 2j * np.pi * freq * 1e-2)
    return api.EIS_object(freq, Z.real, Z.imag)


def _assert_readonly(array):
    assert not array.flags.writeable
    with pytest.raises(ValueError):
        array[0] = 99.0


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


def test_package_root_exports_the_public_api():
    for name in api.__all__:
        assert getattr(pyDRTtools, name) is getattr(api, name)
        assert name in pyDRTtools.__all__
    # The package root adds five names of its own and nothing else.
    extra = {"ProgressEvent", "__version__", "about", "example_eis_path", "LEGACY_GRID"}
    assert sorted(pyDRTtools.__all__) == sorted(set(api.__all__) | extra)
    for name in pyDRTtools.__all__:
        assert getattr(pyDRTtools, name) is not None
    with pytest.raises(AttributeError):
        pyDRTtools.no_such_name
    # BHTNumericalError is not part of the API.
    with pytest.raises(ImportError):
        from pyDRTtools import BHTNumericalError  # noqa: F401
    assert not hasattr(api, "BHTNumericalError")
    # The typed stub declares exactly the names of __all__.
    stub = ast.parse((Path(pyDRTtools.__file__).parent / "__init__.pyi").read_text(encoding="utf-8"))
    declared = {
        alias.asname or alias.name for node in stub.body if isinstance(node, ast.ImportFrom) for alias in node.names
    }
    assert declared == set(pyDRTtools.__all__)


def test_the_grid_names_are_public():
    # DEFAULT_TAU_MODE, DEFAULT_TAU_EXTENSION and LEGACY_GRID are public and documented in the API reference;
    # LEGACY_GRID is the same object at the package root and unpacks to the 1/f grid without extension.
    from pyDRTtools import options

    assert {"DEFAULT_TAU_MODE", "DEFAULT_TAU_EXTENSION", "LEGACY_GRID"} <= set(options.__all__)
    assert pyDRTtools.LEGACY_GRID is options.LEGACY_GRID is LEGACY_GRID
    legacy = RidgeOptions(**pyDRTtools.LEGACY_GRID)
    assert (legacy.tau_mode, legacy.tau_extension) == ("1/f", (0.0, 0.0))
    reference = (ROOT / "docs" / "api-reference.md").read_text(encoding="utf-8")
    for name in ("DEFAULT_TAU_MODE", "DEFAULT_TAU_EXTENSION", "LEGACY_GRID"):
        assert f"`options.{name}`" in reference
    assert "`pyDRTtools.LEGACY_GRID`" in reference


def test_the_legacy_grid_is_read_only_and_unpacks_to_its_two_options():
    # A script that changed it would change the grid of every later run that unpacks it.
    with pytest.raises(TypeError):
        pyDRTtools.LEGACY_GRID["tau_mode"] = "1/(2pi f)"
    with pytest.raises(TypeError):
        pyDRTtools.LEGACY_GRID["tau_grid"] = (1e-3, 1.0)
    with pytest.raises(TypeError):
        del pyDRTtools.LEGACY_GRID["tau_extension"]
    assert {**pyDRTtools.LEGACY_GRID} == {"tau_mode": "1/f", "tau_extension": (0.0, 0.0)}
    assert dict(pyDRTtools.LEGACY_GRID) == {"tau_mode": "1/f", "tau_extension": (0.0, 0.0)}


def test_public_api_is_deprecation_warning_clean(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("Freq,Real,Imag\n10,4,-0.5\n1,5,-1.0\n0.1,6,-1.5\n0.01,7,-1.0\n0.001,8,-0.5\n")
    # Any DeprecationWarning would be an unexpected warning; the band-limit warning is the one the data call for.
    with expected_warnings(BAND_LIMIT_PEAK):
        loaded = pyDRTtools.load_eis_file(path)
        result = pyDRTtools.run_simple(loaded, **RIDGE)
    np.testing.assert_allclose(loaded.Z_double_prime, [-0.5, -1.0, -1.5, -1.0, -0.5])
    assert result.status == "ok"


@pytest.mark.parametrize(
    ("name", "expected"),
    [("BHT", "bht_consistency"), ("bht", "bht_consistency"), ("credit", "bayesian"), ("peak", "peak_analysis")],
)
def test_method_labels_normalize_to_one_vocabulary(name, expected):
    assert normalize_method(name) == expected


def test_exceptions_form_one_hierarchy_with_details():
    for error in (EISInputError, OptionError, SolverError, api.ExportError):
        assert issubclass(error, PyDRTtoolsError)
    assert issubclass(OptionError, ValueError) and issubclass(SolverError, RuntimeError)
    error = SolverError("failed", details={"method": "simple", "limit": 50})
    assert error.details == {"method": "simple", "limit": 50}
    assert not OptionError("x").details


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


def test_option_defaults():
    ridge = RidgeOptions()
    assert (ridge.rbf_type, ridge.data_used, ridge.induct_used, ridge.der_used) == (
        "Gaussian",
        "Combined Re-Im Data",
        1,
        "1st order",
    )
    assert (ridge.cv_type, ridge.reg_param, ridge.shape_control, ridge.coeff) == ("mGCV", 1e-3, "FWHM Coefficient", 0.5)
    assert (ridge.lambda_interval, ridge.adaptive_lambda_interval, ridge.sigma_n) == ((1e-8, 1e2), False, None)
    assert (ridge.lambda_expansion_factor, ridge.lambda_max_expansions, ridge.output_tau_density) == (100.0, 3, 10)
    bayes = BayesianOptions()
    assert (bayes.NMC_sample, bayes.burn_in, bayes.n_chains, bayes.seed) == (750, 375, 4, None)
    assert (bayes.credible_level, bayes.parallel) == (0.99, False)
    assert bayes.trajectory_time == pytest.approx(np.pi / 2) and bayes.max_bounces_per_trajectory == 10_000
    assert bayes.random_trajectory_time == "auto"
    assert {f.name for f in dataclasses.fields(BHTOptions)} == {
        "rbf_type",
        "der_used",
        "shape_control",
        "coeff",
        "output_tau_density",
        "tau_mode",
        "tau_extension",
        "tau_grid",
        "induct_used",
        "legacy_prior",
    }
    # Nodes at 1/(2 pi f), continued 0.8 decade toward slow times; BHT keeps the legacy grid 1/f.
    assert (ridge.tau_mode, ridge.tau_extension, ridge.tau_grid) == ("1/(2pi f)", (0.0, 0.8), None)
    assert (BHTOptions().tau_mode, BHTOptions().tau_extension, BHTOptions().tau_grid) == ("1/f", (0.0, 0.0), None)
    assert ridge.fallback_on_boundary == "auto"
    assert (BHTOptions().induct_used, BHTOptions().legacy_prior) == (0, False)
    peak = PeakOptions()
    assert (peak.peak_method, peak.N_peaks, peak.selection_policy, peak.de_mutation) == (
        "combine",
        1,
        "most_prominent",
        (0.5, 1.5),
    )


def test_default_selector_is_mgcv_everywhere(example):
    defaults = [options_type().cv_type for options_type in (RidgeOptions, BayesianOptions, PeakOptions)]
    assert defaults == ["mGCV"] * 3
    assert api.run_simple(example).lambda_selection.effective_method == "mGCV"


@pytest.mark.parametrize("options_type", ALL_OPTIONS)
def test_options_are_frozen_keyword_only_and_json_round_trip(options_type):
    with pytest.raises(TypeError):
        options_type("Gaussian")
    # Every run takes the L2 "0th order" penalty under its "zeroth order" spelling; the others also take the
    # coefficient identity, BHT only with its legacy prior, and a Bayesian run rejects it (its prior is a function norm).
    for der_used, extra in (("zeroth order", {}), ("coefficient identity", {"legacy_prior": True})):
        if options_type is BayesianOptions and der_used == "coefficient identity":
            with pytest.raises(OptionError, match="coefficient identity"):
                options_type(rbf_type="PWL", der_used=der_used)
            continue
        options = options_type(rbf_type="PWL", der_used=der_used, **(extra if options_type is BHTOptions else {}))
        with pytest.raises(dataclasses.FrozenInstanceError):
            options.coeff = 1.0
        assert options.der_used == {"zeroth order": "0th order"}.get(der_used, der_used)
        assert options_type(**json.loads(json.dumps(json_safe(options.as_kwargs())))) == options


def test_choice_types_list_every_accepted_value():
    assert get_args(CVType)[-1] == "custom"
    for cv_type in get_args(CVType):
        assert RidgeOptions(cv_type=cv_type).cv_type == cv_type
    with pytest.raises(OptionError) as caught:
        RidgeOptions(cv_type="qp-gcv")
    assert all(cv_type in str(caught.value) for cv_type in get_args(CVType))
    assert DATA_USED_OPTIONS == ("Combined Re-Im Data", "Im Data", "Re Data")
    assert TAU_MODE_OPTIONS == get_args(TauMode) == ("1/f", "1/(2pi f)")
    literal, boolean = get_args(FallbackMode)
    assert get_args(literal) == ("auto",) and boolean is bool


@pytest.mark.parametrize("options_type", ALL_OPTIONS)
def test_tau_mode_takes_its_two_values_and_their_aliases(options_type):
    for spelling, canonical in (
        ("1/f", "1/f"),
        ("1/(2pi f)", "1/(2pi f)"),
        ("1/(2πf)", "1/(2pi f)"),
        ("reciprocal_frequency", "1/f"),
        ("characteristic_time", "1/(2pi f)"),
        (" characteristic_time ", "1/(2pi f)"),
    ):
        options = options_type(tau_mode=spelling)
        assert options.tau_mode == canonical
        assert options_type(**json.loads(json.dumps(json_safe(options.as_kwargs())))) == options
    for bad in ("1/(2 pi f)", "omega", "", None, 1, True, ("1/f",)):
        with pytest.raises(OptionError, match=r"tau_mode must be '1/f' or '1/\(2pi f\)'"):
            options_type(tau_mode=bad)
    # A tau_grid replaces the nodes of tau_mode: either value beside it is not used and is stored as "1/f".
    for spelling in ("characteristic_time", "reciprocal_frequency"):
        options = options_type(tau_grid=(1e-3, 1e-2), tau_mode=spelling)
        assert (options.tau_grid, options.tau_mode, options.tau_extension) == ((1e-3, 1e-2), "1/f", (0.0, 0.0))


# MATLAB DRTtools' spelling -> the option value it stands for.
DRTTOOLS_SPELLINGS = {
    "rbf_type": {"Piecewise linear": "PWL", "Inverse quadratic": "Inverse Quadratic"},
    "der_used": {
        "0th-order L2": "0th order",
        "0th-order": "0th order",
        "1st-order L2": "1st order",
        "1st-order": "1st order",
        "2nd-order L2": "2nd order",
        "2nd-order": "2nd order",
    },
}


@pytest.mark.parametrize("options_type", ALL_OPTIONS)
@pytest.mark.parametrize(
    ("name", "spelling", "canonical"),
    [
        (name, spelling, canonical)
        for name, table in DRTTOOLS_SPELLINGS.items()
        for spelling, canonical in table.items()
    ],
)
def test_drttools_spellings_give_the_options_of_the_canonical_value(options_type, name, spelling, canonical):
    options = options_type(**{name: spelling})
    assert options == options_type(**{name: canonical})
    assert getattr(options, name) == canonical
    assert options_type.build(**{name: spelling}) == options
    method = {RidgeOptions: "simple", BayesianOptions: "bayesian", BHTOptions: "bht", PeakOptions: "peak"}
    assert api.build_options(method[options_type], None, **{name: spelling}) == options
    assert api.build_options(method[options_type], options_type(), **{name: spelling}) == options


@pytest.mark.parametrize("options_type", ALL_OPTIONS)
def test_unknown_spellings_still_raise_and_name_the_canonical_values(options_type):
    for bad in ("piecewise linear", "Piecewise Linear", " Piecewise linear", "PWL ", "Inverse Quadric", None, 1):
        with pytest.raises(OptionError, match="rbf_type"):
            options_type(rbf_type=bad)
    with pytest.raises(OptionError, match=r"'PWL'.*DRTtools spellings 'Piecewise linear' and 'Inverse quadratic'"):
        options_type(rbf_type="Piecewise-linear")
    for bad in ("1st-order l2", "1st order L2", "1st-Order", "first order", "3rd-order L2", "", None):
        with pytest.raises(OptionError, match=r"der_used must be '0th order'.*DRTtools spellings.*accepted"):
            options_type(der_used=bad)
    # The pairs are checked on the canonical values.
    with pytest.raises(OptionError, match="second-derivative penalty is undefined"):
        options_type(rbf_type="C0 Matern", der_used="2nd-order L2")
    # The coefficient identity keeps its own rules.
    if options_type is BayesianOptions:
        with pytest.raises(OptionError, match="coefficient identity"):
            options_type(der_used="coefficient identity")
    else:
        extra = {"legacy_prior": True} if options_type is BHTOptions else {}
        assert options_type(der_used="coefficient identity", **extra).der_used == "coefficient identity"


def test_run_simple_with_drttools_spellings_matches_the_canonical_values(example):
    drttools = api.run_simple(example, cv_type="custom", rbf_type="Piecewise linear", der_used="1st-order L2")
    canonical = api.run_simple(example, cv_type="custom", rbf_type="PWL", der_used="1st order")
    assert (drttools.options.rbf_type, drttools.options.der_used) == ("PWL", "1st order")
    assert drttools.options == canonical.options
    np.testing.assert_array_equal(drttools.gamma, canonical.gamma)


def test_run_batch_takes_the_drttools_spellings():
    freq = np.logspace(-2.0, 4.0, 25)
    Z = 0.5 + 1.0 / (1.0 + 2j * np.pi * freq * 1e-2)
    entries = [api.EIS_object(freq, Z.real, Z.imag), api.EIS_object(freq, 2.0 * Z.real, 2.0 * Z.imag)]
    drttools = api.run_batch(entries, cv_type="custom", rbf_type="Inverse quadratic", der_used="2nd-order")
    canonical = api.run_batch(entries, cv_type="custom", rbf_type="Inverse Quadratic", der_used="2nd order")
    for mine, theirs in zip(drttools.items, canonical.items, strict=True):
        assert mine.status == theirs.status == "succeeded"
        assert mine.result.options == theirs.result.options
        np.testing.assert_array_equal(mine.result.gamma, theirs.result.gamma)


@pytest.mark.parametrize("options_type", [RidgeOptions, BayesianOptions, PeakOptions])
def test_fallback_on_boundary_is_auto_true_or_false(options_type):
    assert options_type().fallback_on_boundary == "auto"
    for value, expected in (("auto", "auto"), (True, True), (False, False), (np.bool_(True), True)):
        options = options_type(fallback_on_boundary=value)
        assert options.fallback_on_boundary == expected and type(options.fallback_on_boundary) is type(expected)
        assert options_type(**json.loads(json.dumps(json_safe(options.as_kwargs())))) == options
    for bad in (1, 0, 1.0, "yes", "Auto", "true", None, np.int64(1)):
        with pytest.raises(OptionError, match="fallback_on_boundary must be 'auto', True, or False"):
            options_type(fallback_on_boundary=bad)


def test_random_trajectory_time_is_auto_true_or_false():
    assert BayesianOptions().random_trajectory_time == "auto"
    for value, expected in (("auto", "auto"), (True, True), (False, False), (np.bool_(False), False)):
        options = BayesianOptions(random_trajectory_time=value)
        assert options.random_trajectory_time == expected and type(options.random_trajectory_time) is type(expected)
        assert BayesianOptions(**json.loads(json.dumps(json_safe(options.as_kwargs())))) == options
    for bad in (1, "yes", "Auto", None):
        with pytest.raises(OptionError, match="random_trajectory_time must be 'auto', True, or False"):
            BayesianOptions(random_trajectory_time=bad)


@pytest.mark.parametrize(
    ("options_type", "kwargs"),
    [
        (RidgeOptions, {"rbf_type": "not-an-rbf"}),
        (RidgeOptions, {"data_used": "not-data"}),
        (RidgeOptions, {"der_used": "bad derivative"}),
        (RidgeOptions, {"cv_type": "legacy-gcv"}),
        (RidgeOptions, {"cv_type": "re-im", "data_used": "Re Data"}),
        (RidgeOptions, {"reg_param": 0.0}),
        (RidgeOptions, {"reg_param": True}),
        (RidgeOptions, {"reg_param": np.array(True)}),
        (RidgeOptions, {"reg_param": 10**1000}),
        (RidgeOptions, {"reg_param": np.inf}),
        (RidgeOptions, {"shape_control": "bad shape"}),
        (RidgeOptions, {"coeff": -1.0}),
        (RidgeOptions, {"coeff": np.complex128(0.5 + 2.0j)}),
        (RidgeOptions, {"coeff": np.array(np.complex128(0.5 + 2.0j), dtype=object)}),
        (RidgeOptions, {"lambda_interval": (1.0, 1.0)}),
        (RidgeOptions, {"lambda_interval": 3.0}),
        (RidgeOptions, {"adaptive_lambda_interval": "yes"}),
        (RidgeOptions, {"lambda_expansion_factor": 1.0}),
        (RidgeOptions, {"lambda_max_expansions": -1}),
        (RidgeOptions, {"lambda_max_expansions": False}),
        (RidgeOptions, {"pwl_penalty_mode": "continuous"}),
        (RidgeOptions, {"sigma_n": 0.0}),
        (RidgeOptions, {"sigma_n": (1.0, -1.0)}),
        (RidgeOptions, {"sigma_n": (1.0,)}),
        (RidgeOptions, {"sigma_n": 1e-170}),
        (RidgeOptions, {"sigma_n": 1e200}),
        (RidgeOptions, {"sigma_n": (1e-170, 1.0)}),
        (RidgeOptions, {"output_tau_density": 0}),
        (BayesianOptions, {"NMC_sample": 0}),
        (BayesianOptions, {"NMC_sample": 10.5}),
        (BayesianOptions, {"NMC_sample": "10"}),
        (BayesianOptions, {"burn_in": -1}),
        (BayesianOptions, {"burn_in": True}),
        (BayesianOptions, {"NMC_sample": 9, "burn_in": 4}),
        (BayesianOptions, {"credible_level": True}),
        (BayesianOptions, {"credible_level": np.array("0.95")}),
        (BayesianOptions, {"credible_level": float("nan")}),
        (BayesianOptions, {"credible_level": 1.0}),
        (BayesianOptions, {"n_chains": 0}),
        (BayesianOptions, {"n_chains": 1.5}),
        (BayesianOptions, {"seed": -1}),
        (BayesianOptions, {"sampler": "gibbs"}),
        (BayesianOptions, {"trajectory_time": 0.0}),
        (BayesianOptions, {"max_bounces_per_trajectory": 0}),
        (BayesianOptions, {"parallel": 1}),
        (BHTOptions, {"coeff": False}),
        (PeakOptions, {"peak_method": "joint"}),
        (PeakOptions, {"selection_policy": "largest_height"}),
        (PeakOptions, {"height_threshold_factor": -1.0}),
        (PeakOptions, {"peak_distance": 0}),
        (PeakOptions, {"combine_max_relative_l2_error": -0.1}),
        (PeakOptions, {"de_mutation": (1.5, 0.5)}),
        (PeakOptions, {"de_recombination": 1.5}),
        (PeakOptions, {"de_maxiter": -1}),
        (PeakOptions, {"rng": "foo"}),
        (PeakOptions, {"rng": 3.5}),
        (PeakOptions, {"rng": True}),
        (PeakOptions, {"rng": np.random}),
        (PeakOptions, {"rng": np.random.mtrand._rand}),
    ],
)
def test_invalid_options_raise_option_error(options_type, kwargs):
    with pytest.raises(OptionError):
        options_type(**kwargs)


# A valid number for every numeric option, and a valid pair for every option that takes one.
NUMERIC_OPTIONS = {
    "induct_used": 1,
    "reg_param": 1e-3,
    "coeff": 0.5,
    "sigma_n": 0.1,
    "lambda_expansion_factor": 10.0,
    "lambda_max_expansions": 2,
    "output_tau_density": 5,
    "NMC_sample": 1000,
    "burn_in": 10,
    "n_chains": 2,
    "seed": 3,
    "credible_level": 0.9,
    "trajectory_time": 1.0,
    "max_bounces_per_trajectory": 100,
    "N_peaks": 2,
    "height_threshold_factor": 0.1,
    "peak_distance": 3,
    "peak_prominence": 0.1,
    "peak_width": 0.1,
    "separate_max_relative_l2_error": 0.5,
    "combine_max_relative_l2_error": 0.5,
    "de_popsize": 10,
    "de_mutation": 0.7,
    "de_recombination": 0.5,
    "de_maxiter": 10,
}
PAIR_OPTIONS = {
    "lambda_interval": (1e-8, 1e2),
    "sigma_n": (0.1, 0.2),
    "de_mutation": (0.5, 1.5),
    "tau_extension": (1.0, 0.5),
}
NUMERIC_OPTION_CASES = [
    (options_type, name, table[name])
    for options_type in ALL_OPTIONS
    for table in (NUMERIC_OPTIONS, PAIR_OPTIONS)
    for name in (f.name for f in dataclasses.fields(options_type))
    if name in table
]


@pytest.mark.parametrize("options_type", ALL_OPTIONS)
def test_the_text_cases_cover_every_numeric_option(options_type):
    numeric = {
        f.name
        for f in dataclasses.fields(options_type)
        if isinstance(f.default, (int, float, tuple)) and not isinstance(f.default, bool)
    }
    assert numeric <= set(NUMERIC_OPTIONS) | set(PAIR_OPTIONS)


@pytest.mark.parametrize(
    ("options_type", "name", "value"),
    NUMERIC_OPTION_CASES,
    ids=[f"{t.__name__}-{n}" for t, n, _ in NUMERIC_OPTION_CASES],
)
@pytest.mark.parametrize("spell", [str, lambda number: str(number).encode()], ids=["str", "bytes"])
def test_text_that_spells_a_number_is_not_a_numeric_option(options_type, name, value, spell):
    assert getattr(options_type(**{name: value}), name) == value  # the number itself is valid
    if isinstance(value, tuple):
        texts = [tuple(spell(v) for v in value), (value[0], spell(value[1])), (spell(value[0]), value[1])]
    else:
        texts = [spell(value)]
    for text in texts:
        with pytest.raises(OptionError, match=name):
            options_type(**{name: text})


@pytest.mark.parametrize("run", [api.run_simple, api.run_bayesian, api.run_bht_consistency, api.run_peak_analysis])
def test_unknown_run_keywords_raise_option_error(run):
    entry = api.load_eis_file(pyDRTtools.example_eis_path())
    with pytest.raises(OptionError):
        run(entry, bayesian_chains=2)


@pytest.mark.parametrize("kwargs", [{"imaginary": "negative"}, {"progress_callback": "not callable"}])
def test_run_batch_checks_its_shared_arguments_before_any_item(tmp_path, kwargs):
    # The input does not exist: an argument checked only once an item loads would never be checked.
    with pytest.raises(OptionError):
        api.run_batch([tmp_path / "missing.csv"], **kwargs)


def test_run_batch_points_a_peak_analysis_to_run_peak_analysis(tmp_path):
    with pytest.raises(OptionError, match="run_peak_analysis"):
        api.run_batch([tmp_path / "missing.csv"], method="peak")


def test_build_options_normalizes_the_method_and_applies_overrides():
    assert api.build_options("peak", N_peaks=2) == PeakOptions(N_peaks=2)
    assert api.build_options("BHT") == BHTOptions()
    options = RidgeOptions(cv_type="custom")
    assert api.build_options("simple", options) is options
    assert api.build_options("simple", options, reg_param=0.5) == RidgeOptions(cv_type="custom", reg_param=0.5)
    for args, kwargs in ((("lasso",), {}), (("simple", BayesianOptions()), {}), (("bayesian",), {"N_peaks": 2})):
        with pytest.raises(OptionError):
            api.build_options(*args, **kwargs)


def test_reg_param_without_the_custom_selector_is_rejected_as_in_the_cli(example):
    # The other selectors choose lambda themselves; the CLI rejects --reg-param with them the same way.
    for method, options, overrides in (
        ("simple", None, {"reg_param": 0.5}),
        ("bayesian", None, {"cv_type": "GCV", "reg_param": 0.5}),
        ("peak", PeakOptions(cv_type="custom"), {"cv_type": "mGCV", "reg_param": 0.5}),
    ):
        with pytest.raises(OptionError, match="reg_param requires cv_type='custom'"):
            api.build_options(method, options, **overrides)
    with pytest.raises(OptionError, match="reg_param requires cv_type='custom'"):
        api.run_simple(example, reg_param=0.5)
    # Changing only the selector of options that hold a reg_param is not passing one.
    assert api.build_options("simple", RidgeOptions(cv_type="custom", reg_param=0.5), cv_type="GCV").cv_type == "GCV"


def test_options_normalize_accepted_spellings():
    assert RidgeOptions(sigma_n=[0.25, 0.5]).sigma_n == (0.25, 0.5)
    assert RidgeOptions(sigma_n=np.float64(0.1)).sigma_n == 0.1
    assert RidgeOptions(lambda_interval=[1e-4, 1]).lambda_interval == (1e-4, 1.0)
    assert RidgeOptions(induct_used=np.int64(0)).induct_used == 0
    assert BayesianOptions(parallel=np.bool_(True)).parallel is True
    for spelling in ("high-frequency first", "High Frequency First", "high_frequency_first"):
        assert PeakOptions(selection_policy=spelling).selection_policy == "high_frequency_first"


@pytest.mark.parametrize("options_type", ALL_OPTIONS)
def test_second_order_capability(options_type):
    assert options_type(rbf_type="PWL", der_used="2nd order")
    with pytest.raises(OptionError):
        options_type(rbf_type="C0 Matern", der_used="2nd order")


@pytest.mark.parametrize("options_type", ALL_OPTIONS)
@pytest.mark.parametrize("mode", ["legacy_discrete", "continuous", "natural_cubic"])
def test_passing_pwl_penalty_mode_is_refused(options_type, mode):
    for build in (options_type, options_type.build):
        with pytest.raises(OptionError, match="pwl_penalty_mode is not available:"):
            build(rbf_type="PWL", pwl_penalty_mode=mode)


def test_run_functions_refuse_pwl_penalty_mode():
    for run in (api.run_simple, api.run_bht_consistency):
        with pytest.raises(OptionError, match="pwl_penalty_mode is not available:"):
            run(make_entry(), rbf_type="PWL", pwl_penalty_mode="continuous")


@pytest.mark.parametrize("options_type", ALL_OPTIONS)
@pytest.mark.parametrize("window", [None, (-50.0, 50.0)])
def test_passing_rbf_forward_window_is_refused(options_type, window):
    for build in (options_type, options_type.build):
        with pytest.raises(OptionError, match="rbf_forward_window is not available:"):
            build(rbf_forward_window=window)


def test_run_functions_refuse_rbf_forward_window():
    for run in (api.run_simple, api.run_bht_consistency):
        with pytest.raises(OptionError, match="rbf_forward_window is not available:"):
            run(make_entry(), rbf_forward_window=(-50.0, 50.0))


@pytest.mark.parametrize(("name", "value"), [("rng", None), ("rng", np.random.default_rng(0)), ("bht_seed", 3)])
def test_passing_bht_start_options_is_refused(name, value):
    message = f"{name} is not available: BHT fits once from its deterministic start"
    for build in (BHTOptions, BHTOptions.build, lambda **kwargs: api.run_bht_consistency(make_entry(), **kwargs)):
        with pytest.raises(OptionError, match=message):
            build(**{name: value})


@pytest.mark.parametrize("options_type", ALL_OPTIONS)
@pytest.mark.parametrize("rbf_type", ["Cauchy", "Inverse Quadric"])
def test_the_two_unsupported_bases_are_rejected_with_the_reason(options_type, rbf_type):
    # With these bases the fit takes the series resistance into the DRT (R_inf = 0 for a spectrum with 10 ohm);
    # the error gives that reason.
    with pytest.raises(OptionError, match=f"rbf_type='{rbf_type}' is not available:.*R_inf comes out as 0"):
        options_type(rbf_type=rbf_type)


# ---------------------------------------------------------------------------
# api.run_*
# ---------------------------------------------------------------------------


def test_run_simple_returns_a_frozen_result_without_touching_the_input(example):
    before = {name: getattr(example, name).copy() for name in ("freq", "Z_prime", "Z_double_prime")}

    result = api.run_simple(example, cv_type="custom", reg_param=1e-3, **LEGACY_GRID)

    assert isinstance(result, SimpleResult) and result.method == "simple" and result.status == "ok"
    for name, values in before.items():
        np.testing.assert_array_equal(getattr(example, name), values)
    np.testing.assert_array_equal(result.frequency, example.freq)
    np.testing.assert_array_equal(result.tau, 1.0 / example.freq)
    assert result.out_tau.shape == result.gamma.shape == (10 * example.freq.size,)
    np.testing.assert_allclose(result.residual_real, result.z_real_fit - example.Z_prime)
    np.testing.assert_allclose(result.residual_imag, result.z_imag_fit - example.Z_double_prime)
    assert (
        result.resistance > 0.0 and result.lambda_value == 1e-3 and result.lambda_selection.effective_method == "custom"
    )
    for name in ("gamma", "out_tau", "z_real_fit", "A_re", "M", "mu", "Sigma_inv", "frequency"):
        _assert_readonly(getattr(result, name))
    with pytest.raises(TypeError):
        result.noise_diagnostics["data_used"] = "Re Data"
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.gamma = None


def test_run_functions_accept_an_options_object_and_keyword_overrides(example):
    options = RidgeOptions(rbf_type="PWL", cv_type="custom", reg_param=1.0)

    by_object = api.run_simple(example, options)
    by_override = api.run_simple(example, options, reg_param=1e-2)
    by_keyword = api.run_simple(example, rbf_type="PWL", cv_type="custom", reg_param=1e-2)

    assert by_object.options is options and by_object.lambda_value == 1.0
    assert by_override.options == RidgeOptions(rbf_type="PWL", cv_type="custom", reg_param=1e-2)
    np.testing.assert_array_equal(by_override.gamma, by_keyword.gamma)
    for bad in ({"options": BayesianOptions()}, {"unknown_option": 1}, {"reg_param": -1.0}):
        with pytest.raises(OptionError):
            api.run_simple(example, **bad)


def test_run_simple_accepts_paths_and_path_like_objects(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("Freq,Real,Imag\n10,4,-0.5\n1,5,-1.0\n0.1,6,-1.5\n0.01,7,-1.0\n0.001,8,-0.5\n")

    class PathLike:
        def __fspath__(self):
            return str(path)

    for data in (path, str(path), PathLike()):
        with expected_warnings(BAND_LIMIT_PEAK):
            result = api.run_simple(data, **RIDGE)
        np.testing.assert_array_equal(result.frequency, [10.0, 1.0, 0.1, 0.01, 0.001])
    for bad in (tmp_path / "missing.csv", 3.0, [1.0, 2.0]):
        with pytest.raises(EISInputError):
            api.run_simple(bad)


@pytest.mark.parametrize(
    "runner",
    [
        api.run_simple,
        api.run_bht_consistency,
        api.run_peak_analysis,
        lambda data, **kw: api.run_bayesian(data, **FAST_BAYES, **kw),
    ],
)
def test_invalid_input_is_an_eis_input_error_before_any_work(runner, monkeypatch):
    monkeypatch.setattr(rbf_kernels, "compute_epsilon", lambda *a: pytest.fail("work started"))
    entry = make_entry()
    entry.freq[1] = entry.freq[0]
    with pytest.raises(EISInputError):
        runner(entry)


def test_numerical_failures_become_solver_errors_with_the_method(example, monkeypatch):
    original = ValueError("solver diverged")

    def fail(*args, **kwargs):
        raise original

    monkeypatch.setattr(ridge_core, "solve_prepared_ridge", fail)
    runners = ((api.run_simple, "simple"), (api.run_bayesian, "bayesian"), (api.run_peak_analysis, "peak_analysis"))
    for runner, method in runners:
        with pytest.raises(SolverError) as caught:
            runner(example, cv_type="custom")
        assert caught.value.__cause__ is original and caught.value.details["method"] == method


def test_a_sampling_failure_carries_the_ridge_map(example, monkeypatch):
    from pyDRTtools import bayesian, hmc

    def fail(*args):
        raise hmc.HMCSamplingError("left the feasible region")

    monkeypatch.setattr(bayesian, "_sample_chains", fail)
    with pytest.raises(SolverError) as caught:
        api.run_bayesian(example, rbf_type="PWL", cv_type="custom", **FAST_BAYES)
    assert caught.value.details["method"] == "bayesian"
    assert caught.value.details["simple_result"].lambda_value == 1e-3


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_run_bayesian_returns_the_band_with_its_ridge_map(example):
    fixed = dict(rbf_type="PWL", cv_type="custom", reg_param=1e-2, **LEGACY_GRID, **FAST_BAYES)
    result = api.run_bayesian(example, **fixed)

    assert isinstance(result, BayesianResult) and result.status == "ok"
    assert isinstance(result.simple, SimpleResult) and result.simple.lambda_value == 1e-2
    assert result.options.n_chains == 2 and result.diagnostics["seed"] == 7
    assert result.Xs_gamma_chains.shape == (2, example.freq.size, 30)
    assert np.all(result.lower_bound <= result.upper_bound)
    assert result.diagnostics["sigma_n_estimated"] and result.message
    for name in ("lower_bound", "upper_bound", "mean", "Xs_gamma_chains"):
        _assert_readonly(getattr(result, name))
    again = api.run_bayesian(example, **fixed)
    np.testing.assert_array_equal(again.Xs_gamma_chains, result.Xs_gamma_chains)


def test_output_tau_density_sets_the_output_grid(example):
    result = api.run_simple(example, cv_type="custom", output_tau_density=3, **LEGACY_GRID)
    assert result.out_tau.size == result.gamma.size == 3 * example.freq.size
    assert example.tau_fine.size == 10 * example.freq.size


# LC selects the lower end of this interval on the example, at a lambda where exact HMC moves.
ON_BOUNDARY = dict(cv_type="LC", lambda_interval=(1e-2, 1e-1))


def test_lambda_on_the_interval_boundary_is_a_result_warning(example):
    with pytest.warns(RuntimeWarning):
        result = api.run_simple(example, rbf_type="PWL", lambda_interval=(1e-12, 1e-11), **LEGACY_GRID)
    assert result.lambda_selection.at_boundary and len(result.warnings) == 1
    # Exact HMC cannot move at so small a lambda; at the boundary of a larger interval it samples.
    with pytest.warns(RuntimeWarning):
        simple = api.run_simple(example, **ON_BOUNDARY)
        bayes = api.run_bayesian(example, **ON_BOUNDARY, **FAST_BAYES)
    assert simple.lambda_selection.at_boundary and bayes.warnings[0] == simple.warnings[0]


# A Gaussian of shape factor 2 on the example grid is full rank but ill conditioned; 1.5 is rank deficient.
ILL_CONDITIONED = dict(rbf_type="Gaussian", shape_control="Shape Factor", coeff=2.0, cv_type="custom", reg_param=1e-3)


def test_numerical_warnings_of_a_simple_run_stay_with_the_result_and_its_metadata(example, tmp_path):
    with pytest.warns(RuntimeWarning, match="ill conditioned") as emitted:
        result = api.run_simple(example, **ILL_CONDITIONED)
    raised = tuple(str(record.message) for record in emitted if record.category is RuntimeWarning)
    assert result.warnings == raised and len(raised) == 1 and "ill conditioned" in raised[0]
    export_drt(result, tmp_path / "drt.csv")
    metadata = json.loads((tmp_path / "drt.csv.metadata.json").read_text(encoding="utf-8"))
    assert metadata["diagnostics"]["warnings"] == list(raised)
    assert metadata["diagnostics"]["noise_diagnostics"] == json_safe(result.noise_diagnostics)
    # Exact HMC cannot move on the ill-conditioned system, so the Bayesian run carries the boundary warning.
    with pytest.warns(RuntimeWarning, match="lower end"):
        raised = api.run_simple(example, **ON_BOUNDARY).warnings
    with expected_warnings("lower end", *FEW_DRAWS["required"], allowed=FEW_DRAWS["allowed"]) as shown:
        bayes = api.run_bayesian(example, **ON_BOUNDARY, **FAST_BAYES)
    assert bayes.warnings[: len(raised)] == raised and len(set(bayes.warnings)) == len(bayes.warnings)
    assert [str(record.message) for record in shown] == list(bayes.warnings)


def test_a_batch_lists_each_numerical_warning_once(example):
    with pytest.warns(RuntimeWarning, match="ill conditioned"):
        batch = api.run_batch([example, example], method="simple", **ILL_CONDITIONED)
    for item in batch.items:
        assert item.warnings == item.result.warnings and len(item.warnings) == 1


@pytest.mark.parametrize("grid", [{}, LEGACY_GRID], ids=["default", "legacy"])
@pytest.mark.parametrize("options", [{"cv_type": "custom", "reg_param": 1e-3}, {}], ids=["gui-lambda", "api-defaults"])
def test_a_simple_run_without_warnings_has_none(example, grid, options):
    # On the default grid the comparison of the example is a note: what it moves lies past 1/(2 pi f_max).
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert api.run_simple(example, **options, **grid).warnings == ()


def test_concurrent_runs_keep_their_own_warnings_and_leave_the_warnings_state_alone(example):
    # A starts, B starts while A waits, A finishes while B waits: the runs overlap without relying on timing.
    a_started, b_started, a_done = threading.Event(), threading.Event(), threading.Event()
    results = {}

    def progress_a(event):
        if event.phase == "simple_prepare_start":
            a_started.set()
            assert b_started.wait(60)

    def progress_b(event):
        if event.phase == "simple_prepare_start":
            b_started.set()
            assert a_done.wait(60)

    def run(name, done, **kwargs):
        try:
            results[name] = api.run_simple(example, **kwargs)
        finally:
            if done is not None:
                done.set()

    # The warning of run A is shown once, by the filters as the caller left them: here they record it.
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        filters, show = list(warnings.filters), getattr(warnings, "_showwarnmsg_impl", None)
        thread_a = threading.Thread(
            target=run, args=("A", a_done), kwargs={**ILL_CONDITIONED, "progress_callback": progress_a}
        )
        thread_b = threading.Thread(target=run, args=("B", None), kwargs={"progress_callback": progress_b})
        thread_a.start()
        assert a_started.wait(60)
        thread_b.start()
        thread_a.join(120)
        thread_b.join(120)
        assert warnings.filters == filters and getattr(warnings, "_showwarnmsg_impl", None) is show
    assert len(results["A"].warnings) == 1 and "ill conditioned" in results["A"].warnings[0]
    assert results["B"].warnings == ()
    assert [str(record.message) for record in shown] == list(results["A"].warnings)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.warn("raised after the runs", UserWarning)
    assert [str(record.message) for record in caught] == ["raised after the runs"]


def test_the_once_filter_shows_a_run_warning_once_over_three_runs():
    code = (
        "import warnings\n"
        "import pyDRTtools\n"
        "from pyDRTtools.api import load_eis_file, run_simple\n"
        "entry = load_eis_file(pyDRTtools.example_eis_path())\n"
        "warnings.simplefilter('once')\n"
        f"results = [run_simple(entry, **{ILL_CONDITIONED!r}) for _ in range(3)]\n"
        "print(all(any('ill conditioned' in text for text in r.warnings) for r in results))\n"
    )
    completed = run_python(code, timeout=300)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "True"
    assert completed.stderr.count("ill conditioned") == 1


def test_a_warning_of_a_callback_without_a_module_is_shown_once(example):
    namespace = {}
    source = "import warnings\ndef progress(event):\n    if event.phase == 'simple_prepare_start':\n        warnings.warn('from a cell', RuntimeWarning)\n"
    exec(compile(source, "/nonexistent/cell_1.py", "exec"), namespace)
    for runner in (api.run_simple, api.run_batch):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            runner(example, cv_type="custom", reg_param=1e-3, progress_callback=namespace["progress"])
        assert [str(record.message) for record in caught].count("from a cell") == 1


def test_a_cancelled_batch_still_shows_the_warnings_it_raised(example):
    def cancel(event):
        return event.phase != "simple_prepare_complete"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(CancelledByCallback):
            api.run_batch(example, method="simple", **ILL_CONDITIONED, progress_callback=cancel)
    assert sum("ill conditioned" in str(record.message) for record in caught) == 1


# Each call warns; it is written on one line, which is where its warnings must point.
PEAK_WARNINGS = dict(N_peaks=1, cv_type="custom", reg_param=1e-3, peak_method="combine")
WARNING_CALLS = {
    "simple-gaussian": lambda e, p: api.run_simple(e, **ILL_CONDITIONED),
    "simple-boundary": lambda e, p: api.run_simple(e, **ON_BOUNDARY),
    "bayesian": lambda e, p: api.run_bayesian(e, **ON_BOUNDARY, **FAST_BAYES),
    "peak": lambda e, p: api.run_peak_analysis(e, **PEAK_WARNINGS, selection_policy="high_frequency_first"),
    "envelope": lambda e, p: suggest_lambda_by_envelope(e, lambda_grid=[1e-3, 1e-2], **ILL_CONDITIONED),
    "load": lambda e, p: api.load_eis_file(p),
    "pretreatment": lambda e, p: api.prepare_eis_arrays(
        e.freq[:5], e.Z_prime[:5], e.Z_double_prime[:5], flag_outliers=True
    ),
    "batch": lambda e, p: api.run_batch([e], **ILL_CONDITIONED),
}


def _positive_imaginary_file(example, path):
    rows = zip(example.freq, example.Z_prime, -example.Z_double_prime)
    path.write_text(
        "freq,Z',Z''\n" + "".join(f"{f:.17g},{re:.17g},{im:.17g}\n" for f, re, im in rows), encoding="utf-8"
    )
    return path


@pytest.mark.parametrize("case", WARNING_CALLS)
def test_every_warning_points_at_the_calling_line(example, tmp_path, case):
    call = WARNING_CALLS[case]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call(example.copy_input(), _positive_imaginary_file(example, tmp_path / "positive.csv"))
    assert caught
    assert {(record.filename, record.lineno) for record in caught} == {(__file__, call.__code__.co_firstlineno)}


def test_a_warning_of_a_bht_run_points_at_the_calling_line(example, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("planned failure")

    monkeypatch.setattr(BHT, "HT_single_est", fail)  # the fit fails: the run warns that it has no scores
    call = lambda e: api.run_bht_consistency(e, rbf_type="PWL")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call(example)
    assert caught
    assert {(record.filename, record.lineno) for record in caught} == {(__file__, call.__code__.co_firstlineno)}


def test_two_calls_on_two_lines_show_two_warnings_under_the_default_filter(example):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        api.run_simple(example, **ILL_CONDITIONED)
        api.run_simple(example, **ILL_CONDITIONED)
    assert sum("ill conditioned" in str(record.message) for record in caught) == 2


def test_peak_warnings_are_warnings_and_stay_with_the_result(example):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message="(?!selection_policy)")
        with pytest.raises(Warning, match="selection_policy"):
            api.run_peak_analysis(example, **PEAK_WARNINGS, selection_policy="high_frequency_first")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = api.run_peak_analysis(example, **PEAK_WARNINGS, selection_policy="high_frequency_first")
    shown = [str(record.message) for record in caught]
    assert len(shown) == len(set(shown)) and set(result.warnings) == set(shown)
    assert any("selection_policy" in text for text in shown)


def test_a_batch_item_stops_at_its_first_warning_under_the_error_filter(example):
    phases = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        batch = api.run_batch(example, **ILL_CONDITIONED, progress_callback=lambda event: phases.append(event.phase))
        with pytest.raises(RuntimeWarning, match="ill conditioned"):
            api.run_batch(example, **ILL_CONDITIONED, stop_on_error=True)
    (item,) = batch.items
    assert (item.status, item.exception_type, item.result) == ("failed", "RuntimeWarning", None)
    assert "ill conditioned" in item.error and "simple_solve_start" not in phases


def test_a_batch_keeps_the_callers_ignore_filter_and_lists_the_warnings(example):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        batch = api.run_batch(example, **ILL_CONDITIONED)
    assert caught == [] and batch.items[0].warnings == batch.items[0].result.warnings != ()


def test_a_cancelled_batch_raises_cancelled_by_callback_under_an_error_filter(example):
    def cancel(event):
        return event.phase != "simple_solve_start"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("error", module="pyDRTtools")
        with pytest.raises(CancelledByCallback):
            api.run_batch(example, **ILL_CONDITIONED, progress_callback=cancel)
    assert sum("ill conditioned" in str(record.message) for record in caught) == 1


FIXED = dict(cv_type="custom", reg_param=1e-2)
SIGN_WARNING = "Most imaginary impedance values are positive"


@pytest.mark.parametrize(("action", "shown"), [("default", 1), ("once", 1), ("ignore", 0)])
def test_each_batch_item_lists_its_warnings_whatever_the_filters_show(example, action, shown):
    # Two items warn of the same thing on the same line: the filters show it once or never, each item lists it.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter(action)
        batch = api.run_batch([example, example], **ILL_CONDITIONED)
    assert len(caught) == shown and [len(item.warnings) for item in batch.items] == [1, 1]
    assert all("ill conditioned" in item.warnings[0] for item in batch.items)


def test_a_failed_batch_item_keeps_the_warnings_raised_before_its_failure(example, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise SolverError("planned failure")

    monkeypatch.setattr(ridge_core, "solve_prepared_ridge", fail)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        (item,) = api.run_batch([_positive_imaginary_file(example, tmp_path / "positive.csv")], **FIXED).items
    assert (item.status, item.exception_type, item.error) == ("failed", "SolverError", "planned failure")
    assert len(item.warnings) == 1 and item.warnings[0].startswith(SIGN_WARNING)


def test_a_batch_item_does_not_list_the_warnings_of_another_thread(example):
    # The item waits until a run in another thread has warned; the warning is shown there, not listed here.
    item_started, other_done = threading.Event(), threading.Event()
    outcome = {}

    def pause(event):
        if event.phase == "simple_prepare_start":
            item_started.set()
            assert other_done.wait(60)

    def batch():
        outcome["batch"] = api.run_batch(
            example, cv_type="custom", reg_param=1e-3, **LEGACY_GRID, progress_callback=pause
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        thread = threading.Thread(target=batch)
        thread.start()
        assert item_started.wait(60)
        try:
            other = api.run_simple(example, **ILL_CONDITIONED)
        finally:
            other_done.set()
        thread.join(120)
    (item,) = outcome["batch"].items
    assert (item.status, item.warnings) == ("succeeded", ())
    assert [str(record.message) for record in caught] == list(other.warnings) != []


def test_silenced_warnings_are_neither_shown_collected_nor_recorded():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with run_warnings.record_warnings() as recorded, run_warnings.collect_run_warnings() as collected:
            with run_warnings.silence_warnings():
                run_warnings.warn_in_run("silenced")
            run_warnings.warn_in_run("shown")
    assert [str(record.message) for record in caught] == ["shown"] and recorded == collected == ["shown"]


def test_the_envelope_noise_check_silences_only_its_own_thread(example):
    # The supplied-noise check silences its reference selection, the only lambda selection of the scan; it pauses
    # there while another thread warns.
    selecting, warned = threading.Event(), threading.Event()
    outcome = {}

    def pause(event):
        if event.phase == "lambda_selection_candidate" and not selecting.is_set():
            selecting.set()
            assert warned.wait(60)

    def scan():
        outcome["suggestion"] = suggest_lambda_by_envelope(
            example, lambda_grid=[1e-3, 1e-2], sigma_n=1.0, progress_callback=pause
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        thread = threading.Thread(target=scan)
        thread.start()
        assert selecting.wait(60)
        try:
            result = api.run_simple(example, **ILL_CONDITIONED)
        finally:
            warned.set()
        thread.join(120)
    assert outcome["suggestion"].sigma_ratio is not None and len(result.warnings) == 1
    assert [str(record.message) for record in caught] == list(result.warnings)


def test_run_bht_consistency_returns_scores_and_its_status(example, tmp_path):
    result = api.run_bht_consistency(example, rbf_type="PWL")

    assert isinstance(result, BHTConsistencyResult) and (result.status, result.message) == ("ok", "")
    assert {"s_res_re", "s_mu_im", "s_HD_re", "s_JSD_im"} <= set(result.scores)
    assert len(result.optimizer_diagnostics["real"]["theta_0"]) == 3 and result.errors == ()
    export_drt(result, tmp_path / "bht.csv")
    metadata = json.loads((tmp_path / "bht.csv.metadata.json").read_text(encoding="utf-8"))
    assert metadata["diagnostics"]["status"] == "ok" and "rng" not in metadata["run_options"]
    assert metadata["resistance"] is None and metadata["inductance"] is None


def test_run_peak_analysis_returns_its_result_without_touching_the_input(example):
    options = PeakOptions(cv_type="custom")
    result = api.run_peak_analysis(example, options)
    assert isinstance(result, PeakAnalysisResult) and result.options is options


def test_a_peak_fit_over_its_error_limit_is_a_solver_error_of_run_peak_analysis(example):
    with pytest.raises(SolverError, match="separate_max_relative_l2_error") as caught:
        api.run_peak_analysis(example, cv_type="custom", peak_method="separate", separate_max_relative_l2_error=1e-9)
    assert caught.value.details["method"] == "peak_analysis"


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_results_survive_copy_and_pickle_and_export_strict_json(example):
    results = [
        api.run_simple(example, **RIDGE),
        api.run_bayesian(example, **RIDGE, **FAST_BAYES),
        api.run_peak_analysis(example, cv_type="custom"),
    ]
    for result in results:
        for clone in (copy.deepcopy(result), pickle.loads(pickle.dumps(result))):
            assert type(clone) is type(result)
            np.testing.assert_array_equal(clone.options.as_kwargs()["lambda_interval"], (1e-8, 1e2))
        metadata = export_metadata(result)
        assert metadata["method"] == result.method and metadata["lambda"] > 0.0
        json.dumps(metadata, allow_nan=False)


@pytest.mark.parametrize("data_used", DATA_USED_OPTIONS)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_bayesian_run_samples_the_conditional_posterior_of_the_simple_run(data_used):
    simple = api.run_simple(make_entry(), **RIDGE, data_used=data_used)
    options = {**RIDGE, "data_used": data_used, "NMC_sample": 30, "burn_in": 10, "n_chains": 2, "seed": 7}

    first = api.run_bayesian(make_entry(), **options)
    result = api.run_bayesian(make_entry(), **options)

    assert isinstance(result, BayesianResult) and result.simple.lambda_value == pytest.approx(0.25)
    np.testing.assert_allclose(result.simple.mu, simple.mu)
    # The series L/R are held at their MAP values: Gaussian conditioning on x_map[:N_RL].
    S, F = slice(simple.N_RL, None), slice(0, simple.N_RL)
    np.testing.assert_allclose(result.Sigma_inv_gamma, simple.Sigma_inv[S, S])
    linear = simple.mu_numerator[S] - simple.Sigma_inv[S, F] @ simple.x_map[F]
    np.testing.assert_allclose(
        result.Sigma_inv_gamma @ result.mu_gamma, linear, rtol=1e-8, atol=1e-8 * np.abs(linear).max()
    )
    np.testing.assert_allclose(simple.x_map[S], simple.x)
    np.testing.assert_allclose(result.Sigma_gamma @ result.Sigma_inv_gamma, np.eye(simple.x.size), atol=1e-8)
    assert result.Xs_gamma_chains.shape == (2, simple.x.size, 30) and np.all(result.Xs_gamma_chains >= 0.0)
    assert np.all(result.lower_bound <= result.upper_bound)
    np.testing.assert_array_equal(result.Xs_gamma_chains, first.Xs_gamma_chains)
    np.testing.assert_array_equal(result.lower_bound, first.lower_bound)


def test_every_result_names_its_ridge_result(example):
    simple = api.run_simple(example, cv_type="custom")
    assert simple.ridge is simple
    with expected_warnings(*FEW_DRAWS["required"], allowed=FEW_DRAWS["allowed"]):
        assert api.run_bayesian(example, cv_type="custom", **FAST_BAYES).ridge.method == "simple"
    assert api.run_bht_consistency(example, rbf_type="PWL").ridge is None


@pytest.mark.parametrize("data_used", DATA_USED_OPTIONS)
@pytest.mark.parametrize("shape_control", ["FWHM Coefficient", "Shape Factor"])
def test_simple_run_accepts_the_gui_option_strings(data_used, shape_control):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = api.run_simple(
            make_entry(), data_used=data_used, cv_type="custom", reg_param=1e-3, shape_control=shape_control, coeff=2.0
        )
    assert result.method == "simple" and result.lambda_value == pytest.approx(1e-3) and np.all(result.x >= -1e-10)


def test_simple_run_forwards_the_interval_expansion_to_the_selector(example):
    with pytest.warns(RuntimeWarning):
        result = api.run_simple(
            example,
            rbf_type="PWL",
            lambda_interval=(1e-12, 1e-11),
            adaptive_lambda_interval=True,
            lambda_expansion_factor=10.0,
            lambda_max_expansions=2,
        )
    selection = result.lambda_selection
    assert selection.at_boundary and selection.grid[-1] == pytest.approx(1e-9)
    assert result.lambda_value == selection.lambda_
    assert abs(np.log(selection.lambda_ / 1e-9)) <= brent_resolution(np.log(1e-9))
