#!/usr/bin/env python3
"""Reference band of tests/test_legacy_equivalence.py from the HMC sampler of ../pyDRTtools_legacy.

It samples the current 1ZARC Bayesian target with the legacy ``HMC.generate_tmg`` (20,000 retained
draws) and saves the band and its Monte Carlo standard errors to tests/golden/legacy/hmc_band_1ZARC.npz.
The runs use the legacy collocation grid ``1/f`` (``options.LEGACY_GRID``), the default of the legacy code.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT.parent / "pyDRTtools_legacy"
OUT = ROOT / "tests" / "golden" / "legacy"
# Sample this tree, never an installed copy.
sys.path.insert(0, str(ROOT))


def hmc_band(draws=20_000, burn_in=501):
    """Save the legacy-HMC credible band of the current 1ZARC target (GCV ridge)."""
    import importlib
    import types

    from pyDRTtools import api, bayesian
    from pyDRTtools.options import LEGACY_GRID, BayesianOptions

    simple = api.run_simple(ROOT / "pyDRTtools" / "example_data" / "1ZARC.csv", cv_type="GCV", **LEGACY_GRID)
    Q, r, x0 = bayesian._sampling_target(simple)
    mu = np.linalg.solve(Q, r)
    package = types.ModuleType("legacy_pyDRTtools")  # skip the legacy __init__, which imports the GUI
    package.__path__ = [str(LEGACY / "pyDRTtools")]
    sys.modules[package.__name__] = package
    legacy_hmc = importlib.import_module("legacy_pyDRTtools.HMC")
    np.random.seed(0)
    covariance = np.linalg.inv(Q)
    d = mu.size
    with contextlib.redirect_stdout(io.StringIO()):
        Xs = legacy_hmc.generate_tmg(
            np.eye(d), np.finfo(float).eps * np.ones(d), 0.5 * (covariance + covariance.T), mu, x0, L=draws + burn_in
        )
    options = BayesianOptions(
        cv_type="GCV", NMC_sample=draws + burn_in, burn_in=burn_in, credible_level=0.99, **LEGACY_GRID
    )
    tau, band = bayesian._bands(simple, Xs[None], options)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "hmc_band_1ZARC.npz", tau=tau, **{k: band[k] for k in ("lower", "upper", "lower_se", "upper_se")})


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    warnings.simplefilter("ignore")
    hmc_band()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
