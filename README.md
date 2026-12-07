# pyDRTtools

pyDRTtools recovers the distribution of relaxation times (DRT) from
electrochemical impedance spectroscopy (EIS) data. It is the Python version
of DRTtools and offers:

- ridge (Tikhonov) DRT recovery with radial-basis-function or piecewise-linear
  discretisation;
- automatic selection of the regularization parameter λ (GCV, mGCV, rGCV,
  L-curve, re-im, k-fold, blocked k-fold);
- Bayesian credible bands from exact truncated-Gaussian Hamiltonian Monte Carlo
  with several chains, R-hat and effective sample sizes;
- Kramers-Kronig consistency scores with the Bayesian Hilbert transform (BHT);
- Gaussian peak analysis of the recovered DRT;
- diagnostics that say when the collocation grid cuts off a process and
  which DRT peaks move with λ;
- a desktop GUI, a headless Python API and a batch command line.

![DRT recovered from the bundled example spectrum, with its 99% credible band](https://raw.githubusercontent.com/ciuccislab/pyDRTtools/master/docs/figures/bayesian_band.png)

## Install

pyDRTtools needs Python 3.12 to 3.14. The GUI (PyQt5 and Matplotlib) is an
optional extra. From a source checkout or an unpacked source archive, in the
folder that contains `pyproject.toml`:

```bash
python -m pip install ".[gui]"   # GUI and scripting
python -m pip install .          # headless scripting only
```

From PyPI, `python -m pip install "pyDRTtools[gui]"` installs the newest
published version: that is 0.2 until a 2.x release is published there, and on a
Python older than 3.12. See [Installation](https://github.com/ciuccislab/pyDRTtools/blob/master/docs/installation.md) for
Conda and the Windows installer.

## Quick start

Start the GUI with

```bash
pyDRTtools
```

or script a run on the bundled example spectrum (one ZARC element, `tau` = 0.1 s):

```python
from pyDRTtools import example_eis_path, load_eis_file, run_simple

eis = load_eis_file(example_eis_path())        # a CSV or TXT file
result = run_simple(eis, rbf_type="Gaussian", der_used="1st order")
print(f"lambda = {result.lambda_value:.3g}, R_inf = {result.resistance:.2f} Ohm")
print(result.out_tau.shape, result.gamma.shape)
```

## Documentation

The [documentation](https://ciuccislab.github.io/pyDRTtools/) covers the [quick start](https://github.com/ciuccislab/pyDRTtools/blob/master/docs/quickstart.md),
the [user guide](https://github.com/ciuccislab/pyDRTtools/blob/master/docs/user-guide.md) for the GUI, scripting and the `pyDRTtools batch`
command line, the [methods](https://github.com/ciuccislab/pyDRTtools/blob/master/docs/methods/tau-convention.md) (with the run times of
[Bayesian credible bands](https://github.com/ciuccislab/pyDRTtools/blob/master/docs/methods/bayesian.md)), the
[API reference](https://ciuccislab.github.io/pyDRTtools/api-reference/) and
[migrating to 2.4](https://github.com/ciuccislab/pyDRTtools/blob/master/docs/migration.md): 2.4 removes `pyDRTtools.runs`
(`simple_run`, `Bayesian_run`, `BHT_run`, `peak_analysis`) and the result
attributes of `EIS_object`, and the helper modules of 0.2 (`basics`, `HMC`, …)
have moved. The
[tutorial notebook](https://github.com/ciuccislab/pyDRTtools/blob/master/tutorial/tutorial-pyDRTtools.ipynb) recovers known
synthetic DRTs step by step. Changes are listed in the [changelog](https://github.com/ciuccislab/pyDRTtools/blob/master/CHANGELOG.md);
[contributing](https://github.com/ciuccislab/pyDRTtools/blob/master/docs/contributing.md) explains how to run the checks.
The [user manual (PDF)](https://github.com/ciuccislab/pyDRTtools/blob/master/manual/pyDRTtools_User_Manual.pdf) walks through the GUI with screenshots.

Users of MATLAB DRTtools: [pyDRTtools and DRTtools](https://github.com/ciuccislab/pyDRTtools/blob/master/docs/user-guide.md#pydrttools-and-drttools) lists what the two tools share and where they differ by design.

To report a problem, include the output of `python -m pyDRTtools --about`.

## How to cite

[CITATION.cff](https://github.com/ciuccislab/pyDRTtools/blob/master/CITATION.cff) describes the software (title, version and authors) and
names the 2015 article on radial basis functions, the first entry below, as
the preferred citation. Please cite that article, the version of pyDRTtools
you used, and the papers behind the methods you use:

- DRT by radial basis functions (all runs): T. H. Wan, M. Saccoccio, C. Chen,
  F. Ciucci, *Electrochimica Acta* 184 (2015) 483-499,
  [doi:10.1016/j.electacta.2015.09.097](https://doi.org/10.1016/j.electacta.2015.09.097).
- Ridge regression and its regularization: M. Saccoccio, T. H. Wan, C. Chen,
  F. Ciucci, *Electrochimica Acta* 147 (2014) 470-482,
  [doi:10.1016/j.electacta.2014.09.058](https://doi.org/10.1016/j.electacta.2014.09.058).
- Selecting λ: A. Maradesa, B. Py, T. H. Wan, M. B. Effat, F. Ciucci,
  *J. Electrochem. Soc.* 170 (2023) 030502,
  [doi:10.1149/1945-7111/acbca4](https://doi.org/10.1149/1945-7111/acbca4).
- Bayesian credible bands: F. Ciucci, C. Chen, *Electrochimica Acta* 167
  (2015) 439-454,
  [doi:10.1016/j.electacta.2015.03.123](https://doi.org/10.1016/j.electacta.2015.03.123);
  M. B. Effat, F. Ciucci, *Electrochimica Acta* 247 (2017) 1117-1129,
  [doi:10.1016/j.electacta.2017.07.050](https://doi.org/10.1016/j.electacta.2017.07.050).
- BHT consistency scores: J. Liu, T. H. Wan, F. Ciucci, *Electrochimica Acta*
  357 (2020) 136864,
  [doi:10.1016/j.electacta.2020.136864](https://doi.org/10.1016/j.electacta.2020.136864).

Related reading: F. Ciucci, *Curr. Opin. Electrochem.* 13 (2019) 132-139
(modeling EIS); F. Ciucci, *J. Electrochem. Soc.* 167 (2020) 126503 (Gaussian
process Hilbert transform); J. Liu, F. Ciucci, *Electrochimica Acta* 331
(2020) 135316 (Gaussian process DRT) and *J. Electrochem. Soc.* 167 (2020)
026506 (deep-prior DRT).

## License and support

MIT license. Questions: francesco.ciucci@uni-bayreuth.de.
