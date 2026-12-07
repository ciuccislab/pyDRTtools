# pyDRTtools

pyDRTtools recovers the distribution of relaxation times (DRT) `gamma` from
electrochemical impedance spectroscopy (EIS) data by regularized regression on
a basis of radial basis functions (RBFs) or piecewise-linear functions. The
impedance model is on [Tau and sign conventions](methods/tau-convention.md).

![Recovered and exact DRTs of three two-ZARC spectra from the tutorial](figures/two_zarc_recovery.png)

| Task | Run | Page |
| --- | --- | --- |
| DRT with automatic λ | `run_simple`, GUI **Simple DRT** | [Lambda selection](methods/lambda-selection.md) |
| DRT with a credible band | `run_bayesian`, GUI **Bayesian DRT** | [Bayesian credible bands](methods/bayesian.md) |
| Kramers-Kronig consistency | `run_bht_consistency`, GUI **Hilbert Transform** | [BHT](methods/bht.md) |
| Gaussian peaks of the DRT | `run_peak_analysis`, GUI **Peak Fit** | [Peak analysis](methods/peaks.md) |
| Many files at once | `run_batch`, `export_batch`, `pyDRTtools batch` | [User guide](user-guide.md#batches-and-the-command-line) |

## Where to start

- [Installation](installation.md), then the [quick start](quickstart.md).
- The [user guide](user-guide.md) walks through the GUI, the Python API and
  the command line. The methods pages also cover
  [bases and shape control](methods/rbf.md) and [input checks](methods/pretreatment.md);
  the [API reference](api-reference.md) is generated from the docstrings.
- Users of 0.2 or 2.3 should read [migrating to 2.4](migration.md).
- Users of MATLAB DRTtools: [pyDRTtools and DRTtools](user-guide.md#pydrttools-and-drttools)
  lists what the two tools share and where they differ by design.
- The tutorial notebook `tutorial/tutorial-pyDRTtools.ipynb` in the source
  repository recovers known synthetic DRTs step by step and analyses a
  measured battery spectrum; one cell sets the options its examples share.
