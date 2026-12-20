# Quick start

The examples use the spectrum bundled with the package: one ZARC element with
`R_inf` = 10 Ω, `R_pol` = 50 Ω, `tau` = 0.1 s, `phi` = 0.8 and a little noise.

## The GUI

Run `pyDRTtools`, click **Import**, choose a CSV, TXT or ZPlot `.z` file, pick the
options on the left and click **Simple DRT** in the **Run** box. The
[user guide](user-guide.md#the-gui) describes every control.

## Load a spectrum

```python
import numpy as np
from pyDRTtools import EIS_object, example_eis_path, load_eis_file

eis = load_eis_file(example_eis_path())        # CSV or whitespace-separated TXT
print(eis.freq.shape, eis.Z_prime[:2], eis.Z_double_prime[:2])

# From arrays: frequency in Hz, Z' and signed Z'' in Ohm.
freq = np.logspace(5, -2, 50)
z = 10 + 50 / (1 + (2j * np.pi * freq * 0.1) ** 0.8)
eis_from_arrays = EIS_object(freq, z.real, z.imag)
```

The third column must hold the signed `Z''`; for a file that stores `-Z''`,
see [Input files](user-guide.md#input-files).

## Recover the DRT

```python
from pyDRTtools import RidgeOptions, example_eis_path, load_eis_file, run_simple

eis = load_eis_file(example_eis_path())
options = RidgeOptions(rbf_type="Gaussian", der_used="1st order", cv_type="mGCV")
result = run_simple(eis, options)
print(result.lambda_selection.effective_method, result.lambda_value, result.resistance)

# Keywords override fields of the options object.
fixed = run_simple(eis, options, cv_type="custom", reg_param=1e-3)
peak_tau = fixed.out_tau[fixed.gamma.argmax()]
print(f"peak at tau = {peak_tau:.3g} s")
```

## Plot and export

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyDRTtools import example_eis_path, run_simple
from pyDRTtools.io import export_drt, export_eis, export_figure
from pyDRTtools.plotting import plot_drt, plot_nyquist

result = run_simple(example_eis_path())
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
plot_nyquist(left, result)
plot_drt(right, result)
export_figure(fig, "drt.png", result)
export_drt(result, "drt.csv")        # metadata rows, then the table L, R, tau, gamma
export_eis(result, "eis_fit.csv")    # metadata rows, then freq, the fitted Z', Z'' and their residuals
```

Both tables start with key/value metadata rows (the series L and R, the shape
factor and the λ selection in `drt.csv`, where the `L` row also says whether L
was fitted and the `R` row gives the impedance unit); the header line of `drt.csv` is
`L,R,tau,gamma` and that of `eis_fit.csv` is
`freq,mu_Z_re,mu_Z_im,Z_re_res,Z_im_res`. Each export also writes a
`.metadata.json` sidecar, see [Export](user-guide.md#the-gui).

## Next steps

- [What a result holds](user-guide.md#scripting) and the other run functions.
- [Bayesian credible bands](methods/bayesian.md) with `run_bayesian`.
- [Kramers-Kronig consistency](methods/bht.md) with `run_bht_consistency`.
- [Batches and the command line](user-guide.md#batches-and-the-command-line).
