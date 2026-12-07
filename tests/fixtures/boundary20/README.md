# Boundary20 spectra

The 20 synthetic spectra of the Boundary20 study (24 November 2026), a tester's
review of targets near and past the fast end of the collocation grid. Each is
a sum of ideal RC elements,

    Z(f) = R_inf + sum_k R_k / (1 + j 2 pi f tau_k),   R_inf = 2 Ohm,

on log-spaced frequencies from `f_max_Hz` down to `f_min_Hz` (100 kHz to 1 Hz,
101 points except C15 with 31 and C16 with 151).

- `cases.json`: the circuit of each case, reduced from the study's data pack
  to what the tests use: `id`, `label`, `R_inf_ohm`, `components` (`R_ohm`,
  `tau_s`), `f_min_Hz`, `f_max_Hz`, `n_points`, `noise_sd_per_component_ohm`
  and `target_index` (the component the case is about).
- `C12.csv`, `C13.csv`, `C14.csv`: byte-for-byte copies of the three noisy
  spectra of the pack (C10 with noise of SD 0.001, 0.005 and 0.02 Ohm on the
  real and on the imaginary part); their noise cannot be regenerated bit for
  bit. Columns `freq_Hz,Zreal_ohm,Zimag_ohm`, imaginary part signed.

The other 17 spectra are noise-free and `tests/boundary20.py` regenerates them
from `cases.json`; they agree with the CSV files of the pack to 3e-16
relative.
