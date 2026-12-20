"""Monte Carlo of the inductive-tail warning (U2): cells, seeded draws and the counts the tests assert.

The spectrum is that of the inductive-tail checks: 0.8 Ohm in series with a ZARC (3 Ohm, 0.02 s, exponent 0.8) and
a series inductance L, from ``f_max`` down to 0.01 Hz, with multiplicative Gaussian noise on both channels. A cell is
(points per decade, ``f_max``, L, noise). Besides L = 0, 0.2, 2 and 20 uH, each grid has the inductances whose
noise-free bound ``||max(Z'', 0)|| / ||Z||`` is 5, 5.25, 5.5, 6, 6.5 and 7 %: the warning must catch every tail whose
noise-free bound is at least 5 %.

The threshold was fixed on the draws of ``FIT_SEED`` (and on those of the acceptance script, seed 12345, where it
was first looked at); the tests count on the disjoint draws of ``TEST_SEED``. A first threshold of 5 % was tested
on ``FIRST_TEST_SEED`` and missed up to 7.25 % of the draws at a noise-free bound of 5 % (3 % noise): noise lowered
the bound by up to 0.43 points there (0.35 on ``FIT_SEED``, 0.42 on ``TEST_SEED``), and it can raise it as well.
The threshold was then lowered to 4 % on the draws of ``FIT_SEED`` alone, and
``FIRST_TEST_SEED``, no longer out of sample, was replaced by ``TEST_SEED``. Each cell draws from its own child of
``numpy.random.SeedSequence(seed)``, so a cell's draws do not depend on the other cells.

Run as a script for the table of every cell: ``python tests/inductive_bound.py [--seed N] [--draws N]``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from pyDRTtools import api
from pyDRTtools.pretreatment import INDUCTIVE_BOUND_THRESHOLD, unmodelled_inductive_tail_message

FIT_SEED, FIRST_TEST_SEED, TEST_SEED = 20261214, 20261215, 20261216
# 0 of 381 draws bounds a rate below 1 % at 95 % confidence (Wilson); 400 draws per cell leave a margin.
TEST_DRAWS = 400
POINTS_PER_DECADE, TOP_FREQUENCIES, NOISES = (10, 20), (1e5, 1e6), (0.001, 0.01, 0.03)
INDUCTANCES = (0.0, 0.2e-6, 2e-6, 20e-6)
CLEAN_BOUNDS = (0.05, 0.0525, 0.055, 0.06, 0.065, 0.07)


def spectrum(points, f_max, inductance):
    """Frequencies from ``f_max`` down to 0.01 Hz and the noise-free impedance of the circuit."""
    freq = np.logspace(np.log10(f_max), -2.0, points)
    return freq, 0.8 + 3.0 / (1.0 + (2j * np.pi * freq * 0.02) ** 0.8) + 2j * np.pi * freq * inductance


def positive_imaginary_bound(z_real, z_imag):
    """``||max(Z'', 0)|| / ||Z||``, computed here independently of pyDRTtools."""
    z_real, z_imag = np.asarray(z_real, float), np.asarray(z_imag, float)
    return float(np.linalg.norm(np.maximum(z_imag, 0.0)) / np.linalg.norm(np.hypot(z_real, z_imag)))


def inductance_for_bound(points, f_max, target):
    """The smallest inductance (to 1e-12 relative) whose noise-free bound on this grid is at least ``target``."""
    low, high = 1e-12, 1e-3
    while high / low > 1.0 + 1e-12:
        middle = math.sqrt(low * high)
        z = spectrum(points, f_max, middle)[1]
        if positive_imaginary_bound(z.real, z.imag) < target:
            low = middle
        else:
            high = middle
    return high


@dataclass(frozen=True)
class Cell:
    points_per_decade: int
    f_max: float
    inductance: float
    noise: float
    clean_bound: float


@dataclass(frozen=True)
class CellCount:
    cell: Cell
    draws: int
    flagged: int  # draws for which unmodelled_inductive_tail_message returns a message
    over_threshold: int  # draws whose bound alone reaches INDUCTIVE_BOUND_THRESHOLD


def cells():
    """Every cell, in a fixed order."""
    result = []
    for ppd in POINTS_PER_DECADE:
        for f_max in TOP_FREQUENCIES:
            points = int(round(ppd * (np.log10(f_max) + 2.0))) + 1
            inductances = INDUCTANCES + tuple(inductance_for_bound(points, f_max, b) for b in CLEAN_BOUNDS)
            for inductance in inductances:
                z = spectrum(points, f_max, inductance)[1]
                clean = positive_imaginary_bound(z.real, z.imag)
                result.extend(Cell(ppd, f_max, inductance, noise, clean) for noise in NOISES)
    return result


def count(seed, draws, selected=None):
    """The counts of every cell (or of the cells for which ``selected(cell)`` is true), from the seed's draws."""
    every = cells()
    counts = []
    for cell, sequence in zip(every, np.random.SeedSequence(seed).spawn(len(every))):
        if selected is not None and not selected(cell):
            continue
        rng = np.random.default_rng(sequence)
        points = int(round(cell.points_per_decade * (np.log10(cell.f_max) + 2.0))) + 1
        freq, z = spectrum(points, cell.f_max, cell.inductance)
        flagged = over = 0
        for _ in range(draws):
            noisy = z + cell.noise * np.abs(z) * (rng.standard_normal(points) + 1j * rng.standard_normal(points))
            with warnings.catch_warnings():  # the large inductances make most Z'' positive, which EIS_object notes
                warnings.filterwarnings("ignore", "Most imaginary impedance values are positive", UserWarning)
                entry = api.EIS_object(freq, noisy.real, noisy.imag)
            flagged += unmodelled_inductive_tail_message(entry) is not None
            over += positive_imaginary_bound(entry.Z_prime, entry.Z_double_prime) >= INDUCTIVE_BOUND_THRESHOLD
        counts.append(CellCount(cell, draws, flagged, over))
    return counts


def wilson(k, n, z=1.96):
    """Wilson 95 % interval of a proportion ``k / n``."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Table of the inductive-tail Monte Carlo, one row per cell.")
    parser.add_argument("--seed", type=int, default=TEST_SEED)
    parser.add_argument("--draws", type=int, default=TEST_DRAWS)
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    print(f"seed {args.seed}, {args.draws} draws per cell, threshold {INDUCTIVE_BOUND_THRESHOLD}")
    print("ppd  f_max   L/uH      noise%  clean bound  flagged  bound>=T  rate %  Wilson 95 %")
    for c in count(args.seed, args.draws):
        cell = c.cell
        k = c.draws - c.flagged if cell.inductance > 0.0 else c.flagged
        low, high = wilson(k, c.draws)
        kind = "missed" if cell.inductance > 0.0 else "false"
        print(
            f"{cell.points_per_decade:>3}  {cell.f_max:.0e}  {1e6 * cell.inductance:<9.5g} {100 * cell.noise:>5g}  "
            f"{cell.clean_bound:>11.4f}  {c.flagged:>7}  {c.over_threshold:>8}  {kind} {100 * k / c.draws:5.2f}  "
            f"{100 * low:.2f} to {100 * high:.2f}"
        )


if __name__ == "__main__":
    main()
