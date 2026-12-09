#!/usr/bin/env python3
"""Generate deterministic synthetic EIS data for the local pyDRTtools tutorial.

The generated spectra use circuits of the form

    Z(f) = R_inf + sum_k R_k / (1 + (j 2*pi*f*tau_k)**phi_k) + j 2*pi*f*L

The third CSV column is the signed imaginary part Z''; capacitive arcs are
therefore negative.  The corresponding reader call is
``EIS_object.from_file(path)`` or ``EIS_object.from_file(path, imaginary="Zpp")``.

Run from the repository root with

    python tutorial/generate_artificial_eis_data.py

or from inside ``tutorial/`` with

    python generate_artificial_eis_data.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "pyDRTtools" / "example_data"
# Spectra shipped with the package as its bundled example; written there, not duplicated here.
PACKAGED = {"1ZARC.csv"}


@dataclass(frozen=True)
class ZARCElement:
    """Parameters for one ZARC/Cole-Cole element."""

    name: str
    R_ct_ohm: float
    tau_s: float
    phi: float


@dataclass(frozen=True)
class SpectrumDefinition:
    """Ground truth for one generated spectrum."""

    filename: str
    label: str
    R_inf_ohm: float
    elements: tuple[ZARCElement, ...]
    inductance_H: float = 0.0
    noise_sigma_ohm: float = 0.0
    seed: int | None = None


def zarc_impedance(freq_hz: np.ndarray, element: ZARCElement) -> np.ndarray:
    """Return the complex impedance of one ZARC element."""

    omega_tau = 2.0 * np.pi * freq_hz * element.tau_s
    return element.R_ct_ohm / (1.0 + (1j * omega_tau) ** element.phi)


def circuit_impedance(freq_hz: np.ndarray, definition: SpectrumDefinition) -> np.ndarray:
    """Return the exact circuit impedance for a spectrum definition."""

    z = np.full(freq_hz.shape, definition.R_inf_ohm, dtype=complex)
    for element in definition.elements:
        z += zarc_impedance(freq_hz, element)
    if definition.inductance_H:
        z += 1j * 2.0 * np.pi * freq_hz * definition.inductance_H
    return z


def add_complex_white_noise(z: np.ndarray, sigma_ohm: float, seed: int | None) -> np.ndarray:
    """Add independent real/imaginary Gaussian noise in ohms."""

    if sigma_ohm <= 0.0:
        return z.copy()
    rng = np.random.default_rng(seed)
    return z + sigma_ohm * (rng.normal(size=z.size) + 1j * rng.normal(size=z.size))


def write_spectrum(path: Path, freq_hz: np.ndarray, z: np.ndarray) -> None:
    """Write a pyDRTtools-readable CSV with no pandas index column."""

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "Freq": freq_hz,
            "Real": np.real(z),
            "Imag": np.imag(z),
        }
    ).to_csv(path, index=False)


def default_definitions(noise_sigma_ohm: float, seed: int) -> list[SpectrumDefinition]:
    """Return the default one-ZARC and two-ZARC tutorial data set."""

    definitions: list[SpectrumDefinition] = [
        SpectrumDefinition(
            filename="1ZARC_exact.csv",
            label="single ZARC, noiseless reference",
            R_inf_ohm=10.0,
            elements=(ZARCElement("ZARC_1", R_ct_ohm=50.0, tau_s=0.1, phi=0.8),),
            noise_sigma_ohm=0.0,
            seed=None,
        ),
        SpectrumDefinition(
            filename="1ZARC.csv",
            label="single ZARC, noisy",
            R_inf_ohm=10.0,
            elements=(ZARCElement("ZARC_1", R_ct_ohm=50.0, tau_s=0.1, phi=0.8),),
            noise_sigma_ohm=noise_sigma_ohm,
            seed=seed,
        ),
    ]

    for n, R_ct_1 in enumerate([5.0, 15.0, 25.0, 35.0, 45.0, 55.0]):
        definitions.append(
            SpectrumDefinition(
                filename=f"2ZARC{n}.csv",
                label=f"two ZARCs, slow resistance {R_ct_1:.0f} ohm",
                R_inf_ohm=10.0,
                elements=(
                    ZARCElement("slow_ZARC", R_ct_ohm=R_ct_1, tau_s=0.1, phi=0.8),
                    ZARCElement("fast_ZARC", R_ct_ohm=50.0, tau_s=1.0e-4, phi=0.8),
                ),
                noise_sigma_ohm=noise_sigma_ohm,
                seed=seed + n + 1,
            )
        )

    return definitions


def metadata_record(definition: SpectrumDefinition, freq_hz: np.ndarray) -> dict:
    record = asdict(definition)
    record["R_pol_ohm"] = float(sum(element.R_ct_ohm for element in definition.elements))
    record["expected_tau_peaks_s"] = [float(element.tau_s) for element in definition.elements]
    record["frequency_min_hz"] = float(freq_hz.min())
    record["frequency_max_hz"] = float(freq_hz.max())
    record["n_frequencies"] = int(freq_hz.size)
    return record


def generate_data(
    output_dir: Path,
    *,
    log_freq_min: float = -2.0,
    log_freq_max: float = 6.0,
    points_per_decade: int = 10,
    noise_sigma_ohm: float = 0.05,
    seed: int = 12129,
    example_dir: Path | None = None,
) -> dict:
    """Generate all tutorial spectra and return the metadata dictionary.

    Spectra in ``PACKAGED`` go to ``example_dir`` (default ``output_dir``). A truth file is written only
    when no identical noiseless spectrum exists; otherwise ``truth_filename``
    names that spectrum.
    """

    n_freqs = points_per_decade * int(log_freq_max - log_freq_min) + 1
    freq_hz = np.logspace(log_freq_min, log_freq_max, num=n_freqs, endpoint=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    spectra_metadata = []
    truth_files: dict[bytes, str] = {}
    for definition in default_definitions(noise_sigma_ohm=noise_sigma_ohm, seed=seed):
        z_exact = circuit_impedance(freq_hz, definition)
        z_observed = add_complex_white_noise(z_exact, definition.noise_sigma_ohm, definition.seed)
        target_dir = example_dir if example_dir is not None and definition.filename in PACKAGED else output_dir
        write_spectrum(target_dir / definition.filename, freq_hz, z_observed)
        key = z_exact.tobytes()
        if definition.noise_sigma_ohm == 0.0:
            truth_files.setdefault(key, definition.filename)
        if key not in truth_files:
            truth_files[key] = definition.filename.replace(".csv", "_truth.csv")
            write_spectrum(output_dir / truth_files[key], freq_hz, z_exact)
        record = metadata_record(definition, freq_hz)
        record["truth_filename"] = truth_files[key]
        spectra_metadata.append(record)

    metadata = {
        "description": "Synthetic pyDRTtools tutorial data. Imag is signed Z''; capacitive values are negative.",
        "formula": "Z = R_inf + sum_k R_k/(1 + (j*2*pi*f*tau_k)**phi_k) + j*2*pi*f*L",
        "tau_grid_convention": "pyDRTtools uses tau = 1/frequency for collocation; impedance formulas use omega = 2*pi*frequency.",
        "seed_base": seed,
        "noise_sigma_ohm_default": noise_sigma_ohm,
        "spectra": spectra_metadata,
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata


def make_preview_plot(output_path: Path, paths: Iterable[Path]) -> None:
    """Create a small Nyquist preview plot for the generated spectra."""

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for path in paths:
        df = pd.read_csv(path)
        ax.plot(df["Real"], -df["Imag"], marker="o", markersize=3, linewidth=1, label=path.name)
    ax.set_xlabel("Z' / ohm")
    ax.set_ylabel("-Z'' / ohm")
    ax.set_title("Synthetic tutorial EIS spectra")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic pyDRTtools tutorial EIS data.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory for generated CSV and metadata files.",
    )
    parser.add_argument("--noise-sigma-ohm", type=float, default=0.05, help="Gaussian noise sigma in ohms.")
    parser.add_argument("--seed", type=int, default=12129, help="Base random seed.")
    parser.add_argument("--points-per-decade", type=int, default=10, help="Frequency density.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Only the default tutorial run refreshes the packaged example spectrum.
    example_dir = EXAMPLE_DIR if args.output_dir.resolve() == DATA_DIR else args.output_dir
    metadata = generate_data(
        args.output_dir,
        example_dir=example_dir,
        noise_sigma_ohm=args.noise_sigma_ohm,
        seed=args.seed,
        points_per_decade=args.points_per_decade,
    )
    make_preview_plot(
        Path(__file__).resolve().parent / "figs" / "synthetic_data_preview.png",
        [example_dir / "1ZARC.csv", args.output_dir / "2ZARC0.csv", args.output_dir / "2ZARC5.csv"],
    )
    print(f"Wrote {len(metadata['spectra'])} spectra to {args.output_dir}")
    print(f"Metadata: {args.output_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
