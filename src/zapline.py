import json
from time import perf_counter
from importlib.metadata import version

import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mne_denoise.zapline import ZapLine

from src.config import RESULTS_DIR, REPRESENTATIVE_SUBJECT
from src.spectral_analysis import compute_psd, to_db

from src.spectrum_interpolation import (
    get_denoising_frequencies,
    HALF_WIDTH
)


# Start conservatively with one noise component per frequency.
# We can investigate other values during parameter sensitivity analysis.
N_COMPONENTS = 1

# Only target the specified frequency during each ZapLine pass.
# Otherwise ZapLine may also remove harmonics that we did not select.
N_HARMONICS = 1

NFFT = 4800


def apply_zapline(raw, targets, n_components=N_COMPONENTS):
    # Work on a copy of the HFC baseline, just like spectrum
    # interpolation, so the two methods remain independent.
    cleaned = raw.copy()

    picks = mne.pick_types(
        cleaned.info,
        meg="mag",
        exclude="bads"
    )

    sfreq = cleaned.info["sfreq"]

    # ZapLine needs the channels together because it identifies
    # spatial patterns of interference across the sensor array.
    data = cleaned.get_data(picks=picks)

    # Convert Tesla to femtoTesla for numerical calculations.
    # We convert back to Tesla before returning the cleaned signal.
    data *= 1e15

    for target in targets:

        print(f"Applying ZapLine at {target} Hz")

        # Standard ZapLine uses a fixed number of components
        # and a global fit across the recording.
        model = ZapLine(
            sfreq=sfreq,
            line_freq=float(target),
            n_select=n_components,
            n_harmonics=N_HARMONICS,
            nfft=NFFT,
            adaptive=False
        )

        data = model.fit_transform(data)

        if not np.all(np.isfinite(data)):
            raise ValueError(
                f"Non-finite values after ZapLine at {target} Hz"
            )

    # Put the corrected magnetometer signals back into the Raw object.
    # Trigger channels, bad channels and metadata remain unchanged.
    cleaned[picks, :] = data * 1e-15

    return cleaned


def plot_comparison(before, after, targets, path):
    # Use the same PSD and shielding calculations as Method A.
    # The shielding calculation follows the MNE OPM tutorial.
    freqs = before.freqs

    power_before = before.get_data().mean(axis=0)
    power_after = after.get_data().mean(axis=0)

    shielding = to_db(power_before) - to_db(power_after)

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 8),
        sharex=True
    )

    axes[0].semilogy(
        freqs,
        power_before * 1e30,
        label="HFC baseline"
    )

    axes[0].semilogy(
        freqs,
        power_after * 1e30,
        label="ZapLine"
    )

    axes[0].set_ylabel("PSD (fT²/Hz)")
    axes[0].set_title("Standard ZapLine")
    axes[0].legend()

    axes[1].plot(freqs, shielding)
    axes[1].axhline(0, color="gray", linestyle="--")
    axes[1].set_ylabel("Shielding (dB)")
    axes[1].set_xlabel("Frequency (Hz)")

    # Highlight the bands used to measure attenuation.
    # Unlike interpolation, ZapLine does not have a strict
    # rectangular frequency mask.
    for ax in axes:
        for target in targets:
            ax.axvspan(
                target - HALF_WIDTH,
                target + HALF_WIDTH,
                color="gray",
                alpha=0.15
            )

        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    # Load the inventory generated during Objective 1.
    inventory = pd.read_csv(
        RESULTS_DIR / "recording_inventory.csv"
    )

    output_dir = RESULTS_DIR / "denoising" / "zapline"
    output_dir.mkdir(parents=True, exist_ok=True)

    measurements = []
    processing_log = []

    for recording in inventory["recording"]:

        print(f"\nProcessing: {recording}")

        # Start from HFC, not from the interpolated recording.
        baseline_path = (
            RESULTS_DIR / recording / "hfc_raw.fif"
        )

        raw = mne.io.read_raw_fif(
            baseline_path,
            preload=True
        )

        targets = get_denoising_frequencies(recording)

        print("Target frequencies:", targets)

        psd_before = compute_psd(raw)

        # Only measure the time spent on the denoising method,
        # excluding file loading, plotting and PSD calculations.
        start = perf_counter()

        cleaned = apply_zapline(raw, targets)

        runtime = perf_counter() - start

        psd_after = compute_psd(cleaned)

        # Make sure we are comparing identical channels
        # and frequency bins before calculating attenuation.
        if (
            psd_before.ch_names != psd_after.ch_names
            or not np.array_equal(
                psd_before.freqs,
                psd_after.freqs
            )
        ):
            raise ValueError("PSD channels or frequencies do not match.")

        power_before = psd_before.get_data().mean(axis=0)
        power_after = psd_after.get_data().mean(axis=0)

        freqs = psd_before.freqs

        # Use the same measurement bands as spectrum interpolation
        # so the attenuation results are directly comparable.
        for target in targets:

            band = (
                np.abs(freqs - target) <= HALF_WIDTH
            )

            before = power_before[band].mean()
            after = power_after[band].mean()

            attenuation = float(
                to_db(before) - to_db(after)
            )

            measurements.append({
                "recording": recording,
                "frequency_hz": target,
                "before_fT2_per_Hz": before * 1e30,
                "after_fT2_per_Hz": after * 1e30,
                "attenuation_db": attenuation
            })

            print(
                f"{target} Hz: "
                f"{attenuation:.2f} dB attenuation"
            )

        # Save the ZapLine result separately from the other methods.
        recording_dir = output_dir / recording
        recording_dir.mkdir(parents=True, exist_ok=True)

        cleaned.save(
            recording_dir / "zapline_raw.fif",
            overwrite=True
        )

        # Generate the same representative figure as Method A.
        if REPRESENTATIVE_SUBJECT in recording:
            plot_comparison(
                psd_before,
                psd_after,
                targets,
                output_dir / "psd_comparison.png"
            )

        processing_log.append({
            "recording": recording,
            "targets_hz": targets,
            "runtime_sec": runtime,
            "bad_channels": raw.info["bads"]
        })

        print(f"Denoising runtime: {runtime:.2f} seconds")

        # Release large recordings before moving to the next one.
        del raw, cleaned, psd_before, psd_after

    pd.DataFrame(measurements).to_csv(
        output_dir / "attenuation.csv",
        index=False
    )

    # Record the exact implementation and parameters for the report.
    log = {
        "method": "ZapLine",
        "reference": "de Cheveigne (2020)",
        "implementation": "mne_denoise.zapline.ZapLine",
        "adaptive": False,
        "n_components_per_target": N_COMPONENTS,
        "n_harmonics": N_HARMONICS,
        "nfft": NFFT,
        "evaluation_half_width_hz": HALF_WIDTH,
        "versions": {
            package: version(package)
            for package in [
                "mne",
                "mne-denoise",
                "numpy",
                "scipy"
            ]
        },
        "recordings": processing_log
    }

    with open(output_dir / "processing_log.json", "w") as file:
        json.dump(log, file, indent=4)

    print("\nZapLine completed.")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    main()