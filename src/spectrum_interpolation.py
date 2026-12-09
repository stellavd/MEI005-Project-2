import json
from time import perf_counter
from importlib.metadata import version

import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.fft import rfft, irfft, rfftfreq

from src.config import RESULTS_DIR, REPRESENTATIVE_SUBJECT
from src.spectral_analysis import compute_psd, to_db


# These frequencies were consistently detected after HFC.
# We will use the same main targets when comparing the methods.
DENOISING_FREQS = [50, 150, 227, 250, 277, 350, 450]

# Remove interference within +/- 1 Hz of each target.
HALF_WIDTH = 1.0

# Use another 1 Hz on either side to estimate the replacement amplitude.
NEIGHBOUR_WIDTH = 1.0


def get_denoising_frequencies(recording):
    targets = DENOISING_FREQS.copy()

    # This recording contained particularly strong interference
    # at 204 Hz, which was not common across the dataset.
    if "sub-mns03109" in recording:
        targets.append(204)

    return sorted(targets)


def interpolate_signal(signal, sfreq, targets):
    # Spectrum interpolation following the principle described by
    # Leske and Dalal (2019), using SciPy's Fourier transform.

    spectrum = rfft(signal)
    freqs = rfftfreq(len(signal), d=1 / sfreq)

    original_amplitude = np.abs(spectrum)
    phase = np.angle(spectrum)

    for target in targets:

        lower = target - HALF_WIDTH
        upper = target + HALF_WIDTH

        # Find the Fourier coefficients affected by interference.
        noise_band = (
            (freqs >= lower)
            & (freqs <= upper)
        )

        # Estimate the normal amplitude from neighbouring frequencies.
        neighbours = (
            (
                (freqs >= lower - NEIGHBOUR_WIDTH)
                & (freqs < lower)
            )
            |
            (
                (freqs > upper)
                & (freqs <= upper + NEIGHBOUR_WIDTH)
            )
        )

        if not noise_band.any() or not neighbours.any():
            raise ValueError(f"Cannot interpolate {target} Hz")

        replacement = np.mean(
            original_amplitude[neighbours]
        )

        # Replace the contaminated amplitudes but keep their phases.
        # Everything outside the selected bands stays unchanged.
        spectrum[noise_band] = (
            replacement
            * np.exp(1j * phase[noise_band])
        )

    # Return to the time domain with the original number of samples.
    return irfft(spectrum, n=len(signal))


def apply_spectrum_interpolation(raw, targets):
    # Work on a copy so that the HFC baseline remains untouched.
    cleaned = raw.copy()

    picks = mne.pick_types(
        cleaned.info,
        meg="mag",
        exclude="bads"
    )

    # Process each good magnetometer independently.
    # Bad channels and trigger channels are left unchanged.
    cleaned.apply_function(
        interpolate_signal,
        picks=picks,
        channel_wise=True,
        n_jobs=1,
        sfreq=cleaned.info["sfreq"],
        targets=targets
    )

    return cleaned


def plot_comparison(before, after, targets, path):
    # Reuse the same Welch PSD settings from Objective 1.
    # Average power across the good magnetometers.
    freqs = before.freqs

    power_before = before.get_data().mean(axis=0)
    power_after = after.get_data().mean(axis=0)

    # Shielding factor from the MNE OPM preprocessing tutorial.
    # Positive values mean that spectral power was reduced.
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
        label="Spectrum interpolation"
    )

    axes[0].set_ylabel("PSD (fT²/Hz)")
    axes[0].set_title("Spectrum interpolation")
    axes[0].legend()

    axes[1].plot(freqs, shielding)
    axes[1].axhline(0, color="gray", linestyle="--")
    axes[1].set_ylabel("Shielding (dB)")
    axes[1].set_xlabel("Frequency (Hz)")

    # Mark the frequency bands that we intentionally modified.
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
    # Use the saved HFC recordings instead of repeating Objective 1.
    inventory = pd.read_csv(
        RESULTS_DIR / "recording_inventory.csv"
    )

    output_dir = RESULTS_DIR / "denoising" / "interpolation"
    output_dir.mkdir(parents=True, exist_ok=True)

    measurements = []
    processing_log = []

    for recording in inventory["recording"]:

        print(f"\nProcessing: {recording}")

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

        # Measure the denoising runtime separately from loading,
        # PSD computation, plotting and saving.
        start = perf_counter()

        cleaned = apply_spectrum_interpolation(
            raw, targets
        )

        runtime = perf_counter() - start

        psd_after = compute_psd(cleaned)

        if (
            psd_before.ch_names != psd_after.ch_names
            or not np.array_equal(
                psd_before.freqs, psd_after.freqs
            )
        ):
            raise ValueError("PSD channels or frequencies do not match.")

        power_before = psd_before.get_data().mean(axis=0)
        power_after = psd_after.get_data().mean(axis=0)

        freqs = psd_before.freqs

        # Initial check of how much power was removed from each
        # target band. A more complete comparison will be shared
        # by all four methods in evaluation.py.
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

        # Save the denoised signal separately from the HFC baseline.
        recording_dir = output_dir / recording
        recording_dir.mkdir(parents=True, exist_ok=True)

        cleaned.save(
            recording_dir / "interpolation_raw.fif",
            overwrite=True
        )

        # One representative comparison is enough for the initial test.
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

        del raw, cleaned, psd_before, psd_after

    pd.DataFrame(measurements).to_csv(
        output_dir / "attenuation.csv",
        index=False
    )

    log = {
        "method": "Spectrum interpolation",
        "reference": "Leske and Dalal (2019)",
        "implementation": "Custom SciPy FFT implementation",
        "half_width_hz": HALF_WIDTH,
        "neighbour_width_hz": NEIGHBOUR_WIDTH,
        "versions": {
            package: version(package)
            for package in ["mne", "numpy", "scipy"]
        },
        "recordings": processing_log
    }

    with open(output_dir / "processing_log.json", "w") as file:
        json.dump(log, file, indent=4)

    print("\nSpectrum interpolation completed.")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    main()