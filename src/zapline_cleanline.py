import json

from time import perf_counter
from importlib.metadata import version

import mne
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import RESULTS_DIR, REPRESENTATIVE_SUBJECT
from src.spectral_analysis import compute_psd, to_db

from src.spectrum_interpolation import (
    get_denoising_frequencies,
    HALF_WIDTH
)


# -------------------- Parameters --------------------

# Based on the window duration and taper bandwidth used
# in the paper recommended by the professor.
FILTER_LENGTH = "4s"
MT_BANDWIDTH = 2.0


# -------------------- CleanLine-style correction --------------------

def apply_cleanline(raw, targets):
    # The input has already been processed using standard ZapLine.
    # Work on a copy so that the original ZapLine result stays intact.
    cleaned = raw.copy()

    picks = mne.pick_types(
        cleaned.info,
        meg="mag",
        exclude="bads"
    )

    # Spectrum fitting estimates sinusoidal interference and
    # subtracts it from the signal using multitaper analysis.
    #
    # This is the MNE equivalent of the CleanLine principle,
    # rather than a conventional notch filter.
    #
    # We specify the same target frequencies as the other methods
    # so that our comparison remains consistent.
    cleaned.notch_filter(
        freqs=np.asarray(targets, dtype=float),
        picks=picks,
        method="spectrum_fit",
        filter_length=FILTER_LENGTH,
        mt_bandwidth=MT_BANDWIDTH,
        n_jobs=1,
        verbose=False
    )

    return cleaned


# -------------------- Evaluation --------------------

def calculate_attenuation(
    baseline,
    zapline,
    combined,
    targets,
    recording
):
    # Compare the same channels and frequency bins in all three
    # processing stages to avoid misleading attenuation results.
    for psd in [zapline, combined]:

        if (
            baseline.ch_names != psd.ch_names
            or not np.array_equal(baseline.freqs, psd.freqs)
        ):
            raise ValueError("PSD channels or frequencies do not match.")

    freqs = baseline.freqs

    baseline_power = baseline.get_data().mean(axis=0)
    zapline_power = zapline.get_data().mean(axis=0)
    combined_power = combined.get_data().mean(axis=0)

    rows = []

    for target in targets:

        # Keep the same +/- 1 Hz evaluation band that we used
        # for spectrum interpolation and standard ZapLine.
        band = np.abs(freqs - target) <= HALF_WIDTH

        before = baseline_power[band].mean()
        intermediate = zapline_power[band].mean()
        after = combined_power[band].mean()

        # Total attenuation relative to the common HFC baseline.
        total_attenuation = float(
            to_db(before) - to_db(after)
        )

        # Additional benefit of applying CleanLine after ZapLine.
        additional_attenuation = float(
            to_db(intermediate) - to_db(after)
        )

        rows.append({
            "recording": recording,
            "frequency_hz": target,
            "before_fT2_per_Hz": before * 1e30,
            "after_zapline_fT2_per_Hz": intermediate * 1e30,
            "after_fT2_per_Hz": after * 1e30,
            "attenuation_db": total_attenuation,
            "additional_cleanline_attenuation_db": (
                additional_attenuation
            )
        })

        print(
            f"{target} Hz | "
            f"Total: {total_attenuation:.2f} dB | "
            f"Additional: {additional_attenuation:.2f} dB"
        )

    return pd.DataFrame(rows)


def plot_comparison(
    baseline,
    zapline,
    combined,
    targets,
    path
):
    # Show all three stages so that we can see whether the second
    # correction actually improves the standard ZapLine result.
    freqs = baseline.freqs

    baseline_power = baseline.get_data().mean(axis=0)
    zapline_power = zapline.get_data().mean(axis=0)
    combined_power = combined.get_data().mean(axis=0)

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 8),
        sharex=True
    )

    for power, label in [
        (baseline_power, "HFC baseline"),
        (zapline_power, "ZapLine"),
        (combined_power, "ZapLine + CleanLine")
    ]:

        axes[0].semilogy(
            freqs,
            power * 1e30,
            label=label
        )

    axes[0].set_ylabel("PSD (fT²/Hz)")
    axes[0].set_title("ZapLine followed by spectrum fitting")
    axes[0].legend()

    # Shielding-factor calculation from the MNE OPM tutorial.
    # Both methods are evaluated relative to the HFC baseline.
    axes[1].plot(
        freqs,
        to_db(baseline_power) - to_db(zapline_power),
        label="ZapLine"
    )

    axes[1].plot(
        freqs,
        to_db(baseline_power) - to_db(combined_power),
        label="ZapLine + CleanLine"
    )

    axes[1].axhline(
        0,
        color="gray",
        linestyle="--"
    )

    axes[1].set_ylabel("Shielding (dB)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].legend()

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


# -------------------- Processing pipeline --------------------

def main():

    inventory = pd.read_csv(
        RESULTS_DIR / "recording_inventory.csv"
    )

    zapline_dir = (
        RESULTS_DIR / "denoising" / "zapline"
    )

    output_dir = (
        RESULTS_DIR / "denoising" / "zapline_cleanline"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # We already measured the runtime of standard ZapLine.
    # Include it in the combined runtime instead of reporting
    # only the cost of the second processing stage.
    with open(
        zapline_dir / "processing_log.json",
        encoding="utf-8"
    ) as file:
        zapline_log = json.load(file)

    zapline_runtimes = {
        entry["recording"]: entry["runtime_sec"]
        for entry in zapline_log["recordings"]
    }

    measurements = []
    processing_log = []

    recordings = inventory["recording"].tolist()

    for index, recording in enumerate(recordings, start=1):

        print("\n" + "=" * 60)
        print(
            f"Recording {index}/{len(recordings)}: "
            f"{recording}"
        )
        print("=" * 60)

        baseline_path = (
            RESULTS_DIR / recording / "hfc_raw.fif"
        )

        zapline_path = (
            zapline_dir / recording / "zapline_raw.fif"
        )

        recording_dir = output_dir / recording
        recording_dir.mkdir(parents=True, exist_ok=True)

        targets = get_denoising_frequencies(recording)

        print("Target frequencies:", targets)

        # Load the HFC baseline only to calculate its PSD.
        # It does not need to remain in memory during cleaning.
        baseline = mne.io.read_raw_fif(
            baseline_path,
            preload=False
        )

        psd_baseline = compute_psd(baseline)

        baseline.close()
        del baseline

        # Start from standard ZapLine, not from ZapLine-plus
        # or spectrum interpolation.
        raw_zapline = mne.io.read_raw_fif(
            zapline_path,
            preload=True
        )

        psd_zapline = compute_psd(raw_zapline)

        # Measure only the additional spectrum-fitting runtime.
        print("Applying CleanLine-style correction")

        start = perf_counter()

        cleaned = apply_cleanline(
            raw_zapline,
            targets
        )

        cleanline_runtime = perf_counter() - start

        # Total computational cost of Method D.
        zapline_runtime = zapline_runtimes[recording]

        total_runtime = (
            zapline_runtime + cleanline_runtime
        )

        psd_combined = compute_psd(cleaned)

        attenuation = calculate_attenuation(
            psd_baseline,
            psd_zapline,
            psd_combined,
            targets,
            recording
        )

        measurements.append(attenuation)

        # Save the final combined result separately.
        # None of the previous methods are overwritten.
        cleaned.save(
            recording_dir / "zapline_cleanline_raw.fif",
            overwrite=True
        )

        if REPRESENTATIVE_SUBJECT in recording:

            plot_comparison(
                psd_baseline,
                psd_zapline,
                psd_combined,
                targets,
                output_dir / "psd_comparison.png"
            )

        processing_log.append({
            "recording": recording,
            "targets_hz": targets,
            "sampling_frequency_hz": cleaned.info["sfreq"],
            "bad_channels": cleaned.info["bads"],
            "zapline_runtime_sec": zapline_runtime,
            "cleanline_runtime_sec": cleanline_runtime,
            "runtime_sec": total_runtime
        })

        print(
            f"\nZapLine runtime: "
            f"{zapline_runtime:.2f} seconds"
        )

        print(
            f"CleanLine runtime: "
            f"{cleanline_runtime:.2f} seconds"
        )

        print(
            f"Combined runtime: "
            f"{total_runtime:.2f} seconds"
        )

        raw_zapline.close()
        cleaned.close()

        del raw_zapline, cleaned
        del psd_baseline, psd_zapline, psd_combined

        print(f"Completed: {recording}")

    # Combine the results from all recordings in one CSV.
    pd.concat(
        measurements,
        ignore_index=True
    ).to_csv(
        output_dir / "attenuation.csv",
        index=False
    )

    log = {
        "method": "ZapLine + CleanLine-style correction",
        "reference": "Miyakoshi et al. (2021)",
        "implementation": "MNE multitaper spectrum fitting",
        "baseline": "HFC-corrected MEG",
        "input": "Standard ZapLine output",
        "filter_length": FILTER_LENGTH,
        "mt_bandwidth_hz": MT_BANDWIDTH,
        "frequency_selection": "Explicit target frequencies",
        "evaluation_half_width_hz": HALF_WIDTH,
        "n_jobs": 1,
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

    with open(
        output_dir / "processing_log.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(log, file, indent=4)

    print("\nZapLine + CleanLine completed.")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    main()