from pathlib import Path
import json
import time

import mne
import numpy as np
import pandas as pd
from scipy.fft import rfft, irfft, rfftfreq
import matplotlib.pyplot as plt

from src.preprocessing import (
    load_recording,
    calculate_psd,
    psd_to_db,
    get_sensor_axis,
    get_sensor_name
)


# -------------------- Parameters --------------------

TARGET_FREQUENCIES = [
    50, 100, 150, 200, 227, 250,
    277, 300, 350, 450, 473, 554
]

HALF_WIDTH = 1.0
REFERENCE_WIDTH = 1.0
DPI = 150


# -------------------- Spectrum interpolation --------------------

def interpolate_spectrum(signal, sfreq, targets):
    frequencies = rfftfreq(len(signal), d=1 / sfreq)

    spectrum = rfft(signal)
    magnitude = np.abs(spectrum)
    phase = np.angle(spectrum)

    corrected = magnitude.copy()

    for target in targets:
        left = target - HALF_WIDTH
        right = target + HALF_WIDTH

        affected = (
            (frequencies >= left)
            & (frequencies <= right)
        )

        left_reference = (
            (frequencies >= left - REFERENCE_WIDTH)
            & (frequencies < left)
        )

        right_reference = (
            (frequencies > right)
            & (frequencies <= right + REFERENCE_WIDTH)
        )

        if not (
            affected.any()
            and left_reference.any()
            and right_reference.any()
        ):
            raise ValueError(f"Invalid correction band at {target} Hz")

        # Estimate Fourier magnitude from neighbouring frequencies.
        left_magnitude = np.median(magnitude[left_reference])
        right_magnitude = np.median(magnitude[right_reference])

        corrected[affected] = np.interp(
            frequencies[affected],
            [left, right],
            [left_magnitude, right_magnitude]
        )

    # Reconstruct the signal using the original Fourier phase.
    corrected_spectrum = corrected * np.exp(1j * phase)

    return irfft(corrected_spectrum, n=len(signal))


# -------------------- Evaluation --------------------

def ratio_db(before, after):
    tiny = np.finfo(float).tiny

    return 10 * np.log10(
        np.maximum(before, tiny) / np.maximum(after, tiny)
    )


def evaluate_interpolation(raw, corrected, targets, folder):
    sfreq = raw.info["sfreq"]

    peak_results = []
    channel_results = []
    psd_before_all = []
    psd_after_all = []

    for name in raw.ch_names:
        before = raw.get_data(picks=[name])[0]
        after = corrected.get_data(picks=[name])[0]

        frequencies, p_before = calculate_psd(before, sfreq)
        _, p_after = calculate_psd(after, sfreq)

        df = frequencies[1] - frequencies[0]
        target_mask = np.zeros(len(frequencies), dtype=bool)

        psd_before_all.append(p_before)
        psd_after_all.append(p_after)

        for target in targets:
            distance = np.abs(frequencies - target)
            band = distance <= HALF_WIDTH

            background = (
                (distance > HALF_WIDTH)
                & (distance <= HALF_WIDTH + 2.0)
            )

            target_mask |= band

            peak_before = np.max(p_before[band])
            peak_after = np.max(p_after[band])

            power_before = np.sum(p_before[band]) * df
            power_after = np.sum(p_after[band]) * df

            background_before = np.median(p_before[background])
            background_after = np.median(p_after[background])

            peak_results.append({
                "Channel": name,
                "Sensor": get_sensor_name(name),
                "Axis": get_sensor_axis(name),
                "Target_Hz": target,
                "Peak_frequency_before_Hz": frequencies[band][
                    np.argmax(p_before[band])
                ],
                "Peak_frequency_after_Hz": frequencies[band][
                    np.argmax(p_after[band])
                ],
                "Peak_PSD_before_fT2_per_Hz": peak_before * 1e30,
                "Peak_PSD_after_fT2_per_Hz": peak_after * 1e30,
                "Peak_to_background_before_dB": ratio_db(
                    peak_before, background_before
                ),
                "Peak_to_background_after_dB": ratio_db(
                    peak_after, background_after
                ),
                "Peak_attenuation_dB": ratio_db(
                    peak_before, peak_after
                ),
                "Band_attenuation_dB": ratio_db(
                    power_before, power_after
                )
            })

        # Spectral changes outside the correction bands.
        off_target = ~target_mask

        off_before = np.sum(p_before[off_target]) * df
        off_after = np.sum(p_after[off_target]) * df

        spectral_change = ratio_db(
            p_after[off_target],
            p_before[off_target]
        )

        correlation = np.corrcoef(before, after)[0, 1]

        channel_results.append({
            "Channel": name,
            "Sensor": get_sensor_name(name),
            "Axis": get_sensor_axis(name),
            "Off_target_power_change_percent": (
                100 * (off_after - off_before) / off_before
            ),
            "Median_absolute_off_target_change_dB": (
                np.median(np.abs(spectral_change))
            ),
            "Off_target_change_95th_percentile_dB": (
                np.percentile(np.abs(spectral_change), 95)
            ),
            "STD_before_fT": np.std(before) * 1e15,
            "STD_after_fT": np.std(after) * 1e15,
            "Time_domain_difference_RMS_fT": (
                np.sqrt(np.mean((after - before)**2)) * 1e15
            ),
            "Time_domain_correlation": correlation
        })

    peaks = pd.DataFrame(peak_results)
    channels = pd.DataFrame(channel_results)

    peaks.to_csv(folder / "peak_attenuation.csv", index=False)
    channels.to_csv(folder / "channel_comparison.csv", index=False)

    summary = peaks.groupby("Target_Hz").agg(
        Median_peak_attenuation_dB=("Peak_attenuation_dB", "median"),
        Median_band_attenuation_dB=("Band_attenuation_dB", "median"),
        Median_background_ratio_before_dB=(
            "Peak_to_background_before_dB", "median"
        ),
        Median_background_ratio_after_dB=(
            "Peak_to_background_after_dB", "median"
        )
    ).reset_index()

    summary.to_csv(folder / "frequency_summary.csv", index=False)

    # Save PSD data for the final method comparison.
    psd_before_all = np.asarray(psd_before_all)
    psd_after_all = np.asarray(psd_after_all)

    np.savez_compressed(
        folder / "psd_comparison.npz",
        frequencies=frequencies,
        psd_before=psd_before_all,
        psd_after=psd_after_all,
        channel_names=np.asarray(raw.ch_names, dtype=str)
    )

    plot_results(
        frequencies, psd_before_all, psd_after_all,
        summary, folder
    )

    return summary, channels


# -------------------- Figures --------------------

def plot_results(frequencies, before, after, summary, folder):
    median_before = np.median(before, axis=0)
    median_after = np.median(after, axis=0)

    # Full-spectrum PSD comparison.
    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(frequencies, psd_to_db(median_before), label="HFC baseline")
    ax.plot(frequencies, psd_to_db(median_after), label="Spectrum interpolation")

    ax.set_xlim(0, frequencies[-1])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (dB re 1 fT²/Hz)")
    ax.set_title("Power spectral density before and after spectrum interpolation")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(folder / "psd_comparison.png", dpi=DPI)
    plt.close(fig)

    # Frequency-specific attenuation.
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.bar(
        summary["Target_Hz"].astype(str),
        summary["Median_peak_attenuation_dB"],
        color="steelblue"
    )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Target frequency (Hz)")
    ax.set_ylabel("Median attenuation (dB)")
    ax.set_title("Peak attenuation after spectrum interpolation")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(folder / "peak_attenuation.png", dpi=DPI)
    plt.close(fig)

    # Zoom into three dominant interference components.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, target in zip(axes, [50, 150, 277]):
        mask = np.abs(frequencies - target) <= 5

        ax.plot(
            frequencies[mask],
            psd_to_db(median_before[mask]),
            label="Before"
        )

        ax.plot(
            frequencies[mask],
            psd_to_db(median_after[mask]),
            label="After"
        )

        ax.axvspan(
            target - HALF_WIDTH,
            target + HALF_WIDTH,
            color="grey", alpha=0.15
        )

        ax.set_title(f"{target} Hz")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (dB re 1 fT²/Hz)")
        ax.legend()
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(folder / "target_frequency_zoom.png", dpi=DPI)
    plt.close(fig)


# -------------------- Main processing function --------------------

def run_spectrum_interpolation(
    processed_path, output_dir, targets=TARGET_FREQUENCIES
):
    processed_path = Path(processed_path)

    recording_id = processed_path.stem.replace("_hfc_raw", "")
    folder = Path(output_dir) / recording_id
    folder.mkdir(parents=True, exist_ok=True)

    print(f"\nSpectrum interpolation: {recording_id}")

    raw = load_recording(processed_path)
    corrected = None

    try:
        sfreq = raw.info["sfreq"]
        targets = sorted(set(targets))

        if not targets:
            raise ValueError("No target frequencies provided.")

        if any(
            f - HALF_WIDTH - REFERENCE_WIDTH <= 0
            or f + HALF_WIDTH + REFERENCE_WIDTH >= sfreq / 2
            for f in targets
        ):
            raise ValueError("Target frequencies outside valid range.")

        if np.any(np.diff(targets) <= 2 * (
            HALF_WIDTH + REFERENCE_WIDTH
        )):
            raise ValueError("Overlapping target or reference bands.")

        corrected = raw.copy().load_data()

        # Measure denoising runtime separately from plotting and saving.
        start = time.perf_counter()

        corrected.apply_function(
            interpolate_spectrum,
            picks=corrected.ch_names,
            channel_wise=True,
            sfreq=sfreq,
            targets=targets
        )

        runtime = time.perf_counter() - start

        output_file = folder / f"{recording_id}_interpolated_raw.fif"

        corrected.save(
            output_file,
            overwrite=True,
            fmt="double",
            verbose=False
        )

        summary, channels = evaluate_interpolation(
            raw, corrected, targets, folder
        )

        log = {
            "Method": "Spectrum interpolation",
            "Input": str(processed_path),
            "Output": str(output_file),
            "Baseline": "HFC-corrected MEG",
            "Target_frequencies_Hz": targets,
            "Correction_half_width_Hz": HALF_WIDTH,
            "Reference_width_Hz": REFERENCE_WIDTH,
            "Interpolation": "Linear Fourier magnitude",
            "Phase_preserved": True,
            "Reference_estimator": "Median magnitude",
            "Sampling_frequency_Hz": sfreq,
            "Number_of_channels": len(raw.ch_names),
            "Duration_s": raw.n_times / sfreq,
            "Denoising_runtime_seconds": runtime,
            "Median_off_target_power_change_percent": float(
                channels["Off_target_power_change_percent"].median()
            ),
            "Median_absolute_off_target_change_dB": float(
                channels["Median_absolute_off_target_change_dB"].median()
            ),
            "MNE_version": mne.__version__,
            "NumPy_version": np.__version__
        }

        with open(folder / "processing_log.json", "w") as file:
            json.dump(log, file, indent=4)

        print(summary.round(2).to_string(index=False))
        print(f"\nDenoising runtime: {runtime:.2f} seconds")
        print(f"Results saved to: {folder}")

        return output_file

    finally:
        raw.close()

        if corrected is not None:
            corrected.close()