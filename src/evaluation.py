from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing import (
    calculate_psd,
    psd_to_db,
    get_sensor_axis,
    get_sensor_name
)


HALF_WIDTH = 1.0
DPI = 150


def ratio_db(before, after):
    tiny = np.finfo(float).tiny

    return 10 * np.log10(
        np.maximum(before, tiny) / np.maximum(after, tiny)
    )


def evaluate_method(raw, corrected, targets, folder, method):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    sfreq = raw.info["sfreq"]

    if (
        raw.ch_names != corrected.ch_names
        or raw.n_times != corrected.n_times
        or sfreq != corrected.info["sfreq"]
    ):
        raise ValueError("Baseline and corrected data do not match.")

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

            peak_results.append({
                "Channel": name,
                "Sensor": get_sensor_name(name),
                "Axis": get_sensor_axis(name),
                "Target_Hz": target,
                "Peak_frequency_before_Hz":
                    frequencies[band][np.argmax(p_before[band])],
                "Peak_frequency_after_Hz":
                    frequencies[band][np.argmax(p_after[band])],
                "Peak_PSD_before_fT2_per_Hz": peak_before * 1e30,
                "Peak_PSD_after_fT2_per_Hz": peak_after * 1e30,
                "Peak_to_background_before_dB":
                    ratio_db(peak_before, np.median(p_before[background])),
                "Peak_to_background_after_dB":
                    ratio_db(peak_after, np.median(p_after[background])),
                "Peak_attenuation_dB":
                    ratio_db(peak_before, peak_after),
                "Band_attenuation_dB":
                    ratio_db(power_before, power_after)
            })

        # Changes outside the target frequency bands.
        off_target = ~target_mask

        off_before = np.sum(p_before[off_target]) * df
        off_after = np.sum(p_after[off_target]) * df

        spectral_change = ratio_db(
            p_after[off_target], p_before[off_target]
        )

        channel_results.append({
            "Channel": name,
            "Sensor": get_sensor_name(name),
            "Axis": get_sensor_axis(name),
            "Off_target_power_change_percent":
                100 * (off_after - off_before) / off_before,
            "Median_absolute_off_target_change_dB":
                np.median(np.abs(spectral_change)),
            "Off_target_change_95th_percentile_dB":
                np.percentile(np.abs(spectral_change), 95),
            "STD_before_fT": np.std(before) * 1e15,
            "STD_after_fT": np.std(after) * 1e15,
            "Time_domain_difference_RMS_fT":
                np.sqrt(np.mean((after - before)**2)) * 1e15,
            "Time_domain_correlation":
                np.corrcoef(before, after)[0, 1]
        })

    peaks = pd.DataFrame(peak_results)
    channels = pd.DataFrame(channel_results)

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

    peaks.to_csv(folder / "peak_attenuation.csv", index=False)
    channels.to_csv(folder / "channel_comparison.csv", index=False)
    summary.to_csv(folder / "frequency_summary.csv", index=False)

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
        summary, folder, method
    )

    return summary, channels


def plot_results(frequencies, before, after, summary, folder, method):
    median_before = np.median(before, axis=0)
    median_after = np.median(after, axis=0)

    # Full-spectrum PSD.
    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(frequencies, psd_to_db(median_before), label="HFC baseline")
    ax.plot(frequencies, psd_to_db(median_after), label=method)

    ax.set_xlim(0, frequencies[-1])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (dB re 1 fT²/Hz)")
    ax.set_title(f"Power spectral density before and after {method}")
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
    ax.set_title(f"Peak attenuation after {method}")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(folder / "peak_attenuation.png", dpi=DPI)
    plt.close(fig)

    # Dominant interference frequencies.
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