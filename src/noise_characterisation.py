from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths, spectrogram
import matplotlib.pyplot as plt

from src.preprocessing import (
    load_recording,
    get_sensor_axis,
    get_sensor_name,
    calculate_psd,
    psd_to_db,
    PSD_WINDOW,
    PSD_OVERLAP
)


# -------------------- Parameters --------------------

MIN_FREQUENCY = 1.0
MAX_PLOT_FREQUENCY = 600.0

PROMINENCE_DB = 6.0
BACKGROUND_DB = 6.0

BACKGROUND_INNER_HZ = 1.0
BACKGROUND_OUTER_HZ = 3.0

CANDIDATE_FREQUENCIES = [27.0, 73.0]
CANDIDATE_TOLERANCE = 2.0

PEAK_MATCH_TOLERANCE = 0.5
HARMONIC_TOLERANCE = 0.5

DPI = 150


# -------------------- Spectral peak detection --------------------

def local_background(psd, frequencies, index):
    distance = np.abs(frequencies - frequencies[index])
    mask = (
        (distance >= BACKGROUND_INNER_HZ)
        & (distance <= BACKGROUND_OUTER_HZ)
    )
    return np.median(psd[..., mask], axis=-1)


def power_ratio_db(power, background):
    tiny = np.finfo(float).tiny
    return 10 * np.log10(
        np.maximum(power, tiny) / np.maximum(background, tiny)
    )


def detect_spectral_peaks(frequencies, psd):
    psd_db = psd_to_db(psd)
    df = frequencies[1] - frequencies[0]

    indices, properties = find_peaks(
        psd_db,
        prominence=PROMINENCE_DB,
        distance=max(1, int(0.5 / df))
    )

    widths = peak_widths(
        psd_db, indices, rel_height=0.5
    )[0] * df

    rows = []

    for i, index in enumerate(indices):
        frequency = frequencies[index]

        if frequency < MIN_FREQUENCY:
            continue

        background = local_background(psd, frequencies, index)
        ratio = power_ratio_db(psd[index], background)

        if ratio >= BACKGROUND_DB:
            rows.append([
                frequency,
                psd[index] * 1e30,
                psd_db[index],
                background * 1e30,
                ratio,
                properties["prominences"][i],
                widths[i]
            ])

    return pd.DataFrame(rows, columns=[
        "Frequency_Hz",
        "PSD_fT2_per_Hz",
        "PSD_dB",
        "Background_PSD_fT2_per_Hz",
        "Peak_to_background_dB",
        "Prominence_dB",
        "Bandwidth_Hz"
    ])


# -------------------- PSD analysis --------------------

def analyse_psds(raw):
    psds, channel_peaks = [], []
    axes = np.array([get_sensor_axis(n) for n in raw.ch_names])

    for name in raw.ch_names:
        signal = raw.get_data(picks=[name])[0]
        frequencies, psd = calculate_psd(signal, raw.info["sfreq"])

        psds.append(psd)

        peaks = detect_spectral_peaks(frequencies, psd)
        peaks["Channel"] = name
        peaks["Sensor"] = get_sensor_name(name)
        peaks["Axis"] = get_sensor_axis(name)
        channel_peaks.append(peaks)

    psds = np.asarray(psds)

    groups = {"All": np.median(psds, axis=0)}

    for axis in ["X", "Y", "Z"]:
        if np.any(axes == axis):
            groups[axis] = np.median(psds[axes == axis], axis=0)

    group_peaks = []

    for group, psd in groups.items():
        peaks = detect_spectral_peaks(frequencies, psd)
        peaks["Group"] = group
        group_peaks.append(peaks)

    return (
        frequencies, psds, groups,
        pd.concat(channel_peaks, ignore_index=True),
        pd.concat(group_peaks, ignore_index=True)
    )


def frequency_clusters(values):
    clusters = []

    for frequency in np.sort(np.unique(values)):
        if (
            not clusters
            or frequency - clusters[-1][0] > PEAK_MATCH_TOLERANCE
        ):
            clusters.append([frequency])
        else:
            clusters[-1].append(frequency)

    return clusters


def consolidate_peaks(channel_peaks, group_peaks):
    values = np.concatenate([
        channel_peaks["Frequency_Hz"].to_numpy(dtype=float),
        group_peaks["Frequency_Hz"].to_numpy(dtype=float)
    ])

    rows = []

    for cluster in frequency_clusters(values):
        channels = channel_peaks[
            channel_peaks["Frequency_Hz"].isin(cluster)
        ]

        groups = group_peaks[
            group_peaks["Frequency_Hz"].isin(cluster)
        ]

        source = groups if not groups.empty else channels

        strongest = source.loc[
            source["Peak_to_background_dB"].idxmax()
        ]

        maximum = pd.concat([
            channels["Peak_to_background_dB"],
            groups["Peak_to_background_dB"]
        ]).max()

        rows.append([
            strongest["Frequency_Hz"],
            channels["Channel"].nunique(),
            channels["Sensor"].nunique(),
            ", ".join(sorted(groups["Group"].unique())),
            maximum
        ])

    return pd.DataFrame(rows, columns=[
        "Frequency_Hz",
        "Detected_channels",
        "Detected_sensors",
        "Detected_groups",
        "Maximum_peak_to_background_dB"
    ])


# -------------------- Candidate frequencies --------------------

def investigate_candidates(frequencies, groups, group_peaks):
    rows = []

    for target in CANDIDATE_FREQUENCIES:
        indices = np.flatnonzero(
            np.abs(frequencies - target) <= CANDIDATE_TOLERANCE
        )

        if len(indices) == 0:
            continue

        for group, psd in groups.items():
            matches = group_peaks[
                (group_peaks["Group"] == group)
                & (
                    (group_peaks["Frequency_Hz"] - target).abs()
                    <= CANDIDATE_TOLERANCE
                )
            ]

            if matches.empty:
                index = indices[np.argmax(psd[indices])]
                bandwidth = np.nan
            else:
                peak = matches.loc[
                    matches["Peak_to_background_dB"].idxmax()
                ]
                index = np.argmin(
                    np.abs(frequencies - peak["Frequency_Hz"])
                )
                bandwidth = peak["Bandwidth_Hz"]

            background = local_background(psd, frequencies, index)

            rows.append({
                "Candidate_Hz": target,
                "Group": group,
                "Measured_frequency_Hz": frequencies[index],
                "PSD_fT2_per_Hz": psd[index] * 1e30,
                "Peak_to_background_dB": power_ratio_db(
                    psd[index], background
                ),
                "Bandwidth_Hz": bandwidth,
                "Peak_detected": not matches.empty
            })

    return pd.DataFrame(rows)


# -------------------- Harmonic relationships --------------------

def analyse_harmonics(catalogue):
    frequencies = np.sort(catalogue["Frequency_Hz"].to_numpy())
    rows = []

    for fundamental in frequencies:
        for frequency in frequencies[frequencies > fundamental]:
            harmonic = int(round(frequency / fundamental))
            expected = harmonic * fundamental
            error = abs(frequency - expected)

            if harmonic >= 2 and error <= HARMONIC_TOLERANCE:
                rows.append([
                    fundamental, frequency, harmonic, expected, error
                ])

    return pd.DataFrame(rows, columns=[
        "Candidate_fundamental_Hz",
        "Observed_frequency_Hz",
        "Harmonic_number",
        "Expected_frequency_Hz",
        "Frequency_error_Hz"
    ])


# -------------------- Time-frequency analysis --------------------

def calculate_spectrograms(raw):
    sfreq = raw.info["sfreq"]
    nperseg = min(int(round(PSD_WINDOW * sfreq)), raw.n_times)
    spectra = []

    for name in raw.ch_names:
        frequencies, times, power = spectrogram(
            raw.get_data(picks=[name])[0],
            fs=sfreq,
            window="hann",
            nperseg=nperseg,
            noverlap=int(nperseg * PSD_OVERLAP),
            detrend="constant",
            scaling="density",
            mode="psd"
        )

        spectra.append((power * 1e30).astype(np.float32))

    return frequencies, times, np.asarray(spectra)


def analyse_variability(raw, frequencies, spectra, catalogue):
    rows = []

    for frequency in catalogue["Frequency_Hz"]:
        distance = np.abs(frequencies - frequency)

        peak_mask = distance <= PEAK_MATCH_TOLERANCE

        background_mask = (
            (distance >= BACKGROUND_INNER_HZ)
            & (distance <= BACKGROUND_OUTER_HZ)
        )

        peak_power = np.max(spectra[:, peak_mask, :], axis=1)
        background = np.median(spectra[:, background_mask, :], axis=1)

        ratios = power_ratio_db(
            peak_power.astype(float), background.astype(float)
        )

        peak_frequencies = frequencies[peak_mask][
            np.argmax(spectra[:, peak_mask, :], axis=1)
        ]

        present = ratios >= BACKGROUND_DB

        for i, name in enumerate(raw.ch_names):
            detected = peak_frequencies[i, present[i]]

            rows.append({
                "Frequency_Hz": frequency,
                "Channel": name,
                "Sensor": get_sensor_name(name),
                "Axis": get_sensor_axis(name),
                "Median_PSD_fT2_per_Hz": np.median(peak_power[i]),
                "Median_peak_to_background_dB": np.median(ratios[i]),
                "Peak_to_background_IQR_dB": (
                    np.percentile(ratios[i], 75)
                    - np.percentile(ratios[i], 25)
                ),
                "Persistence_percent": 100 * present[i].mean(),
                "Detected_frequency_median_Hz": (
                    np.median(detected) if len(detected) else np.nan
                ),
                "Detected_frequency_STD_Hz": (
                    np.std(detected) if len(detected) else np.nan
                ),
                "Number_of_windows": spectra.shape[-1]
            })

    variability = pd.DataFrame(rows)

    if variability.empty:
        return variability, pd.DataFrame()

    summary = variability.groupby(["Frequency_Hz", "Axis"]).agg(
        Number_of_channels=("Channel", "count"),
        Median_PSD_fT2_per_Hz=("Median_PSD_fT2_per_Hz", "median"),
        Median_peak_to_background_dB=(
            "Median_peak_to_background_dB", "median"
        ),
        Median_persistence_percent=("Persistence_percent", "median"),
        Median_frequency_STD_Hz=("Detected_frequency_STD_Hz", "median"),
        Median_temporal_IQR_dB=("Peak_to_background_IQR_dB", "median")
    ).reset_index()

    return variability, summary


# -------------------- Figures --------------------

def save_figure(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_detected_peaks(frequencies, groups, group_peaks, folder):
    fig, axes = plt.subplots(
        2, 2, figsize=(14, 9), sharex=True, sharey=True
    )

    for ax, group in zip(axes.flat, ["All", "X", "Y", "Z"]):
        if group not in groups:
            ax.set_visible(False)
            continue

        peaks = group_peaks[group_peaks["Group"] == group]

        ax.plot(frequencies, psd_to_db(groups[group]), color="steelblue")

        ax.scatter(
            peaks["Frequency_Hz"], peaks["PSD_dB"],
            color="darkorange", s=18, label="Detected peaks"
        )

        for target in CANDIDATE_FREQUENCIES:
            ax.axvline(target, color="grey", linestyle="--", alpha=0.6)

        ax.set_xlim(0, min(MAX_PLOT_FREQUENCY, frequencies[-1]))
        ax.set_title(f"{group} channels")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (dB re 1 fT²/Hz)")
        ax.legend()
        ax.grid(alpha=0.25)

    fig.suptitle("Residual spectral peaks after HFC")
    fig.tight_layout()
    save_figure(fig, folder / "detected_spectral_peaks.png")


def plot_candidates(frequencies, groups, folder):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, target in zip(axes, CANDIDATE_FREQUENCIES):
        mask = np.abs(frequencies - target) <= 5

        for group, psd in groups.items():
            ax.plot(frequencies[mask], psd_to_db(psd[mask]), label=group)

        ax.axvline(target, color="black", linestyle="--")
        ax.set_xlim(target - 5, target + 5)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (dB re 1 fT²/Hz)")
        ax.set_title(f"Candidate peak: {target:.0f} Hz")
        ax.legend()
        ax.grid(alpha=0.25)

    fig.tight_layout()
    save_figure(fig, folder / "candidate_frequencies.png")


def plot_spectrograms(raw, frequencies, times, spectra, folder):
    channel_axes = np.array([
        get_sensor_axis(n) for n in raw.ch_names
    ])

    mask = frequencies <= MAX_PLOT_FREQUENCY

    groups = {
        "All channels": np.ones(len(raw.ch_names), dtype=bool),
        "X axis": channel_axes == "X",
        "Y axis": channel_axes == "Y",
        "Z axis": channel_axes == "Z"
    }

    images = {
        group: 10 * np.log10(np.maximum(
            np.median(spectra[channels][:, mask, :], axis=0), 1e-30
        ))
        for group, channels in groups.items() if channels.any()
    }

    vmin, vmax = np.percentile(
        np.concatenate([image.ravel() for image in images.values()]),
        [5, 99]
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(15, 9),
        sharex=True, sharey=True, constrained_layout=True
    )

    for ax, group in zip(axes.flat, groups):
        if group not in images:
            ax.set_visible(False)
            continue

        mesh = ax.pcolormesh(
            times, frequencies[mask], images[group],
            shading="auto", cmap="viridis", vmin=vmin, vmax=vmax
        )

        ax.set_title(group)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")

    fig.colorbar(
        mesh, ax=axes.ravel().tolist(),
        label="PSD (dB re 1 fT²/Hz)"
    )

    fig.suptitle("Residual time-frequency interference after HFC")
    save_figure(fig, folder / "spectrograms.png")

    # Representative individual channel.
    total_power = np.mean(spectra, axis=(1, 2))
    index = np.argmin(np.abs(total_power - np.median(total_power)))

    power_db = 10 * np.log10(
        np.maximum(spectra[index, mask, :], 1e-30)
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    mesh = ax.pcolormesh(
        times, frequencies[mask], power_db,
        shading="auto", cmap="viridis", vmin=vmin, vmax=vmax
    )

    ax.set_title(f"Individual channel: {raw.ch_names[index]}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")

    fig.colorbar(mesh, ax=ax, label="PSD (dB re 1 fT²/Hz)")
    fig.tight_layout()
    save_figure(fig, folder / "individual_spectrogram.png")


def plot_variability(variability, catalogue, folder):
    if variability.empty:
        return

    selected = catalogue.sort_values(
        ["Detected_channels", "Maximum_peak_to_background_dB"],
        ascending=False
    ).head(12)["Frequency_Hz"]

    subset = variability[variability["Frequency_Hz"].isin(selected)]

    fig, axes = plt.subplots(
        2, 1, figsize=(18, 10), constrained_layout=True
    )

    for ax, metric, title, cmap, limits in [
        (
            axes[0], "Median_peak_to_background_dB",
            "Spatial distribution of interference", "viridis", {}
        ),
        (
            axes[1], "Persistence_percent",
            "Temporal persistence across channels", "magma",
            {"vmin": 0, "vmax": 100}
        )
    ]:
        table = subset.pivot(
            index="Frequency_Hz", columns="Channel", values=metric
        )

        image = ax.imshow(
            table.to_numpy(), aspect="auto", cmap=cmap, **limits
        )

        ax.set_xticks(np.arange(len(table.columns)))
        ax.set_xticklabels(table.columns, rotation=90, fontsize=6)
        ax.set_yticks(np.arange(len(table.index)))
        ax.set_yticklabels([f"{f:.2f}" for f in table.index])
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(title)

        fig.colorbar(
            image, ax=ax,
            label="Persistence (%)"
            if metric == "Persistence_percent"
            else "Peak-to-background ratio (dB)"
        )

    save_figure(fig, folder / "spatial_temporal_distribution.png")


# -------------------- Noise characterisation pipeline --------------------

def characterise_noise(original_path, processed_path, output_dir):
    folder = Path(output_dir) / Path(original_path).stem
    figures = folder / "Figures"
    figures.mkdir(parents=True, exist_ok=True)

    print(f"\nNoise characterisation: {folder.name}")

    raw = load_recording(processed_path)

    try:
        frequencies, psds, groups, channel_peaks, group_peaks = (
            analyse_psds(raw)
        )

        catalogue = consolidate_peaks(channel_peaks, group_peaks)
        candidates = investigate_candidates(frequencies, groups, group_peaks)
        harmonics = analyse_harmonics(catalogue)

        print("Calculating spectrograms...")

        tf_freqs, times, spectra = calculate_spectrograms(raw)

        variability, axis_summary = analyse_variability(
            raw, tf_freqs, spectra, catalogue
        )

        tables = {
            "channel_peaks": channel_peaks,
            "group_peaks": group_peaks,
            "peak_catalogue": catalogue,
            "candidate_frequencies": candidates,
            "harmonic_relationships": harmonics,
            "channel_variability": variability,
            "axis_variability": axis_summary
        }

        for name, table in tables.items():
            table.to_csv(folder / f"{name}.csv", index=False)

        plot_detected_peaks(frequencies, groups, group_peaks, figures)
        plot_candidates(frequencies, groups, figures)
        plot_spectrograms(raw, tf_freqs, times, spectra, figures)
        plot_variability(variability, catalogue, figures)

        np.savez_compressed(
            folder / "baseline_psd.npz",
            frequencies=frequencies,
            psd=psds,
            channel_names=np.asarray(raw.ch_names, dtype=str),
            channel_axes=np.asarray([
                get_sensor_axis(n) for n in raw.ch_names
            ], dtype=str)
        )

        log = {
            "Recording": folder.name,
            "Input": str(processed_path),
            "Baseline": "HFC-corrected MEG",
            "Number_of_channels": len(raw.ch_names),
            "Sampling_frequency_Hz": raw.info["sfreq"],
            "PSD_method": "Welch",
            "PSD_window": "Hann",
            "PSD_window_seconds": PSD_WINDOW,
            "PSD_overlap_fraction": PSD_OVERLAP,
            "PSD_units": "T^2/Hz",
            "Frequency_bin_spacing_Hz": float(frequencies[1] - frequencies[0]),
            "Minimum_frequency_Hz": MIN_FREQUENCY,
            "Maximum_plot_frequency_Hz": MAX_PLOT_FREQUENCY,
            "Peak_prominence_threshold_dB": PROMINENCE_DB,
            "Peak_to_background_threshold_dB": BACKGROUND_DB,
            "Background_inner_Hz": BACKGROUND_INNER_HZ,
            "Background_outer_Hz": BACKGROUND_OUTER_HZ,
            "Bandwidth_definition": "Half prominence in dB",
            "Candidate_frequencies_Hz": CANDIDATE_FREQUENCIES,
            "Candidate_tolerance_Hz": CANDIDATE_TOLERANCE,
            "Peak_matching_tolerance_Hz": PEAK_MATCH_TOLERANCE,
            "Harmonic_tolerance_Hz": HARMONIC_TOLERANCE,
            "Number_of_time_windows": len(times),
            "Detected_peak_clusters": len(catalogue)
        }

        with open(folder / "noise_characterisation_log.json", "w") as file:
            json.dump(log, file, indent=4)

        print(f"Detected frequency clusters: {len(catalogue)}")

        print("\nMost widely detected residual peaks:")
        print(catalogue.sort_values(
            ["Detected_channels", "Maximum_peak_to_background_dB"],
            ascending=False
        ).head(10).to_string(index=False))

        print("\nCandidate frequencies:")
        print(candidates.to_string(index=False))

        return catalogue

    finally:
        raw.close()


# -------------------- Cross-recording summary --------------------

def summarise_dataset(recordings, output_dir):
    output_dir = Path(output_dir)
    tables = []

    for path in recordings:
        recording = Path(path).stem
        folder = output_dir / recording

        table = pd.read_csv(folder / "peak_catalogue.csv")

        with open(folder / "noise_characterisation_log.json") as file:
            log = json.load(file)

        table["Recording"] = recording
        table["Affected_channels_percent"] = (
            100 * table["Detected_channels"] / log["Number_of_channels"]
        )

        tables.append(table)

    if not tables:
        return

    combined = pd.concat(tables, ignore_index=True)
    rows = []
    total = len(tables)

    for cluster in frequency_clusters(combined["Frequency_Hz"]):
        group = combined[combined["Frequency_Hz"].isin(cluster)]

        # Count each recording only once per frequency cluster.
        group = group.sort_values(
            ["Detected_channels", "Maximum_peak_to_background_dB"],
            ascending=False
        ).drop_duplicates("Recording")

        detected = group["Recording"].nunique()

        rows.append({
            "Frequency_Hz": group["Frequency_Hz"].median(),
            "Recordings_detected": detected,
            "Total_recordings": total,
            "Recording_prevalence_percent": 100 * detected / total,
            "Median_affected_channels_percent": (
                group["Affected_channels_percent"].median()
            ),
            "Median_maximum_peak_to_background_dB": (
                group["Maximum_peak_to_background_dB"].median()
            )
        })

    if not rows:
        print("No spectral peaks available for dataset summary.")
        return

    summary = pd.DataFrame(rows).sort_values(
        ["Recordings_detected", "Median_affected_channels_percent"],
        ascending=False
    )

    summary.to_csv(
        output_dir / "dataset_peak_summary.csv", index=False
    )

    top = summary.head(15)

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.bar(
        top["Frequency_Hz"].map(lambda f: f"{f:g}"),
        top["Recording_prevalence_percent"],
        color="steelblue"
    )

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Recording prevalence (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Residual noise prevalence across {total} recordings")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save_figure(fig, output_dir / "dataset_peak_prevalence.png")

    print("\nDataset peak summary saved.")