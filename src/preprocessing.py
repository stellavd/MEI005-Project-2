from pathlib import Path
import json
import re
import time
import platform

import mne
import numpy as np
import pandas as pd
import scipy
from scipy.signal import welch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -------------------- Parameters --------------------

HFC_ORDER = 1
LOW_RATIO = 0.01
PSD_WINDOW = 4.0
PSD_OVERLAP = 0.5
PLOT_DURATION = 10.0
MAX_FREQUENCY = 600
DPI = 150


# -------------------- Data loading --------------------

def find_recordings(data_dir):
    data_dir = Path(data_dir)

    recordings = sorted(
        p for p in data_dir.rglob("*task-EmptyRoom*_meg.fif")
        if p.is_file()
        and not any(
            part.startswith(".") or part == "__MACOSX"
            for part in p.relative_to(data_dir).parts
        )
    )

    if not recordings:
        raise FileNotFoundError(f"No recordings found in {data_dir}")

    print(f"\nFound {len(recordings)} recordings.")
    return recordings


def load_recording(file_path, preload=False):
    return mne.io.read_raw_fif(
        file_path, preload=preload, verbose=False
    )


def read_json(path):
    if path.exists():
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    return {}


def load_metadata(file_path):
    file_path = Path(file_path)
    metadata = read_json(file_path.with_suffix(".json"))

    channels_path = file_path.with_name(
        file_path.name.replace("_meg.fif", "_channels.tsv")
    )

    channels = (
        pd.read_csv(channels_path, sep="\t")
        if channels_path.exists() else pd.DataFrame()
    )

    prefix = file_path.name.split("_task-")[0]
    coords = read_json(
        file_path.parent / f"{prefix}_coordsystem.json"
    )

    return metadata, channels, coords


def get_sensor_axis(name):
    match = re.search(r"([XYZ])$", name.strip())
    return match.group(1) if match else "Unknown"


def get_sensor_name(name):
    return re.sub(r"\s+[XYZ]$", "", name.strip())


def get_marked_bads(raw, channels):
    bads = set(raw.info["bads"])

    if {"name", "status"}.issubset(channels.columns):
        bads.update(
            channels.loc[
                channels["status"].astype(str).str.strip().str.lower() == "bad",
                "name"
            ]
        )

    return bads


# -------------------- Dataset inventory --------------------

def create_inventory(recordings, output_dir):
    rows = []

    for path in recordings:
        raw = load_recording(path)
        metadata, channels, coords = load_metadata(path)

        picks = mne.pick_types(raw.info, meg=True, exclude=[])
        names = [raw.ch_names[i] for i in picks]
        axes = [get_sensor_axis(name) for name in names]
        bads = get_marked_bads(raw, channels)

        rows.append({
            "Recording": path.stem,
            "File_path": str(path),
            "Subject": path.name.split("_")[0],
            "Session": path.name.split("_")[1],
            "Run": path.name.split("_run-")[1].split("_")[0],
            "Sampling_frequency_Hz": raw.info["sfreq"],
            "Duration_s": raw.n_times / raw.info["sfreq"],
            "Number_of_samples": raw.n_times,
            "Total_channels": len(raw.ch_names),
            "MEG_channels": len(names),
            "Non_MEG_channels": len(raw.ch_names) - len(names),
            "Number_of_sensors": len(set(map(get_sensor_name, names))),
            "X_channels": axes.count("X"),
            "Y_channels": axes.count("Y"),
            "Z_channels": axes.count("Z"),
            "Unknown_axis_channels": axes.count("Unknown"),
            "Marked_bad_MEG_channels": len(bads.intersection(names)),
            "Manufacturer": metadata.get("Manufacturer"),
            "Task": metadata.get("TaskName"),
            "Recording_type": metadata.get("RecordingType"),
            "Power_line_frequency_Hz": metadata.get("PowerLineFrequency"),
            "Software_filters": json.dumps(metadata.get("SoftwareFilters", {})),
            "Coordinate_system": coords.get("MEGCoordinateSystem"),
            "Coordinate_units": coords.get("MEGCoordinateUnits"),
            "Highpass_Hz": raw.info["highpass"],
            "Lowpass_Hz": raw.info["lowpass"],
            "File_size_MB": path.stat().st_size / 1e6
        })

        raw.close()

    inventory = pd.DataFrame(rows)
    inventory.to_csv(
        Path(output_dir) / "dataset_inventory.csv", index=False
    )

    return inventory


# -------------------- Quality control --------------------

def robust_zscore(values):
    median = np.median(values)
    mad = np.median(np.abs(values - median))

    if mad == 0:
        return np.full(len(values), np.nan)

    return 0.67448975 * (values - median) / mad


def detect_bad_channels(raw, channels, z_threshold=5.0, manual_bads=None):
    marked_bads = get_marked_bads(raw, channels)
    manual_bads = set(manual_bads or [])
    picks = mne.pick_types(raw.info, meg=True, exclude=[])

    names = {raw.ch_names[p] for p in picks}
    if not manual_bads.issubset(names):
        raise ValueError(f"Unknown bad channels: {manual_bads - names}")

    rows = []

    for pick in picks:
        name = raw.ch_names[pick]
        signal = raw.get_data(picks=[pick])[0]
        finite = np.all(np.isfinite(signal))

        rows.append({
            "Channel": name,
            "Sensor": get_sensor_name(name),
            "Axis": get_sensor_axis(name),
            "STD_fT": np.std(signal) * 1e15 if finite else np.nan,
            "RMS_fT": np.sqrt(np.mean(signal**2)) * 1e15
                      if finite else np.nan,
            "Difference_RMS_fT": np.sqrt(np.mean(np.diff(signal)**2)) * 1e15
                                 if finite else np.nan,
            "Flat_channel": bool(finite and np.ptp(signal) == 0),
            "Non_finite_values": not finite,
            "Originally_marked_bad": name in marked_bads,
            "Manually_excluded": name in manual_bads
        })

    qc = pd.DataFrame(rows)

    qc["Excluded"] = (
        qc["Flat_channel"]
        | qc["Non_finite_values"]
        | qc["Originally_marked_bad"]
        | qc["Manually_excluded"]
    )

    for column in [
        "STD_robust_z", "Difference_robust_z",
        "Relative_STD", "Relative_Difference_RMS",
        "Axis_median_STD_fT"
    ]:
        qc[column] = np.nan

    for axis in qc["Axis"].unique():
        group = qc["Axis"] == axis
        valid = group & ~qc["Excluded"]

        if valid.sum() < 3:
            continue

        std = qc.loc[valid, "STD_fT"].to_numpy()
        diff = qc.loc[valid, "Difference_RMS_fT"].to_numpy()

        median_std = np.median(std)
        median_diff = np.median(diff)

        qc.loc[valid, "STD_robust_z"] = robust_zscore(std)
        qc.loc[valid, "Difference_robust_z"] = robust_zscore(diff)
        qc.loc[group, "Axis_median_STD_fT"] = median_std

        if median_std > 0:
            qc.loc[group, "Relative_STD"] = (
                qc.loc[group, "STD_fT"] / median_std
            )

        if median_diff > 0:
            qc.loc[group, "Relative_Difference_RMS"] = (
                qc.loc[group, "Difference_RMS_fT"] / median_diff
            )

    qc["Low_relative_STD"] = qc["Relative_STD"] < LOW_RATIO
    qc["Low_relative_Difference_RMS"] = (
        qc["Relative_Difference_RMS"] < LOW_RATIO
    )

    qc["Potential_bad_channel"] = (
        (qc["STD_robust_z"].abs() > z_threshold)
        | (qc["Difference_robust_z"].abs() > z_threshold)
        | qc["Low_relative_STD"]
        | qc["Low_relative_Difference_RMS"]
    )

    qc["Requires_review"] = (
        qc["Potential_bad_channel"] & ~qc["Excluded"]
    )

    bads = qc.loc[qc["Excluded"], "Channel"].tolist()
    review = qc.loc[qc["Requires_review"], "Channel"].tolist()

    print(f"Excluded channels: {bads}")
    print(f"Channels requiring review: {review}")

    return bads, qc


# -------------------- Homogeneous field correction --------------------

def apply_hfc(raw, bad_channels):
    picks = mne.pick_types(raw.info, meg=True, exclude=[])

    good_names = [
        raw.ch_names[p] for p in picks
        if raw.ch_names[p] not in bad_channels
    ]

    if len(good_names) <= 3:
        raise ValueError("Insufficient good MEG channels for HFC.")

    corrected = raw.copy().pick(good_names)
    corrected.info["bads"] = []

    # Remove unrelated inactive projectors.
    for i in reversed(range(len(corrected.info["projs"]))):
        if not corrected.info["projs"][i]["active"]:
            corrected.del_proj(i)

    orientations = np.array([
        ch["loc"][9:12] for ch in corrected.info["chs"]
    ])

    if not np.all(np.isfinite(orientations)):
        raise ValueError("Invalid sensor orientations.")

    if np.any(np.linalg.norm(orientations, axis=1) == 0):
        raise ValueError("Missing sensor orientations.")

    if np.linalg.matrix_rank(orientations) < 3:
        raise ValueError("Sensor orientations do not span three dimensions.")

    corrected.load_data()

    projectors = mne.preprocessing.compute_proj_hfc(
        corrected.info, order=HFC_ORDER, verbose=False
    )

    if len(projectors) != 3:
        raise RuntimeError("Expected three first-order HFC projectors.")

    corrected.add_proj(projectors)
    corrected.apply_proj(verbose=False)

    if not all(p["active"] for p in corrected.info["projs"]):
        raise RuntimeError("Projector activation failed.")

    print(f"HFC applied. Retained channels: {len(good_names)}")

    return corrected


# -------------------- Power spectral density --------------------

def calculate_psd(signal, sfreq):
    nperseg = min(
        int(round(PSD_WINDOW * sfreq)), signal.shape[-1]
    )

    return welch(
        signal,
        fs=sfreq,
        window="hann",
        nperseg=nperseg,
        noverlap=int(nperseg * PSD_OVERLAP),
        detrend="constant",
        scaling="density",
        average="mean",
        axis=-1
    )


def psd_to_db(psd):
    return 10 * np.log10(
        np.maximum(np.asarray(psd) * 1e30, np.finfo(float).tiny)
    )


# -------------------- Quality control figures --------------------

def reference_channel(qc, axis):
    group = qc[
        (qc["Axis"] == axis)
        & ~qc["Potential_bad_channel"]
        & ~qc["Excluded"]
    ]

    if group.empty:
        return None

    distance = (
        group["STD_fT"] - group["STD_fT"].median()
    ).abs()

    return group.loc[distance.idxmin(), "Channel"]


def plot_qc(raw, qc, output_dir):
    fig, axes = plt.subplots(3, 1, figsize=(15, 11))

    for ax, axis in zip(axes, ["X", "Y", "Z"]):
        group = qc[qc["Axis"] == axis]

        colors = np.where(
            group["Excluded"], "red",
            np.where(group["Requires_review"], "orange", "steelblue")
        )

        ax.bar(group["Channel"], group["STD_fT"], color=colors)

        median = group["Axis_median_STD_fT"].median()
        ax.axhline(median, color="black", linestyle="--", label="Axis median")
        ax.axhline(
            median * LOW_RATIO, color="red",
            linestyle=":", label="Low amplitude threshold"
        )

        ax.set_yscale("log")
        ax.tick_params(axis="x", labelrotation=90, labelsize=7)
        ax.set_ylabel("STD (fT)")
        ax.set_title(f"{axis} axis")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Channel QC: blue = retained, orange = review, red = excluded")
    fig.tight_layout()
    fig.savefig(output_dir / "channel_qc_std.png", dpi=DPI)
    plt.close(fig)

    # Examine flagged and excluded channels against typical channels.
    flagged = qc[qc["Potential_bad_channel"] | qc["Excluded"]]

    sfreq = raw.info["sfreq"]
    stop = min(raw.n_times, int(PLOT_DURATION * sfreq))
    times = np.arange(stop) / sfreq

    for _, row in flagged.iterrows():
        if row["Non_finite_values"]:
            continue

        name = row["Channel"]
        ref = reference_channel(qc, row["Axis"])

        if ref is None:
            continue

        signal = raw.get_data(picks=[name])[0]
        reference = raw.get_data(picks=[ref])[0]

        fig, axes = plt.subplots(3, 1, figsize=(12, 9))

        for ax, data, label in [
            (axes[0], signal, name),
            (axes[1], reference, ref)
        ]:
            segment = data[:stop]
            ax.plot(times, (segment - segment.mean()) * 1e15, linewidth=0.7)
            ax.set_title(label)
            ax.set_ylabel("Amplitude (fT)")
            ax.set_xlabel("Time (s)")

        for data, label in [(signal, name), (reference, ref)]:
            f, psd = calculate_psd(data, sfreq)
            axes[2].plot(f, psd_to_db(psd), label=label)

        axes[2].set_xlim(0, MAX_FREQUENCY)
        axes[2].set_xlabel("Frequency (Hz)")
        axes[2].set_ylabel("PSD (dB re 1 fT²/Hz)")
        axes[2].legend()

        fig.tight_layout()
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
        fig.savefig(output_dir / f"{safe_name}_qc.png", dpi=DPI)
        plt.close(fig)


# -------------------- HFC evaluation --------------------

def evaluate_hfc(raw, corrected, qc, output_dir, figures_dir):
    sfreq = raw.info["sfreq"]

    if corrected.n_times != raw.n_times:
        raise ValueError("Raw and corrected recording lengths differ.")

    rows, psd_before, psd_after = [], [], []

    for name in corrected.ch_names:
        before = raw.get_data(picks=[name])[0]
        after = corrected.get_data(picks=[name])[0]

        std_before = np.std(before)
        std_after = np.std(after)
        tiny = np.finfo(float).tiny

        rows.append({
            "Channel": name,
            "Sensor": get_sensor_name(name),
            "Axis": get_sensor_axis(name),
            "STD_before_fT": std_before * 1e15,
            "STD_after_fT": std_after * 1e15,
            "STD_reduction_percent": 100 * (1 - std_after / std_before),
            "Variance_attenuation_dB": 10 * np.log10(
                max(std_before**2, tiny) / max(std_after**2, tiny)
            )
        })

        frequencies, p_before = calculate_psd(before, sfreq)
        _, p_after = calculate_psd(after, sfreq)

        psd_before.append(p_before)
        psd_after.append(p_after)

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        output_dir / "hfc_channel_comparison.csv", index=False
    )

    summary = comparison.groupby("Axis").agg(
        Number_of_channels=("Channel", "count"),
        Median_STD_before_fT=("STD_before_fT", "median"),
        Median_STD_after_fT=("STD_after_fT", "median"),
        Median_STD_reduction_percent=("STD_reduction_percent", "median"),
        Median_variance_attenuation_dB=("Variance_attenuation_dB", "median")
    )

    summary.to_csv(output_dir / "hfc_axis_summary.csv")

    psd_before = np.asarray(psd_before)
    psd_after = np.asarray(psd_after)
    channel_axes = comparison["Axis"].to_numpy(dtype=str)

    np.savez_compressed(
        output_dir / "hfc_psd_data.npz",
        frequencies=frequencies,
        psd_before=psd_before,
        psd_after=psd_after,
        channel_names=np.asarray(corrected.ch_names, dtype=str),
        channel_axes=channel_axes
    )

    # Median PSD before and after HFC.
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)

    for ax, group in zip(axes.flat, ["All channels", "X", "Y", "Z"]):
        mask = (
            np.ones(len(channel_axes), dtype=bool)
            if group == "All channels" else channel_axes == group
        )

        if not mask.any():
            ax.set_visible(False)
            continue

        ax.plot(
            frequencies, psd_to_db(np.median(psd_before[mask], axis=0)),
            label="Before HFC"
        )
        ax.plot(
            frequencies, psd_to_db(np.median(psd_after[mask], axis=0)),
            label="After HFC"
        )

        ax.set_xlim(0, MAX_FREQUENCY)
        ax.set_title(group)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (dB re 1 fT²/Hz)")
        ax.legend()
        ax.grid(alpha=0.25)

    fig.suptitle("Power spectral density before and after HFC")
    fig.tight_layout()
    fig.savefig(figures_dir / "hfc_psd_comparison.png", dpi=DPI)
    plt.close(fig)

    # Channel-wise variance attenuation.
    fig, axes = plt.subplots(3, 1, figsize=(15, 10))

    for ax, axis in zip(axes, ["X", "Y", "Z"]):
        group = comparison[comparison["Axis"] == axis]
        values = group["Variance_attenuation_dB"]

        ax.bar(
            group["Channel"], values,
            color=np.where(values >= 0, "steelblue", "orange")
        )

        ax.axhline(0, color="black", linewidth=0.8)
        ax.tick_params(axis="x", labelrotation=90, labelsize=7)
        ax.set_title(f"{axis} axis")
        ax.set_ylabel("Attenuation (dB)")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Channel-wise variance attenuation after HFC")
    fig.tight_layout()
    fig.savefig(figures_dir / "hfc_channel_attenuation.png", dpi=DPI)
    plt.close(fig)

    # Representative time series.
    stop = min(raw.n_times, int(PLOT_DURATION * sfreq))
    times = np.arange(stop) / sfreq

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    for ax, axis in zip(axes, ["X", "Y", "Z"]):
        name = reference_channel(qc, axis)

        if name is None or name not in corrected.ch_names:
            ax.set_visible(False)
            continue

        before = raw.get_data(picks=[name], stop=stop)[0]
        after = corrected.get_data(picks=[name], stop=stop)[0]

        ax.plot(times, (before - before.mean()) * 1e15,
                label="Before HFC", linewidth=0.7)
        ax.plot(times, (after - after.mean()) * 1e15,
                label="After HFC", linewidth=0.7)

        ax.set_title(f"{axis} axis - {name}")
        ax.set_ylabel("Amplitude (fT)")
        ax.set_xlabel("Time (s)")
        ax.legend()
        ax.grid(alpha=0.25)

    fig.suptitle("Representative time series before and after HFC")
    fig.tight_layout()
    fig.savefig(figures_dir / "hfc_time_series.png", dpi=DPI)
    plt.close(fig)

    attenuation = comparison["Variance_attenuation_dB"].median()
    reduction = comparison["STD_reduction_percent"].median()

    print(f"Median HFC attenuation: {attenuation:.2f} dB")
    print(f"Median STD reduction: {reduction:.2f}%")

    return float(attenuation), float(reduction)


# -------------------- Preprocessing pipeline --------------------

def preprocess_recording(
    file_path, output_dir, z_threshold=5.0, manual_bads=None
):
    start = time.perf_counter()
    file_path = Path(file_path)

    folder = Path(output_dir) / file_path.stem
    figures = folder / "Figures"
    figures.mkdir(parents=True, exist_ok=True)

    print(f"\nPreprocessing: {file_path.stem}")

    raw = load_recording(file_path)
    metadata, channels, coords = load_metadata(file_path)

    corrected = None

    try:
        # Quality control.
        bads, qc = detect_bad_channels(
            raw, channels, z_threshold, manual_bads
        )

        qc.to_csv(folder / "channel_quality_control.csv", index=False)
        plot_qc(raw, qc, figures)

        review = qc.loc[qc["Requires_review"], "Channel"].tolist()

        if review:
            print("WARNING: QC review pending. HFC baseline is provisional.")

        # HFC.
        hfc_start = time.perf_counter()
        corrected = apply_hfc(raw, bads)
        hfc_runtime = time.perf_counter() - hfc_start

        attenuation, reduction = evaluate_hfc(
            raw, corrected, qc, folder, figures
        )

        # Save corrected data.
        output_file = folder / f"{file_path.stem}_hfc_raw.fif"

        corrected.save(
            output_file, overwrite=True, fmt="double", verbose=False
        )

        # Reproducible processing log.
        log = {
            "Original_recording": str(file_path),
            "Processed_recording": str(output_file),
            "Sampling_frequency_Hz": raw.info["sfreq"],
            "Duration_s": raw.n_times / raw.info["sfreq"],
            "Original_MEG_channels": len(qc),
            "Remaining_MEG_channels": len(corrected.ch_names),
            "Excluded_channels": bads,
            "Manual_bad_channels": sorted(manual_bads or []),
            "Channels_requiring_review": review,
            "QC_review_pending": bool(review),
            "Baseline_status": "Provisional" if review else "No unresolved QC flags",
            "QC_z_threshold": z_threshold,
            "Low_relative_STD_threshold": LOW_RATIO,
            "Low_relative_difference_RMS_threshold": LOW_RATIO,
            "HFC_order": HFC_ORDER,
            "Original_projectors": [
                {"description": p["desc"], "active": bool(p["active"])}
                for p in raw.info["projs"]
            ],
            "Active_projectors_after_HFC": [
                p["desc"] for p in corrected.info["projs"] if p["active"]
            ],
            "Median_HFC_variance_attenuation_dB": attenuation,
            "Median_HFC_STD_reduction_percent": reduction,
            "PSD_method": "Welch",
            "PSD_window": "Hann",
            "PSD_window_seconds": PSD_WINDOW,
            "PSD_overlap_fraction": PSD_OVERLAP,
            "PSD_average": "mean",
            "PSD_detrend": "constant",
            "PSD_units": "T^2/Hz",
            "Additional_temporal_filtering": False,
            "Resampling": False,
            "Original_software_filters": metadata.get("SoftwareFilters", {}),
            "Coordinate_system": coords.get("MEGCoordinateSystem"),
            "HFC_runtime_seconds": hfc_runtime,
            "Total_preprocessing_runtime_seconds": time.perf_counter() - start,
            "Python_version": platform.python_version(),
            "MNE_version": mne.__version__,
            "NumPy_version": np.__version__,
            "SciPy_version": scipy.__version__,
            "Pandas_version": pd.__version__,
            "Matplotlib_version": matplotlib.__version__
        }

        with open(folder / "preprocessing_log.json", "w") as file:
            json.dump(log, file, indent=4)

        print(f"Preprocessing completed in {time.perf_counter() - start:.2f} s")

        return output_file

    finally:
        raw.close()
        if corrected is not None:
            corrected.close()