import json

import mne
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.signal import welch

from src.config import RESULTS_DIR, WINDOW_SEC, OVERLAP
from src.spectral_analysis import to_db

from src.spectrum_interpolation import (
    get_denoising_frequencies,
    HALF_WIDTH
)


# Use four seconds on either side of each boundary.
# This gives us enough data for our usual Welch PSD settings.
WINDOW_DURATION = 4.0

# Compare boundaries with ordinary locations 10 seconds away.
CONTROL_OFFSET = 10.0

# Show one second on either side of the worst boundary.
PLOT_DURATION = 1.0

OUTPUT_DIR = RESULTS_DIR / "boundary_analysis"


def rms(data, axis=-1):
    return np.sqrt(np.mean(data ** 2, axis=axis))


def safe_ratio(numerator, denominator):
    return numerator / np.maximum(
        denominator, np.finfo(float).tiny
    )


def read_window(raw, channels, center, half_window):
    # Read only the small section we need.
    # There is no reason to load the entire recording into RAM.
    return raw.get_data(
        picks=channels,
        start=center - half_window,
        stop=center + half_window
    )


def off_target_change(before, after, sfreq, targets):
    # Use the same Welch settings as the rest of the project.
    nperseg = int(WINDOW_SEC * sfreq)

    freqs, psd_before = welch(
        before,
        fs=sfreq,
        window="hamming",
        nperseg=nperseg,
        noverlap=int(nperseg * OVERLAP),
        axis=-1,
        detrend="constant"
    )

    _, psd_after = welch(
        after,
        fs=sfreq,
        window="hamming",
        nperseg=nperseg,
        noverlap=int(nperseg * OVERLAP),
        axis=-1,
        detrend="constant"
    )

    # Exclude the intended correction bands.
    # We want to see whether other frequencies were affected.
    mask = (
        (freqs >= 3)
        & (freqs < sfreq / 2)
    )

    for target in targets:
        mask &= np.abs(freqs - target) > HALF_WIDTH

    difference = (
        to_db(psd_after[:, mask])
        - to_db(psd_before[:, mask])
    )

    # Median absolute spectral change for each channel.
    return np.median(np.abs(difference), axis=1)


def measure_location(
    raw,
    cleaned,
    channels,
    center,
    targets
):
    sfreq = raw.info["sfreq"]
    half_window = int(WINDOW_DURATION * sfreq)

    before = read_window(
        raw, channels, center, half_window
    )

    after = read_window(
        cleaned, channels, center, half_window
    )

    # The correction is what ZapLine-plus actually changed.
    correction = after - before

    middle = half_window

    # Measure the jump at the exact sample where two
    # independently processed blocks meet.
    jump_before = np.abs(
        before[:, middle] - before[:, middle - 1]
    )

    jump_after = np.abs(
        after[:, middle] - after[:, middle - 1]
    )

    jump_correction = np.abs(
        correction[:, middle]
        - correction[:, middle - 1]
    )

    # Compare that jump with normal sample-to-sample changes
    # within the same local window, excluding the central jump.
    normal_jumps = np.abs(
        np.diff(correction, axis=1)
    )

    normal_jumps = np.delete(
        normal_jumps, middle - 1, axis=1
    )

    normal_jump_95 = np.percentile(
        normal_jumps, 95, axis=1
    )

    correction_jump_ratio = safe_ratio(
        jump_correction, normal_jump_95
    )

    # Compare amplitude changes immediately before and after
    # the location, relative to the original HFC signal.
    before_left = before[:, :middle]
    before_right = before[:, middle:]

    after_left = after[:, :middle]
    after_right = after[:, middle:]

    # Remove local means when measuring signal fluctuations.
    before_left = before_left - before_left.mean(
        axis=1, keepdims=True
    )

    before_right = before_right - before_right.mean(
        axis=1, keepdims=True
    )

    after_left = after_left - after_left.mean(
        axis=1, keepdims=True
    )

    after_right = after_right - after_right.mean(
        axis=1, keepdims=True
    )

    gain_left = safe_ratio(
        rms(after_left), rms(before_left)
    )

    gain_right = safe_ratio(
        rms(after_right), rms(before_right)
    )

    rms_change_db = 20 * np.log10(
        np.maximum(
            safe_ratio(gain_right, gain_left),
            np.finfo(float).tiny
        )
    )

    spectral_change = off_target_change(
        before, after, sfreq, targets
    )

    return pd.DataFrame({
        "channel": channels,
        "baseline_jump_fT": jump_before * 1e15,
        "cleaned_jump_fT": jump_after * 1e15,
        "correction_jump_fT": jump_correction * 1e15,
        "correction_jump_ratio": correction_jump_ratio,
        "rms_change_db": rms_change_db,
        "absolute_rms_change_db": np.abs(rms_change_db),
        "off_target_change_db": spectral_change
    })


def analyze_recording(recording):
    baseline_path = (
        RESULTS_DIR / recording / "hfc_raw.fif"
    )

    folder = (
        RESULTS_DIR
        / "denoising"
        / "zapline_plus"
        / recording
    )

    cleaned_path = folder / "zapline_plus_raw.fif"

    # Read the actual block duration from the processing log.
    # This avoids using incorrect boundaries if we change
    # the block duration in a future experiment.
    with open(
        folder / "processing_log.json",
        encoding="utf-8"
    ) as file:
        log = json.load(file)

    block_duration = log["block_duration_sec"]

    targets = log.get(
        "target_frequencies_hz",
        get_denoising_frequencies(recording)
    )

    raw = mne.io.read_raw_fif(
        baseline_path, preload=False, verbose=False
    )

    cleaned = mne.io.read_raw_fif(
        cleaned_path, preload=False, verbose=False
    )

    tables = []

    try:
        # Both recordings must represent exactly the same samples.
        # Otherwise a boundary comparison would be meaningless.
        if (
            raw.n_times != cleaned.n_times
            or raw.info["sfreq"] != cleaned.info["sfreq"]
            or raw.ch_names != cleaned.ch_names
            or raw.first_samp != cleaned.first_samp
            or set(raw.info["bads"]) != set(cleaned.info["bads"])
        ):
            raise ValueError(
                f"Recording mismatch: {recording}"
            )

        sfreq = raw.info["sfreq"]

        picks = mne.pick_types(
            raw.info, meg="mag", exclude="bads"
        )

        channels = [
            raw.ch_names[i] for i in picks
        ]

        block_samples = int(block_duration * sfreq)
        half_window = int(WINDOW_DURATION * sfreq)
        offset = int(CONTROL_OFFSET * sfreq)

        boundaries = range(
            block_samples,
            raw.n_times,
            block_samples
        )

        for boundary in boundaries:

            # Skip boundaries too close to the recording ends
            # because we cannot extract a complete window.
            if (
                boundary - half_window < 0
                or boundary + half_window > raw.n_times
            ):
                continue

            controls = [
                boundary - offset,
                boundary + offset
            ]

            controls = [
                center for center in controls
                if center - half_window >= 0
                and center + half_window <= raw.n_times
            ]

            if not controls:
                continue

            print(
                f"  Boundary at {boundary / sfreq:.1f} s"
            )

            locations = [
                (boundary, "boundary")
            ] + [
                (center, "control")
                for center in controls
            ]

            for center, location_type in locations:

                table = measure_location(
                    raw,
                    cleaned,
                    channels,
                    center,
                    targets
                )

                table["recording"] = recording
                table["boundary_sec"] = boundary / sfreq
                table["location_sec"] = center / sfreq
                table["location_type"] = location_type

                table["axis"] = table["channel"].apply(
                    lambda name: name.rsplit(" ", 1)[-1]
                )

                tables.append(table)

    finally:
        raw.close()
        cleaned.close()

    if not tables:
        return pd.DataFrame()

    return pd.concat(tables, ignore_index=True)


def summarize_boundaries(results):
    # First combine channels at each location.
    # Channels are not independent recording sessions.
    metrics = [
        "correction_jump_ratio",
        "correction_jump_fT",
        "absolute_rms_change_db",
        "off_target_change_db"
    ]

    locations = results.groupby([
        "recording",
        "boundary_sec",
        "location_sec",
        "location_type"
    ])[metrics].median().reset_index()

    # Each boundary is compared with its nearby control locations.
    paired = locations.groupby([
        "recording",
        "boundary_sec",
        "location_type"
    ])[metrics].median().unstack("location_type")

    rows = []

    for (recording, boundary), values in paired.iterrows():

        row = {
            "recording": recording,
            "boundary_sec": boundary
        }

        for metric in metrics:

            boundary_value = values[(metric, "boundary")]
            control_value = values[(metric, "control")]

            row[f"{metric}_boundary"] = boundary_value
            row[f"{metric}_control"] = control_value

            row[f"{metric}_difference"] = (
                boundary_value - control_value
            )

        rows.append(row)

    return pd.DataFrame(rows)


def plot_summary(summary):
    # Points above the diagonal indicate that the metric
    # was larger at the boundary than at its controls.
    metrics = [
        (
            "correction_jump_ratio",
            "Correction jump ratio"
        ),
        (
            "correction_jump_fT",
            "Correction jump (fT)"
        ),
        (
            "absolute_rms_change_db",
            "Absolute RMS change (dB)"
        ),
        (
            "off_target_change_db",
            "Off-target PSD change (dB)"
        )
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 9)
    )

    for ax, (metric, label) in zip(
        axes.ravel(), metrics
    ):
        control = summary[f"{metric}_control"]
        boundary = summary[f"{metric}_boundary"]

        ax.scatter(
            control, boundary, alpha=0.65
        )

        maximum = max(
            control.max(),
            boundary.max(),
            1e-12
        ) * 1.05

        ax.plot(
            [0, maximum],
            [0, maximum],
            "--",
            color="gray"
        )

        ax.set_xlim(0, maximum)
        ax.set_ylim(0, maximum)

        ax.set_xlabel("Control locations")
        ax.set_ylabel("Block boundaries")
        ax.set_title(label)
        ax.grid(alpha=0.3)

    fig.suptitle(
        "Boundary artefact assessment"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "boundary_summary.png",
        dpi=200
    )

    plt.close(fig)


def plot_worst_boundary(results):
    # Inspect the channel with the largest correction jump
    # relative to its ordinary local sample differences.
    boundaries = results[
        results["location_type"] == "boundary"
    ]

    worst = boundaries.loc[
        boundaries["correction_jump_ratio"].idxmax()
    ]

    recording = worst["recording"]
    channel = worst["channel"]
    boundary = worst["boundary_sec"]

    raw = mne.io.read_raw_fif(
        RESULTS_DIR / recording / "hfc_raw.fif",
        preload=False,
        verbose=False
    )

    cleaned = mne.io.read_raw_fif(
        RESULTS_DIR
        / "denoising"
        / "zapline_plus"
        / recording
        / "zapline_plus_raw.fif",
        preload=False,
        verbose=False
    )

    try:
        sfreq = raw.info["sfreq"]

        center = round(boundary * sfreq)
        half_window = int(PLOT_DURATION * sfreq)

        before = read_window(
            raw, [channel], center, half_window
        )[0] * 1e15

        after = read_window(
            cleaned, [channel], center, half_window
        )[0] * 1e15

        correction = after - before

        times = (
            np.arange(len(before)) - half_window
        ) / sfreq

        fig, axes = plt.subplots(
            3, 1, figsize=(12, 8), sharex=True
        )

        signals = [
            before - before.mean(),
            after - after.mean(),
            correction
        ]

        labels = [
            "HFC baseline",
            "Blockwise ZapLine-plus",
            "Correction introduced by denoising"
        ]

        for ax, signal, label in zip(
            axes, signals, labels
        ):
            ax.plot(times, signal, linewidth=0.8)

            ax.axvline(
                0,
                linestyle="--",
                color="red",
                label="Block boundary"
            )

            ax.set_title(label)
            ax.set_ylabel("Amplitude (fT)")
            ax.grid(alpha=0.3)
            ax.legend()

        # Keep the first two plots on the same amplitude scale.
        limit = max(
            np.max(np.abs(signals[0])),
            np.max(np.abs(signals[1]))
        )

        if limit > 0:
            axes[0].set_ylim(-limit, limit)
            axes[1].set_ylim(-limit, limit)

        axes[-1].set_xlabel(
            "Time relative to boundary (s)"
        )

        fig.suptitle(
            f"{recording}\n"
            f"{channel} | Boundary: {boundary:.1f} s"
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / "worst_boundary.png",
            dpi=200
        )

        # A closer view can reveal a sudden one-sample jump
        # that might not be visible in the two-second plot.
        for ax in axes:
            ax.set_xlim(-0.02, 0.02)

        fig.savefig(
            OUTPUT_DIR / "worst_boundary_zoom.png",
            dpi=200
        )

        plt.close(fig)

        print("\nWorst observed correction jump:")
        print(worst.to_string())

    finally:
        raw.close()
        cleaned.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    inventory = pd.read_csv(
        RESULTS_DIR / "recording_inventory.csv"
    )

    all_results = []

    for recording in inventory["recording"]:

        print(f"\nProcessing: {recording}")

        results = analyze_recording(recording)

        if not results.empty:
            all_results.append(results)

    if not all_results:
        raise RuntimeError("No valid boundaries found.")

    results = pd.concat(
        all_results, ignore_index=True
    )

    results.to_csv(
        OUTPUT_DIR / "boundary_channels.csv",
        index=False
    )

    summary = summarize_boundaries(results)

    summary.to_csv(
        OUTPUT_DIR / "boundary_summary.csv",
        index=False
    )

    # Average within recordings before comparing across them.
    # This prevents longer recordings from dominating the results.
    recording_summary = summary.groupby(
        "recording"
    ).median(numeric_only=True)

    recording_summary = recording_summary.drop(
        columns=["boundary_sec"]
    ).reset_index()

    recording_summary.to_csv(
        OUTPUT_DIR / "recording_summary.csv",
        index=False
    )

    plot_summary(summary)
    plot_worst_boundary(results)

    print("\n" + "=" * 60)
    print("BOUNDARY ANALYSIS RESULTS")
    print("=" * 60)

    print(f"Recordings evaluated: {results['recording'].nunique()}")
    print(f"Internal boundaries evaluated: {len(summary)}")

    metrics = [
        "correction_jump_ratio",
        "correction_jump_fT",
        "absolute_rms_change_db",
        "off_target_change_db"
    ]

    for metric in metrics:

        boundary = recording_summary[
            f"{metric}_boundary"
        ].median()

        control = recording_summary[
            f"{metric}_control"
        ].median()

        print(f"\n{metric}")
        print(f"  Boundary median: {boundary:.4f}")
        print(f"  Control median:  {control:.4f}")

    # This is a descriptive diagnostic, not an automatic
    # statistical proof that the boundaries are artefact-free.
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()