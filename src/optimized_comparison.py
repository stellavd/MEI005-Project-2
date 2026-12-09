import gc
import json

from time import perf_counter

import mne
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import RESULTS_DIR
from src.spectral_analysis import compute_psd

from src.spectrum_interpolation import (
    get_denoising_frequencies
)

from src.sensitivity_analysis import (
    apply_alternative,
    evaluate_setting,
    load_original_runtimes
)


OUTPUT_DIR = RESULTS_DIR / "optimized_comparison"

# These settings performed better during our sensitivity analysis.
# We now want to see whether that improvement holds across all recordings.
SETTINGS = {
    "interpolation": {
        "original": 1.0,
        "optimized": 0.5,
        "labels": ["±1 Hz", "±0.5 Hz"]
    },
    "zapline": {
        "original": 1,
        "optimized": 2,
        "labels": ["1 component", "2 components"]
    }
}


def save_results(results, frequency_results):
    # Save our progress after each experiment so that completed
    # measurements are not lost if the pipeline is interrupted.
    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "recording_comparison.csv",
        index=False
    )

    pd.concat(
        frequency_results,
        ignore_index=True
    ).to_csv(
        OUTPUT_DIR / "frequency_comparison.csv",
        index=False
    )


def summarize_results(results):
    # Each recording contributes equally to the final summary,
    # regardless of its duration or number of good channels.
    summary = results.groupby([
        "method",
        "configuration",
        "parameter_value"
    ]).agg(
        n_recordings=("recording", "nunique"),

        median_attenuation_db=(
            "attenuation_db", "median"
        ),

        attenuation_std_db=(
            "attenuation_db", "std"
        ),

        median_off_target_db=(
            "off_target_db", "median"
        ),

        median_neighbour_change_db=(
            "neighbour_change_db", "median"
        ),

        median_overcorrection_percent=(
            "overcorrection_percent", "median"
        ),

        median_negative_attenuation_percent=(
            "negative_attenuation_percent", "median"
        ),

        mean_runtime_sec=(
            "runtime_sec", "mean"
        )
    ).reset_index()

    return summary


def paired_comparison(results):
    # Compare each recording with itself under the two settings.
    # This is more informative than comparing unrelated averages.
    metrics = [
        "attenuation_db",
        "off_target_db",
        "neighbour_change_db",
        "overcorrection_percent",
        "negative_attenuation_percent"
    ]

    rows = []

    for method in SETTINGS:

        subset = results[
            results["method"] == method
        ]

        for metric in metrics:

            table = subset.pivot(
                index="recording",
                columns="configuration",
                values=metric
            ).dropna()

            difference = (
                table["optimized"] - table["original"]
            )

            # Higher attenuation is desirable. For the other
            # metrics, a reduction is generally preferable.
            if metric == "attenuation_db":
                improved = difference > 0
            else:
                improved = difference < 0

            rows.append({
                "method": method,
                "metric": metric,
                "n_recordings": len(table),

                "original_median": table[
                    "original"
                ].median(),

                "optimized_median": table[
                    "optimized"
                ].median(),

                "median_paired_difference": difference.median(),

                "recordings_improved": int(improved.sum()),

                "recordings_unchanged": int(
                    (difference == 0).sum()
                )
            })

    return pd.DataFrame(rows)


def plot_comparison(results):
    # Connect measurements from the same recording.
    # This lets us see whether an improvement is consistent
    # or driven by only a few recordings.
    metrics = {
        "attenuation_db": "Attenuation (dB)",
        "off_target_db": "Off-target change (dB)",
        "overcorrection_percent": "Potential overcorrection (%)"
    }

    fig, axes = plt.subplots(
        2, 3,
        figsize=(13, 9)
    )

    for i, (method, settings) in enumerate(SETTINGS.items()):

        subset = results[
            results["method"] == method
        ]

        for j, (metric, label) in enumerate(metrics.items()):

            ax = axes[i, j]

            table = subset.pivot(
                index="recording",
                columns="configuration",
                values=metric
            ).dropna()

            table = table[["original", "optimized"]]

            for _, row in table.iterrows():

                ax.plot(
                    [0, 1],
                    row.to_numpy(),
                    color="gray",
                    alpha=0.4,
                    marker="o",
                    markersize=3
                )

            # Highlight the median across all recordings.
            ax.plot(
                [0, 1],
                table.median().to_numpy(),
                color="tab:blue",
                linewidth=3,
                marker="o",
                label="Median"
            )

            ax.set_xticks([0, 1])
            ax.set_xticklabels(settings["labels"])

            ax.set_ylabel(label)
            ax.set_title(method.capitalize())
            ax.grid(alpha=0.3)
            ax.legend()

    fig.suptitle(
        "Original versus optimized configurations"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "optimized_comparison.png",
        dpi=200
    )

    plt.close(fig)


def plot_frequency_comparison(results):
    # An overall attenuation value can hide differences at
    # individual frequencies, especially our important 277 Hz peak.
    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9)
    )

    metrics = {
        "attenuation_db": "Median attenuation (dB)",
        "overcorrection_percent": "Potential overcorrection (%)"
    }

    for i, (method, settings) in enumerate(SETTINGS.items()):

        subset = results[
            (results["method"] == method)
            & (results["target_hz"] != 204)
        ]

        for j, (metric, label) in enumerate(metrics.items()):

            ax = axes[i, j]

            for configuration, name in zip(
                ["original", "optimized"],
                settings["labels"]
            ):

                values = subset[
                    subset["configuration"] == configuration
                ].groupby("target_hz")[metric].median()

                ax.plot(
                    values.index,
                    values.values,
                    marker="o",
                    label=name
                )

            ax.set_title(method.capitalize())
            ax.set_xlabel("Target frequency (Hz)")
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
            ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "frequency_comparison.png",
        dpi=200
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    inventory = pd.read_csv(
        RESULTS_DIR / "recording_inventory.csv"
    )

    recordings = inventory["recording"].tolist()

    # Retrieve the original runtimes from our previous experiments.
    runtimes = load_original_runtimes()

    results = []
    frequency_results = []

    for index, recording in enumerate(recordings, start=1):

        print("\n" + "=" * 60)
        print(f"Recording {index}/{len(recordings)}: {recording}")
        print("=" * 60)

        targets = get_denoising_frequencies(recording)

        # Both configurations must start from the same HFC baseline.
        baseline = mne.io.read_raw_fif(
            RESULTS_DIR / recording / "hfc_raw.fif",
            preload=True,
            verbose=False
        )

        try:

            psd_before = compute_psd(baseline)

            for method, settings in SETTINGS.items():

                print(f"\nMethod: {method}")

                # We already have the original denoised recording.
                # There is no need to run the original method again.
                original_path = (
                    RESULTS_DIR / "denoising" / method
                    / recording / f"{method}_raw.fif"
                )

                original = mne.io.read_raw_fif(
                    original_path,
                    preload=False,
                    verbose=False
                )

                try:

                    row, frequencies = evaluate_setting(
                        baseline,
                        original,
                        psd_before,
                        targets,
                        recording,
                        method,
                        settings["original"],
                        runtimes[(recording, method)],
                        original_setting=True
                    )

                    row["configuration"] = "original"
                    frequencies["configuration"] = "original"

                    results.append(row)
                    frequency_results.append(frequencies)

                finally:
                    original.close()

                # Run only the improved configuration.
                # We reuse the same functions as the sensitivity study.
                print(
                    f"Testing optimized setting: "
                    f"{settings['optimized']}"
                )

                cleaned = None

                try:

                    start = perf_counter()

                    cleaned = apply_alternative(
                        method,
                        baseline,
                        targets,
                        settings["optimized"],
                        recording
                    )

                    runtime = perf_counter() - start

                    row, frequencies = evaluate_setting(
                        baseline,
                        cleaned,
                        psd_before,
                        targets,
                        recording,
                        method,
                        settings["optimized"],
                        runtime
                    )

                    row["configuration"] = "optimized"
                    frequencies["configuration"] = "optimized"

                    results.append(row)
                    frequency_results.append(frequencies)

                    print(
                        f"Attenuation: "
                        f"{row['attenuation_db']:.2f} dB"
                    )

                    print(
                        f"Off-target change: "
                        f"{row['off_target_db']:.4f} dB"
                    )

                    print(
                        f"Potential overcorrection: "
                        f"{row['overcorrection_percent']:.2f}%"
                    )

                    print(
                        f"Runtime: {runtime:.2f} seconds"
                    )

                finally:

                    # We only need the evaluation measurements.
                    # Saving another 34 FIF files would take up
                    # unnecessary space on the laptop.
                    if cleaned is not None:
                        cleaned.close()
                        del cleaned

                    gc.collect()

                save_results(results, frequency_results)

        finally:

            baseline.close()
            del baseline, psd_before
            gc.collect()

        print(f"\nCompleted: {recording}")

    results = pd.DataFrame(results)

    frequency_results = pd.concat(
        frequency_results,
        ignore_index=True
    )

    summary = summarize_results(results)
    paired = paired_comparison(results)

    summary.to_csv(
        OUTPUT_DIR / "optimized_summary.csv",
        index=False
    )

    paired.to_csv(
        OUTPUT_DIR / "paired_comparison.csv",
        index=False
    )

    plot_comparison(results)
    plot_frequency_comparison(frequency_results)

    # Keep a record of what we changed and what stayed constant.
    log = {
        "n_recordings": len(recordings),
        "n_new_denoising_experiments": int(
            (results["configuration"] == "optimized").sum()
        ),
        "settings": SETTINGS,
        "baseline": "HFC-corrected MEG",
        "evaluation_half_width_hz": 1.0,
        "original_results_reused": True,
        "optimized_recordings_saved": False,
        "original_results_overwritten": False,
        "runtime_comparison": "Descriptive",
        "mne_version": mne.__version__
    }

    with open(
        OUTPUT_DIR / "processing_log.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(log, file, indent=4)

    print("\n" + "=" * 60)
    print("OPTIMIZED CONFIGURATION COMPARISON")
    print("=" * 60)

    print(summary.round(4).to_string(index=False))

    print("\nPaired improvements:")
    print(paired.round(4).to_string(index=False))

    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()