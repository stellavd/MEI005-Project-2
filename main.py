import argparse
import importlib
import json
import sys
import platform

from time import perf_counter
from importlib.metadata import version

import pandas as pd

from src import config

from src.config import (
    DATA_DIR,
    RESULTS_DIR,
    REPRESENTATIVE_SUBJECT
)

from src.data_loading import (
    find_recordings,
    load_recording,
    channel_information,
    get_metadata
)

from src.preprocessing import run_qc, apply_hfc

from src.spectral_analysis import (
    compute_psd,
    analyze_noise,
    find_harmonics,
    summarize_results
)

from src.visualization import (
    plot_timeseries,
    plot_psds,
    plot_shielding,
    plot_spectrograms,
    plot_channel_distribution,
    plot_bad_channels,
    plot_summary
)


# ============================================================
# OBJECTIVE 1: NOISE CHARACTERISATION AND HFC
# ============================================================

def run_preprocessing():

    start = perf_counter()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    files = find_recordings(DATA_DIR)

    if not files:
        raise FileNotFoundError(
            f"No recordings found in {DATA_DIR}"
        )

    print(f"Found {len(files)} recordings.")

    inventory = []
    all_channels = []
    all_peaks = []
    all_measurements = []
    all_harmonics = []

    # Save our software versions and processing parameters
    # so someone else can reproduce the same analysis.
    log = {
        "python": sys.version,
        "platform": platform.platform(),

        "versions": {
            package: version(package)
            for package in [
                "mne", "numpy", "scipy",
                "pandas", "matplotlib"
            ]
        },

        "parameters": {
            name: getattr(config, name)
            for name in dir(config)
            if name.isupper()
        },

        "recordings": [
            str(path.relative_to(DATA_DIR))
            for path in files
        ],

        "completed_recordings": []
    }

    log_path = RESULTS_DIR / "processing_log.json"

    with open(log_path, "w", encoding="utf-8") as file:
        json.dump(log, file, indent=4, default=str)

    for i, path in enumerate(files, start=1):

        name = path.stem

        print("\n" + "=" * 60)
        print(f"Recording {i}/{len(files)}: {name}")
        print("=" * 60)

        output_dir = RESULTS_DIR / name
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load the original empty-room recording and identify
        # unusual channels before applying spatial correction.
        raw = load_recording(path)
        raw = run_qc(raw)

        inventory.append(get_metadata(raw, path))

        channels = channel_information(raw)
        channels["recording"] = name
        all_channels.append(channels)

        # Only generate QC figures when channels are flagged.
        plot_bad_channels(
            raw,
            output_dir / "bad_channel_qc.png"
        )

        # Apply HFC using the approach from the MNE OPM tutorial.
        # We calculate the PSD before and after to see what
        # interference was removed by the spatial correction.
        print("Applying HFC")

        psd_before = compute_psd(raw)

        raw_hfc = apply_hfc(raw)
        psd_after = compute_psd(raw_hfc)

        if psd_before.ch_names != psd_after.ch_names:
            raise ValueError("PSD channel mismatch after HFC.")

        # The remaining interference after HFC is what we want
        # to investigate and remove using the four methods.
        print("Analyzing residual noise")

        peaks, measurements, times, freqs, spectra = (
            analyze_noise(raw_hfc, psd_after)
        )

        harmonics = find_harmonics(peaks)

        for table in [peaks, measurements, harmonics]:
            table["recording"] = name

        all_peaks.append(peaks)
        all_measurements.append(measurements)
        all_harmonics.append(harmonics)

        # All recordings are analysed numerically, but we only
        # need detailed figures from a representative recording.
        if REPRESENTATIVE_SUBJECT in name:

            plot_timeseries(
                raw,
                raw_hfc,
                output_dir / "timeseries.png"
            )

            plot_psds(
                psd_before,
                psd_after,
                output_dir / "psd_comparison.png"
            )

            plot_shielding(
                psd_before,
                psd_after,
                output_dir / "shielding.png"
            )

            plot_spectrograms(
                times,
                freqs,
                spectra,
                output_dir / "spectrogram.png"
            )

            plot_channel_distribution(
                measurements,
                output_dir / "channel_distribution.png"
            )

        # Save the common baseline for the denoising methods.
        # This avoids repeating HFC every time we test a method.
        raw_hfc.save(
            output_dir / "hfc_raw.fif",
            overwrite=True
        )

        strongest = peaks[
            (peaks["level"] == "group")
            & (peaks["name"] == "All")
        ].sort_values(
            "prominence_db",
            ascending=False
        )

        print("\nStrongest residual peaks:")

        print(strongest[[
            "frequency_hz",
            "psd_fT2_per_Hz",
            "prominence_db",
            "width_hz"
        ]].head(10).to_string(index=False))

        # The assignment specifically asks us to investigate
        # whether interference is present around 27 and 73 Hz.
        candidates = measurements[
            (measurements["level"] == "group")
            & (measurements["name"] == "All")
            & measurements["target_hz"].isin([27, 73])
        ]

        print("\nCandidate frequencies:")

        print(candidates[[
            "target_hz",
            "observed_hz",
            "peak_to_background_db",
            "detected",
            "persistence_percent"
        ]].to_string(index=False))

        log["completed_recordings"].append(name)

        with open(log_path, "w", encoding="utf-8") as file:
            json.dump(log, file, indent=4, default=str)

        raw.close()
        raw_hfc.close()

        # Release large recordings before loading the next one.
        del raw, raw_hfc, psd_before, psd_after, spectra

        print(f"\nCompleted: {name}")

    # Combine the recordings into shared result tables instead
    # of creating hundreds of separate CSV files.
    inventory = pd.DataFrame(inventory)
    channels = pd.concat(all_channels, ignore_index=True)
    peaks = pd.concat(all_peaks, ignore_index=True)

    measurements = pd.concat(
        all_measurements, ignore_index=True
    )

    harmonics = pd.concat(
        all_harmonics, ignore_index=True
    )

    tables = {
        "recording_inventory.csv": inventory,
        "channels.csv": channels,
        "noise_peaks.csv": peaks,
        "noise_measurements.csv": measurements,
        "harmonics.csv": harmonics
    }

    for filename, table in tables.items():

        table.to_csv(
            RESULTS_DIR / filename,
            index=False
        )

    # Summarise how often peaks occur and how stable they
    # are across all recordings.
    summary = summarize_results(measurements)

    summary.to_csv(
        RESULTS_DIR / "noise_summary.csv",
        index=False
    )

    # Examine the distribution of interference across X, Y
    # and Z channels within each recording.
    channel_summary = measurements[
        measurements["level"] == "channel"
    ].groupby([
        "recording", "axis", "target_hz"
    ]).agg(
        channels_evaluated=("name", "nunique"),
        channels_detected=("detected", "sum"),
        median_ratio_db=("peak_to_background_db", "median"),
        median_persistence_percent=("persistence_percent", "median")
    ).reset_index()

    channel_summary["detection_percent"] = (
        100
        * channel_summary["channels_detected"]
        / channel_summary["channels_evaluated"]
    )

    channel_summary.to_csv(
        RESULTS_DIR / "channel_summary.csv",
        index=False
    )

    plot_summary(summary, RESULTS_DIR)

    log["runtime_sec"] = perf_counter() - start

    with open(log_path, "w", encoding="utf-8") as file:
        json.dump(log, file, indent=4, default=str)

    print("\nNoise characterisation completed.")
    print(f"Results saved in: {RESULTS_DIR}")
    print(f"Runtime: {log['runtime_sec'] / 60:.2f} minutes")


# ============================================================
# OBJECTIVES 2 AND 3: DENOISING AND EVALUATION
# ============================================================

# Each method has its own script and main() function.
# We import modules only when needed, so running preprocessing
# does not require loading all denoising libraries.
MODULES = {
    "interpolation": "src.spectrum_interpolation",
    "zapline": "src.zapline",
    "zapline_plus": "src.zapline_plus",
    "zapline_cleanline": "src.zapline_cleanline",
    "boundary": "src.boundary_analysis",
    "evaluation": "src.evaluation",
    "sensitivity": "src.sensitivity_analysis",
    "optimized": "src.optimized_comparison"
}


# The order matters: all four methods start from HFC,
# except the combined method, which also needs ZapLine.
PIPELINE_ORDER = [
    "preprocessing",
    "interpolation",
    "zapline",
    "zapline_plus",
    "zapline_cleanline",
    "boundary",
    "evaluation",
    "sensitivity",
    "optimized"
]


def run_stage(stage):

    print("\n" + "=" * 70)
    print(f"PIPELINE STAGE: {stage.upper()}")
    print("=" * 70)

    start = perf_counter()

    if stage == "preprocessing":

        run_preprocessing()

    else:

        # All later stages depend on the HFC baseline and
        # recording inventory produced during preprocessing.
        inventory_path = (
            RESULTS_DIR / "recording_inventory.csv"
        )

        if not inventory_path.exists():

            raise FileNotFoundError(
                "Preprocessing results were not found. "
                "Run python main.py --stage preprocessing first."
            )

        module = importlib.import_module(
            MODULES[stage]
        )

        module.main()

    print(
        f"\nStage completed in "
        f"{(perf_counter() - start) / 60:.2f} minutes."
    )


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "OPM-MEG spectral noise characterisation "
            "and denoising comparison pipeline."
        )
    )

    parser.add_argument(
        "--stage",
        choices=PIPELINE_ORDER + ["denoising", "all"],
        help="Choose which part of the project to run."
    )

    parser.add_argument(
        "--method",
        choices=[
            "interpolation",
            "zapline",
            "zapline_plus",
            "zapline_cleanline",
            "all"
        ],
        help="Run a specific denoising method."
    )

    args = parser.parse_args()

    # With no arguments, show instructions rather than
    # accidentally launching several hours of processing.
    if args.stage is None and args.method is None:

        parser.print_help()
        return

    if args.stage is not None and args.method is not None:

        parser.error(
            "Use either --stage or --method, not both."
        )

    start = perf_counter()

    # Run only the four denoising methods.
    if args.method == "all" or args.stage == "denoising":

        stages = [
            "interpolation",
            "zapline",
            "zapline_plus",
            "zapline_cleanline"
        ]

    # Reproduce the complete project, including all
    # supplementary experiments, from the original dataset.
    elif args.stage == "all":

        # Do not silently mix existing denoising results with
        # newly generated preprocessing results.
        if RESULTS_DIR.exists() and any(RESULTS_DIR.iterdir()):

            parser.error(
                "The results directory is not empty. "
                "Move it to a backup location before running "
                "the complete pipeline, or select an individual stage."
            )

        stages = PIPELINE_ORDER

    elif args.method is not None:

        stages = [args.method]

    else:

        stages = [args.stage]

    for stage in stages:

        run_stage(stage)

    print("\n" + "=" * 70)
    print("REQUESTED PROCESSING COMPLETED")
    print("=" * 70)

    print(
        f"Total runtime: "
        f"{(perf_counter() - start) / 60:.2f} minutes"
    )

    print(f"Results directory: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
