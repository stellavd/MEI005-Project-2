import gc
import json

from time import perf_counter
from contextlib import contextmanager

import mne
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import RESULTS_DIR

from src.spectral_analysis import compute_psd

from src.evaluation import (
    evaluate_spectrum,
    check_recordings
)

from src import spectrum_interpolation
from src import zapline
from src import zapline_plus
from src import zapline_cleanline


# -------------------- Parameters --------------------

OUTPUT_DIR = RESULTS_DIR / "sensitivity_analysis"

# These recordings represent different noise conditions.
SELECTED_SUBJECTS = [
    "sub-mns03089",
    "sub-mns03094",
    "sub-mns03109"
]

# ZapLine-plus is expensive, so we only test one recording.
ZAPLINE_PLUS_SUBJECT = "sub-mns03089"

EXPERIMENTS = {
    "interpolation": {
        "parameter": "Half-width (Hz)",
        "original": 1.0,
        "alternatives": [0.5, 1.5]
    },

    "zapline": {
        "parameter": "Components",
        "original": 1,
        "alternatives": [2, 3]
    },

    "zapline_plus": {
        "parameter": "Block duration (s)",
        "original": 60,
        "alternatives": [30]
    },

    "zapline_cleanline": {
        "parameter": "Window duration (s)",
        "original": 4,
        "alternatives": [2, 8]
    }
}

METRICS = {
    "attenuation_db": "Median attenuation (dB)",
    "off_target_db": "Off-target change (dB)",
    "overcorrection_percent": "Potential overcorrection (%)"
}


# -------------------- Temporary parameter changes --------------------

@contextmanager
def temporary_parameter(module, name, value):
    # Some of our existing methods use module-level parameters.
    # Change them temporarily instead of duplicating their code.
    #
    # The original setting is restored even if an experiment fails.
    original = getattr(module, name)

    setattr(module, name, value)

    try:
        yield

    finally:
        setattr(module, name, original)


# -------------------- Apply alternative settings --------------------

def apply_alternative(method, raw, targets, value, recording):

    if method == "interpolation":

        with temporary_parameter(
            spectrum_interpolation,
            "HALF_WIDTH",
            float(value)
        ):

            return spectrum_interpolation.apply_spectrum_interpolation(
                raw, targets
            )

    elif method == "zapline":

        # Our existing ZapLine function already accepts the
        # number of components as an argument.
        return zapline.apply_zapline(
            raw,
            targets,
            n_components=int(value)
        )

    elif method == "zapline_plus":

        # Keep the five-second context and adaptive component
        # selection unchanged. Only the block duration changes.
        corrected = raw.copy().load_data()

        with temporary_parameter(
            zapline_plus,
            "BLOCK_DURATION",
            float(value)
        ):

            details, n_blocks = zapline_plus.zapline_plus_filter(
                raw,
                corrected,
                targets
            )

        details["recording"] = recording
        details["block_duration_sec"] = value

        details.to_csv(
            OUTPUT_DIR / "zapline_plus_30s_components.csv",
            index=False
        )

        return corrected

    elif method == "zapline_cleanline":

        # The standard ZapLine stage stays exactly the same.
        # We only investigate the effect of the fitting window.
        path = (
            RESULTS_DIR / "denoising" / "zapline"
            / recording / "zapline_raw.fif"
        )

        raw_zapline = mne.io.read_raw_fif(
            path,
            preload=True,
            verbose=False
        )

        try:

            with temporary_parameter(
                zapline_cleanline,
                "FILTER_LENGTH",
                f"{int(value)}s"
            ):

                return zapline_cleanline.apply_cleanline(
                    raw_zapline,
                    targets
                )

        finally:
            raw_zapline.close()

    else:
        raise ValueError(f"Unknown method: {method}")


# -------------------- Common evaluation --------------------

def evaluate_setting(
    baseline,
    cleaned,
    psd_before,
    targets,
    recording,
    method,
    value,
    runtime,
    original_setting=False
):

    check_recordings(baseline, cleaned)

    psd_after = compute_psd(cleaned)

    # Reuse the evaluation from Objective 3, including the
    # original evaluation bandwidth and overcorrection threshold.
    channels, frequencies = evaluate_spectrum(
        psd_before,
        psd_after,
        targets,
        recording,
        method
    )

    # Use the same seven common frequencies for the overall
    # attenuation summary. The recording-specific 204 Hz
    # interference is still included in the detailed results.
    common = frequencies[
        frequencies["target_hz"].isin(
            spectrum_interpolation.DENOISING_FREQS
        )
    ]

    # First summarize channels at each frequency, then take
    # the median across frequencies, as in Objective 3.
    frequency_medians = common.groupby(
        "target_hz"
    )["attenuation_db"].median()

    row = {
        "recording": recording,
        "method": method,
        "parameter": EXPERIMENTS[method]["parameter"],
        "parameter_value": value,
        "original_setting": original_setting,

        "attenuation_db": frequency_medians.median(),

        "off_target_db": channels[
            "median_absolute_off_target_db"
        ].median(),

        "neighbour_change_db": channels[
            "neighbour_change_db"
        ].median(),

        "overcorrection_percent": (
            100 * common.groupby("target_hz")[
                "potential_overcorrection"
            ].mean().mean()
        ),

        "negative_attenuation_percent": (
            100 * common.groupby("target_hz")[
                "negative_attenuation"
            ].mean().mean()
        ),

        "runtime_sec": runtime
    }

    # Save frequency-specific summaries too, because an overall
    # median could hide poor performance at important frequencies.
    frequency_summary = frequencies.groupby(
        "target_hz"
    ).agg(
        attenuation_db=("attenuation_db", "median"),
        residual_ratio_db=(
            "residual_peak_to_background_db", "median"
        ),
        overcorrection_percent=(
            "potential_overcorrection", "mean"
        )
    ).reset_index()

    frequency_summary["overcorrection_percent"] *= 100

    frequency_summary["recording"] = recording
    frequency_summary["method"] = method
    frequency_summary["parameter_value"] = value
    frequency_summary["original_setting"] = original_setting

    return row, frequency_summary


# -------------------- Original results --------------------

def load_original_runtimes():
    # The original methods have already been executed.
    # Retrieve their measured runtimes instead of rerunning them.
    runtimes = {}

    for method in EXPERIMENTS:

        path = (
            RESULTS_DIR / "denoising"
            / method / "processing_log.json"
        )

        with open(path, encoding="utf-8") as file:
            log = json.load(file)

        for entry in log["recordings"]:

            key = (entry["recording"], method)

            runtimes[key] = entry["runtime_sec"]

    return runtimes


# -------------------- Figures --------------------

def plot_sensitivity(results):

    fig, axes = plt.subplots(
        4, 3,
        figsize=(14, 14)
    )

    for row_index, (method, settings) in enumerate(
        EXPERIMENTS.items()
    ):

        subset = results[
            results["method"] == method
        ]

        for col_index, (metric, label) in enumerate(
            METRICS.items()
        ):

            ax = axes[row_index, col_index]

            # Each line represents the same recording tested
            # with different parameter values.
            for recording, group in subset.groupby("recording"):

                group = group.sort_values("parameter_value")

                subject = recording.split("_")[0]

                ax.plot(
                    group["parameter_value"],
                    group[metric],
                    marker="o",
                    label=subject
                )

            # The vertical line marks the configuration used
            # in our original comparison of the four methods.
            ax.axvline(
                settings["original"],
                color="gray",
                linestyle="--",
                alpha=0.7
            )

            ax.set_xlabel(settings["parameter"])
            ax.set_ylabel(label)

            ax.set_title(
                method.replace("_", " ").title()
            )

            ax.grid(alpha=0.3)

            if col_index == 0:
                ax.legend(fontsize=8)

    fig.suptitle("Denoising parameter sensitivity")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "sensitivity_comparison.png",
        dpi=200
    )

    plt.close(fig)


def plot_277hz(frequency_results):
    # The 277 Hz component was our strongest recurring
    # narrowband interference, so examine it separately.
    data = frequency_results[
        frequency_results["target_hz"] == 277
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 9)
    )

    for ax, (method, settings) in zip(
        axes.ravel(), EXPERIMENTS.items()
    ):

        subset = data[data["method"] == method]

        for recording, group in subset.groupby("recording"):

            group = group.sort_values("parameter_value")

            ax.plot(
                group["parameter_value"],
                group["attenuation_db"],
                marker="o",
                label=recording.split("_")[0]
            )

        ax.axvline(
            settings["original"],
            color="gray",
            linestyle="--"
        )

        ax.set_title(
            method.replace("_", " ").title()
        )

        ax.set_xlabel(settings["parameter"])
        ax.set_ylabel("Attenuation at 277 Hz (dB)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "sensitivity_277Hz.png",
        dpi=200
    )

    plt.close(fig)


# -------------------- Main experiment --------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    inventory = pd.read_csv(
        RESULTS_DIR / "recording_inventory.csv"
    )

    recordings = [
        recording
        for recording in inventory["recording"]
        if any(
            recording.startswith(subject + "_")
            for subject in SELECTED_SUBJECTS
        )
    ]

    if len(recordings) != len(SELECTED_SUBJECTS):
        raise RuntimeError(
            "Could not uniquely identify the selected recordings."
        )

    runtimes = load_original_runtimes()

    results = []
    frequency_results = []

    for recording in recordings:

        print("\n" + "=" * 60)
        print(f"Recording: {recording}")
        print("=" * 60)

        targets = (
            spectrum_interpolation.get_denoising_frequencies(
                recording
            )
        )

        baseline = mne.io.read_raw_fif(
            RESULTS_DIR / recording / "hfc_raw.fif",
            preload=True,
            verbose=False
        )

        try:

            psd_before = compute_psd(baseline)

            for method, settings in EXPERIMENTS.items():

                # Only test ZapLine-plus on the representative
                # recording to keep computational costs reasonable.
                if (
                    method == "zapline_plus"
                    and ZAPLINE_PLUS_SUBJECT not in recording
                ):
                    continue

                print(f"\nMethod: {method}")

                # Retrieve the original processed recording.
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

                    results.append(row)
                    frequency_results.append(frequencies)

                finally:
                    original.close()

                # Now test each alternative parameter value.
                for value in settings["alternatives"]:

                    print(
                        f"\nTesting {settings['parameter']}: "
                        f"{value}",
                        flush=True
                    )

                    cleaned = None

                    try:

                        start = perf_counter()

                        cleaned = apply_alternative(
                            method,
                            baseline,
                            targets,
                            value,
                            recording
                        )

                        runtime = perf_counter() - start

                        # For the combined method, include the
                        # cost of its unchanged ZapLine stage.
                        if method == "zapline_cleanline":

                            runtime += runtimes[
                                (recording, "zapline")
                            ]

                        row, frequencies = evaluate_setting(
                            baseline,
                            cleaned,
                            psd_before,
                            targets,
                            recording,
                            method,
                            value,
                            runtime
                        )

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
                            f"Overcorrection: "
                            f"{row['overcorrection_percent']:.2f}%"
                        )

                        print(
                            f"Runtime: {runtime:.2f} seconds"
                        )

                    finally:

                        if cleaned is not None:
                            cleaned.close()
                            del cleaned

                        gc.collect()

                    # Save progress after each experiment.
                    # If the laptop runs out of memory, we still
                    # retain the measurements already completed.
                    pd.DataFrame(results).to_csv(
                        OUTPUT_DIR / "sensitivity_results.csv",
                        index=False
                    )

                    pd.concat(
                        frequency_results,
                        ignore_index=True
                    ).to_csv(
                        OUTPUT_DIR / "frequency_sensitivity.csv",
                        index=False
                    )

        finally:

            baseline.close()
            del baseline
            gc.collect()

    results = pd.DataFrame(results)

    frequency_results = pd.concat(
        frequency_results,
        ignore_index=True
    )

    results.to_csv(
        OUTPUT_DIR / "sensitivity_results.csv",
        index=False
    )

    frequency_results.to_csv(
        OUTPUT_DIR / "frequency_sensitivity.csv",
        index=False
    )

    # Summarize the results across our selected recordings.
    summary = results.groupby([
        "method", "parameter", "parameter_value"
    ]).agg(
        n_recordings=("recording", "nunique"),
        attenuation_db=("attenuation_db", "median"),
        off_target_db=("off_target_db", "median"),
        overcorrection_percent=("overcorrection_percent", "median"),
        negative_attenuation_percent=(
            "negative_attenuation_percent", "median"
        ),
        mean_runtime_sec=("runtime_sec", "mean")
    ).reset_index()

    summary.to_csv(
        OUTPUT_DIR / "sensitivity_summary.csv",
        index=False
    )

    plot_sensitivity(results)
    plot_277hz(frequency_results)

    # Record the experimental design so that we can describe
    # exactly what was changed in the report.
    log = {
        "recordings": recordings,
        "zapline_plus_subject": ZAPLINE_PLUS_SUBJECT,
        "experiments": EXPERIMENTS,
        "evaluation_half_width_hz": 1.0,
        "n_alternative_experiments": int(
            (~results["original_setting"]).sum()
        ),
        "original_results_reused": True,
        "alternative_recordings_saved": False,
        "runtime_comparison": "Descriptive",
        "mne_version": mne.__version__,
        "numpy_version": np.__version__
    }

    with open(
        OUTPUT_DIR / "processing_log.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(log, file, indent=4)

    print("\n" + "=" * 60)
    print("PARAMETER SENSITIVITY RESULTS")
    print("=" * 60)

    print(summary.round(4).to_string(index=False))

    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()