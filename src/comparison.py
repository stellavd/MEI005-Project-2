from pathlib import Path
from itertools import combinations
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, wilcoxon


METHODS = {
    "A": "Spectrum_interpolation",
    "B": "ZapLine/frequency_specific",
    "C": "ZapLine_plus/blockwise",
    "D": "ZapLine_CleanLine"
}

PEAK_METRICS = [
    "Peak_attenuation_dB",
    "Band_attenuation_dB",
    "Peak_to_background_after_dB",
    "Negative_attenuation_percent"
]

CHANNEL_METRICS = [
    "Off_target_power_change_percent",
    "Median_absolute_off_target_change_dB",
    "Off_target_change_95th_percentile_dB",
    "Time_domain_correlation",
    "Time_domain_difference_RMS_fT",
    "STD_before_fT",
    "STD_after_fT"
]


# -------------------- Load existing results --------------------

def load_results(results_dir):

    peaks = []
    channels = []
    runtimes = []

    for method, directory in METHODS.items():

        folders = sorted(
            (results_dir / directory).glob("sub-*/processing_log.json")
        )

        if len(folders) != 17:
            raise RuntimeError(
                f"Method {method}: expected 17 recordings, "
                f"found {len(folders)}."
            )

        for log_path in folders:

            folder = log_path.parent
            recording = folder.name

            peak = pd.read_csv(folder / "peak_attenuation.csv")
            channel = pd.read_csv(folder / "channel_comparison.csv")

            peak["Method"] = method
            peak["Recording"] = recording

            channel["Method"] = method
            channel["Recording"] = recording

            peak["Negative_attenuation_percent"] = (
                peak["Peak_attenuation_dB"] < 0
            ) * 100.0

            peaks.append(peak)
            channels.append(channel)

            with open(log_path, encoding="utf-8") as file:
                log = json.load(file)

            runtimes.append({
                "Method": method,
                "Recording": recording,
                "Runtime_s": log["Denoising_runtime_seconds"],
                "Duration_s": log["Duration_s"]
            })

    return (
        pd.concat(peaks, ignore_index=True),
        pd.concat(channels, ignore_index=True),
        pd.DataFrame(runtimes)
    )


# -------------------- Verify matching data --------------------

def validate_results(peaks, channels):

    peak_keys = ["Recording", "Channel", "Target_Hz"]
    channel_keys = ["Recording", "Channel"]

    reference = (
        peaks[peaks["Method"] == "A"]
        .set_index(peak_keys)
        .sort_index()
    )

    reference_channels = (
        channels[channels["Method"] == "A"]
        .set_index(channel_keys)
        .sort_index()
    )

    for method in METHODS:

        current = (
            peaks[peaks["Method"] == method]
            .set_index(peak_keys)
            .sort_index()
        )

        current_channels = (
            channels[channels["Method"] == method]
            .set_index(channel_keys)
            .sort_index()
        )

        if current.index.has_duplicates:
            raise RuntimeError(f"Duplicate peak results: {method}")

        if current_channels.index.has_duplicates:
            raise RuntimeError(f"Duplicate channel results: {method}")

        if not current.index.equals(reference.index):
            raise RuntimeError(f"Unmatched peak results: {method}")

        if not current_channels.index.equals(reference_channels.index):
            raise RuntimeError(f"Unmatched channel results: {method}")

        if not np.allclose(
            current["Peak_PSD_before_fT2_per_Hz"],
            reference["Peak_PSD_before_fT2_per_Hz"],
            rtol=1e-8,
            atol=0
        ):
            raise RuntimeError(f"Different HFC baseline: {method}")

        if not np.allclose(
            current_channels["STD_before_fT"],
            reference_channels["STD_before_fT"],
            rtol=1e-8,
            atol=0
        ):
            raise RuntimeError(f"Different baseline STD: {method}")

        if not np.isfinite(current[PEAK_METRICS]).all().all():
            raise RuntimeError(f"Invalid peak values: {method}")

        if not np.isfinite(
            current_channels[CHANNEL_METRICS]
        ).all().all():
            raise RuntimeError(f"Invalid channel values: {method}")

    print("Matched recordings, channels and baseline verified.")


# -------------------- Statistical analysis --------------------

def holm_correction(p_values):

    p_values = np.asarray(p_values)
    order = np.argsort(p_values)

    adjusted = np.maximum.accumulate(
        p_values[order] * (len(p_values) - np.arange(len(p_values)))
    )

    corrected = np.empty_like(p_values)
    corrected[order] = np.minimum(adjusted, 1.0)

    return corrected


def statistical_analysis(session, output_dir):

    metrics = [
        "Peak_attenuation_dB",
        "Band_attenuation_dB",
        "Median_absolute_off_target_change_dB",
        "Time_domain_correlation"
    ]

    overall_tests = []
    pairwise_tests = []

    for metric in metrics:

        matched = session.pivot(
            index="Recording",
            columns="Method",
            values=metric
        )[list(METHODS)]

        if matched.isna().any().any():
            raise RuntimeError(f"Missing matched values: {metric}")

        values = matched.to_numpy()

        if np.all(values == values[:, :1]):
            statistic, p_value = 0.0, 1.0

        else:
            statistic, p_value = friedmanchisquare(
                *[matched[m] for m in METHODS]
            )

        n = len(matched)
        k = len(METHODS)

        overall_tests.append({
            "Metric": metric,
            "N_recordings": n,
            "Friedman_statistic": statistic,
            "Kendalls_W": statistic / (n * (k - 1)),
            "P_value": p_value
        })

        for first, second in combinations(METHODS, 2):

            differences = matched[first] - matched[second]

            if np.all(differences == 0):
                statistic, p_value = 0.0, 1.0

            else:
                statistic, p_value = wilcoxon(
                    differences,
                    alternative="two-sided"
                )

            pairwise_tests.append({
                "Metric": metric,
                "Method_1": first,
                "Method_2": second,
                "N_recordings": n,
                "Median_paired_difference": differences.median(),
                "Wilcoxon_statistic": statistic,
                "P_value": p_value
            })

    overall = pd.DataFrame(overall_tests)
    pairwise = pd.DataFrame(pairwise_tests)

    overall["Adjusted_p_value"] = holm_correction(
        overall["P_value"]
    )

    pairwise["Adjusted_p_value"] = holm_correction(
        pairwise["P_value"]
    )

    overall["Significant"] = overall["Adjusted_p_value"] < 0.05
    pairwise["Significant"] = pairwise["Adjusted_p_value"] < 0.05

    overall.to_csv(
        output_dir / "friedman_tests.csv",
        index=False
    )

    pairwise.to_csv(
        output_dir / "wilcoxon_tests.csv",
        index=False
    )


# -------------------- Comparison figures --------------------

def plot_comparison(frequency, session, axis, output_dir):

    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False
    })

    # Peak attenuation across frequencies.
    fig, ax = plt.subplots(figsize=(12, 5))

    frequency.pivot(
        index="Target_Hz",
        columns="Method",
        values="Peak_attenuation_dB"
    ).plot.bar(ax=ax, width=0.8)

    ax.set_xlabel("Target frequency (Hz)")
    ax.set_ylabel("Median peak attenuation (dB)")
    ax.set_title("Interference suppression across methods")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Method")

    fig.tight_layout()
    fig.savefig(
        output_dir / "frequency_comparison.png",
        dpi=300
    )
    plt.close(fig)

    # Residual interference relative to local background.
    fig, ax = plt.subplots(figsize=(12, 5))

    frequency.pivot(
        index="Target_Hz",
        columns="Method",
        values="Peak_to_background_after_dB"
    ).plot.bar(ax=ax, width=0.8)

    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Target frequency (Hz)")
    ax.set_ylabel("Peak-to-background ratio (dB)")
    ax.set_title("Residual interference after denoising")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Method")

    fig.tight_layout()
    fig.savefig(
        output_dir / "residual_interference.png",
        dpi=300
    )
    plt.close(fig)

    # Recording-level variability.
    metrics = [
        ("Peak_attenuation_dB", "Peak attenuation (dB)"),
        ("Band_attenuation_dB", "Band attenuation (dB)"),
        (
            "Median_absolute_off_target_change_dB",
            "Absolute off-target PSD change (dB)"
        ),
        ("Time_domain_correlation", "Time-domain correlation")
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    for ax, (metric, label) in zip(axes.flat, metrics):

        matched = session.pivot(
            index="Recording",
            columns="Method",
            values=metric
        )[list(METHODS)]

        ax.boxplot(
            [matched[m].values for m in METHODS],
            showfliers=False
        )

        for _, row in matched.iterrows():

            ax.plot(
                range(1, len(METHODS) + 1),
                row.values,
                color="grey",
                alpha=0.25,
                linewidth=0.7,
                marker=".",
                markersize=3
            )

        ax.set_xticks(
            range(1, len(METHODS) + 1),
            list(METHODS)
        )

        ax.set_ylabel(label)

    fig.suptitle("Matched recording-level comparison (n = 17)")
    fig.tight_layout()

    fig.savefig(
        output_dir / "recording_variability.png",
        dpi=300
    )
    plt.close(fig)

    # Comparison across sensor axes.
    fig, ax = plt.subplots(figsize=(8, 5))

    axis.pivot(
        index="Axis",
        columns="Method",
        values="Peak_attenuation_dB"
    ).plot.bar(ax=ax)

    ax.set_xlabel("Sensor axis")
    ax.set_ylabel("Median peak attenuation (dB)")
    ax.set_title("Denoising performance across sensor axes")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Method")

    fig.tight_layout()
    fig.savefig(
        output_dir / "axis_comparison.png",
        dpi=300
    )
    plt.close(fig)

    # Total denoising runtime.
    fig, ax = plt.subplots(figsize=(7, 5))

    runtime = session.groupby("Method")["Runtime_s"].sum() / 60

    runtime.plot.bar(ax=ax)

    ax.set_xlabel("Method")
    ax.set_ylabel("Total denoising runtime (min)")
    ax.set_title("Computational cost")
    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()
    fig.savefig(
        output_dir / "runtime_comparison.png",
        dpi=300
    )
    plt.close(fig)


# -------------------- Main comparison --------------------

def run_comparison(results_dir):

    results_dir = Path(results_dir)

    output_dir = results_dir / "Comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    peaks, channels, runtimes = load_results(results_dir)

    validate_results(peaks, channels)

    # Recording-level summaries.
    session_peaks = (
        peaks.groupby(["Method", "Recording"])[PEAK_METRICS]
        .median()
    )

    session_peaks["Negative_attenuation_percent"] = (
        peaks.groupby(["Method", "Recording"])
        ["Negative_attenuation_percent"].mean()
    )

    session_channels = (
        channels.groupby(["Method", "Recording"])[CHANNEL_METRICS]
        .median()
    )

    session = (
        session_peaks.join(session_channels)
        .reset_index()
        .merge(
            runtimes,
            on=["Method", "Recording"],
            validate="one_to_one"
        )
    )

    # Frequency-level summaries with equal recording weighting.
    frequency = (
        peaks.groupby(["Method", "Recording", "Target_Hz"])
        [PEAK_METRICS].median()
        .reset_index()
        .groupby(["Method", "Target_Hz"])[PEAK_METRICS]
        .median()
        .reset_index()
    )

    frequency["Negative_attenuation_percent"] = (
        peaks.groupby(["Method", "Target_Hz"])
        ["Negative_attenuation_percent"].mean().values
    )

    # Axis-level summaries.
    axis = (
        peaks.groupby(["Method", "Axis"])[PEAK_METRICS]
        .median()
        .join(
            channels.groupby(["Method", "Axis"])[CHANNEL_METRICS]
            .median()
        )
        .reset_index()
    )

    axis["Negative_attenuation_percent"] = (
        peaks.groupby(["Method", "Axis"])
        ["Negative_attenuation_percent"].mean().values
    )

    # Sensor-level summaries, keeping recordings separate.
    sensor = (
        peaks.groupby(["Method", "Recording", "Sensor"])
        [PEAK_METRICS].median()
        .join(
            channels.groupby(["Method", "Recording", "Sensor"])
            [CHANNEL_METRICS].median()
        )
        .reset_index()
    )

    sensor["Negative_attenuation_percent"] = (
        peaks.groupby(["Method", "Recording", "Sensor"])
        ["Negative_attenuation_percent"].mean().values
    )

    # Overall method comparison.
    overall = (
        session.groupby("Method")[PEAK_METRICS + CHANNEL_METRICS]
        .median()
    )

    overall["Total_runtime_s"] = (
        session.groupby("Method")["Runtime_s"].sum()
    )

    overall["Median_runtime_s"] = (
        session.groupby("Method")["Runtime_s"].median()
    )

    overall["Negative_cases"] = (
        peaks.groupby("Method")["Peak_attenuation_dB"]
        .apply(lambda x: (x < 0).sum())
    )

    overall["Positive_cases"] = (
        peaks.groupby("Method")["Peak_attenuation_dB"]
        .apply(lambda x: (x > 0).sum())
    )

    overall["Positive_attenuation_percent"] = (
        peaks.groupby("Method")["Peak_attenuation_dB"]
        .apply(lambda x: 100 * (x > 0).mean())
    )

    # Interquartile ranges for recording-level variability.
    variability = (
        session.groupby("Method")[PEAK_METRICS + CHANNEL_METRICS]
        .quantile([0.25, 0.5, 0.75])
    )

    variability.index.names = ["Method", "Quantile"]

    # Individual failures.
    failures = peaks[
        peaks["Peak_attenuation_dB"] < 0
    ].sort_values("Peak_attenuation_dB")

    # Save tables.
    session.to_csv(
        output_dir / "recording_comparison.csv", index=False
    )

    frequency.to_csv(
        output_dir / "frequency_comparison.csv", index=False
    )

    axis.to_csv(
        output_dir / "axis_comparison.csv", index=False
    )

    sensor.to_csv(
        output_dir / "sensor_comparison.csv", index=False
    )

    overall.to_csv(
        output_dir / "method_comparison.csv"
    )

    variability.to_csv(
        output_dir / "recording_variability.csv"
    )

    failures.to_csv(
        output_dir / "negative_attenuation_cases.csv",
        index=False
    )

    # Statistical tests and figures.
    statistical_analysis(session, output_dir)

    plot_comparison(
        frequency,
        session,
        axis,
        output_dir
    )

    print("\n" + "=" * 60)
    print("COMPARATIVE EVALUATION COMPLETED")
    print("=" * 60)

    print(overall[[
        "Peak_attenuation_dB",
        "Band_attenuation_dB",
        "Median_absolute_off_target_change_dB",
        "Positive_attenuation_percent",
        "Total_runtime_s"
    ]].round(4).to_string())

    print(f"\nResults saved in: {output_dir}")


if __name__ == "__main__":

    base_dir = Path(__file__).resolve().parents[1]

    run_comparison(base_dir / "Results")