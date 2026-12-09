import json
from itertools import combinations

import mne
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import friedmanchisquare, wilcoxon

from src.config import (
    RESULTS_DIR,
    REPRESENTATIVE_SUBJECT,
    BACKGROUND_INNER,
    BACKGROUND_OUTER
)

from src.spectral_analysis import compute_psd, to_db

from src.spectrum_interpolation import (
    get_denoising_frequencies,
    DENOISING_FREQS,
    HALF_WIDTH
)


# -------------------- Parameters --------------------

OUTPUT_DIR = RESULTS_DIR / "evaluation"

METHODS = {
    "interpolation": "Spectrum interpolation",
    "zapline": "ZapLine",
    "zapline_plus": "Blockwise ZapLine-plus",
    "zapline_cleanline": "ZapLine + CleanLine"
}

# Examine the neighbouring frequencies outside the target band.
NEIGHBOUR_WIDTH = 3.0

# A target band more than 3 dB below its estimated background
# is flagged as potential overcorrection.
# This is a diagnostic threshold, not a universal scientific rule.
OVERCORRECTION_DB = -3.0

# Read the recordings in smaller sections for time-domain analysis.
TIME_BLOCK_SEC = 10

ALPHA = 0.05


# -------------------- Data validation --------------------

def check_recordings(baseline, cleaned):
    # We cannot make a fair comparison if a method changes
    # the number of samples, channels or sampling frequency.
    if (
        baseline.n_times != cleaned.n_times
        or baseline.info["sfreq"] != cleaned.info["sfreq"]
        or baseline.ch_names != cleaned.ch_names
        or baseline.first_samp != cleaned.first_samp
        or set(baseline.info["bads"]) != set(cleaned.info["bads"])
    ):
        raise ValueError("Baseline and cleaned recording mismatch.")


def check_psds(before, after):
    if (
        before.ch_names != after.ch_names
        or not np.array_equal(before.freqs, after.freqs)
    ):
        raise ValueError("PSD channels or frequencies do not match.")


# -------------------- Spectral evaluation --------------------

def evaluate_spectrum(before, after, targets, recording, method):
    check_psds(before, after)

    original, freqs = before.get_data(return_freqs=True)
    corrected = after.get_data()

    channels = before.ch_names

    # Identify every intended correction band.
    # Everything else is treated as off-target.
    target_mask = np.zeros(len(freqs), dtype=bool)

    neighbour_mask = np.zeros(len(freqs), dtype=bool)

    for target in targets:

        distance = np.abs(freqs - target)

        target_mask |= distance <= HALF_WIDTH

        neighbour_mask |= (
            (distance > HALF_WIDTH)
            & (distance <= NEIGHBOUR_WIDTH)
        )

    # Exclude very low frequencies and the Nyquist endpoint.
    # We report this evaluated frequency range in our methodology.
    off_target_mask = (
        (~target_mask)
        & (freqs >= 3)
        & (freqs < freqs[-1])
    )

    neighbour_mask &= off_target_mask

    change_db = to_db(corrected) - to_db(original)

    # Measure spectral distortion independently for each channel.
    off_target_change = np.median(
        np.abs(change_db[:, off_target_mask]),
        axis=1
    )

    # Also retain the upper tail, since the median alone could
    # conceal substantial changes at a few frequencies.
    off_target_p95 = np.percentile(
        np.abs(change_db[:, off_target_mask]),
        95,
        axis=1
    )

    neighbour_change = np.median(
        np.abs(change_db[:, neighbour_mask]),
        axis=1
    )

    # Measure the overall change in power outside the target bands.
    # The frequency resolution is identical, so it cancels in the ratio.
    off_target_power_change = 100 * (
        corrected[:, off_target_mask].sum(axis=1)
        / np.maximum(
            original[:, off_target_mask].sum(axis=1),
            np.finfo(float).tiny
        )
        - 1
    )

    channel_rows = pd.DataFrame({
        "recording": recording,
        "method": method,
        "channel": channels,
        "median_absolute_off_target_db": off_target_change,
        "p95_absolute_off_target_db": off_target_p95,
        "neighbour_change_db": neighbour_change,
        "off_target_power_change_percent": off_target_power_change
    })

    # Now investigate each targeted frequency separately.
    target_tables = []

    for target in targets:

        distance = np.abs(freqs - target)

        band = distance <= HALF_WIDTH

        # Use the same surrounding intervals as Objective 1.
        # Exclude any other intended correction bands.
        background = (
            (distance >= BACKGROUND_INNER)
            & (distance <= BACKGROUND_OUTER)
            & (~target_mask)
        )

        before_band = original[:, band].mean(axis=1)
        after_band = corrected[:, band].mean(axis=1)

        before_peak = original[:, band].max(axis=1)
        after_peak = corrected[:, band].max(axis=1)

        band_freqs = freqs[band]

        before_frequency = band_freqs[
            np.argmax(original[:, band], axis=1)
        ]

        after_frequency = band_freqs[
            np.argmax(corrected[:, band], axis=1)
        ]

        before_background = np.median(
            original[:, background], axis=1
        )

        after_background = np.median(
            corrected[:, background], axis=1
        )

        attenuation = to_db(before_band) - to_db(after_band)

        before_ratio = (
            to_db(before_peak) - to_db(before_background)
        )

        residual_ratio = (
            to_db(after_peak) - to_db(after_background)
        )

        # A negative value means that the average corrected
        # target-band power is below its local background.
        band_to_background = (
            to_db(after_band) - to_db(after_background)
        )

        # Also compare against the original background because
        # some methods may change the surrounding noise floor.
        band_to_original_background = (
            to_db(after_band) - to_db(before_background)
        )

        table = pd.DataFrame({
            "recording": recording,
            "method": method,
            "channel": channels,
            "target_hz": target,

            "before_frequency_hz": before_frequency,
            "after_frequency_hz": after_frequency,

            "before_peak_fT2_per_Hz": before_peak * 1e30,
            "after_peak_fT2_per_Hz": after_peak * 1e30,

            "before_band_fT2_per_Hz": before_band * 1e30,
            "after_band_fT2_per_Hz": after_band * 1e30,

            "attenuation_db": attenuation,

            "before_peak_to_background_db": before_ratio,
            "residual_peak_to_background_db": residual_ratio,

            "band_to_background_db": band_to_background,
            "band_to_original_background_db": (
                band_to_original_background
            ),

            "potential_overcorrection": (
                band_to_background < OVERCORRECTION_DB
            ),

            "negative_attenuation": attenuation < 0
        })

        target_tables.append(table)

    targets_df = pd.concat(
        target_tables, ignore_index=True
    )

    return channel_rows, targets_df


# -------------------- Time-domain evaluation --------------------

def evaluate_time_domain(baseline, cleaned, channels):
    # Work in short sections instead of loading two complete
    # recordings into memory at the same time.
    sfreq = baseline.info["sfreq"]
    block_size = int(TIME_BLOCK_SEC * sfreq)

    n_channels = len(channels)
    n_samples = baseline.n_times

    sum_x = np.zeros(n_channels)
    sum_y = np.zeros(n_channels)

    sum_x2 = np.zeros(n_channels)
    sum_y2 = np.zeros(n_channels)
    sum_xy = np.zeros(n_channels)

    sum_difference2 = np.zeros(n_channels)

    # Subtract a constant reference to improve numerical stability.
    # This does not change variance or Pearson correlation.
    reference_x = baseline.get_data(
        picks=channels, start=0, stop=1
    ) * 1e15

    reference_y = cleaned.get_data(
        picks=channels, start=0, stop=1
    ) * 1e15

    for start in range(0, n_samples, block_size):

        stop = min(start + block_size, n_samples)

        x = baseline.get_data(
            picks=channels, start=start, stop=stop
        ) * 1e15

        y = cleaned.get_data(
            picks=channels, start=start, stop=stop
        ) * 1e15

        difference = y - x

        sum_difference2 += np.sum(
            difference ** 2, axis=1
        )

        x -= reference_x
        y -= reference_y

        sum_x += x.sum(axis=1)
        sum_y += y.sum(axis=1)

        sum_x2 += np.sum(x ** 2, axis=1)
        sum_y2 += np.sum(y ** 2, axis=1)
        sum_xy += np.sum(x * y, axis=1)

    # Calculate variance and correlation across the whole recording.
    # We do not calculate separate correlations for each block.
    var_x = np.maximum(
        sum_x2 / n_samples - (sum_x / n_samples) ** 2,
        0
    )

    var_y = np.maximum(
        sum_y2 / n_samples - (sum_y / n_samples) ** 2,
        0
    )

    covariance = (
        sum_xy / n_samples
        - (sum_x / n_samples) * (sum_y / n_samples)
    )

    rms_before = np.sqrt(var_x)
    rms_after = np.sqrt(var_y)

    difference_rms = np.sqrt(
        sum_difference2 / n_samples
    )

    valid = (var_x > 0) & (var_y > 0)

    correlation = np.full(n_channels, np.nan)

    correlation[valid] = np.clip(
        covariance[valid]
        / np.sqrt(var_x[valid] * var_y[valid]),
        -1,
        1
    )

    relative_change = np.divide(
        100 * difference_rms,
        rms_before,
        out=np.full(n_channels, np.nan),
        where=rms_before > 0
    )

    return pd.DataFrame({
        "channel": channels,
        "baseline_rms_fT": rms_before,
        "cleaned_rms_fT": rms_after,
        "difference_rms_fT": difference_rms,
        "relative_rms_change_percent": relative_change,
        "correlation": correlation
    })


# -------------------- Runtime information --------------------

def load_runtimes():
    # The processing logs already contain the denoising runtimes.
    # There is no reason to rerun the methods just to retrieve them.
    rows = []

    for method in METHODS:

        path = (
            RESULTS_DIR / "denoising"
            / method / "processing_log.json"
        )

        with open(path, encoding="utf-8") as file:
            log = json.load(file)

        for entry in log["recordings"]:

            rows.append({
                "recording": entry["recording"],
                "method": method,
                "runtime_sec": entry["runtime_sec"]
            })

    return pd.DataFrame(rows)


# -------------------- Summaries --------------------

def summarize_results(channels, targets, runtimes):
    # First summarize the target measurements within each recording.
    # This prevents recordings with more good channels from receiving
    # more weight in the final comparison.
    target_summary = targets.groupby([
        "recording", "method", "target_hz"
    ]).agg(
        median_attenuation_db=("attenuation_db", "median"),
        attenuation_std_db=("attenuation_db", "std"),
        median_residual_ratio_db=(
            "residual_peak_to_background_db", "median"
        ),
        overcorrection_percent=(
            "potential_overcorrection", "mean"
        ),
        negative_attenuation_percent=(
            "negative_attenuation", "mean"
        ),
        n_channels=("channel", "nunique")
    ).reset_index()

    target_summary["overcorrection_percent"] *= 100
    target_summary["negative_attenuation_percent"] *= 100

    # The 204 Hz interference was only targeted in one recording.
    # Use the seven common frequencies for overall comparisons.
    common = target_summary[
        target_summary["target_hz"].isin(DENOISING_FREQS)
    ]

    recording_targets = common.groupby([
        "recording", "method"
    ]).agg(
        median_attenuation_db=("median_attenuation_db", "median"),
        median_residual_ratio_db=("median_residual_ratio_db", "median"),
        overcorrection_percent=("overcorrection_percent", "mean"),
        negative_attenuation_percent=(
            "negative_attenuation_percent", "mean"
        )
    ).reset_index()

    recording_channels = channels.groupby([
        "recording", "method"
    ]).agg(
        median_absolute_off_target_db=(
            "median_absolute_off_target_db", "median"
        ),
        p95_absolute_off_target_db=(
            "p95_absolute_off_target_db", "median"
        ),
        neighbour_change_db=("neighbour_change_db", "median"),
        off_target_power_change_percent=(
            "off_target_power_change_percent", "median"
        ),
        relative_rms_change_percent=(
            "relative_rms_change_percent", "median"
        ),
        correlation=("correlation", "median")
    ).reset_index()

    recording_summary = recording_targets.merge(
        recording_channels,
        on=["recording", "method"],
        validate="one_to_one"
    )

    recording_summary = recording_summary.merge(
        runtimes,
        on=["recording", "method"],
        validate="one_to_one"
    )

    # Summarize the variation between X, Y and Z channels.
    axis_summary = targets.groupby([
        "recording", "method", "axis", "target_hz"
    ]).agg(
        median_attenuation_db=("attenuation_db", "median"),
        median_residual_ratio_db=(
            "residual_peak_to_background_db", "median"
        ),
        attenuation_std_db=("attenuation_db", "std"),
        overcorrection_percent=("potential_overcorrection", "mean")
    ).reset_index()

    axis_summary["overcorrection_percent"] *= 100

    # One final table for comparing the four methods.
    # Each row represents one method across all 17 recordings.
    method_summary = recording_summary.groupby(
        "method"
    ).median(numeric_only=True).reset_index()

    method_summary["attenuation_std_across_recordings_db"] = (
        method_summary["method"].map(
            recording_summary.groupby("method")[
                "median_attenuation_db"
            ].std()
        )
    )

    method_summary["mean_runtime_sec"] = (
        method_summary["method"].map(
            recording_summary.groupby("method")[
                "runtime_sec"
            ].mean()
        )
    )

    return (
        target_summary,
        recording_summary,
        axis_summary,
        method_summary
    )


# -------------------- Statistical comparison --------------------

def holm_correction(p_values):
    # Holm correction controls the chance of false positives
    # when performing several pairwise statistical tests.
    p_values = np.asarray(p_values, dtype=float)

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adjusted_sorted = np.maximum.accumulate(
        sorted_p * (len(p_values) - np.arange(len(p_values)))
    )

    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(adjusted_sorted, 1)

    return adjusted


def statistical_tests(recording_summary):
    # Each row of the pivoted table represents one recording.
    # Each column represents one of the four denoising methods.
    metrics = [
        "median_attenuation_db",
        "median_absolute_off_target_db",
        "neighbour_change_db",
        "overcorrection_percent"
    ]

    overall_tests = []
    pairwise_tests = []

    for metric in metrics:

        table = recording_summary.pivot(
            index="recording",
            columns="method",
            values=metric
        ).reindex(columns=list(METHODS))

        # Keep only recordings available for every method.
        table = table.dropna()

        if len(table) < 2:
            continue

        values = table.to_numpy()

        # Friedman cannot calculate a meaningful statistic
        # if every method has exactly the same observations.
        if np.all(values == values[:, :1]):

            statistic, p_value = 0.0, 1.0

        else:

            statistic, p_value = friedmanchisquare(
                *[table[method] for method in METHODS]
            )

        overall_tests.append({
            "metric": metric,
            "n_recordings": len(table),
            "friedman_statistic": statistic,
            "p_value": p_value
        })

        for first, second in combinations(METHODS, 2):

            difference = table[first] - table[second]

            if np.all(difference == 0):

                statistic, p_value = 0.0, 1.0

            else:

                statistic, p_value = wilcoxon(
                    table[first],
                    table[second],
                    alternative="two-sided"
                )

            pairwise_tests.append({
                "metric": metric,
                "method_a": first,
                "method_b": second,
                "n_recordings": len(table),
                "median_paired_difference": difference.median(),
                "wilcoxon_statistic": statistic,
                "p_value": p_value
            })

    overall = pd.DataFrame(overall_tests)
    pairwise = pd.DataFrame(pairwise_tests)

    # Correct across the four overall tests and, separately,
    # across all pairwise tests to limit multiple-testing errors.
    for table in [overall, pairwise]:

        if not table.empty:

            table["p_value_holm"] = holm_correction(
                table["p_value"].to_numpy()
            )

            table["significant"] = (
                table["p_value_holm"] < ALPHA
            )

    return overall, pairwise


# -------------------- Figures --------------------

def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close(fig)


def plot_psd_comparison(freqs, spectra, targets):
    # Show the common baseline and all four methods in one figure.
    fig, axes = plt.subplots(
        2, 1, figsize=(13, 9), sharex=True
    )

    baseline = spectra["HFC"]

    for method, power in spectra.items():

        label = METHODS.get(method, method)

        axes[0].semilogy(
            freqs, power * 1e30, label=label
        )

        if method != "HFC":

            axes[1].plot(
                freqs,
                to_db(baseline) - to_db(power),
                label=label
            )

    axes[0].set_ylabel("PSD (fT²/Hz)")
    axes[0].set_title("Comparison of all denoising methods")
    axes[0].legend()

    axes[1].axhline(0, color="gray", linestyle="--")
    axes[1].set_ylabel("Shielding (dB)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].legend()

    for ax in axes:

        for target in targets:

            ax.axvspan(
                target - HALF_WIDTH,
                target + HALF_WIDTH,
                color="gray",
                alpha=0.1
            )

        ax.grid(alpha=0.3)

    save_figure(fig, "psd_comparison.png")


def plot_attenuation(target_summary):
    # Compare median channel attenuation across recordings.
    # The vertical lines show variability between recordings.
    fig, ax = plt.subplots(figsize=(13, 6))

    frequencies = np.asarray(DENOISING_FREQS)

    positions = np.arange(len(frequencies))
    width = 0.19

    for i, method in enumerate(METHODS):

        values = target_summary[
            target_summary["method"] == method
        ].groupby("target_hz")["median_attenuation_db"]

        medians = values.median().reindex(frequencies)
        lower = values.quantile(0.25).reindex(frequencies)
        upper = values.quantile(0.75).reindex(frequencies)

        errors = np.vstack([
            medians - lower,
            upper - medians
        ])

        ax.bar(
            positions + (i - 1.5) * width,
            medians,
            width,
            yerr=errors,
            capsize=3,
            label=METHODS[method]
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(frequencies)

    ax.axhline(0, color="gray", linestyle="--")
    ax.set_xlabel("Target frequency (Hz)")
    ax.set_ylabel("Attenuation (dB)")
    ax.set_title("Target attenuation across recordings")
    ax.legend()

    save_figure(fig, "attenuation_comparison.png")


def plot_method_comparison(recording_summary):
    # Each individual point represents one recording.
    # This shows robustness rather than only showing averages.
    metrics = [
        ("median_attenuation_db", "Target attenuation (dB)"),
        (
            "median_absolute_off_target_db",
            "Off-target change (dB)"
        ),
        ("neighbour_change_db", "Neighbouring change (dB)"),
        ("overcorrection_percent", "Potential overcorrection (%)")
    ]

    labels = [
        "Interpolation",
        "ZapLine",
        "ZapLine-plus",
        "ZapLine + CL"
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 9)
    )

    for ax, (metric, label) in zip(axes.ravel(), metrics):

        values = [
            recording_summary.loc[
                recording_summary["method"] == method,
                metric
            ].dropna().to_numpy()
            for method in METHODS
        ]

        ax.boxplot(values)

        for i, observations in enumerate(values, start=1):

            ax.scatter(
                np.full(len(observations), i),
                observations,
                alpha=0.5,
                s=15
            )

        ax.set_xticks(range(1, 5))
        ax.set_xticklabels(labels, rotation=15)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "method_comparison.png")


def plot_axis_comparison(axis_summary):
    # Investigate whether one sensor axis responds differently
    # to the four denoising methods.
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5), sharey=True
    )

    for ax, axis in zip(axes, ["X", "Y", "Z"]):

        subset = axis_summary[
            (axis_summary["axis"] == axis)
            & axis_summary["target_hz"].isin(DENOISING_FREQS)
        ]

        for method in METHODS:

            values = subset[
                subset["method"] == method
            ].groupby(
                "target_hz"
            )["median_attenuation_db"].median()

            ax.plot(
                values.index,
                values.values,
                marker="o",
                label=METHODS[method]
            )

        ax.axhline(0, color="gray", linestyle="--")
        ax.set_title(f"{axis}-axis")
        ax.set_xlabel("Frequency (Hz)")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Median attenuation (dB)")
    axes[-1].legend(fontsize=8)

    save_figure(fig, "axis_comparison.png")


def plot_runtime(recording_summary):
    fig, ax = plt.subplots(figsize=(9, 5))

    runtimes = recording_summary.groupby(
        "method"
    )["runtime_sec"].mean().reindex(METHODS)

    bars = ax.bar(
        ["Interpolation", "ZapLine", "ZapLine-plus", "ZapLine + CL"],
        runtimes
    )

    ax.bar_label(
        bars,
        labels=[f"{value:.2f} s" for value in runtimes],
        padding=3
    )

    # A logarithmic scale makes both fast and slow methods visible.
    ax.set_yscale("log")
    ax.set_ylabel("Mean runtime per recording (s)")
    ax.set_title("Computational cost — observed runtimes")

    save_figure(fig, "runtime_comparison.png")


# -------------------- Main evaluation --------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    inventory = pd.read_csv(
        RESULTS_DIR / "recording_inventory.csv"
    )

    recordings = inventory["recording"].tolist()

    # Check that all expected output files exist before starting.
    for recording in recordings:

        baseline_path = RESULTS_DIR / recording / "hfc_raw.fif"

        if not baseline_path.exists():
            raise FileNotFoundError(baseline_path)

        for method in METHODS:

            path = (
                RESULTS_DIR / "denoising" / method
                / recording / f"{method}_raw.fif"
            )

            if not path.exists():
                raise FileNotFoundError(path)

    all_channels = []
    all_targets = []

    for index, recording in enumerate(recordings, start=1):

        print("\n" + "=" * 60)
        print(f"Recording {index}/{len(recordings)}: {recording}")
        print("=" * 60)

        targets = get_denoising_frequencies(recording)

        baseline = mne.io.read_raw_fif(
            RESULTS_DIR / recording / "hfc_raw.fif",
            preload=False,
            verbose=False
        )

        try:

            # The HFC baseline is calculated only once per recording.
            psd_before = compute_psd(baseline)

            spectra = {
                "HFC": psd_before.get_data().mean(axis=0)
            }

            for method, label in METHODS.items():

                print(f"\nEvaluating: {label}")

                path = (
                    RESULTS_DIR / "denoising" / method
                    / recording / f"{method}_raw.fif"
                )

                cleaned = mne.io.read_raw_fif(
                    path, preload=False, verbose=False
                )

                try:

                    check_recordings(baseline, cleaned)

                    psd_after = compute_psd(cleaned)

                    channel_results, target_results = (
                        evaluate_spectrum(
                            psd_before,
                            psd_after,
                            targets,
                            recording,
                            method
                        )
                    )

                    time_results = evaluate_time_domain(
                        baseline,
                        cleaned,
                        psd_before.ch_names
                    )

                    channel_results = channel_results.merge(
                        time_results,
                        on="channel",
                        validate="one_to_one"
                    )

                    # Recover the physical sensor and its axis
                    # from the channel naming convention.
                    for table in [channel_results, target_results]:

                        table["sensor"] = table["channel"].str.rsplit(
                            " ", n=1
                        ).str[0]

                        table["axis"] = table["channel"].str.rsplit(
                            " ", n=1
                        ).str[-1]

                    all_channels.append(channel_results)
                    all_targets.append(target_results)

                    spectra[method] = (
                        psd_after.get_data().mean(axis=0)
                    )

                    print(
                        "Median attenuation: "
                        f"{target_results['attenuation_db'].median():.2f} dB"
                    )

                    print(
                        "Median off-target change: "
                        f"{channel_results['median_absolute_off_target_db'].median():.4f} dB"
                    )

                    del psd_after

                finally:

                    cleaned.close()

            # We only need one representative comparison figure.
            if REPRESENTATIVE_SUBJECT in recording:

                plot_psd_comparison(
                    psd_before.freqs,
                    spectra,
                    targets
                )

        finally:

            baseline.close()

        print(f"\nCompleted: {recording}")

    # Combine the results instead of generating separate
    # evaluation tables for every recording.
    channels = pd.concat(all_channels, ignore_index=True)
    targets = pd.concat(all_targets, ignore_index=True)

    runtimes = load_runtimes()

    (
        target_summary,
        recording_summary,
        axis_summary,
        method_summary
    ) = summarize_results(
        channels, targets, runtimes
    )

    overall_tests, pairwise_tests = statistical_tests(
        recording_summary
    )

    tables = {
        "channel_metrics.csv": channels,
        "target_metrics.csv": targets,
        "frequency_summary.csv": target_summary,
        "recording_summary.csv": recording_summary,
        "axis_summary.csv": axis_summary,
        "method_comparison.csv": method_summary,
        "friedman_tests.csv": overall_tests,
        "wilcoxon_tests.csv": pairwise_tests
    }

    for filename, table in tables.items():

        table.to_csv(
            OUTPUT_DIR / filename, index=False
        )

    plot_attenuation(target_summary)
    plot_method_comparison(recording_summary)
    plot_axis_comparison(axis_summary)
    plot_runtime(recording_summary)

    # Document the evaluation choices for reproducibility.
    log = {
        "baseline": "HFC-corrected MEG",
        "n_recordings": len(recordings),
        "methods": METHODS,
        "common_targets_hz": DENOISING_FREQS,
        "evaluation_half_width_hz": HALF_WIDTH,
        "neighbour_outer_width_hz": NEIGHBOUR_WIDTH,
        "background_inner_hz": BACKGROUND_INNER,
        "background_outer_hz": BACKGROUND_OUTER,
        "off_target_minimum_hz": 3,
        "overcorrection_threshold_db": OVERCORRECTION_DB,
        "statistical_unit": "Recording",
        "overall_test": "Friedman",
        "pairwise_test": "Wilcoxon signed-rank",
        "multiple_testing_correction": "Holm",
        "alpha": ALPHA,
        "runtime_limitation": (
            "Methods were originally executed under "
            "different computational restrictions."
        ),
        "mne_version": mne.__version__,
        "numpy_version": np.__version__
    }

    with open(
        OUTPUT_DIR / "evaluation_log.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(log, file, indent=4)

    print("\n" + "=" * 60)
    print("FINAL METHOD COMPARISON")
    print("=" * 60)

    print(method_summary[[
        "method",
        "median_attenuation_db",
        "median_absolute_off_target_db",
        "neighbour_change_db",
        "overcorrection_percent",
        "mean_runtime_sec"
    ]].round(4).to_string(index=False))

    print("\nOverall statistical comparisons:")

    print(overall_tests.round(5).to_string(index=False))

    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()