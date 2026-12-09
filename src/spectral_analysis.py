import numpy as np
import pandas as pd

from scipy.signal import find_peaks, peak_widths, spectrogram

from src.config import (
    WINDOW_SEC, OVERLAP, FMAX, AXES,
    PEAK_THRESHOLD_DB, TARGET_FREQS,
    CANDIDATE_FREQS, FREQ_TOLERANCE,
    CANDIDATE_TOLERANCE,
    BACKGROUND_INNER, BACKGROUND_OUTER
)


def compute_psd(raw):
    # We use exactly the same PSD settings before and after HFC,
    # and later for all four denoising methods.
    sfreq = raw.info["sfreq"]
    n_fft = int(WINDOW_SEC * sfreq)

    return raw.compute_psd(
        method="welch",
        picks="mag",
        exclude="bads",
        fmin=0,
        fmax=min(FMAX, sfreq / 2),
        n_fft=n_fft,
        n_per_seg=n_fft,
        n_overlap=int(n_fft * OVERLAP),
        window="hamming",
        average="mean",
        proj=False
    )


def to_db(power):
    # Protect against log(0).
    return 10 * np.log10(
        np.maximum(power, np.finfo(float).tiny)
    )


def get_groups(channel_names):
    # We analyse all good channels together, but also each axis
    # separately so that localised interference is not overlooked.
    groups = {"All": np.arange(len(channel_names))}

    for axis in AXES:
        groups[axis] = np.array([
            i for i, name in enumerate(channel_names)
            if name.rsplit(" ", 1)[-1] == axis
        ], dtype=int)

    return {
        name: indices
        for name, indices in groups.items()
        if len(indices) > 0
    }


def detect_peaks(power, freqs):
    # Find narrow spectral features that stand out from their
    # surrounding spectrum, rather than simply taking the largest PSD.
    power_db = to_db(power)

    peaks, properties = find_peaks(
        power_db,
        prominence=PEAK_THRESHOLD_DB
    )

    widths = peak_widths(
        power_db, peaks, rel_height=0.5
    )[0]

    return pd.DataFrame({
        "frequency_hz": freqs[peaks],
        "psd_fT2_per_Hz": power[peaks] * 1e30,
        "prominence_db": properties["prominences"],
        "width_hz": widths * (freqs[1] - freqs[0])
    })


def measure_target(power, freqs, target):
    # The same function works for an average PSD or a spectrogram.
    # The last dimension must contain the frequency bins.
    tolerance = (
        CANDIDATE_TOLERANCE
        if target in CANDIDATE_FREQS
        else FREQ_TOLERANCE
    )

    indices = np.where(
        np.abs(freqs - target) <= tolerance
    )[0]

    background_mask = (
        (np.abs(freqs - target) >= BACKGROUND_INNER)
        & (np.abs(freqs - target) <= BACKGROUND_OUTER)
    )

    if len(indices) == 0 or not background_mask.any():
        raise ValueError(f"Cannot measure {target} Hz")

    peak_idx = indices[
        np.argmax(power[..., indices], axis=-1)
    ]

    peak_power = np.take_along_axis(
        power, np.expand_dims(peak_idx, -1), axis=-1
    )[..., 0]

    background = np.median(
        power[..., background_mask], axis=-1
    )

    ratio = to_db(peak_power) - to_db(background)

    # A high PSD alone is not enough. We also want a local maximum
    # so that broadband noise is less likely to be mistaken for a peak.
    left = np.maximum(peak_idx - 1, 0)
    right = np.minimum(peak_idx + 1, len(freqs) - 1)

    left_power = np.take_along_axis(
        power, np.expand_dims(left, -1), axis=-1
    )[..., 0]

    right_power = np.take_along_axis(
        power, np.expand_dims(right, -1), axis=-1
    )[..., 0]

    detected = (
        (peak_idx > 0)
        & (peak_idx < len(freqs) - 1)
        & (peak_power > left_power)
        & (peak_power >= right_power)
        & (ratio >= PEAK_THRESHOLD_DB)
    )

    return freqs[peak_idx], peak_power, ratio, detected


def get_targets(power, freqs):
    # Start with the frequencies found in our initial investigation.
    targets = list(TARGET_FREQS)

    # Include other peaks found in this particular recording.
    peaks = detect_peaks(power, freqs)

    for freq in peaks["frequency_hz"]:

        # Very low frequencies may represent drift rather than
        # narrowband interference, so we keep them in the peak
        # catalogue but do not automatically treat them as targets.
        if freq < 3:
            continue

        if not any(
            abs(freq - target) <= (
                CANDIDATE_TOLERANCE
                if target in CANDIDATE_FREQS
                else FREQ_TOLERANCE
            )
            for target in targets
        ):
            targets.append(float(freq))

    return sorted(set(
        freq for freq in targets
        if BACKGROUND_OUTER <= freq
        <= freqs[-1] - BACKGROUND_OUTER
    ))


def describe_spectrum(power, freqs, time_power, targets):
    # First describe the average spectrum, then check whether
    # the same features are actually present throughout the recording.
    peaks = detect_peaks(power, freqs)
    rows = []

    for target in targets:

        frequency, amplitude, ratio, detected = measure_target(
            power, freqs, target
        )

        window_freq, window_power, window_ratio, present = (
            measure_target(time_power, freqs, target)
        )

        rows.append({
            "target_hz": target,
            "observed_hz": float(frequency),
            "psd_fT2_per_Hz": float(amplitude) * 1e30,
            "peak_to_background_db": float(ratio),
            "detected": bool(detected),

            # Percentage of four-second windows containing the peak.
            "persistence_percent": 100 * np.mean(present),
            "n_windows": len(present),

            # Variability of the interference across time.
            "frequency_std_hz": (
                np.std(window_freq[present])
                if present.any() else np.nan
            ),
            "ratio_std_db": np.std(window_ratio),
            "peak_psd_std_db": np.std(to_db(window_power))
        })

    return peaks, pd.DataFrame(rows)


def analyze_noise(raw, psd):
    power, freqs = psd.get_data(return_freqs=True)
    names = psd.ch_names

    groups = get_groups(names)
    targets = get_targets(np.mean(power, axis=0), freqs)

    sfreq = raw.info["sfreq"]
    nperseg = int(WINDOW_SEC * sfreq)

    peak_tables = []
    target_tables = []

    group_spectrograms = {}

    # We process each channel separately to avoid storing a huge
    # time-frequency array for all 108 channels in memory.
    for i, channel in enumerate(names):

        signal = raw.get_data(picks=[channel])[0]

        tf_freqs, times, tf = spectrogram(
            signal,
            fs=sfreq,
            window="hamming",
            nperseg=nperseg,
            noverlap=int(nperseg * OVERLAP),
            detrend="constant",
            scaling="density",
            mode="psd"
        )

        mask = tf_freqs <= freqs[-1]

        if not np.allclose(tf_freqs[mask], freqs):
            raise ValueError("PSD frequency grids do not match.")

        # Shape: time windows x frequency bins.
        tf = tf[mask].T

        peaks, measurements = describe_spectrum(
            power[i], freqs, tf, targets
        )

        sensor, axis = channel.rsplit(" ", 1)

        for table in [peaks, measurements]:
            table["level"] = "channel"
            table["name"] = channel
            table["sensor"] = sensor
            table["axis"] = axis

        peak_tables.append(peaks)
        target_tables.append(measurements)

        # Average PSDs, not raw signals, so signals of opposite
        # polarity do not cancel each other.
        for group in ["All", axis]:
            if group not in group_spectrograms:
                group_spectrograms[group] = tf.copy()
            else:
                group_spectrograms[group] += tf

        # Retain one individual channel for representative plots.
        if i == 0:
            example_channel = channel
            example_tf = tf.copy()

    # Repeat the peak and persistence measurements for each axis
    # and for the complete sensor array.
    for group, indices in groups.items():

        group_tf = group_spectrograms[group] / len(indices)
        group_spectrograms[group] = group_tf

        mean_power = np.mean(power[indices], axis=0)

        peaks, measurements = describe_spectrum(
            mean_power, freqs, group_tf, targets
        )

        for table in [peaks, measurements]:
            table["level"] = "group"
            table["name"] = group
            table["sensor"] = ""
            table["axis"] = group

        peak_tables.append(peaks)
        target_tables.append(measurements)

    group_spectrograms[example_channel] = example_tf

    return (
        pd.concat(peak_tables, ignore_index=True),
        pd.concat(target_tables, ignore_index=True),
        times,
        freqs,
        group_spectrograms
    )


def find_harmonics(peaks):
    # Check whether observed frequencies are close to integer
    # multiples of possible fundamental frequencies.
    #
    # A numerical match does not prove that the peaks come
    # from the same physical noise source.
    peaks = peaks[
        (peaks["level"] == "group")
        & (peaks["name"] == "All")
    ]

    rows = []

    for fundamental in [27, 50, 73, 277]:

        fundamental_detected = np.any(
            np.abs(peaks["frequency_hz"] - fundamental)
            <= FREQ_TOLERANCE
        )

        for freq in peaks["frequency_hz"]:

            harmonic = round(freq / fundamental)

            if harmonic < 2:
                continue

            expected = harmonic * fundamental
            error = abs(freq - expected)

            if error <= FREQ_TOLERANCE:
                rows.append({
                    "fundamental_hz": fundamental,
                    "fundamental_detected": fundamental_detected,
                    "harmonic_number": harmonic,
                    "expected_hz": expected,
                    "observed_hz": freq,
                    "error_hz": error
                })

    return pd.DataFrame(rows, columns=[
        "fundamental_hz",
        "fundamental_detected",
        "harmonic_number",
        "expected_hz",
        "observed_hz",
        "error_hz"
    ])


def summarize_results(measurements):
    # Each recording contributes once to the group-level summary.
    # We do not treat channels or overlapping windows as separate
    # independent recordings.
    groups = measurements[
        measurements["level"] == "group"
    ]

    summary = groups.groupby(["name", "target_hz"]).agg(
        recordings_evaluated=("recording", "nunique"),
        recordings_detected=("detected", "sum"),
        median_psd_fT2_per_Hz=("psd_fT2_per_Hz", "median"),
        median_ratio_db=("peak_to_background_db", "median"),
        median_persistence_percent=("persistence_percent", "median"),
        persistence_std_percent=("persistence_percent", "std"),
        median_frequency_std_hz=("frequency_std_hz", "median")
    ).reset_index()

    summary["prevalence_percent"] = (
        100 * summary["recordings_detected"]
        / summary["recordings_evaluated"]
    )

    return summary