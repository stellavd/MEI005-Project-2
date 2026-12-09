import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import mne

from src.config import (
    AXES, TARGET_FREQS, WINDOW_SEC, OVERLAP
)

from src.spectral_analysis import get_groups, to_db


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_timeseries(before, after, path):
    # Show ten seconds rather than several minutes of overlapping
    # signals. The actual analysis still uses the entire recording.
    picks = mne.pick_types(
        before.info, meg="mag", exclude="bads"
    )

    names = [before.ch_names[i] for i in picks]
    groups = get_groups(names)

    stop = min(
        int(10 * before.info["sfreq"]),
        before.n_times
    )

    fig, axes = plt.subplots(
        4, 2,
        figsize=(13, 9),
        sharex=True,
        sharey="row"
    )

    for col, raw in enumerate([before, after]):

        data = raw.get_data(
            picks=names, stop=stop
        ) * 1e12

        # Remove the mean only for visualisation.
        data -= data.mean(axis=1, keepdims=True)

        axes[0, col].plot(raw.times[:stop], data[0])
        axes[0, col].set_ylabel(f"{names[0]} (pT)")

        for row, axis in enumerate(AXES, start=1):

            if axis not in groups:
                continue

            # RMS shows the combined noise amplitude of an axis
            # without cancellation between channels.
            rms = np.sqrt(
                np.mean(data[groups[axis]] ** 2, axis=0)
            )

            axes[row, col].plot(raw.times[:stop], rms)
            axes[row, col].set_ylabel(f"{axis} RMS (pT)")

        axes[0, col].set_title(
            ["Before HFC", "After HFC"][col]
        )

        axes[-1, col].set_xlabel("Time (s)")

    # Shared vertical axes make before/after comparisons fair.
    save_figure(fig, path)


def plot_psds(before, after, path):
    groups = get_groups(after.ch_names)
    groups[f"Channel: {after.ch_names[0]}"] = [0]

    fig, axes = plt.subplots(
        len(groups), 1,
        figsize=(12, 12),
        sharex=True,
        sharey=True
    )

    for ax, (group, indices) in zip(axes, groups.items()):

        for psd, label in [
            (before, "Before HFC"),
            (after, "After HFC")
        ]:
            power = psd.get_data()[indices].mean(axis=0)

            ax.semilogy(
                psd.freqs, power * 1e30,
                label=label
            )

        ax.set_title(group)
        ax.set_ylabel("PSD (fT²/Hz)")
        ax.grid(alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel("Frequency (Hz)")

    save_figure(fig, path)


def plot_shielding(before, after, path):
    # Same shielding-factor principle as the MNE tutorial.
    # Positive values mean that HFC reduced the spectral power.
    shielding = (
        to_db(before.get_data())
        - to_db(after.get_data())
    )

    median = np.median(shielding, axis=0)

    lower, upper = np.percentile(
        shielding, [25, 75], axis=0
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(after.freqs, median, label="Median")

    ax.fill_between(
        after.freqs, lower, upper,
        alpha=0.25,
        label="Interquartile range"
    )

    ax.axhline(0, color="gray", linestyle="--")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Shielding (dB)")
    ax.legend()

    save_figure(fig, path)


def plot_spectrograms(times, freqs, spectra, path):
    # A spectrogram helps us see whether an interference peak
    # is continuous or appears only during certain periods.
    values = [
        to_db(power * 1e30)
        for power in spectra.values()
    ]

    vmin, vmax = np.percentile(
        np.concatenate([v.ravel() for v in values]),
        [5, 99.5]
    )

    fig, axes = plt.subplots(
        len(spectra), 1,
        figsize=(12, 3 * len(spectra)),
        sharex=True,
        layout="constrained"
    )

    for ax, (name, power) in zip(axes, spectra.items()):

        image = ax.pcolormesh(
            times,
            freqs,
            to_db(power.T * 1e30),
            shading="auto",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax
        )

        ax.set_title(name)
        ax.set_ylabel("Frequency (Hz)")

    axes[-1].set_xlabel("Time (s)")

    fig.colorbar(
        image, ax=axes,
        label="PSD (dB re 1 fT²/Hz)"
    )

    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_channel_distribution(measurements, path):
    # Instead of making a separate 3D figure for every frequency,
    # use a sensor heatmap to show where interference is strongest.
    channels = measurements[
        (measurements["level"] == "channel")
        & measurements["target_hz"].isin(TARGET_FREQS)
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 10),
        layout="constrained"
    )

    vmax = max(
        6, channels["peak_to_background_db"].max()
    )

    for ax, axis in zip(axes, AXES):

        table = channels[
            channels["axis"] == axis
        ].pivot(
            index="sensor",
            columns="target_hz",
            values="peak_to_background_db"
        )

        image = ax.imshow(
            table.to_numpy(),
            aspect="auto",
            cmap="viridis",
            vmin=0,
            vmax=vmax
        )

        ax.set_title(f"{axis}-axis")

        ax.set_xticks(range(len(table.columns)))

        ax.set_xticklabels(
            [f"{f:g}" for f in table.columns],
            rotation=90
        )

        ax.set_yticks(range(len(table.index)))
        ax.set_yticklabels(table.index, fontsize=7)
        ax.set_xlabel("Frequency (Hz)")

    fig.colorbar(
        image, ax=axes,
        label="Peak-to-background ratio (dB)"
    )

    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_bad_channels(raw, path):
    # These figures help us decide whether automatically flagged
    # channels really behave differently from the other sensors.
    picks = mne.pick_types(
        raw.info, meg="mag", exclude=[]
    )

    names = [raw.ch_names[i] for i in picks]

    bads = [
        name for name in raw.info["bads"]
        if name in names
    ]

    if not bads:
        return

    sfreq = raw.info["sfreq"]
    n_fft = int(WINDOW_SEC * sfreq)

    # Normally we exclude bad channels from the analysis.
    # Here we deliberately include them because we want
    # to inspect their spectra and compare them with good channels.
    psd = raw.compute_psd(
        method="welch",
        picks=names,
        exclude=[],
        n_fft=n_fft,
        n_per_seg=n_fft,
        n_overlap=int(n_fft * OVERLAP),
        window="hamming",
        proj=False
    )

    # MNE also needs to include bad channels when retrieving
    # the calculated PSD values, not just when computing them.
    power, freqs = psd.get_data(
        picks=psd.ch_names,
        exclude=[],
        return_freqs=True
    )

    stop = min(int(10 * sfreq), raw.n_times)

    fig, axes = plt.subplots(
        len(bads), 2,
        figsize=(13, 3 * len(bads)),
        squeeze=False
    )

    for i, channel in enumerate(bads):

        axis = channel.rsplit(" ", 1)[-1]

        # Compare each flagged channel against the median
        # spectrum of good channels belonging to the same axis.
        good_indices = [
            j for j, name in enumerate(psd.ch_names)
            if name not in bads
            and name.rsplit(" ", 1)[-1] == axis
        ]

        if good_indices:
            axes[i, 0].semilogy(
                freqs,
                np.median(power[good_indices], axis=0) * 1e30,
                label=f"Good {axis} channels"
            )

        axes[i, 0].semilogy(
            freqs,
            power[psd.ch_names.index(channel)] * 1e30,
            label=channel
        )

        axes[i, 0].legend()
        axes[i, 0].set_ylabel("PSD (fT²/Hz)")
        axes[i, 0].set_xlabel("Frequency (Hz)")

        # Also inspect the actual signal for the first 10 seconds.
        signal = raw.get_data(
            picks=[channel], stop=stop
        )[0] * 1e12

        axes[i, 1].plot(
            raw.times[:stop], signal - signal.mean()
        )

        axes[i, 1].set_title(channel)
        axes[i, 1].set_ylabel("Amplitude (pT)")
        axes[i, 1].set_xlabel("Time (s)")

    save_figure(fig, path)


def plot_summary(summary, output_dir):
    # Two dataset-level figures are more useful than repeating
    # the same plots separately for all 17 recordings.
    summary = summary[
        summary["target_hz"].isin(TARGET_FREQS)
    ]

    data = summary[
        summary["name"] == "All"
    ].sort_values("target_hz")

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.bar(
        data["target_hz"].astype(str),
        data["prevalence_percent"]
    )

    ax.set_ylabel("Recordings with detected peak (%)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=45)

    save_figure(fig, output_dir / "peak_prevalence.png")

    table = summary.pivot(
        index="name",
        columns="target_hz",
        values="median_persistence_percent"
    ).reindex(["All", "X", "Y", "Z"])

    fig, ax = plt.subplots(figsize=(13, 4))

    image = ax.imshow(
        table.to_numpy(),
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=100
    )

    ax.set_xticks(range(len(table.columns)))

    ax.set_xticklabels(
        [f"{f:g}" for f in table.columns],
        rotation=45
    )

    ax.set_yticks(range(len(table.index)))
    ax.set_yticklabels(table.index)
    ax.set_xlabel("Frequency (Hz)")

    fig.colorbar(image, ax=ax, label="Persistence (%)")

    save_figure(
        fig, output_dir / "temporal_persistence.png"
    )