import gc
import json
import resource

from time import perf_counter
from tempfile import TemporaryDirectory
from importlib.metadata import version

import mne
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from meegkit.dss import dss_line

from mne_denoise.zapline.adaptive import (
    find_fine_peak,
    check_artifact_presence,
    check_spectral_qa
)

from src.config import RESULTS_DIR, REPRESENTATIVE_SUBJECT
from src.spectral_analysis import compute_psd, to_db

from src.spectrum_interpolation import (
    get_denoising_frequencies,
    HALF_WIDTH
)


# -------------------- Parameters --------------------

BLOCK_DURATION = 60.0
CONTEXT_DURATION = 5.0

MAX_COMPONENTS = 5
N_FFT = 4096
RANK_TOLERANCE = 1e-12


# -------------------- Adaptive cleaning --------------------

def clean_frequency(data, sfreq, target):
    # The actual interference frequency may differ slightly
    # from the nominal frequency, so refine it first.
    fine_freq = find_fine_peak(data, sfreq, target)

    present = check_artifact_presence(
        data, sfreq, fine_freq
    )

    best = data
    selected = 0
    qa_status = "not_present"

    if present:

        max_components = min(
            MAX_COMPONENTS,
            data.shape[0] - 1
        )

        # Try removing one component first. Increase the number
        # only if the spectral QA indicates that more is needed.
        for nremove in range(1, max_components + 1):

            cleaned, artifact = dss_line(
                data.T.copy(),
                fline=fine_freq,
                sfreq=sfreq,
                nremove=nremove,
                nfft=N_FFT,
                show=False
            )

            cleaned = cleaned.T

            del artifact

            status = check_spectral_qa(
                cleaned, sfreq, fine_freq
            )

            qa_status = str(status)

            # Do not accept a result if the interference band
            # has been suppressed excessively.
            if status == "strong":

                del cleaned
                break

            best = cleaned
            selected = nremove

            if status == "ok":
                break

    return (
        best,
        fine_freq,
        selected,
        present,
        qa_status
    )


def clean_block(data, sfreq, targets, start, end, details):
    # Convert Tesla to femtotesla to avoid working with
    # extremely small numerical values.
    x = data * 1e15

    mean = x.mean(axis=1, keepdims=True)
    x -= mean

    # HFC has already removed spatial components, meaning
    # the signal may no longer have its original spatial rank.
    # Account for that before running DSS.
    covariance = x @ x.T / x.shape[1]

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    keep = (
        eigenvalues
        > eigenvalues.max() * RANK_TOLERANCE
    )

    basis = eigenvectors[:, keep]

    rank = int(keep.sum())

    if rank <= 1:
        raise RuntimeError("Insufficient spatial rank.")

    reduced = basis.T @ x

    # Keep the original reduced signal so that we can subtract
    # only the correction estimated by DSS at the end.
    original_reduced = reduced.copy()

    del x, covariance, eigenvalues, eigenvectors

    for target in targets:

        (
            reduced,
            fine_freq,
            nremove,
            present,
            qa_status
        ) = clean_frequency(
            reduced,
            sfreq,
            target
        )

        details.append({
            "target_hz": float(target),
            "refined_frequency_hz": float(fine_freq),
            "block_start_sec": start / sfreq,
            "block_end_sec": end / sfreq,
            "spatial_rank": rank,
            "components_removed": int(nremove),
            "artifact_present": bool(present),
            "qa_status": qa_status
        })

        print(
            f"  {target} Hz | "
            f"Refined: {fine_freq:.3f} Hz | "
            f"Components: {nremove} | "
            f"QA: {qa_status}",
            flush=True
        )

    # Return to the original channel space and units.
    # Subtracting the estimated correction from the original
    # data avoids unnecessarily discarding low-rank directions.
    reduced -= original_reduced

    correction = basis @ reduced
    correction *= 1e-15

    result = data + correction

    if not np.all(np.isfinite(result)):
        raise RuntimeError("Non-finite output.")

    return result


# -------------------- Blockwise processing --------------------

def zapline_plus_filter(raw, corrected, targets):
    sfreq = raw.info["sfreq"]
    n_samples = raw.n_times

    # Only clean good magnetometers. Trigger channels and
    # previously flagged bad channels must remain unchanged.
    picks = mne.pick_types(
        raw.info,
        meg="mag",
        exclude="bads"
    )

    block_samples = int(BLOCK_DURATION * sfreq)
    context_samples = int(CONTEXT_DURATION * sfreq)

    n_blocks = int(
        np.ceil(n_samples / block_samples)
    )

    details = []

    for index, start in enumerate(
        range(0, n_samples, block_samples),
        start=1
    ):

        end = min(
            start + block_samples,
            n_samples
        )

        # Include neighbouring samples on both sides to reduce
        # edge effects during the adaptive cleaning.
        left = max(0, start - context_samples)

        right = min(
            n_samples,
            end + context_samples
        )

        print(
            f"\nBlock {index}/{n_blocks} | "
            f"{start / sfreq:.1f}-"
            f"{end / sfreq:.1f} s",
            flush=True
        )

        # Read only this section of the original HFC recording.
        # We never use already corrected blocks as input.
        data = raw.get_data(
            picks=picks,
            start=left,
            stop=right
        )

        cleaned = clean_block(
            data,
            sfreq,
            targets,
            start,
            end,
            details
        )

        # Discard the context and retain only the central block.
        # The context helps estimate the correction but is not
        # duplicated in the final recording.
        corrected[picks, start:end] = cleaned[
            :, start - left:end - left
        ]

        # Release temporary arrays before processing another block.
        del data, cleaned
        gc.collect()

        # On Linux this reports the cumulative process peak RSS,
        # rather than the memory used by this specific block.
        peak_ram_gb = (
            resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss / 1024 ** 2
        )

        print(
            f"  Process peak RSS: {peak_ram_gb:.2f} GiB",
            flush=True
        )

    return pd.DataFrame(details), n_blocks


# -------------------- Initial evaluation --------------------

def calculate_attenuation(before, after, targets, recording):
    # Use exactly the same attenuation bands as interpolation
    # and standard ZapLine, for a fair initial comparison.
    if (
        before.ch_names != after.ch_names
        or not np.array_equal(before.freqs, after.freqs)
    ):
        raise ValueError("PSD channels or frequencies do not match.")

    freqs = before.freqs

    power_before = before.get_data().mean(axis=0)
    power_after = after.get_data().mean(axis=0)

    rows = []

    for target in targets:

        band = np.abs(freqs - target) <= HALF_WIDTH

        original = power_before[band].mean()
        cleaned = power_after[band].mean()

        attenuation = float(
            to_db(original) - to_db(cleaned)
        )

        rows.append({
            "recording": recording,
            "frequency_hz": target,
            "before_fT2_per_Hz": original * 1e30,
            "after_fT2_per_Hz": cleaned * 1e30,
            "attenuation_db": attenuation
        })

        print(
            f"{target} Hz: {attenuation:.2f} dB attenuation"
        )

    return pd.DataFrame(rows)


def plot_comparison(before, after, targets, path):
    # Reuse the shielding-factor principle from the MNE tutorial.
    freqs = before.freqs

    power_before = before.get_data().mean(axis=0)
    power_after = after.get_data().mean(axis=0)

    shielding = to_db(power_before) - to_db(power_after)

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 8),
        sharex=True
    )

    axes[0].semilogy(
        freqs,
        power_before * 1e30,
        label="HFC baseline"
    )

    axes[0].semilogy(
        freqs,
        power_after * 1e30,
        label="Blockwise ZapLine-plus"
    )

    axes[0].set_ylabel("PSD (fT²/Hz)")
    axes[0].set_title("Blockwise ZapLine-plus")
    axes[0].legend()

    axes[1].plot(freqs, shielding)
    axes[1].axhline(0, color="gray", linestyle="--")
    axes[1].set_ylabel("Shielding (dB)")
    axes[1].set_xlabel("Frequency (Hz)")

    for ax in axes:

        for target in targets:

            ax.axvspan(
                target - HALF_WIDTH,
                target + HALF_WIDTH,
                color="gray",
                alpha=0.15
            )

        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# -------------------- Recording pipeline --------------------

def process_recording(recording, output_dir):

    baseline_path = (
        RESULTS_DIR / recording / "hfc_raw.fif"
    )

    folder = output_dir / recording
    folder.mkdir(parents=True, exist_ok=True)

    output_file = folder / "zapline_plus_raw.fif"

    log_path = folder / "processing_log.json"

    # Resume from the last completed recording if the
    # operating system terminates us because of the RAM limit.
    required_files = [
        output_file,
        folder / "attenuation.csv",
        folder / "adaptive_components.csv",
        log_path
    ]

    if all(path.exists() for path in required_files):

        with open(log_path, encoding="utf-8") as file:
            previous_log = json.load(file)

        if (
            previous_log.get("status") == "success"
            and previous_log.get("block_duration_sec")
            == BLOCK_DURATION
        ):

            print(f"Skipping completed recording: {recording}")
            return

    targets = get_denoising_frequencies(recording)

    print(f"\nProcessing: {recording}")
    print("Target frequencies:", targets)

    # Keep the original recording on disk.
    raw = mne.io.read_raw_fif(
        baseline_path,
        preload=False
    )

    corrected = None

    try:

        psd_before = compute_psd(raw)

        # The temporary memory map stores the output on disk,
        # avoiding another complete in-memory recording array.
        with TemporaryDirectory(dir=folder) as temp_dir:

            corrected = mne.io.read_raw_fif(
                baseline_path,
                preload=f"{temp_dir}/working_data.dat"
            )

            try:

                start = perf_counter()

                details, n_blocks = zapline_plus_filter(
                    raw,
                    corrected,
                    targets
                )

                runtime = perf_counter() - start

                # Save using double precision to avoid introducing
                # additional rounding during this processing stage.
                corrected.save(
                    output_file,
                    overwrite=True,
                    fmt="double"
                )

            finally:

                corrected.close()
                del corrected
                corrected = None
                gc.collect()

        # Calculate PSD from the saved result, after the temporary
        # working array has been released.
        saved = mne.io.read_raw_fif(
            output_file,
            preload=False
        )

        try:

            psd_after = compute_psd(saved)

        finally:

            saved.close()

        attenuation = calculate_attenuation(
            psd_before,
            psd_after,
            targets,
            recording
        )

        attenuation.to_csv(
            folder / "attenuation.csv",
            index=False
        )

        details.insert(0, "recording", recording)

        details.to_csv(
            folder / "adaptive_components.csv",
            index=False
        )

        if REPRESENTATIVE_SUBJECT in recording:

            plot_comparison(
                psd_before,
                psd_after,
                targets,
                output_dir / "psd_comparison.png"
            )

        # Record the actual parameters and software versions.
        # The log also acts as a completion marker.
        log = {
            "recording": recording,
            "status": "success",
            "method": "Blockwise ZapLine-plus adaptation",
            "implementation": (
                "Meegkit DSS with MNE-denoise frequency "
                "refinement and spectral QA"
            ),
            "reference": "Klug and Kloosterman (2022)",
            "baseline": "HFC-corrected MEG",
            "sampling_frequency_hz": raw.info["sfreq"],
            "duration_sec": raw.n_times / raw.info["sfreq"],
            "target_frequencies_hz": targets,
            "block_duration_sec": BLOCK_DURATION,
            "context_duration_sec": CONTEXT_DURATION,
            "number_of_blocks": n_blocks,
            "max_components": MAX_COMPONENTS,
            "nfft": N_FFT,
            "rank_tolerance": RANK_TOLERANCE,
            "evaluation_half_width_hz": HALF_WIDTH,
            "automatic_frequency_refinement": True,
            "automatic_component_selection": True,
            "adaptive_segmentation": False,
            "segmentation": "Fixed blocks with trimmed context",
            "bad_channels": raw.info["bads"],
            "runtime_sec": runtime,
            "process_peak_rss_gib": (
                resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss / 1024 ** 2
            ),
            "versions": {
                package: version(package)
                for package in [
                    "mne",
                    "mne-denoise",
                    "meegkit",
                    "numpy",
                    "scipy"
                ]
            }
        }

        # Write this last, so an incomplete recording is not
        # incorrectly marked as successfully processed.
        with open(log_path, "w", encoding="utf-8") as file:
            json.dump(log, file, indent=4)

        print(f"\nDenoising runtime: {runtime:.2f} seconds")
        print(f"Completed: {recording}")

    finally:

        raw.close()

        if corrected is not None:
            corrected.close()

        gc.collect()


# -------------------- Main --------------------

def main():

    inventory = pd.read_csv(
        RESULTS_DIR / "recording_inventory.csv"
    )

    output_dir = (
        RESULTS_DIR / "denoising" / "zapline_plus"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    recordings = inventory["recording"].tolist()

    for index, recording in enumerate(recordings, start=1):

        print("\n" + "=" * 60)

        print(
            f"Recording {index}/{len(recordings)}: "
            f"{recording}"
        )

        print("=" * 60)

        process_recording(
            recording,
            output_dir
        )

    # Combine the individual results, using the same structure
    # as our previous two denoising methods.
    attenuation = []
    adaptive_components = []
    logs = []

    for recording in recordings:

        folder = output_dir / recording

        attenuation.append(
            pd.read_csv(folder / "attenuation.csv")
        )

        adaptive_components.append(
            pd.read_csv(folder / "adaptive_components.csv")
        )

        with open(
            folder / "processing_log.json",
            encoding="utf-8"
        ) as file:

            logs.append(json.load(file))

    pd.concat(
        attenuation,
        ignore_index=True
    ).to_csv(
        output_dir / "attenuation.csv",
        index=False
    )

    pd.concat(
        adaptive_components,
        ignore_index=True
    ).to_csv(
        output_dir / "adaptive_components.csv",
        index=False
    )

    log = {
        "method": "Blockwise ZapLine-plus adaptation",
        "block_duration_sec": BLOCK_DURATION,
        "context_duration_sec": CONTEXT_DURATION,
        "n_recordings": len(recordings),
        "recordings": logs
    }

    with open(
        output_dir / "processing_log.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(log, file, indent=4)

    print("\nBlockwise ZapLine-plus completed.")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    main()