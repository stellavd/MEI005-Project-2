from pathlib import Path
from importlib.metadata import version
import json
import time
import gc

import mne
import numpy as np
import pandas as pd

from meegkit.dss import dss_line

from mne_denoise.zapline.adaptive import (
    find_fine_peak,
    check_artifact_presence,
    check_spectral_qa
)

from src.preprocessing import load_recording
from src.evaluation import evaluate_method, HALF_WIDTH


# -------------------- Parameters --------------------

FUNDAMENTALS = [50, 227, 277, 473]

BLOCK_DURATION = 30.0
CONTEXT_DURATION = 5.0

MAX_COMPONENTS = 5
N_FFT = 4096
RANK_TOLERANCE = 1e-12


# -------------------- Adaptive cleaning --------------------

def clean_frequency(data, sfreq, target):
    fine_freq = find_fine_peak(data, sfreq, target)

    present = check_artifact_presence(
        data, sfreq, fine_freq
    )

    best = data
    selected = 0

    if present:

        max_components = min(
            MAX_COMPONENTS,
            data.shape[0] - 1
        )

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

            # Reject excessive suppression.
            if status == "strong":
                break

            best = cleaned
            selected = nremove

            if status == "ok":
                break

    return best, fine_freq, selected, present


# -------------------- Block processing --------------------

def clean_block(data, sfreq, start, end, details):

    # Convert Tesla to femtotesla.
    x = data * 1e15

    mean = x.mean(axis=1, keepdims=True)
    x -= mean

    # Account for reduced spatial rank after HFC.
    covariance = x @ x.T / x.shape[1]

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    keep = eigenvalues > eigenvalues.max() * RANK_TOLERANCE
    basis = eigenvectors[:, keep]

    rank = int(keep.sum())

    if rank <= 1:
        raise RuntimeError("Insufficient spatial rank.")

    reduced = basis.T @ x

    del x, covariance, eigenvalues, eigenvectors

    for frequency in FUNDAMENTALS:

        reduced, fine_freq, nremove, present = clean_frequency(
            reduced,
            sfreq,
            frequency
        )

        details.append({
            "Input_frequency_Hz": frequency,
            "Refined_frequency_Hz": float(fine_freq),
            "Start_s": start / sfreq,
            "End_s": end / sfreq,
            "Spatial_rank": rank,
            "Components_removed": int(nremove),
            "Artifact_present": bool(present)
        })

        print(
            f"  {frequency} Hz | "
            f"Refined: {fine_freq:.3f} Hz | "
            f"Components: {nremove}",
            flush=True
        )

    # Restore original channel space and units.
    result = basis @ reduced
    result += mean
    result *= 1e-15

    if not np.all(np.isfinite(result)):
        raise RuntimeError("Non-finite output.")

    return result


# -------------------- Blockwise ZapLine-plus --------------------

def zapline_plus_filter(data, sfreq, details):

    n_samples = data.shape[1]

    block_samples = int(BLOCK_DURATION * sfreq)
    context_samples = int(CONTEXT_DURATION * sfreq)

    n_blocks = int(np.ceil(n_samples / block_samples))

    result = np.empty_like(data)

    chunk_info = []

    for index, start in enumerate(
        range(0, n_samples, block_samples), start=1
    ):

        end = min(start + block_samples, n_samples)

        # Include neighbouring samples for boundary context.
        left = max(0, start - context_samples)
        right = min(n_samples, end + context_samples)

        print(
            f"\nBlock {index}/{n_blocks} | "
            f"{start / sfreq:.1f}-{end / sfreq:.1f} s",
            flush=True
        )

        cleaned = clean_block(
            data[:, left:right],
            sfreq,
            start,
            end,
            chunk_info
        )

        # Retain only the central portion of the block.
        result[:, start:end] = cleaned[
            :, start - left:end - left
        ]

        del cleaned
        gc.collect()

    details["Chunk_info"] = chunk_info
    details["Number_of_blocks"] = n_blocks

    return result


# -------------------- Processing pipeline --------------------

def run_zapline_plus(processed_path, output_dir, targets):

    processed_path = Path(processed_path)

    recording_id = processed_path.stem.replace("_hfc_raw", "")

    folder = Path(output_dir) / "blockwise" / recording_id
    folder.mkdir(parents=True, exist_ok=True)

    output_file = folder / f"{recording_id}_zapline_plus_raw.fif"

    # Skip successfully completed recordings.
    if all((folder / name).exists() for name in [
        "processing_log.json",
        "peak_attenuation.csv",
        "channel_comparison.csv",
        "frequency_summary.csv",
        "adaptive_components.csv"
    ]) and output_file.exists():

        print(f"Skipping completed recording: {recording_id}")
        return output_file

    print(f"\nBlockwise adaptive ZapLine: {recording_id}")

    raw = load_recording(processed_path)
    corrected = None
    saved = None

    sfreq = raw.info["sfreq"]
    details = {}

    try:

        corrected = raw.copy().load_data()

        # Measure denoising runtime.
        start = time.perf_counter()

        corrected.apply_function(
            zapline_plus_filter,
            picks=corrected.ch_names,
            channel_wise=False,
            sfreq=sfreq,
            details=details
        )

        runtime = time.perf_counter() - start

        # Save processed recording.
        corrected.save(
            output_file,
            overwrite=True,
            fmt="double",
            verbose=False
        )

        # Verify saved FIF data.
        saved = load_recording(output_file)

        max_error = 0.0
        max_signal = 0.0

        for name in corrected.ch_names:

            before = corrected.get_data(picks=[name])[0]
            after = saved.get_data(picks=[name])[0]

            max_error = max(
                max_error,
                np.max(np.abs(before - after))
            )

            max_signal = max(
                max_signal,
                np.max(np.abs(before))
            )

        if max_error > max(1e-24, 1e-10 * max_signal):
            raise RuntimeError("Saved FIF verification failed.")

        corrected.close()
        corrected = None

        gc.collect()

        # Shared evaluation on the entire recording.
        summary, channels = evaluate_method(
            raw,
            saved,
            targets,
            folder,
            "Blockwise adaptive ZapLine"
        )

        # Save adaptive processing information.
        pd.DataFrame(details["Chunk_info"]).to_csv(
            folder / "adaptive_components.csv",
            index=False
        )

        # Processing log.
        log = {
            "Method": "Blockwise ZapLine-plus adaptation",
            "Implementation": (
                "Meegkit DSS with MNE-denoise frequency "
                "refinement and spectral QA"
            ),
            "Input": str(processed_path),
            "Output": str(output_file),
            "Baseline": "HFC-corrected MEG",
            "Fundamental_frequencies_Hz": FUNDAMENTALS,
            "Target_frequencies_Hz": targets,
            "Segmentation": "Fixed-duration blocks with context",
            "Block_duration_s": BLOCK_DURATION,
            "Context_duration_s": CONTEXT_DURATION,
            "Number_of_blocks": details["Number_of_blocks"],
            "Automatic_frequency_refinement": True,
            "Automatic_component_selection": True,
            "Automatic_harmonic_processing": True,
            "Maximum_components_per_frequency": MAX_COMPONENTS,
            "FFT_length_argument": N_FFT,
            "Rank_tolerance": RANK_TOLERANCE,
            "Evaluation_half_width_Hz": HALF_WIDTH,
            "Sampling_frequency_Hz": sfreq,
            "Number_of_channels": len(raw.ch_names),
            "Duration_s": raw.n_times / sfreq,
            "Denoising_runtime_seconds": runtime,
            "Saved_FIF_max_error_T": float(max_error),
            "Median_off_target_power_change_percent": float(
                channels["Off_target_power_change_percent"].median()
            ),
            "Median_absolute_off_target_change_dB": float(
                channels["Median_absolute_off_target_change_dB"].median()
            ),
            "Meegkit_version": version("meegkit"),
            "MNE_denoise_version": version("mne-denoise"),
            "MNE_version": mne.__version__,
            "NumPy_version": np.__version__
        }

        with open(folder / "processing_log.json", "w") as file:
            json.dump(log, file, indent=4)

        print(summary.round(2).to_string(index=False))
        print(f"\nDenoising runtime: {runtime:.2f} seconds")

        return output_file

    finally:

        raw.close()

        if corrected is not None:
            corrected.close()

        if saved is not None:
            saved.close()

        gc.collect()