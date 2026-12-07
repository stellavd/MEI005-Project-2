from pathlib import Path
from importlib.metadata import version
import json
import time

import mne
import numpy as np
from meegkit.dss import dss_line

from src.preprocessing import load_recording
from src.evaluation import evaluate_method, HALF_WIDTH


# -------------------- Parameters --------------------

ZAPLINE_COMPONENTS = {
    50: 5,
    227: 2,
    277: 2,
    473: 3
}

N_FFT = 4096
RANK_TOLERANCE = 1e-12


# -------------------- ZapLine algorithm --------------------

def zapline_filter(data, sfreq, details):
    # Convert Tesla to femtotesla and transpose.
    x = data.T * 1e15

    mean = x.mean(axis=0)
    x -= mean

    # Account for reduced spatial rank after HFC.
    covariance = x.T @ x / len(x)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    keep = eigenvalues > eigenvalues.max() * RANK_TOLERANCE
    basis = eigenvectors[:, keep]

    details["Estimated_spatial_rank"] = int(keep.sum())

    print(f"Spatial rank: {keep.sum()}/{data.shape[0]}")

    reduced = x @ basis
    del x

    # Apply ZapLine at each fundamental frequency.
    for frequency, nremove in ZAPLINE_COMPONENTS.items():
        print(f"ZapLine: {frequency} Hz | {nremove} components")

        reduced, artifact = dss_line(
            reduced,
            fline=frequency,
            sfreq=sfreq,
            nremove=nremove,
            nfft=N_FFT,
            show=False
        )

        del artifact

    # Restore original channel space and units.
    return (reduced @ basis.T + mean).T * 1e-15


# -------------------- Processing pipeline --------------------

def run_zapline(processed_path, output_dir, targets):
    processed_path = Path(processed_path)
    recording_id = processed_path.stem.replace("_hfc_raw", "")

    folder = Path(output_dir) / "frequency_specific" / recording_id
    folder.mkdir(parents=True, exist_ok=True)

    print(f"\nZapLine: {recording_id}")

    raw = load_recording(processed_path)
    corrected = raw.copy().load_data()

    sfreq = raw.info["sfreq"]
    details = {}

    # Denoising runtime.
    start = time.perf_counter()

    corrected.apply_function(
        zapline_filter,
        picks=corrected.ch_names,
        channel_wise=False,
        sfreq=sfreq,
        details=details
    )

    runtime = time.perf_counter() - start

    if not np.all(np.isfinite(corrected.get_data())):
        raise RuntimeError("Non-finite ZapLine output.")

    # Save processed recording.
    output_file = folder / f"{recording_id}_zapline_raw.fif"

    corrected.save(
        output_file,
        overwrite=True,
        fmt="double",
        verbose=False
    )

    # Verify saved data.
    saved = load_recording(output_file)

    max_error = 0.0
    max_signal = 0.0

    for name in corrected.ch_names:
        before = corrected.get_data(picks=[name])[0]
        after = saved.get_data(picks=[name])[0]

        max_error = max(max_error, np.max(np.abs(before - after)))
        max_signal = max(max_signal, np.max(np.abs(before)))

    if max_error > max(1e-24, 1e-10 * max_signal):
        raise RuntimeError("Saved FIF verification failed.")

    corrected.close()

    # Shared evaluation.
    summary, channels = evaluate_method(
        raw, saved, targets, folder, "ZapLine"
    )

    # Processing parameters and software versions.
    log = {
        "Method": "ZapLine",
        "Implementation": "meegkit.dss.dss_line",
        "Input": str(processed_path),
        "Output": str(output_file),
        "Baseline": "HFC-corrected MEG",
        "Components_per_frequency": ZAPLINE_COMPONENTS,
        "Target_frequencies_Hz": targets,
        "Automatic_harmonic_processing": True,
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
        "MNE_version": mne.__version__,
        "NumPy_version": np.__version__,
        **details
    }

    with open(folder / "processing_log.json", "w") as file:
        json.dump(log, file, indent=4)

    print(summary.round(2).to_string(index=False))
    print(f"\nDenoising runtime: {runtime:.2f} seconds")

    raw.close()
    saved.close()

    return output_file