from pathlib import Path
import json
import time

import mne
import numpy as np
from mne.filter import notch_filter

from src.preprocessing import load_recording
from src.evaluation import evaluate_method, HALF_WIDTH
from src.zapline import ZAPLINE_COMPONENTS


# -------------------- Parameters --------------------

WINDOW_DURATION = "4s"
MT_BANDWIDTH = 2.0
NOTCH_WIDTH = 2.0


# -------------------- CleanLine-style filtering --------------------

def cleanline_filter(signal, sfreq, targets):

    return notch_filter(
        signal,
        Fs=sfreq,
        freqs=np.asarray(targets, dtype=float),
        filter_length=WINDOW_DURATION,
        notch_widths=NOTCH_WIDTH,
        method="spectrum_fit",
        mt_bandwidth=MT_BANDWIDTH,
        n_jobs=1,
        verbose=False
    )


# -------------------- Processing pipeline --------------------

def run_zapline_cleanline(
    processed_path,
    zapline_dir,
    output_dir,
    targets
):

    processed_path = Path(processed_path)

    recording_id = processed_path.stem.replace("_hfc_raw", "")

    targets = sorted(set(targets))

    zapline_folder = (
        Path(zapline_dir)
        / "frequency_specific"
        / recording_id
    )

    zapline_file = (
        zapline_folder / f"{recording_id}_zapline_raw.fif"
    )

    zapline_log_path = zapline_folder / "processing_log.json"

    folder = Path(output_dir) / recording_id
    folder.mkdir(parents=True, exist_ok=True)

    output_file = (
        folder / f"{recording_id}_zapline_cleanline_raw.fif"
    )

    # Verify that the existing ZapLine results are available.
    if not zapline_file.exists() or not zapline_log_path.exists():

        raise FileNotFoundError(
            f"Missing ZapLine results for {recording_id}."
        )

    with open(zapline_log_path, encoding="utf-8") as file:
        zapline_log = json.load(file)

    # Verify the intermediate processing configuration.
    expected_components = {
        str(f): n for f, n in ZAPLINE_COMPONENTS.items()
    }

    if (
        zapline_log["Components_per_frequency"]
        != expected_components
    ):
        raise RuntimeError("ZapLine parameters do not match.")

    if (
        Path(zapline_log["Input"]).resolve()
        != processed_path.resolve()
    ):
        raise RuntimeError("ZapLine baseline does not match.")

    if (
        Path(zapline_log["Output"]).resolve()
        != zapline_file.resolve()
    ):
        raise RuntimeError("ZapLine output path does not match.")

    if sorted(zapline_log["Target_frequencies_Hz"]) != targets:
        raise RuntimeError("Target frequencies do not match.")

    # Skip successfully completed recordings.
    if all((folder / name).exists() for name in [
        "processing_log.json",
        "peak_attenuation.csv",
        "channel_comparison.csv",
        "frequency_summary.csv"
    ]) and output_file.exists():

        print(f"Skipping completed recording: {recording_id}")
        return output_file

    print(f"\nZapLine + CleanLine-style fitting: {recording_id}")

    raw = load_recording(processed_path)
    corrected = None
    saved = None

    try:

        corrected = load_recording(zapline_file)
        corrected.load_data()

        sfreq = raw.info["sfreq"]

        if (
            raw.ch_names != corrected.ch_names
            or raw.n_times != corrected.n_times
            or sfreq != corrected.info["sfreq"]
        ):
            raise RuntimeError(
                "HFC baseline and ZapLine recording do not match."
            )

        if any(
            f - NOTCH_WIDTH / 2 <= 0
            or f + NOTCH_WIDTH / 2 >= sfreq / 2
            for f in targets
        ):
            raise ValueError("Invalid target frequencies.")

        # Apply multitaper fitting one channel at a time.
        start = time.perf_counter()

        for index, name in enumerate(corrected.ch_names, start=1):

            corrected.apply_function(
                cleanline_filter,
                picks=[name],
                channel_wise=True,
                sfreq=sfreq,
                targets=targets
            )

            if index % 10 == 0 or index == len(corrected.ch_names):

                print(
                    f"Processed {index}/{len(corrected.ch_names)} channels",
                    flush=True
                )

        cleanline_runtime = time.perf_counter() - start

        zapline_runtime = float(
            zapline_log["Denoising_runtime_seconds"]
        )

        total_runtime = zapline_runtime + cleanline_runtime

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

            if not np.all(np.isfinite(after)):
                raise RuntimeError(f"Invalid output in {name}.")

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

        # Evaluate against the original HFC baseline.
        summary, channels = evaluate_method(
            raw,
            saved,
            targets,
            folder,
            "ZapLine + CleanLine-style fitting"
        )

        # Processing log.
        log = {
            "Method": "ZapLine + CleanLine-style fitting",
            "Implementation": "MNE spectrum_fit",
            "Input": str(processed_path),
            "Intermediate_ZapLine_file": str(zapline_file),
            "Output": str(output_file),
            "Baseline": "HFC-corrected MEG",
            "ZapLine_components": expected_components,
            "ZapLine_processing_log": str(zapline_log_path),
            "Target_frequencies_Hz": targets,
            "Window_duration": WINDOW_DURATION,
            "Multitaper_bandwidth_Hz": MT_BANDWIDTH,
            "Target_frequency_width_Hz": NOTCH_WIDTH,
            "F_test": False,
            "Parallel_jobs": 1,
            "Evaluation_half_width_Hz": HALF_WIDTH,
            "Sampling_frequency_Hz": sfreq,
            "Number_of_channels": len(raw.ch_names),
            "Duration_s": raw.n_times / sfreq,
            "ZapLine_runtime_seconds": zapline_runtime,
            "CleanLine_runtime_seconds": cleanline_runtime,
            "Denoising_runtime_seconds": total_runtime,
            "Saved_FIF_max_error_T": float(max_error),
            "Median_off_target_power_change_percent": float(
                channels["Off_target_power_change_percent"].median()
            ),
            "Median_absolute_off_target_change_dB": float(
                channels["Median_absolute_off_target_change_dB"].median()
            ),
            "Meegkit_version": zapline_log["Meegkit_version"],
            "MNE_version": mne.__version__,
            "NumPy_version": np.__version__
        }

        with open(folder / "processing_log.json", "w") as file:
            json.dump(log, file, indent=4)

        print(summary.round(2).to_string(index=False))

        print(f"\nZapLine runtime: {zapline_runtime:.2f} seconds")
        print(f"CleanLine runtime: {cleanline_runtime:.2f} seconds")
        print(f"Combined runtime: {total_runtime:.2f} seconds")

        return output_file

    finally:

        raw.close()

        if corrected is not None:
            corrected.close()

        if saved is not None:
            saved.close()