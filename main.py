from pathlib import Path
import time
import json

from src.preprocessing import (
    find_recordings,
    create_inventory,
    preprocess_recording
)

from src.noise_characterisation import (
    characterise_noise,
    summarise_dataset
)

from src.spectrum_interpolation import run_spectrum_interpolation
from src.zapline import run_zapline
from src.zapline_plus import run_zapline_plus


# -------------------- Paths --------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
RESULTS_DIR = BASE_DIR / "Results"

PREPROCESSING_DIR = RESULTS_DIR / "Preprocessing"
NOISE_DIR = RESULTS_DIR / "Noise_characterisation"
INTERPOLATION_DIR = RESULTS_DIR / "Spectrum_interpolation"
ZAPLINE_DIR = RESULTS_DIR / "ZapLine"
ZAPLINE_PLUS_DIR = RESULTS_DIR / "ZapLine_plus"


# -------------------- Settings --------------------

TEST_MODE = False

RUN_INVENTORY = False
RUN_PREPROCESSING = False
RUN_NOISE_CHARACTERISATION = False

RUN_SPECTRUM_INTERPOLATION = False
RUN_ZAPLINE = False
RUN_ZAPLINE_PLUS = True

QC_Z_THRESHOLD = 5.0

TARGET_FREQUENCIES = [
    50, 100, 150, 200, 227, 250,
    277, 300, 350, 450, 473, 554
]


# -------------------- QC decisions --------------------

MANUAL_BAD_CHANNELS = {
    "03089": ["AFz 59 X", "AFz 59 Y", "AFz 59 Z"],
    "03107": ["Pz 5D X", "Pz 5D Y", "Pz 5D Z"]
}

REVIEWED_GOOD_CHANNELS = {
    "03090": [
        "AFz 59 Y", "AFz 59 X"
    ],
    "03093": [
        "Fpz 63 X", "FCz 5E Z", "Cz 5C Z",
        "Oz 5S Z", "Oz 5S X", "Iz 62 X"
    ],
    "03094": [
        "F7 55 Z", "F7 55 Y", "F7 55 X",
        "Oz 5S Z", "Oz 5S Y", "Oz 5S X"
    ],
    "03097": [
        "Oz 5S Z", "Oz 5S Y", "Oz 5S X"
    ],
    "03098": [
        "O4 5U Z", "O4 5U Y", "O4 5U X"
    ],
    "03104": [
        "C2 5Z Y", "O4 5U Z",
        "O4 5U Y", "O4 5U X"
    ],
    "03105": [
        "O4 5U Y", "O4 5U X",
        "Oz 5S Z", "Oz 5S Y", "Oz 5S X"
    ],
    "03106": [
        "F7 5S X", "P9 5L Z"
    ],
    "03107": [
        "O9 5E Z", "O9 5E X"
    ],
    "03108": [
        "P9 5L Z"
    ],
    "03109": [
        "F7 5S Z", "F7 5S Y", "F7 5S X",
        "O3 5G X",
        "O9 5E Z", "O9 5E Y", "O9 5E X",
        "T3 5R Z", "T3 5R Y", "T3 5R X",
        "T9 5Q Z", "T9 5Q X",
        "T11 5P X"
    ]
}


# -------------------- QC verification --------------------

def verify_qc(path, recording_id):

    log_path = (
        PREPROCESSING_DIR / path.stem
        / "preprocessing_log.json"
    )

    with open(log_path, encoding="utf-8") as file:
        log = json.load(file)

    expected_bads = set(
        MANUAL_BAD_CHANNELS.get(recording_id, [])
    )

    if set(log["Manual_bad_channels"]) != expected_bads:

        raise RuntimeError(
            f"Bad-channel settings changed for {recording_id}. "
            "Enable RUN_PREPROCESSING first."
        )

    flagged = set(log["Channels_requiring_review"])
    accepted = set(REVIEWED_GOOD_CHANNELS.get(recording_id, []))
    unresolved = flagged - accepted

    if unresolved:

        raise RuntimeError(
            f"Unreviewed channels in {recording_id}: "
            f"{sorted(unresolved)}"
        )

    log["Reviewed_retained_channels"] = sorted(flagged & accepted)
    log["Unresolved_QC_channels"] = []
    log["QC_review_pending"] = False
    log["Baseline_status"] = "QC reviewed"

    with open(log_path, "w", encoding="utf-8") as file:
        json.dump(log, file, indent=4)

    print(
        f"QC verified: {recording_id} | "
        f"{log['Remaining_MEG_channels']} retained channels"
    )


# -------------------- Main pipeline --------------------

def main():

    start = time.perf_counter()

    print("=" * 60)
    print("BioMEGa OPM-MEG Noise Analysis Pipeline")
    print("=" * 60)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    recordings = find_recordings(DATA_DIR)

    # Stage 1: Dataset inventory.
    if RUN_INVENTORY:

        inventory = create_inventory(recordings, RESULTS_DIR)

        print(f"Recordings: {len(inventory)}")
        print(f"Sampling frequencies: {inventory['Sampling_frequency_Hz'].unique()}")
        print(f"MEG channels: {inventory['MEG_channels'].unique()}")
        print(f"Total duration: {inventory['Duration_s'].sum() / 60:.2f} min")

    selected = recordings[1:2] if TEST_MODE else recordings

    print(f"\nSelected {len(selected)} recording(s).")

    for path in selected:

        recording_id = path.stem.split("_")[0].replace("sub-mns", "")

        # Stage 2: Preprocessing.
        if RUN_PREPROCESSING:

            processed = preprocess_recording(
                path,
                PREPROCESSING_DIR,
                z_threshold=QC_Z_THRESHOLD,
                manual_bads=MANUAL_BAD_CHANNELS.get(recording_id, [])
            )

        else:

            processed = (
                PREPROCESSING_DIR / path.stem
                / f"{path.stem}_hfc_raw.fif"
            )

            if not processed.exists():

                raise FileNotFoundError(
                    f"{processed}\nEnable RUN_PREPROCESSING first."
                )

        verify_qc(path, recording_id)

        # Stage 3: Noise characterisation.
        if RUN_NOISE_CHARACTERISATION:

            characterise_noise(
                path,
                processed,
                NOISE_DIR
            )

        # Stage 4A: Spectrum interpolation.
        if RUN_SPECTRUM_INTERPOLATION:

            run_spectrum_interpolation(
                processed,
                INTERPOLATION_DIR,
                targets=TARGET_FREQUENCIES
            )

        # Stage 4B: ZapLine.
        if RUN_ZAPLINE:

            run_zapline(
                processed,
                ZAPLINE_DIR,
                targets=TARGET_FREQUENCIES
            )

        # Stage 4C: ZapLine-plus.
        if RUN_ZAPLINE_PLUS:

            run_zapline_plus(
                processed,
                ZAPLINE_PLUS_DIR,
                targets=TARGET_FREQUENCIES
            )

        # Stage 4D: ZapLine followed by CleanLine.

        # Stage 5: Comparative evaluation.

    if RUN_NOISE_CHARACTERISATION and len(selected) > 1:

        summarise_dataset(selected, NOISE_DIR)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED")
    print(f"Recordings completed: {len(selected)}")
    print(f"Runtime: {time.perf_counter() - start:.2f} seconds")
    print("=" * 60)


if __name__ == "__main__":
    main()