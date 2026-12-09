import json

import mne
import pandas as pd


def find_recordings(data_dir):
    # The dataset contains hidden macOS files starting with "._".
    # They look like FIF recordings but do not contain MEG data.
    return sorted(
        path
        for path in data_dir.rglob("*_task-EmptyRoom_*_meg.fif")
        if path.is_file()
        and not any(
            part.startswith(".")
            for part in path.relative_to(data_dir).parts
        )
    )


def load_recording(path):
    raw = mne.io.read_raw_fif(path, preload=True)

    # Keep any bad channels already documented in the dataset.
    channels_path = path.with_name(
        path.name.replace("_meg.fif", "_channels.tsv")
    )

    if channels_path.exists():
        channels = pd.read_csv(channels_path, sep="\t")

        if "status" in channels.columns:
            bads = channels.loc[
                channels["status"].str.lower() == "bad",
                "name"
            ].tolist()

            raw.info["bads"] = sorted(set(
                raw.info["bads"]
                + [ch for ch in bads if ch in raw.ch_names]
            ))

    return raw


def channel_information(raw):
    # Each physical OPM sensor has three channels: X, Y and Z.
    # For example, "C5 5V Z" belongs to sensor "C5 5V".
    picks = mne.pick_types(
        raw.info, meg="mag", exclude=[]
    )

    rows = []

    for idx in picks:
        name = raw.ch_names[idx]
        sensor, axis = name.rsplit(" ", 1)

        # The FIF file also contains the physical sensor position.
        position = raw.info["chs"][idx]["loc"][:3]

        rows.append({
            "channel": name,
            "sensor": sensor,
            "axis": axis,
            "bad": name in raw.info["bads"],
            "x_m": position[0],
            "y_m": position[1],
            "z_m": position[2]
        })

    return pd.DataFrame(rows)


def get_metadata(raw, path):
    json_path = path.with_suffix(".json")

    metadata = {}

    if json_path.exists():
        with open(json_path, encoding="utf-8") as file:
            metadata = json.load(file)

    channels = channel_information(raw)

    entities = dict(
        part.split("-", 1)
        for part in path.stem.split("_")
        if "-" in part
    )

    return {
        "recording": path.stem,
        "subject": entities.get("sub"),
        "session": entities.get("ses"),
        "run": entities.get("run"),
        "task": entities.get("task"),
        "metadata_task": metadata.get("TaskName"),
        "sampling_frequency_hz": raw.info["sfreq"],
        "duration_sec": raw.n_times / raw.info["sfreq"],
        "n_samples": raw.n_times,
        "n_channels": len(raw.ch_names),
        "n_meg_channels": len(channels),
        "n_sensors": channels["sensor"].nunique(),
        "n_x": (channels["axis"] == "X").sum(),
        "n_y": (channels["axis"] == "Y").sum(),
        "n_z": (channels["axis"] == "Z").sum(),
        "n_bad_channels": channels["bad"].sum(),
        "n_good_meg_channels": (~channels["bad"]).sum(),
        "bad_channels": raw.info["bads"],
        "highpass_hz": raw.info["highpass"],
        "lowpass_hz": raw.info["lowpass"],
        "manufacturer": metadata.get("Manufacturer"),
        "power_line_frequency": metadata.get("PowerLineFrequency"),
        "software_filters": metadata.get("SoftwareFilters"),
        "measurement_date": raw.info["meas_date"]
    }