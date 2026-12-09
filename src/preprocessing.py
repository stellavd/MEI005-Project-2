import mne
import numpy as np

from src.config import QC_THRESHOLD, HFC_ORDER, AXES


def detect_bad_channels(raw):
    # A channel with almost no variation may be defective.
    # A channel with unusually high variation may be very noisy.
    #
    # We compare channels belonging to the same axis because
    # X, Y and Z may naturally have different noise levels.

    picks = mne.pick_types(
        raw.info, meg="mag", exclude="bads"
    )

    data = raw.get_data(picks=picks)
    names = [raw.ch_names[i] for i in picks]

    std = np.std(data, axis=1)
    bads = []

    for axis in AXES:

        indices = np.array([
            i for i, name in enumerate(names)
            if name.rsplit(" ", 1)[-1] == axis
        ], dtype=int)

        if len(indices) == 0:
            continue

        values = std[indices]

        valid = np.isfinite(values) & (values > 0)

        if not valid.any():
            bads.extend(names[i] for i in indices)
            continue

        median = np.median(values[valid])
        mad = np.median(
            np.abs(values[valid] - median)
        )

        for idx in indices:

            if not np.isfinite(std[idx]) or std[idx] == 0:
                bads.append(names[idx])

            elif mad > 0:
                robust_z = 0.6745 * (std[idx] - median) / mad

                if abs(robust_z) > QC_THRESHOLD:
                    bads.append(names[idx])

    return sorted(set(bads))


def run_qc(raw):
    # These are automatic candidates, not proof of sensor failure.
    # We will inspect their signals and spectra before accepting
    # the exclusions in the final analysis.
    candidates = detect_bad_channels(raw)

    raw.info["bads"] = sorted(set(
        raw.info["bads"] + candidates
    ))

    print("Bad channel candidates:", candidates)

    return raw


def apply_hfc(raw):
    # HFC models external interference as a homogeneous field.
    # MNE uses the orientations stored in the FIF file to estimate
    # which part of the signal is shared across the sensor array.
    corrected = raw.copy()

    projs = mne.preprocessing.compute_proj_hfc(
        corrected.info,
        order=HFC_ORDER
    )

    # Apply the spatial projections to remove the estimated field.
    corrected.add_proj(projs).apply_proj()

    return corrected