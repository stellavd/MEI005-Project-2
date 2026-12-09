from pathlib import Path

# Paths are relative to the project, so the code works
# on both of our computers without changing directories.
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "Data"
RESULTS_DIR = ROOT_DIR / "results"

# First-order HFC removes the homogeneous magnetic field.
HFC_ORDER = 1

# Four-second windows give us a frequency resolution
# of 0.25 Hz at the sampling rate of our recordings.
WINDOW_SEC = 4
OVERLAP = 0.5
FMAX = 600

# Initial thresholds for finding unusual channels and peaks.
QC_THRESHOLD = 5
PEAK_THRESHOLD_DB = 6

# Frequencies that the assignment asks us to investigate.
# We are not assuming that these peaks actually exist.
CANDIDATE_FREQS = [27, 73]

# Frequencies observed during our first analysis of the dataset.
# Including 204 Hz lets us check whether it occurs elsewhere too.
TARGET_FREQS = [
    27, 50, 73, 100, 150, 200, 204, 227,
    250, 277, 300, 350, 400, 450,
    473, 500, 504, 550, 554
]

FREQ_TOLERANCE = 0.5
CANDIDATE_TOLERANCE = 1.5

# Estimate the surrounding noise floor using nearby frequencies,
# without including the central peak itself.
BACKGROUND_INNER = 2
BACKGROUND_OUTER = 4

AXES = ["X", "Y", "Z"]

# Only generate detailed figures for representative recordings.
# Numerical analysis is still performed on every recording.
REPRESENTATIVE_SUBJECT = "sub-mns03089"