# Characterisation and Suppression of Electromagnetic Interference in OPM-MEG

**MEI005 – Medical Image Processing**

## Overview

This project investigates environmental and instrumental electromagnetic interference in empty-room Optically Pumped Magnetometer Magnetoencephalography (OPM-MEG) recordings acquired using the BioMEGa system.

The aim is to characterise residual spectral interference following Homogeneous Field Correction (HFC), evaluate alternative spectral denoising techniques and identify an effective preprocessing workflow that balances interference suppression, signal preservation and computational efficiency.

## Dataset

The dataset consists of empty-room OPM-MEG recordings acquired using 36 QuSpin triaxial sensors within a magnetically shielded room.

| Parameter | Value |
|---|---|
| Recordings | 17 |
| Sensors | 36 |
| MEG channels per original recording | 108 |
| Sensor axes | X, Y, Z |
| Sampling frequency | 1200 Hz |
| Total recording duration | Approximately 85 minutes |
| Data format | BIDS / FIF |

The original dataset is not included in this repository.

## Project Objectives

- Dataset inventory and quality control.
- Homogeneous Field Correction (HFC).
- Spectral and temporal characterisation of residual electromagnetic interference.
- Implementation of four spectral denoising approaches.
- Comparative evaluation of interference suppression, spectral changes, robustness and computational cost.
- Development of evidence-based preprocessing recommendations.

## Processing Pipeline

```text
Raw OPM-MEG recordings
          |
          v
   Quality Control
          |
          v
 Homogeneous Field Correction
          |
          v
  Noise Characterisation
          |
          v
  HFC-corrected baseline
          |
          +-- A. Spectrum Interpolation
          |
          +-- B. ZapLine
          |
          +-- C. ZapLine-plus Adaptation
          |
          +-- D. ZapLine + CleanLine
          |
          v
  Comparative Evaluation
          |
          v
  Recommended Workflow
```

Each denoising branch uses the same HFC-corrected baseline independently.

## Denoising Methods

### A. Spectrum Interpolation

Frequency-domain correction through interpolation of Fourier magnitudes within predefined frequency bands while retaining phase information.

### B. ZapLine

Multichannel interference suppression using Denoising Source Separation (DSS), implemented through the Meegkit Python package.

Frequency-specific component selection was informed by preliminary parameter sensitivity experiments.

### C. ZapLine-plus Adaptation

A memory-efficient, blockwise adaptation incorporating adaptive frequency refinement, component selection and spectral quality assessment.

The adaptation was developed in response to computational and memory limitations encountered with the MNE-denoise implementation. It uses Meegkit for the underlying DSS calculations.

Fixed-duration blocks replace the original covariance-based adaptive segmentation. Consequently, this implementation is not an exact reproduction of the published ZapLine-plus algorithm.

### D. ZapLine Followed by CleanLine

Sequential application of ZapLine and CleanLine to investigate whether additional sinusoidal interference removal improves denoising performance.

Implementation pending.

## Target Frequencies

The common benchmark frequencies were identified during the noise characterisation stage:

```text
50, 100, 150, 200, 227, 250,
277, 300, 350, 450, 473, 554 Hz
```

Candidate interference components around 27 and 73 Hz were also investigated during the characterisation stage.

## Evaluation Metrics

The denoising methods are evaluated against the HFC-corrected baseline using:

- Peak attenuation (dB).
- Integrated frequency-band attenuation (dB).
- Peak-to-background ratio.
- Off-target spectral power changes.
- Power Spectral Density (PSD).
- Time-domain correlation.
- Root Mean Square (RMS) signal differences.
- Performance across recordings, sensors and sensor axes.
- Computational runtime.
- Parameter sensitivity and processing failures.

## Repository Structure

```text
Project 2/
├── Data/
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── noise_characterisation.py
│   ├── spectrum_interpolation.py
│   ├── zapline.py
│   ├── zapline_plus.py
│   └── evaluation.py
├── Results/
│   ├── Preprocessing/
│   ├── Noise_characterisation/
│   ├── Spectrum_interpolation/
│   ├── ZapLine/
│   └── ZapLine_plus/
├── main.py
└── README.md
```

## Software and Dependencies

The project is implemented in Python using the following libraries:

- NumPy
- SciPy
- pandas
- Matplotlib
- MNE-Python
- Meegkit
- MNE-denoise

### Installation

Create and activate a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install numpy scipy pandas matplotlib mne
python -m pip install meegkit==0.2.0 mne-denoise==0.0.1
```

Software versions and processing parameters are recorded in the individual processing logs.

## Usage

Place the BIDS dataset inside the `Data/` directory.

Processing stages can be enabled or disabled through the configuration variables in `main.py`.

Run the pipeline:

```bash
python main.py
```

Test mode allows individual recordings to be processed before executing the full dataset.

For computationally demanding processing stages, CPU and memory restrictions are used on Linux:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
systemd-run --user --scope \
-p MemoryMax=7G \
-p MemorySwapMax=0 \
-p CPUQuota=200% \
python -u main.py
```

## Outputs

Processing stages generate:

- Processed FIF recordings.
- CSV files containing quantitative evaluation metrics.
- PSD and spectral comparison figures.
- NumPy archives containing spectral data.
- JSON processing logs containing parameters, software versions and runtime measurements.

## Current Project Status

- [x] Dataset inventory
- [x] Quality control
- [x] Homogeneous Field Correction
- [x] Noise characterisation
- [x] Spectrum interpolation
- [x] ZapLine
- [x] ZapLine parameter sensitivity analysis
- [x] Blockwise ZapLine-plus adaptation
- [ ] ZapLine-plus full-dataset evaluation (in progress)
- [ ] ZapLine followed by CleanLine
- [ ] Comparative evaluation
- [ ] Statistical analysis
- [ ] Final recommendations
- [ ] Scientific report and presentation

## Limitations

The dataset consists exclusively of empty-room recordings. Therefore, interference suppression can be evaluated directly, but preservation of neuronal activity cannot be established.

Computational limitations have also influenced the implementation of the adaptive denoising approach. These limitations will be considered in the final comparative analysis.

---

*This repository is currently under development as part of the MEI005 course.*
