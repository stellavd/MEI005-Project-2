# Characterisation and Suppression of Electromagnetic Interference in OPM-MEG

**MEI005 – Medical Imaging Processing**

## Overview

The aim of this project is to characterise electromagnetic interference in empty-room OPM-MEG recordings acquired using the BioMEGa system and evaluate different spectral denoising methods.

Four denoising approaches are implemented and compared in terms of interference suppression, off-target spectral changes, robustness and computational cost, in order to determine which method is more suitable for the given dataset.

## Dataset

The dataset consists of 17 empty-room recordings acquired within the BioMEGa magnetically shielded room using 36 QuSpin triaxial OPM sensors.

| Parameter | Value |
|---|---|
| Number of recordings | 17 |
| Number of sensors | 36 |
| MEG channels per original recording | 108 |
| Sensor axes | X, Y, Z |
| Sampling frequency | 1200 Hz |
| Total recording duration | 85.18 minutes |
| Data format | BIDS / FIF |

The dataset is not included in this repository. In order to run the code, the original dataset should be placed inside the `Data/` folder without changing its directory structure.

## Methodology

### 1. Preprocessing

- Dataset inventory and examination of available metadata.
- Identification and removal of bad channels.
- Application of Homogeneous Field Correction (HFC).

### 2. Noise characterisation

The HFC-corrected recordings are examined in the time and frequency domains using time series, Power Spectral Density (PSD) and spectrograms.

Spectral peaks are identified and examined in terms of their frequency, power, bandwidth, persistence, harmonic relationships and variability across recordings, sensors and axes.

The main frequencies selected for the comparative evaluation are:

50, 100, 150, 200, 227, 250, 277, 300, 350, 450, 473 and 554 Hz.

The presence of interference around 27 and 73 Hz is also investigated.

### 3. Spectral denoising methods

Four independent processing branches are implemented using the same HFC-corrected recordings as the baseline.

**Method A – Spectrum interpolation**

Interpolation of Fourier magnitudes around the selected frequencies while retaining the original phase information.

**Method B – ZapLine**

Removal of frequency-specific interference using Denoising Source Separation (DSS), implemented using the Meegkit Python package.

**Method C – Blockwise ZapLine-plus adaptation**

An adaptation of ZapLine-plus using automatic frequency refinement and component selection. Fixed-duration blocks are used instead of covariance-based adaptive segmentation due to computational and memory limitations.

**Method D – ZapLine followed by CleanLine-style fitting**

Application of multitaper sinusoidal fitting following conventional ZapLine, using the `spectrum_fit` method provided by MNE-Python.

Methods C and D are adaptations and not exact implementations of the original ZapLine-plus and CleanLine algorithms.

### 4. Comparative evaluation

The four methods are compared based on:

- Peak and integrated band attenuation.
- Peak-to-background ratio.
- Off-target spectral changes.
- Time-domain correlation and RMS differences.
- Variability across recordings, sensors and axes.
- Negative attenuation cases.
- Computational runtime.

Statistical analysis is performed using the Friedman test and pairwise Wilcoxon signed-rank tests with Holm correction. Recordings are used as the statistical units.

## Results

All four denoising approaches were applied to the 17 recordings.

| Metric | A | B | C | D |
|---|---:|---:|---:|---:|
| Peak attenuation (dB) | 13.47 | 4.97 | 7.75 | 14.51 |
| Band attenuation (dB) | 8.27 | 3.42 | 5.06 | 13.82 |
| Off-target power change (%) | -0.0103 | -2.47 | -3.36 | -2.47 |
| Positive attenuation (%) | 99.97 | 87.41 | 92.76 | 99.86 |
| Total denoising runtime (s) | 50.04 | 835.57 | 4209.12 | 2476.93 |

Attenuation and off-target power changes are presented as medians of recording-level summaries. Positive attenuation percentages are calculated across all channel-frequency evaluations.

Although Method D provides greater interference suppression, spectrum interpolation provides a better balance between attenuation, off-target spectral preservation and computational cost for the given dataset.

## Repository structure

```text
Project 2/
├── Data/
│   └── README.md
├── src/
│   ├── preprocessing.py
│   ├── noise_characterisation.py
│   ├── spectrum_interpolation.py
│   ├── zapline.py
│   ├── zapline_plus.py
│   ├── zapline_cleanline.py
│   ├── evaluation.py
│   └── comparison.py
├── main.py
├── requirements.txt
└── README.md
```

The `Results/` directory is generated automatically during execution.

## Installation

The project is implemented in Python.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

## Execution

Place the dataset inside the `Data/` folder.

The processing stages can be enabled or disabled through the corresponding variables in `main.py`.

When `TEST_MODE = True`, only one recording is selected for testing. When `TEST_MODE = False`, all recordings are selected.

Run the processing pipeline:

```bash
python main.py
```

For the more computationally demanding methods, particularly the blockwise ZapLine-plus adaptation, the following command can be used on Linux to restrict CPU and memory usage:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
systemd-run --user --scope \
-p MemoryMax=7G \
-p MemorySwapMax=0 \
-p CPUQuota=200% \
python -u main.py
```

Once all four denoising methods have been applied, run the comparative evaluation and statistical analysis:

```bash
python -m src.comparison
```

## Outputs

The results generated during execution include:

- Processed FIF recordings.
- CSV files containing quantitative results.
- PSD, time-series and spectrogram figures.
- Comparative evaluation figures.
- Statistical analysis results.
- JSON processing logs containing parameters, software versions and runtime measurements.

## Limitations

As the dataset consists of empty-room recordings, the preservation of neuronal activity cannot be evaluated.

Furthermore, computational limitations influenced the implementation of Methods C and D. Differences in computational restrictions should also be taken into consideration when comparing the runtime of the methods.

## References

1. Seymour et al. (2022). Interference suppression techniques for OPM-based MEG: Opportunities and challenges. *NeuroImage*, 247, 118834. https://doi.org/10.1016/j.neuroimage.2021.118834

2. Tierney et al. (2021). Modelling optically pumped magnetometer interference in MEG as a spatially homogeneous magnetic field. *NeuroImage*, 244, 118484. https://doi.org/10.1016/j.neuroimage.2021.118484

3. Leske & Dalal (2019). Reducing power line noise in EEG and MEG data via spectrum interpolation. *NeuroImage*, 189, 763–776. https://doi.org/10.1016/j.neuroimage.2019.01.026

4. de Cheveigné (2020). ZapLine: A simple and effective method to remove power line artifacts. *NeuroImage*, 207, 116356. https://doi.org/10.1016/j.neuroimage.2019.116356

5. Klug & Kloosterman (2022). Zapline-plus: A Zapline extension for automatic and adaptive removal of frequency-specific noise artifacts in M/EEG. *Human Brain Mapping*, 43, 2743–2758. https://doi.org/10.1002/hbm.25832

## Author

Styliani Vasileiadou

MEI005 – Medical Imaging Processing
