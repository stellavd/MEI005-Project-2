# Characterisation and Suppression of Electromagnetic Interference in OPM-MEG

Medical Imaging Processing — MEI005  
Academic Year 2026–2027

## Overview

This project investigates electromagnetic interference in empty-room
Optically Pumped Magnetometer Magnetoencephalography (OPM-MEG)
recordings acquired using the BioMEGa system.

The aim is to characterise residual spectral interference following
Homogeneous Field Correction (HFC), compare four spectral denoising
approaches and recommend a preprocessing workflow that balances noise
attenuation, spectral preservation and computational efficiency.

The pipeline is implemented in Python using MNE-Python, NumPy, SciPy,
pandas, Matplotlib, MNE-denoise and Meegkit.

## Dataset

The supplied dataset contains empty-room recordings acquired within
the BioMEGa magnetically shielded room.

| Parameter | Value |
|---|---:|
| Recordings | 17 |
| Sampling frequency | 1200 Hz |
| Triaxial OPM sensors | 36 |
| Magnetometer channels | 108 |
| Trigger channels | 16 |
| Total channels | 124 |
| Frequency resolution | 0.25 Hz |

The recordings are stored in FIF format with accompanying BIDS metadata.

The original dataset is not distributed with this repository.
Users with authorised access to the dataset should place it inside
the `Data/` directory, preserving its original folder structure.

## Project Objectives

1. Characterise the spectral and temporal properties of environmental
   and instrumental noise.
2. Implement four independent spectral denoising approaches following HFC.
3. Compare their effectiveness, spectral distortion, robustness and
   computational requirements.
4. Recommend an evidence-based OPM-MEG preprocessing workflow.

## Processing Pipeline

```mermaid
flowchart TD
    A[Raw OPM-MEG recordings] --> B[Quality control]
    B --> C[Homogeneous Field Correction]
    C --> D[Residual noise characterisation]
    D --> E[Spectrum interpolation]
    D --> F[ZapLine]
    D --> G[Blockwise ZapLine-plus]
    D --> H[ZapLine followed by CleanLine-style correction]
    E --> I[Comparative evaluation]
    F --> I
    G --> I
    H --> I
    I --> J[Parameter sensitivity analysis]
    J --> K[Optimised configuration comparison]
    K --> L[Recommended preprocessing workflow]
```

All four denoising branches are evaluated relative to the same
HFC-corrected baseline.

## Repository Structure

```text
.
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
├── Data/
├── results/
└── src/
    ├── __init__.py
    ├── config.py
    ├── data_loading.py
    ├── preprocessing.py
    ├── spectral_analysis.py
    ├── visualization.py
    ├── spectrum_interpolation.py
    ├── zapline.py
    ├── zapline_plus.py
    ├── zapline_cleanline.py
    ├── boundary_analysis.py
    ├── evaluation.py
    ├── sensitivity_analysis.py
    └── optimized_comparison.py
```

### Source Modules

| Module | Description |
|---|---|
| `config.py` | Paths and analysis parameters |
| `data_loading.py` | FIF loading and recording metadata |
| `preprocessing.py` | Bad-channel detection and HFC |
| `spectral_analysis.py` | PSD, peak detection, harmonics and temporal persistence |
| `visualization.py` | Noise characterisation figures |
| `spectrum_interpolation.py` | FFT-based spectrum interpolation |
| `zapline.py` | Standard ZapLine implementation |
| `zapline_plus.py` | Memory-conscious blockwise ZapLine-plus adaptation |
| `zapline_cleanline.py` | ZapLine followed by multitaper spectrum fitting |
| `boundary_analysis.py` | Validation of blockwise processing boundaries |
| `evaluation.py` | Common evaluation and statistical comparisons |
| `sensitivity_analysis.py` | Denoising parameter sensitivity experiments |
| `optimized_comparison.py` | Full-dataset validation of improved configurations |

## Installation

Python 3.12 was used during development.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The exact installed software versions are documented in
`requirements.txt` and the generated processing logs.

## Usage

Run all commands from the repository root.

Display the available processing options:

```bash
python main.py --help
```

### Objective 1: Noise Characterisation

```bash
python main.py --stage preprocessing
```

This stage performs:

- Recording inventory and metadata extraction.
- Axis-specific automatic bad-channel detection.
- First-order homogeneous field correction.
- Welch power spectral density estimation.
- Spectral peak identification and bandwidth estimation.
- Investigation of candidate frequencies near 27 and 73 Hz.
- Harmonic relationship analysis.
- Temporal persistence and sensor-level noise analysis.

The HFC-corrected recordings are saved and used as the common
baseline for subsequent denoising.

### Objective 2: Spectral Denoising

Run each denoising method independently:

```bash
python main.py --method interpolation
python main.py --method zapline
python main.py --method zapline_plus
python main.py --method zapline_cleanline
```

Alternatively, execute all four methods:

```bash
python main.py --method all
```

The combined ZapLine and CleanLine-style method requires the
standard ZapLine results to be available first.

### Denoising Configurations

| Method | Initial configuration |
|---|---|
| Spectrum interpolation | ±1 Hz interpolation bandwidth |
| ZapLine | One component per target frequency |
| Blockwise ZapLine-plus | 60-second blocks, five-second context, maximum five components |
| ZapLine + CleanLine | Four-second fitting window, 2 Hz multitaper bandwidth |

Common target frequencies:

- 50 Hz
- 150 Hz
- 227 Hz
- 250 Hz
- 277 Hz
- 350 Hz
- 450 Hz

An additional 204 Hz interference component is targeted in the
recording containing particularly strong interference at that frequency.

The candidate frequencies of 27 and 73 Hz are investigated during
noise characterisation but are not automatically removed from
every recording.

### Blockwise ZapLine-plus

Full-recording adaptive processing presented substantial memory
requirements during development.

To maintain the original 1200 Hz sampling frequency, a blockwise
adaptation was implemented using:

- Fixed 60-second processing blocks.
- Five seconds of temporal context on either side, where available.
- Adaptive frequency refinement.
- Adaptive component selection.
- Spatial rank correction following HFC.
- Meegkit DSS and MNE-denoise spectral quality assurance.
- Disk-backed working data to reduce memory pressure.

Only the central portion of each processed block is retained.

This implementation replaces the original covariance-based adaptive
segmentation with fixed-duration segmentation and is therefore
an adaptation rather than an exact reproduction of ZapLine-plus.

Boundary validation can be performed using:

```bash
python main.py --stage boundary
```

### Resource Restrictions

ZapLine-plus is computationally demanding.

On Linux systems supporting systemd user scopes, the following
command can be used to restrict memory and CPU consumption:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
systemd-run --user --scope \
-p MemoryMax=7G \
-p MemorySwapMax=0 \
-p CPUQuota=200% \
python -u main.py --method zapline_plus
```

The resource limits should be adjusted according to the available
system memory and hardware.

The memory limit is a hard restriction and may terminate processing
if exceeded. Successfully completed ZapLine-plus recordings are
retained and can be skipped when restarting an interrupted run.

### Objective 3: Comparative Evaluation

After completing all four denoising methods, run:

```bash
python main.py --stage evaluation
```

The evaluation includes:

- Target-band attenuation.
- Residual peak-to-background ratios.
- Potential overcorrection.
- Off-target spectral changes.
- Neighbouring frequency changes.
- Time-domain RMS differences and correlation.
- Variability across recordings, sensors and axes.
- Computational runtime.
- Friedman and paired Wilcoxon statistical tests.
- Holm correction for multiple comparisons.

Recordings are used as the statistical units rather than
individual channels or overlapping temporal windows.

### Parameter Sensitivity

```bash
python main.py --stage sensitivity
```

The sensitivity analysis investigates:

| Method | Parameters investigated |
|---|---|
| Spectrum interpolation | ±0.5, ±1.0 and ±1.5 Hz |
| ZapLine | One, two and three components |
| Blockwise ZapLine-plus | 30- and 60-second blocks |
| ZapLine + CleanLine | Two-, four- and eight-second windows |

Three selected recordings are used for most sensitivity experiments.
Due to its computational requirements, ZapLine-plus block duration
is investigated using one representative recording.

### Optimised Configuration Comparison

```bash
python main.py --stage optimized
```

The following configurations are additionally evaluated across
all 17 recordings:

- Spectrum interpolation with a ±0.5 Hz correction bandwidth.
- ZapLine with two components per target frequency.

The supplementary experiments do not overwrite the original
four-method comparison.

### Complete Pipeline

To reproduce all stages from the original dataset:

```bash
python main.py --stage all
```

This command requires an empty or nonexistent `results/` directory
to prevent mixing existing and newly generated results.

The complete pipeline is computationally demanding. Resource
restrictions are recommended on memory-limited systems.

## Main Results

### Noise Characterisation

Persistent narrowband interference was observed following HFC.

The most prominent recurring interference components included
50 Hz, 150 Hz, 227 Hz, 250 Hz, 277 Hz, 350 Hz and 450 Hz.

The 277 Hz component was particularly prominent across recordings.

The candidate interference frequencies near 27 and 73 Hz were not
consistently detected in the aggregated spectra, although localised
features were observed at the individual channel level.

### Comparative Evaluation

| Method | Median attenuation (dB) | Off-target change (dB) | Potential overcorrection (%) | Mean runtime (s) |
|---|---:|---:|---:|---:|
| Spectrum interpolation | 12.63 | 0.0044 | 9.92 | 2.22 |
| ZapLine | 4.31 | 0.1720 | 0.00 | 11.97 |
| Blockwise ZapLine-plus | 12.89 | 0.7266 | 0.00 | 355.42 |
| ZapLine + CleanLine | 17.88 | 0.1744 | 52.51 | 57.02 |

The spectral metrics represent medians of recording-level summaries.

Potential overcorrection is defined for this analysis as target-band
power falling more than 3 dB below its estimated local spectral
background.

Runtime measurements are descriptive because the methods were
executed under different computational restrictions.

### Supplementary Optimised Configurations

| Configuration | Attenuation (dB) | Off-target change (dB) | Potential overcorrection (%) |
|---|---:|---:|---:|
| Spectrum interpolation ±0.5 Hz | 12.08 | 0.0044 | 0.00 |
| ZapLine, two components | 11.70 | 0.3767 | 0.00 |

Reducing the spectrum interpolation bandwidth substantially
reduced potential overcorrection while retaining strong attenuation
and minimal off-target spectral changes.

Increasing the ZapLine component count improved targeted attenuation
but also increased unintended spectral changes.

A zero median overcorrection percentage does not imply that every
individual channel-frequency measurement was free of overcorrection.

## Recommended Preprocessing Workflow

Based on the investigated dataset and tested configurations, spectrum
interpolation with a ±0.5 Hz correction bandwidth provides the
preferred balance between noise attenuation, spectral selectivity
and computational efficiency.

```mermaid
flowchart TD
    A[Raw OPM-MEG recording] --> B[Quality control]
    B --> C[Homogeneous Field Correction]
    C --> D[Residual peak identification]
    D --> E[Targeted spectrum interpolation]
    E --> F[Final spectral and temporal quality control]
```

This recommendation is specific to the investigated empty-room
recordings and should not be considered universally optimal for
all OPM-MEG datasets.

## Generated Results

The pipeline generates CSV tables, PNG figures, processed FIF
recordings and JSON processing logs.

```text
results/
├── recording_inventory.csv
├── channels.csv
├── noise_peaks.csv
├── noise_measurements.csv
├── noise_summary.csv
├── channel_summary.csv
├── harmonics.csv
├── processing_log.json
├── denoising/
│   ├── interpolation/
│   ├── zapline/
│   ├── zapline_plus/
│   └── zapline_cleanline/
├── boundary_analysis/
├── evaluation/
├── sensitivity_analysis/
└── optimized_comparison/
```

Generated recordings and local results are excluded from Git
version control due to their size and dataset access considerations.

## Methodological Limitations

- Empty-room recordings do not contain neuronal activity, so
  neuronal signal preservation cannot be directly established.
- Automatic bad-channel identification requires visual validation.
- The blockwise ZapLine-plus implementation replaces the original
  adaptive segmentation with fixed-duration blocks.
- Boundary validation found no substantial evidence of systematic
  artefacts, but does not establish equivalence to full-recording
  ZapLine-plus.
- The CleanLine-style correction uses MNE multitaper spectrum fitting
  rather than the original MATLAB CleanLine implementation.
- Additional harmonic suppression may occur outside explicitly
  selected target frequency bands.
- The overcorrection threshold is an operational diagnostic criterion.
- Runtime comparisons are affected by different resource restrictions.
- Optimised parameters were selected and evaluated within the same
  dataset rather than validated using an independent dataset.

## References

### Technical Resources

- [MNE-Python: OPM-MEG preprocessing tutorial](https://mne.tools/stable/auto_tutorials/preprocessing/80_opm_processing.html)
- [MNE-Python documentation](https://mne.tools/)
- [MNE-denoise](https://pypi.org/project/mne-denoise/)
- [Meegkit](https://pypi.org/project/meegkit/)

### Scientific Literature

1. Seymour, R. A., et al. (2022). Interference suppression
   techniques for OPM-based MEG: Opportunities and challenges.
   NeuroImage, 247, 118834.
   https://doi.org/10.1016/j.neuroimage.2021.118834

2. Tierney, T. M., et al. (2021). Modelling optically pumped
   magnetometer interference in MEG as a spatially homogeneous
   magnetic field. NeuroImage, 244, 118484.
   https://doi.org/10.1016/j.neuroimage.2021.118484

3. Leske, S., & Dalal, S. S. (2019). Reducing power line noise
   in EEG and MEG data via spectrum interpolation.
   NeuroImage, 189, 763–776.
   https://doi.org/10.1016/j.neuroimage.2019.01.026

4. de Cheveigné, A. (2020). ZapLine: A simple and effective
   method to remove power line artifacts.
   NeuroImage, 207, 116356.
   https://doi.org/10.1016/j.neuroimage.2019.116356

5. Klug, M., & Kloosterman, N. A. (2022). Zapline-plus:
   A Zapline extension for automatic and adaptive removal of
   frequency-specific noise artifacts in M/EEG.
   Human Brain Mapping, 43, 2743–2758.
   https://doi.org/10.1002/hbm.25832

6. Miyakoshi, M., et al. (2021). Can We Push the
   "Quasi-Perfect Artifact Rejection" Even Closer to Perfection?
   Frontiers in Neuroinformatics, 14, 597079.
   https://doi.org/10.3389/fninf.2020.597079


Developed as part of the Medical Imaging Processing course (MEI005),
academic year 2026–2027.
