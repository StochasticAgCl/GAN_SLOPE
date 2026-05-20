# Residual-GAN Augmentation on PET-Amyloid Data for AD Continuous Staging

This directory contains the analysis code for the MICCAI 2026 paper:

**Self-supervised Longitudinal Neuroimaging Augmentation for Continuous Staging of Alzheimer's Disease**

The project implements a self-supervised longitudinal data augmentation workflow for amyloid PET imaging. A residual GAN generates biologically plausible pseudo-follow-up visits for single-visit subjects under a monotonic amyloid-change constraint. The augmented data are then used with SLOPE continuous staging to evaluate whether generated follow-ups improve temporal preservation of Alzheimer's disease progression.

## Environment

This release is intended for a Windows CUDA environment matching:

```text
Python 3.13.9
PyTorch 2.9.0+cu128
CUDA 12.8
```

Install dependencies from this directory:

```bash
pip install -r requirements.txt
```

## Project Layout

- `data/`: input amyloid PET CSV files used by the analysis.
- `configs/`: selected GAN hyperparameters for each seed.
- `run_pipeline.py`: main single-seed analysis pipeline.
- `run_tuning.py`: Optuna tuning pipeline.
- `run_seed_experiments.py`: repeated analysis across seeds 42, 43, and 44.
- `tuning_results/`: created when tuning is run; stores Pareto-front tuning results.
- `img/`: figure output directory for the main analysis pipeline and the final multi-seed summary figure.
- `pseudotime_files/`: output directory created by the analysis pipeline for pseudotime-related files.

Run all commands from this directory as the project root.

## Data Description

The pipeline uses two CSV files:

- Detailed data: the full amyloid PET table passed with `--detailed-data`.
- Simple data: the Centiloid summary table passed with `--simple-data`.

The data are protected and are not included in this repository. Users must obtain the required ADNI amyloid PET data through ADNI data access, then place the CSV files under `data/` or pass their paths with `--detailed-data` and `--simple-data`.

The detailed data must contain these columns:

- `RID`: subject identifier.
- `PHC_Age_PET`: PET visit age/time variable used to order longitudinal visits.
- `PHC_Race`, `PHC_Ethnicity`, `PHC_TRACER`: cohort and tracer filtering variables. The workflow keeps rows with `PHC_Race == 5`, `PHC_Ethnicity == 2`, and `PHC_TRACER == "FBP"`.
- `PHC_Diagnosis`: diagnostic label used for downstream plotting and summaries.
- `CTX_LH_*` and `CTX_RH_*`: 68 regional amyloid PET SUVR feature columns. These are the model input features.

The simple data must contain these columns:

- `RID`: subject identifier.
- `PHC_Age_PET`: PET visit age/time variable, used with `RID` to align rows to the detailed data.
- `PHC_CENTILOIDS`: Centiloid value used as an approximate measure of amyloid progression. It is used to select patients with clear progression for generation-quality evaluation.

Additional columns may be present in either CSV. They are ignored unless explicitly referenced above.

## Main Analysis Pipeline

Run the default analysis pipeline:

```bash
python run_pipeline.py --seed 42 --detailed-data data/ADSP_PHC_PET_Amyloid_Detailed_22Aug2025.csv --simple-data data/ADSP_PHC_PET_Amyloid_Simple_22Aug2025.csv
```

This uses the selected hyperparameters in `configs/seed_42.json`, trains the GAN and SLOPE workflow, generates figures, and evaluates temporal preservation on the held-out test split.

Use `--seed` to run with another available seed config.

## Tuning

Optuna tuning is run on the training split for the specified seed. The held-out testing split is not used during hyperparameter selection.

Run tuning for seed 42:

```bash
python run_tuning.py --seed 42 --n-trials 600 --detailed-data data/ADSP_PHC_PET_Amyloid_Detailed_22Aug2025.csv --simple-data data/ADSP_PHC_PET_Amyloid_Simple_22Aug2025.csv
```

Tuning saves Pareto-front best trials to `tuning_results/seed_<seed>_best_trials.json`. The Pareto-front trial with the lowest training-set violation-ratio objective is also written to `configs/seed_<seed>.json`.

## Multi-Seed Analysis

After configs are available for seeds 42, 43, and 44, run the repeated analysis:

```bash
python run_seed_experiments.py --seeds 42 43 44 --detailed-data data/ADSP_PHC_PET_Amyloid_Detailed_22Aug2025.csv --simple-data data/ADSP_PHC_PET_Amyloid_Simple_22Aug2025.csv
```

This reruns the GAN augmentation and downstream staging workflow for each seed and summarizes violation-ratio behavior across seeds.

## Notes

- Run commands from this directory as the project root.
- The testing split is reserved for final evaluation and is not used during tuning.
