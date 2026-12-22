# Code for: predicting glaucoma progression from RNFL thickness descriptors versus clinical variables

Analysis code for the article "Two Clinical Variables Match Regional Retinal Nerve Fibre Layer
Descriptors for Predicting Glaucoma Progression: Implications for Baseline Reporting and Subgroup
Evaluation", *Journal of Imaging Informatics in Medicine* (2026),
https://doi.org/10.1007/s10278-026-02685-6 (Harvard-GDP dataset, target `prog5`).

Authors: Basma Esserkassi, Souad Eddarouich, Abdennaser Bourouhou.

**No patient data are included.** The Harvard-GDP dataset must be downloaded from its original
source and used under its own licence. This repository contains code only.

## Requirements
Python 3.10+ and the packages in `requirements.txt` (`pip install -r requirements.txt`).
The analyses in the paper used Python 3.14.6, scikit-learn 1.9.0, NumPy 2.5.1, pandas 3.0.5, SciPy 1.18.0.
`torch`, `torchvision` and `timm` are needed only for the frozen-encoder analyses (scripts 11 and 12).
All analyses run on a CPU; no GPU is needed.

## How to reproduce
Run the scripts in this order, from one working folder. `path/to/RNFLT` is the folder with the
`data_XXXX.npz` files of Harvard-GDP.

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 0 | `audit_harvard_gdp.py path/to/RNFLT` | Data audit (optional) | `audit_gdp_*` |
| 1 | `01_extract_features.py path/to/RNFLT` | 27 regional descriptors + metadata | `features_regional.csv`, `metadata.csv`, and (if `torch`/`timm` are installed) `features_deep_<encoder>_global.npy` and `_percarte.npy` |
| 2 | `02_benchmark.py` | First benchmark and subgroup analysis | `results_overall.csv`, `results_by_subgroup.csv` |
| 3 | `03_revision.py` | **Main analysis**: CIs, paired differences, Holm, non-linear models, six definitions, odds ratios, ablations, complexity | `results_revision.csv`, `results_paired_diff.csv`, `run_info.txt` |
| 4 | `04_time_extraction.py path/to/RNFLT` | Per-patient timing of the full pipeline | `results_timing_pipeline.csv` |
| 5-6 | `05_lrcv_diagnostic.py`, `06_tuned_probe.py` | Regularisation checks, tuned linear probes | `results_lrcv_*.csv`, `results_tuned_probe_*.csv` |
| 7 | `11_extract_deep_trainonly.py path/to/RNFLT`, then `12_deep_trainonly_eval.py` | Frozen ResNet-50 and DINOv2 features with train-only normalisation (needs the `features_deep_*_global.npy` files of step 1 for its integrity check and for the comparison) | `deep_trainonly/`, `results_deep_*.csv` |
| 8 | `09_robustness.py`, `10_aggregation_check.py` | 20 repeated cross-validations; pooled vs per-fold AUC | `results_repeated_cv*.csv`, `results_aggregation*.csv` |
| 9 | `13_threshold_metrics.py`, `14_precision_at_k.py` | Secondary metrics (MCC, balanced accuracy, precision@k) | `results_*.csv` |
| 10 | `08_make_tables.py` | Builds all manuscript tables from the CSV files | `Tables_revision.docx`, `tables/*.csv` |

Fixed settings: stratified 5-fold cross-validation (seed 42), official train/test partition
(file number <= 300 = train), bootstrap resampling at patient level (seed 42).

## Notes
- Comments and console messages are in English. A few column names and keys written to the result files keep their original French form (for example `positifs`, `strate`, `groupe`, `largeur_IC`, `ecart`; see the header of `02_benchmark.py`).
- `01_extract_features.py` still writes the original 'global' normalisation (constants computed on all maps); the main encoder analysis uses the train-only constants of script 11, as reported in the paper.
- Patient-level files (`metadata.csv`, features) are excluded by `.gitignore` on purpose.
- Licence: MIT (code only).

## How to cite
Please cite the article above. A machine-readable citation is in `CITATION.cff`.
The archived release of this code is on Zenodo (DOI given in the article's Code Availability section).
