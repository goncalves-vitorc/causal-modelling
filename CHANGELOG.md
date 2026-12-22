# Changelog

All notable changes to this project are documented in this file by step.

## [step-02-eda-and-sample] - 2026-12-22
### Added
- `src/data_prep.py`: chunked CSV reader filtering 2015-2017 closed loans (`Fully Paid`, `Charged Off`, $N = 837,940$) and generating a stratified 50,000-row local sample (`lc_sample_50k.parquet`).
- `src/eda_plots.py`: causal EDA script generating `fig01_eda_treatment_outcome.png` and `fig02_eda_confounders_by_term.png`.
- `CHANGELOG.md` and English documentation/plot standardization.

## [step-01-setup] - 2026-12-22
### Added
- Initial repository structure (`data/`, `notebooks/`, `src/`, `reports/figures/`), `.gitignore`, and `README.md`.
- Git workflow (`main` -> `project/lending-club-causal` -> per-step sub-branches).
- Isolated Python 3.11 environment managed by `uv` (`dowhy==0.13`, `econml==0.16.0`, `scikit-learn==1.6.1`, `shap==0.46.0`, `pyarrow==18.1.0`, `networkx`).
