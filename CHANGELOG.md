# Changelog

All notable changes to this project are documented in this file by step.

## [step-04-continuous-refutation] - 2026-12-22
### Added
- `src/continuous_refutation.py`: separate DoWhy refutation tests (`fig16a`, `fig16b`) and unobserved confounding sensitivity curves (`fig17a`, `fig17b`) for `int_rate` and `loan_amnt_k`.
- Updated `README.md` with Part 2 (Continuous Treatments) visual guide and summary table.

## [step-03-continuous-cate] - 2026-12-22
### Added
- `src/continuous_cate.py`: `CausalForestDML` CATE distributions and response curves for `int_rate` and `loan_amnt_k`.
- Figures: `fig14a_cate_int_rate.png`, `fig14b_cate_loan_amnt.png`, `fig15a_cate_curves_int_rate.png`, `fig15b_cate_curves_loan_amnt.png`.

## [step-02-dml-continuous-ate] - 2026-12-22
### Added
- `src/continuous_dml_ate.py`: continuous `LinearDML` ATE estimation (`discrete_treatment=False`) for `int_rate` (+1 p.p.) and `loan_amnt_k` (+$1k).
- Figures: `fig13a_dml_ate_int_rate.png`, `fig13b_dml_ate_loan_amnt.png`.

## [step-01-continuous-dags] - 2026-12-22
### Added
- `src/continuous_dags.py`: Causal DAGs and continuous residual variation (positivity) diagnostics for `int_rate` and `loan_amnt`.
- Figures: `fig11_continuous_dags.png`, `fig12_continuous_overlap.png`.

## [step-07-docs-and-kaggle] - 2026-12-22
### Added
- `src/cate_curves.py`: smooth CATE response curves across `dti` and `fico_range_low` (`fig10_cate_curves_dti_fico.png`).
- `scripts/run_full_pipeline.py`: CLI entrypoint for local 50k sample or full 2015-2017 cohort execution on Kaggle.
- Complete English visual guide in `README.md` embedding all 10 figures and summary tables.

## [step-06-refutation] - 2026-12-22
### Added
- `src/refutation.py`: DoWhy refutation suite (`placebo_treatment_refuter`, `random_common_cause`, `data_subset_refuter`) and unobserved confounding sensitivity analysis (`add_unobserved_common_cause` + E-value).
- Figure: `fig09_refutation_and_sensitivity.png`.

## [step-05-causal-forest-cate] - 2026-12-22
### Added
- `src/causal_forest_cate.py`: `CausalForestDML` estimation of individual CATE ($\tau(X)$) and `SingleTreeCateInterpreter` segment rules on the common-support cohort ($n = 32,853$).
- Figures: `fig07_cate_heterogeneity.png`, `fig08_cate_policy_tree.png`.

## [step-04-dml-ate] - 2026-12-22
### Added
- `src/dml_ate.py`: predictive baseline (`HistGradientBoostingClassifier` + SHAP) vs. `DoWhy` + `EconML` `LinearDML` ATE estimation on the common-support cohort ($n = 32,853$).
- Figure: `fig06_predictive_shap_vs_dml.png`.

## [step-03-dag-and-overlap] - 2026-12-22
### Added
- `src/dag_and_overlap.py`: formal DoWhy GML DAG, out-of-fold Propensity Score estimation, common-support trimming (`loan_amnt >= $10k`, `PS in [0.05, 0.95]`), and IPW covariate balance diagnostics.
- Figures: `fig03_causal_dag.png`, `fig04_propensity_overlap.png`, `fig05_love_plot_smd.png`.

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
