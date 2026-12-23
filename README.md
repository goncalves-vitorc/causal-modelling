# Causal Modelling — Credit Risk (Lending Club)

A didactic, end-to-end **Causal Inference & Causal Machine Learning** project applied to credit risk using the **Lending Club** dataset (`accepted_2007_to_2018Q4`).

---

## Business Question
Traditional credit risk models (*Behaviour / Application Scores*) estimate **association** ($P(Y \mid X)$). Here we answer an **interventional** question ($P(Y \mid do(T))$):

> **What is the causal effect of granting a `60-month` loan term vs. a `36-month` loan term on default probability, and how does that effect vary across borrower profiles (CATE)?**

---

## Key Results Summary

| Metric / Method | Scope | Estimated Effect (60m vs 36m) | Takeaway |
|---|---|---|---|
| Crude Difference | Full 50k sample | **+17.98 p.p.** | Includes selection bias & `< $10k` positivity violation |
| Crude Difference | Common Support ($n=32,853$) | **+17.91 p.p.** | Confounding from `loan_amnt`, `dti`, `revol_util` still present |
| Predictive ML (S-Learner) | Common Support | **+14.85 p.p.** | Regularization shrinkage, no causal CI |
| **Causal ATE (`LinearDML`)** | Common Support | **+15.85 p.p.** *(95% CI: [14.83, 16.86])* | Unbiased average causal effect under observed $W$ |
| **CATE (`CausalForestDML`)** | Common Support | **+9.64 to +21.04 p.p.** *(P5–P95)* | Ranges from **+10.2 p.p.** (FICO 741+, Low DTI) to **+19.5 p.p.** (FICO 600–670, High DTI) |
| **Refutations (`DoWhy`)** | Placebo / Random / Subset | **+0.01 / +15.89 / +15.92 p.p.** | Passes all falsification checks; **E-value = 3.20** |

---

## Step-by-Step Visual Guide

### 1. Cohort & Causal EDA (`src/data_prep.py`, `src/eda_plots.py`)
- Filtered **2,260,701** raw loans to closed **2015–2017** originations (`Fully Paid` / `Charged Off`, $N = 837,940$) to avoid right-censoring bias (`Current` loans).
- Built a stratified **50,000-loan** local sample (`21.86%` default, `23.16%` 60-month term).

![Crude vs FICO-stratified Default Rate](reports/figures/fig01_eda_treatment_outcome.png)
![Covariate Distributions by Term](reports/figures/fig02_eda_confounders_by_term.png)

### 2. Causal DAG, Overlap & Covariate Balance (`src/dag_and_overlap.py`)
- Separated pre-treatment confounders $W$ (`fico_range_low`, `annual_inc`, `dti`, `loan_amnt`, `revol_util`, `emp_length_num`, `delinq_2yrs`, `inq_last_6mths`, `home_ownership`, `purpose`) from the mediator `int_rate` (excluded from $W$ to prevent overcontrol bias).
- Trimmed to **Common Support** (`loan_amnt >= $10,000` and Propensity Score $\in [0.05, 0.95]$, retaining $n = 32,853$ loans).
- IPW + trimming reduced every covariate's `|SMD|` from up to `0.968` (`loan_amnt`) down to `<= 0.021`.

![Causal DAG](reports/figures/fig03_causal_dag.png)
![Propensity Score Overlap](reports/figures/fig04_propensity_overlap.png)
![Love Plot](reports/figures/fig05_love_plot_smd.png)

### 3. Predictive Baseline (SHAP) vs. Double Machine Learning (`src/dml_ate.py`)
- `LinearDML` (`DoWhy` + `EconML`, 5-fold cross-fitting) isolates **+15.85 p.p.** ATE after orthogonalizing both $Y$ and $T$ against $W$.

![Predictive SHAP vs DML ATE](reports/figures/fig06_predictive_shap_vs_dml.png)

### 4. Heterogeneous Effects (CATE) with `CausalForestDML` (`src/causal_forest_cate.py`, `src/cate_curves.py`)
- `dti` (`38.4%`) and `annual_inc` (`21.3%`) drive the largest heterogeneity in term-extension risk.

![CATE Heterogeneity](reports/figures/fig07_cate_heterogeneity.png)
![CATE Policy Tree](reports/figures/fig08_cate_policy_tree.png)
![CATE Curves by DTI and FICO](reports/figures/fig10_cate_curves_dti_fico.png)

### 5. Refutation Tests & Sensitivity Analysis (`src/refutation.py`)
- Placebo permutation drops the effect to **+0.01 p.p.**; Random Common Cause (**+15.89 p.p.**) and 80% Data Subset (**+15.92 p.p.**) remain stable.
- An unobserved confounder $U$ would need an **E-value = 3.20** (strong simultaneous effect on both $T$ and $Y$) to nullify the estimated ATE.

![Refutation and Sensitivity](reports/figures/fig09_refutation_and_sensitivity.png)

---

## Running Locally or on Kaggle Cloud

```bash
# 1. Install environment with uv
uv sync --python 3.11

# 2. Run full pipeline on the 50k local sample
.venv/bin/python -m scripts.run_full_pipeline --parquet data/processed/lc_sample_50k.parquet

# 3. (Optional) Scale to the full 2015-2017 closed cohort (837,940 rows) on Kaggle Cloud
.venv/bin/python -m scripts.run_full_pipeline --parquet data/processed/lc_2015_2017_closed.parquet
```

---

## Part 2 — Continuous Treatments: `int_rate` and `loan_amnt` (`project/lending-club-continuous`)

### Continuous Summary

| Treatment | Unit | Unadjusted OLS | Causal ATE (`LinearDML`) | CATE Range (`P5–P95`) | Placebo Refuter |
|---|---|---|---|---|---|
| `int_rate` | `+1 p.p.` interest rate | **+2.44 p.p.** | **+1.61 p.p.** *(95% CI: [1.50, 1.71])* | `+1.27` to `+2.00 p.p.` | **-0.006 p.p.** |
| `loan_amnt_k` | `+$1,000` loan amount | **+0.33 p.p.** | **+0.72 p.p.** *(95% CI: [0.67, 0.77])* | `+0.44` to `+1.44 p.p.` | **0.000 p.p.** |

### 6. Separate Causal DAGs & Residual Positivity (`src/continuous_dags.py`)
- For `int_rate -> default`, `grade`/`sub_grade` are excluded (deterministic proxy of `int_rate`). Residual `SD = 3.62 p.p.` (`R² = 0.454`).
- For `loan_amnt -> default`, `term_60m` and `int_rate` are excluded as mediators. Residual `SD = $7.18k` (`R² = 0.347`).

![DAG int_rate](reports/figures/fig11a_dag_int_rate.png)
![DAG loan_amnt](reports/figures/fig11b_dag_loan_amnt.png)
![Residual Overlap int_rate](reports/figures/fig12a_overlap_int_rate.png)
![Residual Overlap loan_amnt](reports/figures/fig12b_overlap_loan_amnt.png)

### 7. Continuous `LinearDML` ATE (`src/continuous_dml_ate.py`)
- **Negative confounding (suppression bias) on `loan_amnt`:** higher-income borrowers receive larger loans, masking risk in the unadjusted slope (`+0.33 p.p.`); once `W` is controlled, the causal effect more than doubles to **`+0.72 p.p.` per `+$1k`**.

![ATE int_rate](reports/figures/fig13a_dml_ate_int_rate.png)
![ATE loan_amnt](reports/figures/fig13b_dml_ate_loan_amnt.png)

### 8. Continuous `CausalForestDML` CATE & Curves (`src/continuous_cate.py`)
- `annual_inc` accounts for **85.2%** of CATE heterogeneity for `loan_amnt_k`.

![CATE int_rate](reports/figures/fig14a_cate_int_rate.png)
![CATE loan_amnt](reports/figures/fig14b_cate_loan_amnt.png)
![CATE Curves int_rate](reports/figures/fig15a_cate_curves_int_rate.png)
![CATE Curves loan_amnt](reports/figures/fig15b_cate_curves_loan_amnt.png)

### 9. Continuous Refutation Tests (`src/continuous_refutation.py`)

![Refutation int_rate](reports/figures/fig16a_refutation_int_rate.png)
![Refutation loan_amnt](reports/figures/fig16b_refutation_loan_amnt.png)

### 10. Continuous Sensitivity to Unobserved Confounding (`src/continuous_refutation.py`)
- Both continuous estimates remain strictly positive even under strong simulated unobserved confounding (`s = 0.30`: `+0.97 p.p.` for `int_rate` and `+0.54 p.p.` for `loan_amnt_k`).

![Sensitivity int_rate](reports/figures/fig17a_sensitivity_int_rate.png)
![Sensitivity loan_amnt](reports/figures/fig17b_sensitivity_loan_amnt.png)
