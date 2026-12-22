# Causal Modelling — Credit Risk (Lending Club)

A didactic **Causal Inference & Causal Machine Learning** project applied to credit risk using the **Lending Club** dataset (`accepted_2007_to_2018Q4`).

## Objective
Move beyond traditional predictive modeling (*Behaviour Score*, $P(Y \mid X)$) to answer interventional and counterfactual questions ($P(Y \mid do(T))$):
> *What is the causal effect of granting a longer loan term (`60 months` vs. `36 months`) on default probability, and how does this effect vary across borrower profiles (CATE)?*

## Project Roadmap
1. **Setup & Environment** (`step-01-setup`)
2. **Chunked Ingestion, Filtering & Causal EDA** (`step-02-eda-and-sample`)
3. **DAG Formulation & Overlap Diagnostics** (`step-03-dag-and-overlap`)
4. **Predictive Baseline (SHAP) vs. ATE via Double Machine Learning** (`step-04-dml-ate`)
5. **Heterogeneous Treatment Effects (CATE) with Causal Forest** (`step-05-causal-forest-cate`)
6. **Refutation Tests & Sensitivity Analysis** (`step-06-refutation`)
7. **Visual Guide & Full-Cohort Kaggle Execution** (`step-07-docs-and-kaggle`)
