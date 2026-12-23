"""End-to-end runner for local sample or full-cohort Kaggle execution."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.causal_forest_cate import run_causal_forest_cate
from src.cate_curves import plot_cate_curves
from src.dag_and_overlap import run_overlap_diagnostics
from src.dml_ate import run_dml_ate
from src.eda_plots import run_eda
from src.refutation import run_refutations


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full causal modelling pipeline.")
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path("data/processed/lc_sample_50k.parquet"),
        help="Path to input Parquet file (50k sample locally or full 2015-2017 cohort on Kaggle).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("reports/figures"),
        help="Directory to save generated figures.",
    )
    args = parser.parse_args()

    print("1/5 Running Causal EDA...")
    print(run_eda(args.parquet, args.figures_dir))

    print("2/5 Running DAG & Propensity Overlap Diagnostics...")
    print(run_overlap_diagnostics(args.parquet, args.figures_dir))

    print("3/5 Running Predictive Baseline vs LinearDML ATE...")
    print(run_dml_ate(args.parquet, args.figures_dir))

    print("4/5 Running CausalForestDML CATE & Curves...")
    print(run_causal_forest_cate(args.parquet, args.figures_dir))
    print(plot_cate_curves(args.parquet, args.figures_dir))

    print("5/5 Running DoWhy Refutation & Sensitivity...")
    print(run_refutations(args.parquet, args.figures_dir))


if __name__ == "__main__":
    main()
