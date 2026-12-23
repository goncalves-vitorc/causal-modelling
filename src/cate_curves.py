"""Step 7: Smooth CATE response curves by DTI and FICO Score with 95% CI."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from econml.dml import CausalForestDML
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from src.dag_and_overlap import NUMERIC_CONFOUNDERS
from src.dml_ate import prepare_encoded_common_support


def plot_cate_curves(sample_parquet_path: Path, figures_dir: Path) -> Path:
    """Plot smooth CATE curves across DTI and FICO Score with 95% confidence bands."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    _, model_df, w_cols = prepare_encoded_common_support(sample_parquet_path)
    cat_cols = [c for c in w_cols if c not in NUMERIC_CONFOUNDERS]

    x_df = model_df[NUMERIC_CONFOUNDERS]
    w_df = model_df[cat_cols]

    cf = CausalForestDML(
        model_y=HistGradientBoostingRegressor(
            max_depth=5, learning_rate=0.05, max_iter=200, random_state=42
        ),
        model_t=HistGradientBoostingClassifier(
            max_depth=5, learning_rate=0.05, max_iter=200, random_state=42
        ),
        discrete_treatment=True,
        n_estimators=200,
        min_samples_leaf=50,
        max_depth=8,
        cv=5,
        n_jobs=-1,
        random_state=42,
    )
    cf.fit(
        Y=model_df["default"].to_numpy(),
        T=model_df["term_60m"].to_numpy(),
        X=x_df,
        W=w_df,
    )

    medians = x_df.median()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left: CATE across DTI (holding other features at median)
    dti_grid = np.linspace(2, 38, 60)
    grid_dti = pd.DataFrame([medians] * len(dti_grid)).reset_index(drop=True)
    grid_dti["dti"] = dti_grid
    eff_dti = cf.effect(grid_dti).ravel() * 100
    lb_dti, ub_dti = cf.effect_interval(grid_dti, alpha=0.05)

    axes[0].plot(dti_grid, eff_dti, color="#dd6b20", linewidth=2.5, label="Estimated CATE")
    axes[0].fill_between(
        dti_grid,
        lb_dti.ravel() * 100,
        ub_dti.ravel() * 100,
        color="#dd6b20",
        alpha=0.2,
        label="95% Confidence Band",
    )
    axes[0].set_title("Causal Effect of 60m vs 36m Term by DTI", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Debt-to-Income (DTI %)")
    axes[0].set_ylabel("CATE on Default Probability (p.p.)")
    axes[0].legend()

    # Right: CATE across FICO Score (holding other features at median)
    fico_grid = np.linspace(660, 810, 60)
    grid_fico = pd.DataFrame([medians] * len(fico_grid)).reset_index(drop=True)
    grid_fico["fico_range_low"] = fico_grid
    eff_fico = cf.effect(grid_fico).ravel() * 100
    lb_fico, ub_fico = cf.effect_interval(grid_fico, alpha=0.05)

    axes[1].plot(fico_grid, eff_fico, color="#2b6cb0", linewidth=2.5, label="Estimated CATE")
    axes[1].fill_between(
        fico_grid,
        lb_fico.ravel() * 100,
        ub_fico.ravel() * 100,
        color="#2b6cb0",
        alpha=0.2,
        label="95% Confidence Band",
    )
    axes[1].set_title("Causal Effect of 60m vs 36m Term by FICO Score", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("FICO Score (Lower Bound)")
    axes[1].set_ylabel("CATE on Default Probability (p.p.)")
    axes[1].legend()

    plt.tight_layout()
    out_path = figures_dir / "fig10_cate_curves_dti_fico.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = plot_cate_curves(
        Path("data/processed/lc_sample_50k.parquet"),
        Path("reports/figures"),
    )
    print(f"Saved: {p}")
