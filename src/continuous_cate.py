"""Step 3 (Continuous): CausalForestDML CATE & response curves for int_rate and loan_amnt."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from econml.dml import CausalForestDML
from sklearn.ensemble import HistGradientBoostingRegressor

from src.continuous_dags import (
    BASE_NUM_CONFOUNDERS,
    CAT_CONFOUNDERS,
    INT_RATE_CONFOUNDERS,
    LOAN_AMNT_CONFOUNDERS,
)
from src.continuous_dml_ate import _encode_df


def _fit_and_plot_continuous_cate(
    df: pd.DataFrame,
    confounders: list[str],
    treat_col: str,
    unit_label: str,
    color: str,
    fig_dist_path: Path,
    fig_curves_path: Path,
) -> dict[str, object]:
    model_df, w_cols = _encode_df(df, confounders, treat_col)
    num_x_cols = [c for c in confounders if c not in CAT_CONFOUNDERS]
    cat_w_cols = [c for c in w_cols if c not in num_x_cols]

    x_df = model_df[num_x_cols]
    w_df = model_df[cat_w_cols]

    cf = CausalForestDML(
        model_y=HistGradientBoostingRegressor(
            max_depth=5, learning_rate=0.05, max_iter=200, random_state=42
        ),
        model_t=HistGradientBoostingRegressor(
            max_depth=5, learning_rate=0.05, max_iter=200, random_state=42
        ),
        discrete_treatment=False,
        n_estimators=200,
        min_samples_leaf=50,
        max_depth=8,
        cv=5,
        n_jobs=-1,
        random_state=42,
    )
    cf.fit(
        Y=model_df["default"].to_numpy(dtype=float),
        T=model_df[treat_col].to_numpy(dtype=float),
        X=x_df,
        W=w_df,
    )

    cate_pp = cf.effect(x_df).ravel() * 100
    eval_df = x_df.copy()
    eval_df["cate_pp"] = cate_pp
    eval_df["fico_band"] = pd.cut(
        eval_df["fico_range_low"],
        bins=[600, 670, 700, 740, 860],
        labels=["600-670", "671-700", "701-740", "741+"],
    )
    eval_df["dti_band"] = pd.qcut(
        eval_df["dti"], q=3, labels=["Low DTI", "Mid DTI", "High DTI"]
    )

    # Figure A: CATE distribution + FICO x DTI
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    sns.histplot(cate_pp, bins=40, kde=True, color=color, alpha=0.65, ax=axes[0])
    mean_cate = float(np.mean(cate_pp))
    axes[0].axvline(
        mean_cate,
        color="#1a202c",
        linestyle="--",
        linewidth=2,
        label=f"Mean CATE: {mean_cate:+.2f} p.p.",
    )
    axes[0].set_title(
        f"CATE Distribution: {treat_col} ({unit_label})",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[0].set_xlabel(f"Estimated CATE per {unit_label} (p.p.)")
    axes[0].set_ylabel("Number of Borrowers")
    axes[0].legend()

    grouped = (
        eval_df.groupby(["fico_band", "dti_band"], observed=True)["cate_pp"]
        .mean()
        .reset_index()
    )
    sns.barplot(
        data=grouped,
        x="fico_band",
        y="cate_pp",
        hue="dti_band",
        palette=["#38a169", "#3182ce", "#c53030"],
        ax=axes[1],
    )
    axes[1].set_title(
        f"CATE Heterogeneity by FICO & DTI: {treat_col}",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].set_xlabel("FICO Score Band")
    axes[1].set_ylabel(f"Mean CATE per {unit_label} (p.p.)")
    axes[1].legend(title="DTI Tercile")

    plt.tight_layout()
    fig.savefig(fig_dist_path, dpi=150)
    plt.close(fig)

    # Figure B: Smooth CATE curves across DTI and FICO
    medians = x_df.median()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    dti_grid = np.linspace(2, 38, 60)
    grid_dti = pd.DataFrame([medians] * len(dti_grid)).reset_index(drop=True)
    grid_dti["dti"] = dti_grid
    eff_dti = cf.effect(grid_dti).ravel() * 100
    lb_dti, ub_dti = cf.effect_interval(grid_dti, alpha=0.05)

    axes[0].plot(dti_grid, eff_dti, color=color, linewidth=2.5, label="Estimated CATE")
    axes[0].fill_between(
        dti_grid,
        lb_dti.ravel() * 100,
        ub_dti.ravel() * 100,
        color=color,
        alpha=0.2,
        label="95% Confidence Band",
    )
    axes[0].set_title(
        f"Causal Effect of {treat_col} by DTI", fontsize=11.5, fontweight="bold"
    )
    axes[0].set_xlabel("Debt-to-Income (DTI %)")
    axes[0].set_ylabel(f"CATE per {unit_label} (p.p.)")
    axes[0].legend()

    fico_grid = np.linspace(660, 810, 60)
    grid_fico = pd.DataFrame([medians] * len(fico_grid)).reset_index(drop=True)
    grid_fico["fico_range_low"] = fico_grid
    eff_fico = cf.effect(grid_fico).ravel() * 100
    lb_fico, ub_fico = cf.effect_interval(grid_fico, alpha=0.05)

    axes[1].plot(fico_grid, eff_fico, color=color, linewidth=2.5, label="Estimated CATE")
    axes[1].fill_between(
        fico_grid,
        lb_fico.ravel() * 100,
        ub_fico.ravel() * 100,
        color=color,
        alpha=0.2,
        label="95% Confidence Band",
    )
    axes[1].set_title(
        f"Causal Effect of {treat_col} by FICO Score", fontsize=11.5, fontweight="bold"
    )
    axes[1].set_xlabel("FICO Score (Lower Bound)")
    axes[1].set_ylabel(f"CATE per {unit_label} (p.p.)")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(fig_curves_path, dpi=150)
    plt.close(fig)

    feat_imp = (
        pd.Series(cf.feature_importances_, index=num_x_cols)
        .sort_values(ascending=False)
        .round(4)
        .to_dict()
    )

    return {
        "treatment": treat_col,
        "cate_mean_pp": round(mean_cate, 3),
        "cate_quantiles_pp": {
            str(q): round(float(v), 3)
            for q, v in zip([0.05, 0.5, 0.95], np.quantile(cate_pp, [0.05, 0.5, 0.95]))
        },
        "feature_importances": feat_imp,
        "figures": [str(fig_dist_path), str(fig_curves_path)],
    }


def run_continuous_cate(sample_parquet_path: Path, figures_dir: Path) -> dict[str, object]:
    """Run CausalForestDML for int_rate and loan_amnt_k with separate figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.read_parquet(sample_parquet_path)
    df["loan_amnt_k"] = df["loan_amnt"] / 1000.0

    res_rate = _fit_and_plot_continuous_cate(
        df,
        INT_RATE_CONFOUNDERS,
        "int_rate",
        "+1 p.p. interest rate",
        "#dd6b20",
        figures_dir / "fig14a_cate_int_rate.png",
        figures_dir / "fig15a_cate_curves_int_rate.png",
    )
    res_amt = _fit_and_plot_continuous_cate(
        df,
        LOAN_AMNT_CONFOUNDERS,
        "loan_amnt_k",
        "+$1,000 loan amount",
        "#2b6cb0",
        figures_dir / "fig14b_cate_loan_amnt.png",
        figures_dir / "fig15b_cate_curves_loan_amnt.png",
    )
    return {"int_rate": res_rate, "loan_amnt_k": res_amt}


if __name__ == "__main__":
    out = run_continuous_cate(
        Path("data/processed/lc_sample_50k.parquet"),
        Path("reports/figures"),
    )
    for k, v in out.items():
        print(f"=== {k} ===")
        print(v)
