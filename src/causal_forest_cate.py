"""Step 5: Heterogeneous Treatment Effects (CATE) using CausalForestDML."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from econml.cate_interpreter import SingleTreeCateInterpreter
from econml.dml import CausalForestDML
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from src.dag_and_overlap import NUMERIC_CONFOUNDERS
from src.dml_ate import prepare_encoded_common_support


def run_causal_forest_cate(
    sample_parquet_path: Path, figures_dir: Path
) -> dict[str, object]:
    """Fit CausalForestDML on common support and visualize CATE heterogeneity."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    _, model_df, w_cols = prepare_encoded_common_support(sample_parquet_path)
    cat_cols = [c for c in w_cols if c not in NUMERIC_CONFOUNDERS]

    x_df = model_df[NUMERIC_CONFOUNDERS]
    w_df = model_df[cat_cols]
    t_arr = model_df["term_60m"].to_numpy()
    y_arr = model_df["default"].to_numpy()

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
    cf.fit(Y=y_arr, T=t_arr, X=x_df, W=w_df)

    cate = cf.effect(x_df).ravel()
    lb, ub = cf.effect_interval(x_df, alpha=0.05)
    lb = lb.ravel()
    ub = ub.ravel()

    eval_df = x_df.copy()
    eval_df["cate"] = cate
    eval_df["cate_lb"] = lb
    eval_df["cate_ub"] = ub
    eval_df["fico_band"] = pd.cut(
        eval_df["fico_range_low"],
        bins=[600, 670, 700, 740, 860],
        labels=["600-670", "671-700", "701-740", "741+"],
    )
    eval_df["dti_band"] = pd.qcut(
        eval_df["dti"], q=3, labels=["Low DTI", "Mid DTI", "High DTI"]
    )

    # Feature importances in Causal Forest
    feat_imp = (
        pd.Series(cf.feature_importances_, index=NUMERIC_CONFOUNDERS)
        .sort_values(ascending=False)
        .round(4)
        .to_dict()
    )

    # Figure 7: CATE distribution + Heterogeneity by FICO & DTI
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.histplot(
        eval_df["cate"] * 100,
        bins=40,
        kde=True,
        color="#2b6cb0",
        alpha=0.65,
        ax=axes[0],
    )
    mean_cate = float(np.mean(cate) * 100)
    axes[0].axvline(
        mean_cate,
        color="#dd6b20",
        linestyle="--",
        linewidth=2,
        label=f"Mean CATE (ATE): +{mean_cate:.2f} p.p.",
    )
    axes[0].axvline(0, color="#1a202c", linestyle=":", linewidth=1.2, label="Zero Effect")
    axes[0].set_title(
        "Distribution of Individual CATE Estimates (CausalForestDML)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Estimated Effect of 60m vs 36m on Default (p.p.)")
    axes[0].set_ylabel("Number of Borrowers")
    axes[0].legend()

    grouped = (
        eval_df.groupby(["fico_band", "dti_band"], observed=True)["cate"]
        .mean()
        .reset_index()
    )
    grouped["cate_pp"] = grouped["cate"] * 100
    sns.barplot(
        data=grouped,
        x="fico_band",
        y="cate_pp",
        hue="dti_band",
        palette=["#38a169", "#3182ce", "#c53030"],
        ax=axes[1],
    )
    axes[1].set_title(
        "CATE Heterogeneity by FICO Score and DTI Tercile",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].set_xlabel("FICO Score Band")
    axes[1].set_ylabel("Mean Estimated CATE (p.p.)")
    axes[1].legend(title="DTI Tercile")

    plt.tight_layout()
    fig7_path = figures_dir / "fig07_cate_heterogeneity.png"
    fig.savefig(fig7_path, dpi=150)
    plt.close(fig)

    # Figure 8: SingleTreeCateInterpreter for segment rules
    intrp = SingleTreeCateInterpreter(
        include_model_uncertainty=True, max_depth=3, min_samples_leaf=500
    )
    intrp.interpret(cf, x_df)
    fig, ax = plt.subplots(figsize=(16, 8))
    intrp.plot(feature_names=NUMERIC_CONFOUNDERS, fontsize=9, ax=ax)
    ax.set_title(
        "Causal Forest CATE Interpreter Tree (Max Depth = 3)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig8_path = figures_dir / "fig08_cate_policy_tree.png"
    fig.savefig(fig8_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_common_support": int(len(model_df)),
        "cate_mean_pp": round(float(np.mean(cate) * 100), 2),
        "cate_std_pp": round(float(np.std(cate) * 100), 2),
        "cate_quantiles_pp": {
            str(q): round(float(v * 100), 2)
            for q, v in zip([0.05, 0.25, 0.5, 0.75, 0.95], np.quantile(cate, [0.05, 0.25, 0.5, 0.75, 0.95]))
        },
        "feature_importances": feat_imp,
        "fico_dti_summary_pp": grouped.assign(cate_pp=grouped["cate_pp"].round(2)).to_dict(orient="records"),
        "figures": [str(fig7_path), str(fig8_path)],
    }


if __name__ == "__main__":
    res = run_causal_forest_cate(
        Path("data/processed/lc_sample_50k.parquet"),
        Path("reports/figures"),
    )
    for k, v in res.items():
        print(f"=== {k} ===")
        print(v)
