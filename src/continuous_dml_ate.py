"""Step 2 (Continuous): LinearDML ATE estimation for int_rate and loan_amnt."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dowhy import CausalModel
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from src.continuous_dags import (
    CAT_CONFOUNDERS,
    INT_RATE_CONFOUNDERS,
    LOAN_AMNT_CONFOUNDERS,
)


def _encode_df(df: pd.DataFrame, confounders: list[str], treat_col: str) -> tuple[pd.DataFrame, list[str]]:
    num_cols = [c for c in confounders if c not in CAT_CONFOUNDERS]
    num_df = pd.DataFrame(
        SimpleImputer(strategy="median").fit_transform(df[num_cols]),
        columns=num_cols,
    )
    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    cat_arr = ohe.fit_transform(df[CAT_CONFOUNDERS].astype(str))
    cat_cols = [
        c.replace(" ", "_").replace("-", "_")
        for c in ohe.get_feature_names_out(CAT_CONFOUNDERS)
    ]
    cat_df = pd.DataFrame(cat_arr, columns=cat_cols)
    w_df = pd.concat([num_df, cat_df], axis=1)
    w_cols = list(w_df.columns)
    model_df = pd.concat(
        [w_df, df[[treat_col, "default"]].reset_index(drop=True)],
        axis=1,
    )
    return model_df, w_cols


def _estimate_continuous_ate(
    df: pd.DataFrame,
    confounders: list[str],
    treat_col: str,
    unit_label: str,
    color: str,
    output_path: Path,
) -> dict[str, object]:
    model_df, w_cols = _encode_df(df, confounders, treat_col)

    t = model_df[treat_col].to_numpy(dtype=float)
    y = model_df["default"].to_numpy(dtype=float)
    crude_slope = float(np.cov(t, y, ddof=1)[0, 1] / np.var(t, ddof=1))

    causal_model = CausalModel(
        data=model_df,
        treatment=treat_col,
        outcome="default",
        common_causes=w_cols,
    )
    estimand = causal_model.identify_effect(proceed_when_unidentifiable=True)
    est = causal_model.estimate_effect(
        estimand,
        method_name="backdoor.econml.dml.LinearDML",
        control_value=0,
        treatment_value=1,
        confidence_intervals=True,
        method_params={
            "init_params": {
                "model_y": HistGradientBoostingRegressor(
                    max_depth=5, learning_rate=0.05, max_iter=200, random_state=42
                ),
                "model_t": HistGradientBoostingRegressor(
                    max_depth=5, learning_rate=0.05, max_iter=200, random_state=42
                ),
                "discrete_treatment": False,
                "cv": 5,
                "random_state": 42,
            },
            "fit_params": {},
        },
    )

    ate = float(np.asarray(est.value, dtype=float).ravel()[0])
    ci_arr = np.asarray(est.get_confidence_intervals(), dtype=float).ravel()
    ci_low, ci_high = float(ci_arr[0]), float(ci_arr[1])

    # Plot separate bar comparison
    fig, ax = plt.subplots(figsize=(7.5, 5))
    labels = ["Unadjusted OLS Slope\n(With Confounding)", "Causal ATE\n(LinearDML + 95% CI)"]
    vals = [crude_slope * 100, ate * 100]
    ax.bar(labels, vals, color=["#718096", color], width=0.48, alpha=0.9)
    ax.errorbar(
        [1],
        [ate * 100],
        yerr=[[(ate - ci_low) * 100], [(ci_high - ate) * 100]],
        fmt="none",
        ecolor="#1a202c",
        elinewidth=2,
        capsize=6,
    )
    ax.axhline(0, color="#1a202c", linestyle="--", linewidth=1)
    ax.set_ylabel(f"Default Rate Change per {unit_label} (p.p.)")
    ax.set_title(
        f"Unadjusted Slope vs. Causal ATE: {treat_col} -> default",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylim(min(0, min(vals) - 0.5), max(vals) + 0.6)
    for i, v in enumerate(vals):
        offset = 0.08 if i == 0 else ((ci_high - ate) * 100) + 0.08
        ax.text(i, v + offset, f"{v:+.2f} p.p.", ha="center", fontweight="bold")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return {
        "treatment": treat_col,
        "unit": unit_label,
        "crude_slope_pp": round(crude_slope * 100, 3),
        "dml_ate_pp": round(ate * 100, 3),
        "ci_95_pp": [round(ci_low * 100, 3), round(ci_high * 100, 3)],
        "figure": str(output_path),
    }


def run_continuous_dml_ate(sample_parquet_path: Path, figures_dir: Path) -> dict[str, object]:
    """Run continuous LinearDML ATE for both int_rate and loan_amnt_k."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.read_parquet(sample_parquet_path)
    df["loan_amnt_k"] = df["loan_amnt"] / 1000.0

    res_rate = _estimate_continuous_ate(
        df,
        INT_RATE_CONFOUNDERS,
        "int_rate",
        "+1 p.p. interest rate",
        "#dd6b20",
        figures_dir / "fig13a_dml_ate_int_rate.png",
    )
    res_amt = _estimate_continuous_ate(
        df,
        LOAN_AMNT_CONFOUNDERS,
        "loan_amnt_k",
        "+$1,000 loan amount",
        "#2b6cb0",
        figures_dir / "fig13b_dml_ate_loan_amnt.png",
    )
    return {"int_rate": res_rate, "loan_amnt_k": res_amt}


if __name__ == "__main__":
    res = run_continuous_dml_ate(
        Path("data/processed/lc_sample_50k.parquet"),
        Path("reports/figures"),
    )
    for k, v in res.items():
        print(f"=== {k} ===")
        print(v)
