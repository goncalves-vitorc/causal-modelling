"""Step 4: Predictive Baseline (SHAP) vs. Double Machine Learning (LinearDML) ATE."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from dowhy import CausalModel
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from src.dag_and_overlap import (
    ALL_CONFOUNDERS,
    CATEGORICAL_CONFOUNDERS,
    NUMERIC_CONFOUNDERS,
)


def prepare_encoded_common_support(
    sample_parquet_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load 50k sample, filter to common support, and return clean encoded W."""
    df = pd.read_parquet(sample_parquet_path)

    # Recompute out-of-fold Propensity Score for common-support trimming
    pre_ps = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_CONFOUNDERS),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "enc",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_CONFOUNDERS,
            ),
        ]
    )
    ps_clf = Pipeline(
        [
            ("pre", pre_ps),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_depth=5,
                    learning_rate=0.05,
                    max_iter=200,
                    categorical_features=[
                        len(NUMERIC_CONFOUNDERS) + i
                        for i in range(len(CATEGORICAL_CONFOUNDERS))
                    ],
                    random_state=42,
                ),
            ),
        ]
    )
    ps = cross_val_predict(
        ps_clf, df[ALL_CONFOUNDERS], df["term_60m"], cv=5, method="predict_proba"
    )[:, 1]
    df["propensity_score"] = np.clip(ps, 1e-4, 1 - 1e-4)

    common_mask = (df["loan_amnt"] >= 10_000) & (
        df["propensity_score"].between(0.05, 0.95)
    )
    df_cs = df.loc[common_mask].reset_index(drop=True)

    # Impute numerics & one-hot encode categoricals for uniform DoWhy / EconML / SHAP matrix
    num_df = pd.DataFrame(
        SimpleImputer(strategy="median").fit_transform(df_cs[NUMERIC_CONFOUNDERS]),
        columns=NUMERIC_CONFOUNDERS,
    )
    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    cat_arr = ohe.fit_transform(df_cs[CATEGORICAL_CONFOUNDERS].astype(str))
    cat_cols = [
        c.replace(" ", "_").replace("-", "_")
        for c in ohe.get_feature_names_out(CATEGORICAL_CONFOUNDERS)
    ]
    cat_df = pd.DataFrame(cat_arr, columns=cat_cols)

    w_encoded = pd.concat([num_df, cat_df], axis=1)
    w_cols = list(w_encoded.columns)
    model_df = pd.concat(
        [
            w_encoded,
            df_cs[["term_60m", "default", "propensity_score"]].reset_index(drop=True),
        ],
        axis=1,
    )
    return df, model_df, w_cols


def run_dml_ate(sample_parquet_path: Path, figures_dir: Path) -> dict[str, object]:
    """Compare predictive baseline + SHAP against DoWhy/EconML LinearDML ATE."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df_full, model_df, w_cols = prepare_encoded_common_support(sample_parquet_path)

    # 1. Crude differences
    crude_full = float(
        df_full.loc[df_full["term_60m"] == 1, "default"].mean()
        - df_full.loc[df_full["term_60m"] == 0, "default"].mean()
    )
    crude_cs = float(
        model_df.loc[model_df["term_60m"] == 1, "default"].mean()
        - model_df.loc[model_df["term_60m"] == 0, "default"].mean()
    )

    # 2. Predictive Baseline (HistGradientBoostingClassifier on W + term_60m)
    x_pred = model_df[w_cols + ["term_60m"]]
    y_pred_target = model_df["default"]

    pred_clf = HistGradientBoostingClassifier(
        max_depth=5, learning_rate=0.05, max_iter=200, random_state=42
    )
    oof_probs = cross_val_predict(
        pred_clf,
        x_pred,
        y_pred_target,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        method="predict_proba",
    )[:, 1]
    pred_auc = float(roc_auc_score(y_pred_target, oof_probs))

    # Fit on full common-support for SHAP & marginal S-learner-style comparison
    pred_clf.fit(x_pred, y_pred_target)
    x_t1 = x_pred.copy()
    x_t1["term_60m"] = 1
    x_t0 = x_pred.copy()
    x_t0["term_60m"] = 0
    pred_marginal_diff = float(
        np.mean(pred_clf.predict_proba(x_t1)[:, 1] - pred_clf.predict_proba(x_t0)[:, 1])
    )

    # SHAP on a 2,000-row subsample for fast, crisp plotting
    shap_sample = x_pred.sample(n=2000, random_state=42)
    explainer = shap.TreeExplainer(pred_clf)
    shap_values = explainer.shap_values(shap_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    mean_abs_shap = (
        pd.Series(np.abs(shap_values).mean(axis=0), index=shap_sample.columns)
        .sort_values(ascending=True)
        .tail(10)
    )

    # 3. Causal Inference: DoWhy + EconML LinearDML
    causal_model = CausalModel(
        data=model_df,
        treatment="term_60m",
        outcome="default",
        common_causes=w_cols,
    )
    identified_estimand = causal_model.identify_effect(proceed_when_unidentifiable=True)
    dml_estimate = causal_model.estimate_effect(
        identified_estimand,
        method_name="backdoor.econml.dml.LinearDML",
        control_value=0,
        treatment_value=1,
        confidence_intervals=True,
        method_params={
            "init_params": {
                "model_y": HistGradientBoostingRegressor(
                    max_depth=5, learning_rate=0.05, max_iter=200, random_state=42
                ),
                "model_t": HistGradientBoostingClassifier(
                    max_depth=5, learning_rate=0.05, max_iter=200, random_state=42
                ),
                "discrete_treatment": True,
                "cv": 5,
                "random_state": 42,
            },
            "fit_params": {},
        },
    )

    ate = float(np.asarray(dml_estimate.value, dtype=float).ravel()[0])
    ci_arr = np.asarray(dml_estimate.get_confidence_intervals(), dtype=float).ravel()
    ci_low, ci_high = float(ci_arr[0]), float(ci_arr[1])

    # 4. Figure 6: Predictive SHAP vs. Causal ATE Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    colors_shap = [
        "#dd6b20" if feat == "term_60m" else "#2b6cb0"
        for feat in mean_abs_shap.index
    ]
    axes[0].barh(mean_abs_shap.index, mean_abs_shap.values, color=colors_shap)
    axes[0].set_title(
        f"Predictive Model Top 10 Features (Mean |SHAP|, AUC={pred_auc:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_xlabel("Mean |SHAP value| (log-odds impact)")

    labels = [
        "Crude Diff.\n(Full 50k)",
        "Crude Diff.\n(Common Support)",
        "Predictive ML\n(S-Learner Diff.)",
        "Causal ATE\n(LinearDML + 95% CI)",
    ]
    vals = [crude_full, crude_cs, pred_marginal_diff, ate]
    bar_colors = ["#a0aec0", "#718096", "#3182ce", "#dd6b20"]
    x_pos = np.arange(len(labels))

    axes[1].bar(x_pos, vals, color=bar_colors, width=0.55, alpha=0.9)
    axes[1].errorbar(
        [3],
        [ate],
        yerr=[[ate - ci_low], [ci_high - ate]],
        fmt="none",
        ecolor="#1a202c",
        elinewidth=2,
        capsize=6,
    )
    axes[1].axhline(0, color="#1a202c", linewidth=1, linestyle="--")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels, fontsize=9.5)
    axes[1].set_ylabel("Estimated Effect on Default Probability")
    axes[1].set_ylim(0, max(vals) + 0.05)
    axes[1].set_title(
        "Selection Bias vs. Causal Effect (60m vs 36m Term)",
        fontsize=11,
        fontweight="bold",
    )
    for i, v in enumerate(vals):
        offset = 0.012 if i != 3 else (ci_high - ate) + 0.012
        axes[1].text(i, v + offset, f"+{v*100:.2f} p.p.", ha="center", fontweight="bold")

    plt.tight_layout()
    fig6_path = figures_dir / "fig06_predictive_shap_vs_dml.png"
    fig.savefig(fig6_path, dpi=150)
    plt.close(fig)

    return {
        "n_common_support": int(len(model_df)),
        "pred_auc": round(pred_auc, 4),
        "crude_full": round(crude_full, 4),
        "crude_common_support": round(crude_cs, 4),
        "pred_marginal_diff": round(pred_marginal_diff, 4),
        "dml_ate": round(ate, 4),
        "dml_ci_95": [round(ci_low, 4), round(ci_high, 4)],
        "figure": str(fig6_path),
    }


if __name__ == "__main__":
    out = run_dml_ate(
        Path("data/processed/lc_sample_50k.parquet"),
        Path("reports/figures"),
    )
    for k, v in out.items():
        print(f"=== {k} ===")
        print(v)
