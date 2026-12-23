"""Step 4 (Continuous): Separate DoWhy refutation tests for int_rate and loan_amnt."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dowhy import CausalModel
from sklearn.ensemble import HistGradientBoostingRegressor

from src.continuous_dags import INT_RATE_CONFOUNDERS, LOAN_AMNT_CONFOUNDERS
from src.continuous_dml_ate import _encode_df


def _refute_single_continuous(
    df: pd.DataFrame,
    confounders: list[str],
    treat_col: str,
    unit_label: str,
    color: str,
    ref_output_path: Path,
    sens_output_path: Path,
) -> dict[str, object]:
    model_df, w_cols = _encode_df(df, confounders, treat_col)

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
        method_params={
            "init_params": {
                "model_y": HistGradientBoostingRegressor(
                    max_depth=5, learning_rate=0.07, max_iter=100, random_state=42
                ),
                "model_t": HistGradientBoostingRegressor(
                    max_depth=5, learning_rate=0.07, max_iter=100, random_state=42
                ),
                "discrete_treatment": False,
                "cv": 3,
                "random_state": 42,
            },
            "fit_params": {},
        },
    )
    orig_ate = float(np.asarray(est.value, dtype=float).ravel()[0])

    ref_placebo = causal_model.refute_estimate(
        estimand,
        est,
        method_name="placebo_treatment_refuter",
        placebo_type="permute",
        num_simulations=10,
        random_seed=42,
    )
    ref_random = causal_model.refute_estimate(
        estimand,
        est,
        method_name="random_common_cause",
        num_simulations=10,
        random_seed=42,
    )
    ref_subset = causal_model.refute_estimate(
        estimand,
        est,
        method_name="data_subset_refuter",
        subset_fraction=0.8,
        num_simulations=10,
        random_seed=42,
    )

    labels = [
        "Original ATE\n(LinearDML)",
        "Random Common\nCause",
        "Data Subset\n(80% sample)",
        "Placebo Treatment\n(Permuted T)",
    ]
    vals = [
        orig_ate * 100,
        float(ref_random.new_effect) * 100,
        float(ref_subset.new_effect) * 100,
        float(ref_placebo.new_effect) * 100,
    ]
    colors = [color, "#2b6cb0", "#3182ce", "#38a169"]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(labels, vals, color=colors, width=0.52, alpha=0.9)
    ax.axhline(0, color="#1a202c", linestyle="--", linewidth=1)
    ax.set_ylabel(f"Estimated ATE per {unit_label} (p.p.)")
    ax.set_title(
        f"DoWhy Refutation Tests: {treat_col} -> default",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylim(min(-0.2, min(vals) - 0.2), max(vals) + 0.35)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.05, f"{v:+.2f} p.p.", ha="center", fontweight="bold")

    plt.tight_layout()
    fig.savefig(ref_output_path, dpi=150)
    plt.close(fig)

    # Sensitivity curve to unobserved confounding (U)
    strengths = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    sens_effects = []
    for s in strengths:
        ref_u = causal_model.refute_estimate(
            estimand,
            est,
            method_name="add_unobserved_common_cause",
            confounders_effect_on_treatment="linear",
            confounders_effect_on_outcome="linear",
            effect_strength_on_treatment=s,
            effect_strength_on_outcome=s,
        )
        sens_effects.append(float(ref_u.new_effect) * 100)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(
        strengths,
        sens_effects,
        marker="o",
        linewidth=2.2,
        color="#c53030",
        label="Adjusted ATE under Unobserved U",
    )
    ax.axhline(
        orig_ate * 100,
        color=color,
        linestyle="--",
        linewidth=1.5,
        label=f"Original ATE ({orig_ate * 100:+.2f} p.p.)",
    )
    ax.axhline(0, color="#1a202c", linestyle=":", linewidth=1.2, label="Zero Effect")
    ax.set_xlabel("Unobserved Confounder Strength (on T & Y)")
    ax.set_ylabel(f"Adjusted ATE per {unit_label} (p.p.)")
    ax.set_title(
        f"Sensitivity to Unobserved Confounding: {treat_col} -> default",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend()
    plt.tight_layout()
    fig.savefig(sens_output_path, dpi=150)
    plt.close(fig)

    return {
        "treatment": treat_col,
        "orig_ate_pp": round(orig_ate * 100, 3),
        "random_common_cause_pp": round(float(ref_random.new_effect) * 100, 3),
        "data_subset_pp": round(float(ref_subset.new_effect) * 100, 3),
        "placebo_pp": round(float(ref_placebo.new_effect) * 100, 3),
        "sensitivity_curve_pp": {
            str(s): round(val, 3) for s, val in zip(strengths, sens_effects)
        },
        "figures": [str(ref_output_path), str(sens_output_path)],
    }


def run_continuous_refutations(sample_parquet_path: Path, figures_dir: Path) -> dict[str, object]:
    """Run DoWhy refutations separately for int_rate and loan_amnt_k."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.read_parquet(sample_parquet_path)
    df["loan_amnt_k"] = df["loan_amnt"] / 1000.0

    res_rate = _refute_single_continuous(
        df,
        INT_RATE_CONFOUNDERS,
        "int_rate",
        "+1 p.p. interest rate",
        "#dd6b20",
        figures_dir / "fig16a_refutation_int_rate.png",
        figures_dir / "fig17a_sensitivity_int_rate.png",
    )
    res_amt = _refute_single_continuous(
        df,
        LOAN_AMNT_CONFOUNDERS,
        "loan_amnt_k",
        "+$1,000 loan amount",
        "#2b6cb0",
        figures_dir / "fig16b_refutation_loan_amnt.png",
        figures_dir / "fig17b_sensitivity_loan_amnt.png",
    )
    return {"int_rate": res_rate, "loan_amnt_k": res_amt}


if __name__ == "__main__":
    res = run_continuous_refutations(
        Path("data/processed/lc_sample_50k.parquet"),
        Path("reports/figures"),
    )
    for k, v in res.items():
        print(f"=== {k} ===")
        print(v)
