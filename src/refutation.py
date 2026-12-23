"""Step 6: DoWhy Refutation Tests and Unobserved Confounding Sensitivity Analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dowhy import CausalModel
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from src.dml_ate import prepare_encoded_common_support


def compute_e_value(risk_treated: float, risk_control: float) -> float:
    """Compute the VanderWeele & Ding E-value on the Risk Ratio scale."""
    rr = risk_treated / max(risk_control, 1e-6)
    if rr < 1.0:
        rr = 1.0 / rr
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def run_refutations(
    sample_parquet_path: Path, figures_dir: Path
) -> dict[str, object]:
    """Run Placebo, Random Common Cause, Data Subset, and Sensitivity checks."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    _, model_df, w_cols = prepare_encoded_common_support(sample_parquet_path)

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
        method_params={
            "init_params": {
                "model_y": HistGradientBoostingRegressor(
                    max_depth=5, learning_rate=0.07, max_iter=100, random_state=42
                ),
                "model_t": HistGradientBoostingClassifier(
                    max_depth=5, learning_rate=0.07, max_iter=100, random_state=42
                ),
                "discrete_treatment": True,
                "cv": 3,
                "random_state": 42,
            },
            "fit_params": {},
        },
    )
    orig_ate = float(np.asarray(dml_estimate.value, dtype=float).ravel()[0])

    # 1. Placebo Treatment Refuter
    ref_placebo = causal_model.refute_estimate(
        identified_estimand,
        dml_estimate,
        method_name="placebo_treatment_refuter",
        placebo_type="permute",
        num_simulations=10,
        random_seed=42,
    )

    # 2. Random Common Cause Refuter
    ref_random = causal_model.refute_estimate(
        identified_estimand,
        dml_estimate,
        method_name="random_common_cause",
        num_simulations=10,
        random_seed=42,
    )

    # 3. Data Subset Refuter (80% subsamples)
    ref_subset = causal_model.refute_estimate(
        identified_estimand,
        dml_estimate,
        method_name="data_subset_refuter",
        subset_fraction=0.8,
        num_simulations=10,
        random_seed=42,
    )

    # 4. Unobserved Confounding Sensitivity (add_unobserved_common_cause)
    strengths = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    sens_effects = []
    for s in strengths:
        ref_u = causal_model.refute_estimate(
            identified_estimand,
            dml_estimate,
            method_name="add_unobserved_common_cause",
            confounders_effect_on_treatment="binary_flip",
            confounders_effect_on_outcome="linear",
            effect_strength_on_treatment=s,
            effect_strength_on_outcome=s,
        )
        sens_effects.append(float(ref_u.new_effect))

    # E-value calculation
    p0 = float(model_df.loc[model_df["term_60m"] == 0, "default"].mean())
    e_val = compute_e_value(p0 + orig_ate, p0)

    # Figure 9: Refutation Bar Summary & Sensitivity Curve
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ref_labels = [
        "Original ATE\n(LinearDML)",
        "Random Common\nCause",
        "Data Subset\n(80% sample)",
        "Placebo Treatment\n(Permuted T)",
    ]
    ref_vals = [
        orig_ate * 100,
        float(ref_random.new_effect) * 100,
        float(ref_subset.new_effect) * 100,
        float(ref_placebo.new_effect) * 100,
    ]
    ref_colors = ["#dd6b20", "#2b6cb0", "#3182ce", "#38a169"]

    axes[0].bar(ref_labels, ref_vals, color=ref_colors, width=0.55, alpha=0.9)
    axes[0].axhline(0, color="#1a202c", linewidth=1, linestyle="--")
    axes[0].set_ylabel("Estimated ATE (p.p.)")
    axes[0].set_ylim(-2.5, max(ref_vals) + 4)
    axes[0].set_title("DoWhy Refutation Tests (10 Simulations Each)", fontsize=11.5, fontweight="bold")
    for i, v in enumerate(ref_vals):
        axes[0].text(i, v + 0.5, f"{v:+.2f} p.p.", ha="center", fontweight="bold")

    axes[1].plot(
        strengths,
        [e * 100 for e in sens_effects],
        marker="o",
        linewidth=2.2,
        color="#c53030",
        label="Adjusted ATE under Unobserved U",
    )
    axes[1].axhline(
        orig_ate * 100,
        color="#dd6b20",
        linestyle="--",
        linewidth=1.5,
        label=f"Original ATE (+{orig_ate*100:.2f} p.p.)",
    )
    axes[1].axhline(0, color="#1a202c", linestyle=":", linewidth=1.2, label="Zero Effect")
    axes[1].set_xlabel("Unobserved Confounder Strength (on T & Y)")
    axes[1].set_ylabel("Adjusted ATE (p.p.)")
    axes[1].set_title(
        f"Sensitivity to Unobserved Confounding (E-value = {e_val:.2f})",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].legend()

    plt.tight_layout()
    fig9_path = figures_dir / "fig09_refutation_and_sensitivity.png"
    fig.savefig(fig9_path, dpi=150)
    plt.close(fig)

    return {
        "orig_ate_pp": round(orig_ate * 100, 2),
        "random_common_cause_pp": round(float(ref_random.new_effect) * 100, 2),
        "data_subset_pp": round(float(ref_subset.new_effect) * 100, 2),
        "placebo_pp": round(float(ref_placebo.new_effect) * 100, 2),
        "sensitivity_curve_pp": {
            str(s): round(e * 100, 2) for s, e in zip(strengths, sens_effects)
        },
        "e_value": round(e_val, 2),
        "figure": str(fig9_path),
    }


if __name__ == "__main__":
    res = run_refutations(
        Path("data/processed/lc_sample_50k.parquet"),
        Path("reports/figures"),
    )
    for k, v in res.items():
        print(f"=== {k} ===")
        print(v)
