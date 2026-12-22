"""Didactic EDA plots and summary statistics for the 50k Lending Club sample."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def run_eda(sample_parquet_path: Path, figures_dir: Path) -> dict[str, object]:
    """Compute EDA summaries and save didactic figures for Step 2."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.read_parquet(sample_parquet_path)

    # Basic missingness & group summary
    missing_pct = (df.isna().mean() * 100).round(2).to_dict()
    group_summary = (
        df.groupby("term_60m")[
            ["default", "loan_amnt", "annual_inc", "dti", "fico_range_low", "int_rate"]
        ]
        .agg(["count", "mean", "median"])
        .round(3)
    )

    # Figure 1: Crude default rate vs FICO-stratified default rate (Selection Bias demo)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    crude = df.groupby("term_clean")["default"].agg(["mean", "count"]).reset_index()
    sns.barplot(
        data=crude,
        x="term_clean",
        y="mean",
        hue="term_clean",
        palette=["#2b6cb0", "#dd6b20"],
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Taxa de Default Bruta por Prazo (Sem Controle)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Prazo do Empréstimo")
    axes[0].set_ylabel("Taxa de Default")
    axes[0].set_ylim(0, 0.42)
    for idx, row in crude.iterrows():
        axes[0].text(
            idx,
            row["mean"] + 0.01,
            f"{row['mean']*100:.1f}%\n(n={int(row['count']):,})",
            ha="center",
            fontsize=10,
        )

    df["fico_band"] = pd.cut(
        df["fico_range_low"],
        bins=[600, 670, 700, 740, 860],
        labels=["600-670", "671-700", "701-740", "741+"],
    )
    fico_rates = (
        df.groupby(["fico_band", "term_clean"], observed=True)["default"]
        .mean()
        .reset_index()
    )
    sns.barplot(
        data=fico_rates,
        x="fico_band",
        y="default",
        hue="term_clean",
        palette=["#2b6cb0", "#dd6b20"],
        ax=axes[1],
    )
    axes[1].set_title("Taxa de Default por Faixa de FICO e Prazo", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Faixa de FICO Score")
    axes[1].set_ylabel("Taxa de Default")
    axes[1].set_ylim(0, 0.42)
    axes[1].legend(title="Prazo")

    plt.tight_layout()
    fig1_path = figures_dir / "fig01_eda_treatment_outcome.png"
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)

    # Figure 2: Confounder & covariate distributions by treatment (36m vs 60m)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    plot_specs = [
        ("loan_amnt", "Valor do Empréstimo (USD)", False, axes[0, 0]),
        ("fico_range_low", "FICO Score (Limite Inferior)", False, axes[0, 1]),
        ("dti", "Debt-to-Income (DTI %)", True, axes[1, 0]),
        ("int_rate", "Taxa de Juros (%)", False, axes[1, 1]),
    ]

    for col, title, clip_99, ax in plot_specs:
        sub = df[[col, "term_clean"]].dropna()
        if clip_99:
            upper = sub[col].quantile(0.99)
            sub = sub[sub[col] <= upper]
        sns.kdeplot(
            data=sub,
            x=col,
            hue="term_clean",
            common_norm=False,
            fill=True,
            alpha=0.35,
            palette=["#2b6cb0", "#dd6b20"],
            ax=ax,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Densidade")

    fig.suptitle(
        "Distribuição das Covariáveis por Prazo (36 vs 60 meses) — Sinal de Viés de Seleção",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig2_path = figures_dir / "fig02_eda_confounders_by_term.png"
    fig.savefig(fig2_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "shape": df.shape,
        "missing_pct": missing_pct,
        "crude_rates": crude.to_dict(orient="records"),
        "fico_rates": fico_rates.to_dict(orient="records"),
        "means_by_term": group_summary.xs("mean", level=1, axis=1).to_dict(),
        "medians_by_term": group_summary.xs("median", level=1, axis=1).to_dict(),
        "figures": [str(fig1_path), str(fig2_path)],
    }


if __name__ == "__main__":
    result = run_eda(
        Path("data/processed/lc_sample_50k.parquet"),
        Path("reports/figures"),
    )
    for key, val in result.items():
        print(f"=== {key} ===")
        print(val)
