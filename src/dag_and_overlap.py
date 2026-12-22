"""Causal DAG definition, Propensity Score overlap, and Love Plot (SMD) diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

NUMERIC_CONFOUNDERS: list[str] = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "fico_range_low",
    "emp_length_num",
    "delinq_2yrs",
    "revol_util",
    "inq_last_6mths",
]

CATEGORICAL_CONFOUNDERS: list[str] = [
    "home_ownership",
    "purpose",
]

ALL_CONFOUNDERS: list[str] = NUMERIC_CONFOUNDERS + CATEGORICAL_CONFOUNDERS


def build_dowhy_gml() -> str:
    """Return the formal Causal DAG in GML format for DoWhy."""
    edges = []
    for w in ALL_CONFOUNDERS:
        edges.append(f'  edge [ source "{w}" target "term_60m" ]')
        edges.append(f'  edge [ source "{w}" target "default" ]')
        edges.append(f'  edge [ source "{w}" target "int_rate" ]')
    # Treatment -> Outcome (direct) and Treatment -> Mediator -> Outcome
    edges.append('  edge [ source "term_60m" target "default" ]')
    edges.append('  edge [ source "term_60m" target "int_rate" ]')
    edges.append('  edge [ source "int_rate" target "default" ]')

    nodes = [
        f'  node [ id "{col}" label "{col}" ]'
        for col in [*ALL_CONFOUNDERS, "term_60m", "int_rate", "default"]
    ]
    return "graph [\n  directed 1\n" + "\n".join(nodes) + "\n" + "\n".join(edges) + "\n]"


def plot_causal_dag(output_path: Path) -> None:
    """Render a didactic, color-coded Causal DAG diagram in English."""
    g = nx.DiGraph()
    g.add_edges_from(
        [
            ("Credit History\n(FICO, delinq, inq, revol)", "term_60m"),
            ("Credit History\n(FICO, delinq, inq, revol)", "default"),
            ("Credit History\n(FICO, delinq, inq, revol)", "int_rate"),
            ("Capacity & Loan Size\n(annual_inc, dti, loan_amnt)", "term_60m"),
            ("Capacity & Loan Size\n(annual_inc, dti, loan_amnt)", "default"),
            ("Capacity & Loan Size\n(annual_inc, dti, loan_amnt)", "int_rate"),
            ("Borrower Profile\n(emp_length, home, purpose)", "term_60m"),
            ("Borrower Profile\n(emp_length, home, purpose)", "default"),
            ("term_60m", "default"),
            ("term_60m", "int_rate"),
            ("int_rate", "default"),
            ("Unobserved (U)\n(Cash-flow / Liquidity pref.)", "term_60m"),
            ("Unobserved (U)\n(Cash-flow / Liquidity pref.)", "default"),
        ]
    )

    pos = {
        "Credit History\n(FICO, delinq, inq, revol)": (-1.2, 1.0),
        "Capacity & Loan Size\n(annual_inc, dti, loan_amnt)": (0.0, 1.15),
        "Borrower Profile\n(emp_length, home, purpose)": (1.2, 1.0),
        "term_60m": (-0.85, 0.0),
        "int_rate": (0.0, -0.45),
        "default": (0.85, 0.0),
        "Unobserved (U)\n(Cash-flow / Liquidity pref.)": (0.0, -1.15),
    }

    node_colors = {
        "Credit History\n(FICO, delinq, inq, revol)": "#2b6cb0",
        "Capacity & Loan Size\n(annual_inc, dti, loan_amnt)": "#2b6cb0",
        "Borrower Profile\n(emp_length, home, purpose)": "#2b6cb0",
        "term_60m": "#dd6b20",
        "int_rate": "#805ad5",
        "default": "#c53030",
        "Unobserved (U)\n(Cash-flow / Liquidity pref.)": "#718096",
    }

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.55, 1.65)

    obs_edges = [e for e in g.edges() if "Unobserved" not in e[0] and "int_rate" not in e]
    med_edges = [e for e in g.edges() if "int_rate" in e]
    unobs_edges = [e for e in g.edges() if "Unobserved" in e[0]]

    for edgelist, color, style, rad in [
        (obs_edges, "#2d3748", "solid", 0.04),
        (med_edges, "#805ad5", "dashed", 0.07),
        (unobs_edges, "#718096", "dotted", 0.04),
    ]:
        nx.draw_networkx_edges(
            g,
            pos,
            edgelist=edgelist,
            arrows=True,
            arrowsize=18,
            edge_color=color,
            style=style,
            width=1.8,
            connectionstyle=f"arc3,rad={rad}",
            node_size=4500,
            ax=ax,
        )

    for node, (x, y) in pos.items():
        ax.text(
            x,
            y,
            node,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="white",
            bbox=dict(
                boxstyle="round,pad=0.55,rounding_size=0.18",
                facecolor=node_colors[node],
                edgecolor="white",
                linewidth=1.5,
            ),
            zorder=5,
        )

    legend_handles = [
        mpatches.Patch(color="#2b6cb0", label="Pre-treatment Confounders (W)"),
        mpatches.Patch(color="#dd6b20", label="Treatment (T): term_60m"),
        mpatches.Patch(color="#805ad5", label="Mediator (M): int_rate (Excluded from W)"),
        mpatches.Patch(color="#c53030", label="Outcome (Y): default"),
        mpatches.Patch(color="#718096", label="Unobserved Confounders (U)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=True,
        fontsize=9.5,
    )
    ax.set_title(
        "Causal DAG: Effect of Loan Term (60m vs 36m) on Default",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def compute_smd(df: pd.DataFrame, cols: list[str], treat_col: str, weights: np.ndarray | None = None) -> pd.Series:
    """Compute Standardized Mean Difference (treated - control) for numeric features."""
    t = df[treat_col].to_numpy() == 1
    c = ~t
    smds = {}
    for col in cols:
        x = df[col].astype(float).to_numpy()
        valid = ~np.isnan(x)
        if weights is None:
            wt = np.ones(np.sum(t & valid))
            wc = np.ones(np.sum(c & valid))
        else:
            wt = weights[t & valid]
            wc = weights[c & valid]
        xt = x[t & valid]
        xc = x[c & valid]
        mt = np.average(xt, weights=wt)
        mc = np.average(xc, weights=wc)
        vt = np.average((xt - mt) ** 2, weights=wt)
        vc = np.average((xc - mc) ** 2, weights=wc)
        pooled_sd = np.sqrt((vt + vc) / 2.0)
        smds[col] = abs(mt - mc) / pooled_sd if pooled_sd > 0 else 0.0
    return pd.Series(smds)


def run_overlap_diagnostics(sample_parquet_path: Path, figures_dir: Path) -> dict[str, object]:
    """Fit out-of-fold Propensity Score and generate Overlap + Love Plot figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.read_parquet(sample_parquet_path)

    dag_path = figures_dir / "fig03_causal_dag.png"
    plot_causal_dag(dag_path)

    pre = ColumnTransformer(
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

    ps_model = Pipeline(
        [
            ("pre", pre),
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
        ps_model,
        df[ALL_CONFOUNDERS],
        df["term_60m"],
        cv=5,
        method="predict_proba",
    )[:, 1]
    df["propensity_score"] = np.clip(ps, 1e-4, 1 - 1e-4)

    # Common support subset: loan_amnt >= 10000 and 0.05 <= ps <= 0.95
    trim_mask = (df["loan_amnt"] >= 10_000) & (df["propensity_score"].between(0.05, 0.95))
    df_trim = df.loc[trim_mask].copy()

    # Overlap figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, sub, title in [
        (axes[0], df, f"Full Sample (n={len(df):,}) — Positivity Violation < $10k"),
        (
            axes[1],
            df_trim,
            f"Common Support (loan_amnt >= $10k, PS in [0.05, 0.95], n={len(df_trim):,})",
        ),
    ]:
        sns.kdeplot(
            data=sub,
            x="propensity_score",
            hue="term_clean",
            common_norm=False,
            fill=True,
            alpha=0.35,
            palette=["#2b6cb0", "#dd6b20"],
            ax=ax,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Propensity Score P(term_60m = 1 | W)")
        ax.set_ylabel("Density")
        ax.set_xlim(0, 1)

    plt.tight_layout()
    overlap_path = figures_dir / "fig04_propensity_overlap.png"
    fig.savefig(overlap_path, dpi=150)
    plt.close(fig)

    # IPW weights on trimmed sample (stabilized ATE weights)
    p_treat = df_trim["term_60m"].mean()
    ipw = np.where(
        df_trim["term_60m"] == 1,
        p_treat / df_trim["propensity_score"],
        (1 - p_treat) / (1 - df_trim["propensity_score"]),
    )

    smd_before = compute_smd(df, NUMERIC_CONFOUNDERS, "term_60m")
    smd_after = compute_smd(df_trim, NUMERIC_CONFOUNDERS, "term_60m", weights=ipw)

    love_df = (
        pd.DataFrame({"Unadjusted (Full)": smd_before, "IPW + Common Support": smd_after})
        .sort_values("Unadjusted (Full)", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    y_pos = np.arange(len(love_df))
    ax.scatter(love_df["Unadjusted (Full)"], y_pos, color="#c53030", s=70, label="Unadjusted (Full)")
    ax.scatter(love_df["IPW + Common Support"], y_pos, color="#2b6cb0", s=70, label="IPW + Common Support")
    ax.axvline(0.10, color="#718096", linestyle="--", linewidth=1.2, label="Balance Threshold (|SMD| = 0.10)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(love_df.index)
    ax.set_xlabel("Absolute Standardized Mean Difference (|SMD|)")
    ax.set_title("Love Plot: Covariate Balance Before vs. After IPW & Trimming", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    love_path = figures_dir / "fig05_love_plot_smd.png"
    fig.savefig(love_path, dpi=150)
    plt.close(fig)

    return {
        "n_full": int(len(df)),
        "n_common_support": int(len(df_trim)),
        "retained_pct": round(100 * len(df_trim) / len(df), 2),
        "treated_pct_full": round(100 * df["term_60m"].mean(), 2),
        "treated_pct_trim": round(100 * df_trim["term_60m"].mean(), 2),
        "ps_quantiles_36m": df.loc[df["term_60m"] == 0, "propensity_score"].quantile([0.05, 0.5, 0.95]).round(3).to_dict(),
        "ps_quantiles_60m": df.loc[df["term_60m"] == 1, "propensity_score"].quantile([0.05, 0.5, 0.95]).round(3).to_dict(),
        "smd_before": smd_before.round(3).to_dict(),
        "smd_after": smd_after.round(3).to_dict(),
        "figures": [str(dag_path), str(overlap_path), str(love_path)],
    }


if __name__ == "__main__":
    res = run_overlap_diagnostics(
        Path("data/processed/lc_sample_50k.parquet"),
        Path("reports/figures"),
    )
    for k, v in res.items():
        print(f"=== {k} ===")
        print(v)
