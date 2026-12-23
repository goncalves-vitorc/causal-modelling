"""Step 1 (Continuous): Causal DAGs and Residual Variation (Positivity) for int_rate & loan_amnt."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

BASE_NUM_CONFOUNDERS: list[str] = [
    "annual_inc",
    "dti",
    "fico_range_low",
    "emp_length_num",
    "delinq_2yrs",
    "revol_util",
    "inq_last_6mths",
]
CAT_CONFOUNDERS: list[str] = ["home_ownership", "purpose"]

INT_RATE_CONFOUNDERS: list[str] = BASE_NUM_CONFOUNDERS + [
    "loan_amnt",
    "term_60m",
] + CAT_CONFOUNDERS

LOAN_AMNT_CONFOUNDERS: list[str] = BASE_NUM_CONFOUNDERS + CAT_CONFOUNDERS


def _draw_dag_panel(
    ax: plt.Axes,
    edges: list[tuple[str, str]],
    pos: dict[str, tuple[float, float]],
    node_colors: dict[str, str],
    title: str,
) -> None:
    g = nx.DiGraph()
    g.add_edges_from(edges)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.45, 1.55)

    obs_edges = [e for e in g.edges() if "Unobserved" not in e[0] and "Mediator" not in e[0] and "Mediator" not in e[1]]
    med_edges = [e for e in g.edges() if "Mediator" in e[0] or "Mediator" in e[1]]
    unobs_edges = [e for e in g.edges() if "Unobserved" in e[0]]

    for edgelist, color, style, rad in [
        (obs_edges, "#2d3748", "solid", 0.04),
        (med_edges, "#805ad5", "dashed", 0.06),
        (unobs_edges, "#718096", "dotted", 0.04),
    ]:
        if edgelist:
            nx.draw_networkx_edges(
                g,
                pos,
                edgelist=edgelist,
                arrows=True,
                arrowsize=16,
                edge_color=color,
                style=style,
                width=1.7,
                connectionstyle=f"arc3,rad={rad}",
                node_size=3800,
                ax=ax,
            )

    for node, (x, y) in pos.items():
        ax.text(
            x,
            y,
            node,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="white",
            bbox=dict(
                boxstyle="round,pad=0.45,rounding_size=0.16",
                facecolor=node_colors[node],
                edgecolor="white",
                linewidth=1.3,
            ),
            zorder=5,
        )

    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax.axis("off")


def plot_continuous_dags(output_path: Path) -> None:
    """Plot side-by-side Causal DAGs for int_rate and loan_amnt."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7))

    # Panel 1: int_rate -> default
    edges_rate = [
        ("Credit History\n(FICO, delinq, inq, revol)", "int_rate"),
        ("Credit History\n(FICO, delinq, inq, revol)", "default"),
        ("Capacity & Loan\n(inc, dti, loan_amnt, term_60m)", "int_rate"),
        ("Capacity & Loan\n(inc, dti, loan_amnt, term_60m)", "default"),
        ("Profile\n(emp, home, purpose)", "int_rate"),
        ("Profile\n(emp, home, purpose)", "default"),
        ("int_rate", "default"),
        ("Unobserved (U)\n(Risk pricing / Channel)", "int_rate"),
        ("Unobserved (U)\n(Risk pricing / Channel)", "default"),
    ]
    pos_rate = {
        "Credit History\n(FICO, delinq, inq, revol)": (-1.05, 1.05),
        "Capacity & Loan\n(inc, dti, loan_amnt, term_60m)": (0.0, 1.15),
        "Profile\n(emp, home, purpose)": (1.05, 1.05),
        "int_rate": (-0.75, 0.0),
        "default": (0.75, 0.0),
        "Unobserved (U)\n(Risk pricing / Channel)": (0.0, -1.05),
    }
    colors_rate = {
        "Credit History\n(FICO, delinq, inq, revol)": "#2b6cb0",
        "Capacity & Loan\n(inc, dti, loan_amnt, term_60m)": "#2b6cb0",
        "Profile\n(emp, home, purpose)": "#2b6cb0",
        "int_rate": "#dd6b20",
        "default": "#c53030",
        "Unobserved (U)\n(Risk pricing / Channel)": "#718096",
    }
    _draw_dag_panel(
        axes[0],
        edges_rate,
        pos_rate,
        colors_rate,
        "DAG 1: Interest Rate (int_rate) -> Default\n(grade/sub_grade excluded: deterministic proxy)",
    )

    # Panel 2: loan_amnt -> default
    edges_amt = [
        ("Credit History\n(FICO, delinq, inq, revol)", "loan_amnt"),
        ("Credit History\n(FICO, delinq, inq, revol)", "default"),
        ("Capacity\n(annual_inc, dti)", "loan_amnt"),
        ("Capacity\n(annual_inc, dti)", "default"),
        ("Profile\n(emp, home, purpose)", "loan_amnt"),
        ("Profile\n(emp, home, purpose)", "default"),
        ("loan_amnt", "default"),
        ("loan_amnt", "Mediator (M)\n(term_60m, int_rate)"),
        ("Mediator (M)\n(term_60m, int_rate)", "default"),
        ("Unobserved (U)\n(Borrower need / Liquidity)", "loan_amnt"),
        ("Unobserved (U)\n(Borrower need / Liquidity)", "default"),
    ]
    pos_amt = {
        "Credit History\n(FICO, delinq, inq, revol)": (-1.05, 1.05),
        "Capacity\n(annual_inc, dti)": (0.0, 1.15),
        "Profile\n(emp, home, purpose)": (1.05, 1.05),
        "loan_amnt": (-0.75, 0.05),
        "Mediator (M)\n(term_60m, int_rate)": (0.0, -0.45),
        "default": (0.75, 0.05),
        "Unobserved (U)\n(Borrower need / Liquidity)": (0.0, -1.10),
    }
    colors_amt = {
        "Credit History\n(FICO, delinq, inq, revol)": "#2b6cb0",
        "Capacity\n(annual_inc, dti)": "#2b6cb0",
        "Profile\n(emp, home, purpose)": "#2b6cb0",
        "loan_amnt": "#dd6b20",
        "Mediator (M)\n(term_60m, int_rate)": "#805ad5",
        "default": "#c53030",
        "Unobserved (U)\n(Borrower need / Liquidity)": "#718096",
    }
    _draw_dag_panel(
        axes[1],
        edges_amt,
        pos_amt,
        colors_amt,
        "DAG 2: Loan Amount (loan_amnt) -> Default\n(term_60m & int_rate excluded from W as mediators)",
    )

    legend_handles = [
        mpatches.Patch(color="#2b6cb0", label="Pre-treatment Confounders (W)"),
        mpatches.Patch(color="#dd6b20", label="Continuous Treatment (T)"),
        mpatches.Patch(color="#805ad5", label="Mediators (M, Excluded from W)"),
        mpatches.Patch(color="#c53030", label="Outcome (Y): default"),
        mpatches.Patch(color="#718096", label="Unobserved Confounders (U)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=5,
        frameon=True,
        fontsize=9.5,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _residualize_treatment(df: pd.DataFrame, confounders: list[str], target_col: str) -> tuple[np.ndarray, float]:
    num_cols = [c for c in confounders if c not in CAT_CONFOUNDERS]
    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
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
                CAT_CONFOUNDERS,
            ),
        ]
    )
    reg = Pipeline(
        [
            ("pre", pre),
            (
                "reg",
                HistGradientBoostingRegressor(
                    max_depth=5,
                    learning_rate=0.05,
                    max_iter=200,
                    categorical_features=[len(num_cols) + i for i in range(len(CAT_CONFOUNDERS))],
                    random_state=42,
                ),
            ),
        ]
    )
    y_t = df[target_col].to_numpy(dtype=float)
    t_hat = cross_val_predict(reg, df[confounders], y_t, cv=5)
    residuals = y_t - t_hat
    r2 = float(r2_score(y_t, t_hat))
    return residuals, r2


def run_continuous_diagnostics(sample_parquet_path: Path, figures_dir: Path) -> dict[str, object]:
    """Generate continuous DAGs and residual variation (positivity) diagnostics."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.read_parquet(sample_parquet_path)
    df["loan_amnt_k"] = df["loan_amnt"] / 1000.0

    dag_path = figures_dir / "fig11_continuous_dags.png"
    plot_continuous_dags(dag_path)

    res_rate, r2_rate = _residualize_treatment(df, INT_RATE_CONFOUNDERS, "int_rate")
    res_amt, r2_amt = _residualize_treatment(df, LOAN_AMNT_CONFOUNDERS, "loan_amnt_k")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(res_rate, bins=50, kde=True, color="#dd6b20", alpha=0.65, ax=axes[0])
    axes[0].axvline(0, color="#1a202c", linestyle="--", linewidth=1.2)
    axes[0].set_title(
        f"Residual Variation: int_rate | W (R² = {r2_rate:.3f}, SD = {np.std(res_rate):.2f} p.p.)",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_xlabel("Residualized Interest Rate (int_rate - E[int_rate | W], p.p.)")
    axes[0].set_ylabel("Count")

    sns.histplot(res_amt, bins=50, kde=True, color="#2b6cb0", alpha=0.65, ax=axes[1])
    axes[1].axvline(0, color="#1a202c", linestyle="--", linewidth=1.2)
    axes[1].set_title(
        f"Residual Variation: loan_amnt_k | W (R² = {r2_amt:.3f}, SD = ${np.std(res_amt):.2f}k)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_xlabel("Residualized Loan Amount (loan_amnt_k - E[loan_amnt_k | W], $1k)")
    axes[1].set_ylabel("Count")

    plt.tight_layout()
    overlap_path = figures_dir / "fig12_continuous_overlap.png"
    fig.savefig(overlap_path, dpi=150)
    plt.close(fig)

    return {
        "n_rows": int(len(df)),
        "int_rate_r2_given_w": round(r2_rate, 4),
        "int_rate_resid_sd_pp": round(float(np.std(res_rate)), 3),
        "loan_amnt_k_r2_given_w": round(r2_amt, 4),
        "loan_amnt_k_resid_sd_k": round(float(np.std(res_amt)), 3),
        "figures": [str(dag_path), str(overlap_path)],
    }


if __name__ == "__main__":
    out = run_continuous_diagnostics(
        Path("data/processed/lc_sample_50k.parquet"),
        Path("reports/figures"),
    )
    for k, v in out.items():
        print(f"=== {k} ===")
        print(v)
