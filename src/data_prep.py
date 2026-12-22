"""Chunked ingestion and stratified sampling for Lending Club data.

Designed to stay well within a 16 GB RAM budget by reading only the
confirmed columns in chunks and persisting compact Parquet files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_COLUMNS: tuple[str, ...] = (
    "issue_d",
    "loan_status",
    "term",
    "loan_amnt",
    "annual_inc",
    "dti",
    "fico_range_low",
    "emp_length",
    "home_ownership",
    "purpose",
    "delinq_2yrs",
    "revol_util",
    "inq_last_6mths",
    "int_rate",
    "grade",
    "sub_grade",
)

CLOSED_STATUSES: tuple[str, str] = ("Fully Paid", "Charged Off")


def parse_emp_length(series: pd.Series) -> pd.Series:
    """Convert Lending Club `emp_length` strings to numeric years (0 to 10)."""
    cleaned = (
        series.astype("string")
        .str.replace("years", "", regex=False)
        .str.replace("year", "", regex=False)
        .str.replace("+", "", regex=False)
        .str.replace("< 1", "0", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def build_cohort_parquet(
    raw_csv_path: Path,
    cohort_parquet_path: Path,
    sample_parquet_path: Path,
    years: Sequence[int] = (2015, 2016, 2017),
    sample_size: int = 50_000,
    chunksize: int = 100_000,
    random_state: int = 42,
) -> dict[str, int | float]:
    """Stream raw Lending Club CSV, filter closed 2015-2017 loans, and save Parquets."""
    cohort_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    sample_parquet_path.parent.mkdir(parents=True, exist_ok=True)

    chunks: list[pd.DataFrame] = []
    total_rows = 0

    reader = pd.read_csv(
        raw_csv_path,
        usecols=list(RAW_COLUMNS),
        chunksize=chunksize,
        low_memory=False,
    )

    for chunk in reader:
        total_rows += len(chunk)
        issue_dt = pd.to_datetime(chunk["issue_d"], format="%b-%Y", errors="coerce")
        mask = (
            issue_dt.dt.year.isin(years)
            & chunk["loan_status"].isin(CLOSED_STATUSES)
            & chunk["term"].isin([" 36 months", " 60 months", "36 months", "60 months"])
        )
        filtered = chunk.loc[mask].copy()
        if filtered.empty:
            continue

        filtered["issue_year"] = issue_dt.loc[mask].dt.year.astype("int16")
        filtered["term_clean"] = filtered["term"].astype("string").str.strip()
        filtered["term_60m"] = (filtered["term_clean"] == "60 months").astype("int8")
        filtered["default"] = (filtered["loan_status"] == "Charged Off").astype("int8")
        filtered["emp_length_num"] = parse_emp_length(filtered["emp_length"]).astype("float32")
        chunks.append(filtered)

    cohort_df = pd.concat(chunks, ignore_index=True)
    cohort_df.to_parquet(cohort_parquet_path, index=False)

    strat_key = cohort_df["default"].astype(str) + "_" + cohort_df["term_60m"].astype(str)
    _, sample_df = train_test_split(
        cohort_df,
        test_size=min(sample_size, len(cohort_df)),
        stratify=strat_key,
        random_state=random_state,
    )
    sample_df = sample_df.reset_index(drop=True)
    sample_df.to_parquet(sample_parquet_path, index=False)

    return {
        "raw_rows_scanned": int(total_rows),
        "cohort_rows": int(len(cohort_df)),
        "sample_rows": int(len(sample_df)),
        "cohort_default_rate": float(np.mean(cohort_df["default"])),
        "sample_default_rate": float(np.mean(sample_df["default"])),
        "cohort_term_60m_rate": float(np.mean(cohort_df["term_60m"])),
        "sample_term_60m_rate": float(np.mean(sample_df["term_60m"])),
    }
