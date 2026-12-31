"""Data quality auditing and validation report generation."""

from __future__ import annotations

import pandas as pd

from src.config import EXPECTED_COLUMNS


def run_data_quality_audit(df: pd.DataFrame) -> dict:
    """
    Run comprehensive data quality checks on the transaction dataset.
    Preserves the original dataset and documents any anomalies or invalid rows.
    """
    total_rows = len(df)
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]

    null_counts = {col: int(df[col].isna().sum()) for col in EXPECTED_COLUMNS if col in df.columns}
    total_nulls = sum(null_counts.values())

    exact_dupes = int(df.duplicated().sum()) if total_rows else 0
    txn_id_dupes = int(df["transaction_id"].duplicated().sum()) if "transaction_id" in df.columns else 0
    invalid_qty = int((df["quantity"] <= 0).sum()) if "quantity" in df.columns else 0
    invalid_price = int((df["unit_price"] <= 0).sum()) if "unit_price" in df.columns else 0
    invalid_ts = int(df["timestamp"].isna().sum()) if "timestamp" in df.columns else 0

    total_cells = total_rows * len(EXPECTED_COLUMNS) if total_rows else 1
    completeness_pct = ((total_cells - total_nulls) / total_cells) * 100.0

    checks_df = pd.DataFrame(
        [
            {"Check": "Schema Completeness", "Result": "Pass" if not missing_cols else f"Missing {missing_cols}", "Issues Found": len(missing_cols)},
            {"Check": "Missing / Null Values", "Result": "Pass" if total_nulls == 0 else "Warning", "Issues Found": total_nulls},
            {"Check": "Exact Duplicate Rows", "Result": "Pass" if exact_dupes == 0 else "Warning", "Issues Found": exact_dupes},
            {"Check": "Duplicate Transaction IDs", "Result": "Pass" if txn_id_dupes == 0 else "Warning", "Issues Found": txn_id_dupes},
            {"Check": "Non-Positive Quantities (<= 0)", "Result": "Pass" if invalid_qty == 0 else "Fail", "Issues Found": invalid_qty},
            {"Check": "Non-Positive Unit Prices (<= 0)", "Result": "Pass" if invalid_price == 0 else "Fail", "Issues Found": invalid_price},
            {"Check": "Invalid / Unparseable Timestamps", "Result": "Pass" if invalid_ts == 0 else "Fail", "Issues Found": invalid_ts},
        ]
    )

    dtype_df = pd.DataFrame(
        [
            {"Column": col, "Detected Dtype": str(df[col].dtype), "Null Count": int(df[col].isna().sum()), "Unique Values": int(df[col].nunique())}
            for col in df.columns
        ]
    )

    return {
        "total_rows": total_rows,
        "total_columns": len(df.columns),
        "completeness_pct": round(completeness_pct, 4),
        "total_nulls": total_nulls,
        "exact_dupes": exact_dupes,
        "txn_id_dupes": txn_id_dupes,
        "invalid_qty": invalid_qty,
        "invalid_price": invalid_price,
        "invalid_ts": invalid_ts,
        "checks_df": checks_df,
        "dtype_df": dtype_df,
        "status": "Healthy" if (total_nulls + exact_dupes + invalid_qty + invalid_price + invalid_ts + len(missing_cols)) == 0 else "Needs Review",
    }
