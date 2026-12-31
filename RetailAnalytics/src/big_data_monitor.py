"""Big Data Engineering Monitor: Hadoop HDFS/MapReduce pipeline verification and telemetry."""

from __future__ import annotations

import pandas as pd

from src.config import (
    MAPPER_PATH,
    MAPREDUCE_RESULTS_PATH,
    REDUCER_PATH,
    STREAMING_ARGS_PATH,
    TRANSACTIONS_PATH,
)


def inspect_pipeline_artifacts(df: pd.DataFrame, mr_df: pd.DataFrame) -> dict:
    """
    Inspect local Hadoop MapReduce scripts, streaming args, dataset size,
    and reconcile MapReduce results.txt against retail_sales.csv.
    Does NOT fabricate cluster execution times or memory usage.
    """
    csv_size_mb = TRANSACTIONS_PATH.stat().st_size / (1024 * 1024) if TRANSACTIONS_PATH.exists() else 0.0
    results_size_kb = MAPREDUCE_RESULTS_PATH.stat().st_size / 1024 if MAPREDUCE_RESULTS_PATH.exists() else 0.0

    streaming_args = (
        STREAMING_ARGS_PATH.read_text(encoding="utf-8").strip().splitlines()
        if STREAMING_ARGS_PATH.exists()
        else []
    )
    mapper_code = MAPPER_PATH.read_text(encoding="utf-8") if MAPPER_PATH.exists() else ""
    reducer_code = REDUCER_PATH.read_text(encoding="utf-8") if REDUCER_PATH.exists() else ""

    # Exact reconciliation: MapReduce TOTAL|Revenue & TOTAL|Transactions vs CSV
    mr_totals = mr_df[mr_df["Metric"] == "TOTAL"].set_index("Name")["Value"]
    mr_rev = int(mr_totals.get("Revenue", 0))
    mr_txns = int(mr_totals.get("Transactions", 0))

    csv_rev = int(df["revenue"].sum()) if not df.empty else 0
    csv_txns = int(len(df)) if not df.empty else 0

    mr_stores = int((mr_df["Metric"] == "STORE").sum())
    csv_stores = int(df["store_id"].nunique()) if not df.empty else 0

    reconciled = (mr_rev == csv_rev) and (mr_txns == csv_txns) and (mr_stores == csv_stores)

    reconciliation_df = pd.DataFrame(
        [
            {"Metric": "Total Revenue (INR)", "Hadoop MapReduce (results.txt)": mr_rev, "Raw Dataset (retail_sales.csv)": csv_rev, "Match": mr_rev == csv_rev},
            {"Metric": "Total Transactions", "Hadoop MapReduce (results.txt)": mr_txns, "Raw Dataset (retail_sales.csv)": csv_txns, "Match": mr_txns == csv_txns},
            {"Metric": "Unique Stores", "Hadoop MapReduce (results.txt)": mr_stores, "Raw Dataset (retail_sales.csv)": csv_stores, "Match": mr_stores == csv_stores},
        ]
    )

    return {
        "csv_size_mb": round(csv_size_mb, 2),
        "results_size_kb": round(results_size_kb, 2),
        "records_processed": csv_txns,
        "stores_count": csv_stores,
        "mr_keys_count": len(mr_df),
        "reconciled": reconciled,
        "reconciliation_df": reconciliation_df,
        "streaming_args": streaming_args,
        "mapper_code": mapper_code,
        "reducer_code": reducer_code,
    }
