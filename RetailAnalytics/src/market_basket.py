"""Market basket feasibility check and honest store-hour co-occurrence exploration."""

from __future__ import annotations

from itertools import combinations
from collections import Counter
import pandas as pd


def check_basket_granularity(df: pd.DataFrame) -> dict:
    """
    Verify whether transaction_id contains multi-item baskets required for Apriori / FP-Growth.
    """
    if df.empty:
        return {
            "has_baskets": False,
            "total_rows": 0,
            "unique_transactions": 0,
            "multi_item_baskets": 0,
            "max_items_per_txn": 0,
            "explanation": "Dataset is empty.",
        }

    txn_sizes = df.groupby("transaction_id")["product_id"].nunique()
    multi_item = int((txn_sizes > 1).sum())
    max_items = int(txn_sizes.max())

    has_baskets = multi_item > 0
    if not has_baskets:
        explanation = (
            f"All {len(df):,} rows have unique `transaction_id` values ({len(txn_sizes):,} unique IDs, "
            f"max {max_items} distinct product per transaction). True customer-level Apriori / FP-Growth "
            "association rules require multi-item basket identifiers (multiple SKUs sharing a single receipt/order ID). "
            "To avoid fabricating artificial associations, formal Apriori/FP-Growth rules are not generated."
        )
    else:
        explanation = f"Found {multi_item:,} multi-item baskets suitable for association rule mining."

    return {
        "has_baskets": has_baskets,
        "total_rows": int(len(df)),
        "unique_transactions": int(len(txn_sizes)),
        "multi_item_baskets": multi_item,
        "max_items_per_txn": max_items,
        "explanation": explanation,
    }


def compute_store_hour_cooccurrence(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """
    Exploratory analysis ONLY (not customer basket association):
    measures how often pairs of products are purchased within the same (store_id, date, hour) window.
    """
    if df.empty:
        return pd.DataFrame()

    ts = df.copy()
    ts["hour_bucket"] = ts["timestamp"].dt.floor("h")
    buckets = ts.groupby(["store_id", "hour_bucket"])["product_name"].apply(lambda s: sorted(set(s)))
    total_buckets = len(buckets)
    if total_buckets == 0:
        return pd.DataFrame()

    item_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()

    for items in buckets:
        for item in items:
            item_counts[item] += 1
        if len(items) >= 2:
            for pair in combinations(items, 2):
                pair_counts[pair] += 1

    rows = []
    for (a, b), count in pair_counts.most_common(top_n):
        sup_ab = count / total_buckets
        sup_a = item_counts[a] / total_buckets
        sup_b = item_counts[b] / total_buckets
        conf_a_to_b = count / item_counts[a] if item_counts[a] else 0.0
        lift = sup_ab / (sup_a * sup_b) if (sup_a * sup_b) > 0 else 0.0
        rows.append(
            {
                "Product A": a,
                "Product B": b,
                "Co-occurring Store-Hours": count,
                "Window Support": round(sup_ab, 4),
                "Window Confidence (A->B)": round(conf_a_to_b, 4),
                "Window Lift": round(lift, 3),
            }
        )
    return pd.DataFrame(rows)
