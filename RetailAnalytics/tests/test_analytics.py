"""Unit tests for core analytics, Big Data reconciliation, and data quality."""

from __future__ import annotations

from src.analytics import (
    compute_category_analytics,
    compute_kpis,
    compute_product_analytics,
    compute_store_rankings,
    filter_transactions,
)
from src.big_data_monitor import inspect_pipeline_artifacts
from src.data_loader import load_mapreduce_results_raw, load_transactions_raw
from src.data_quality import run_data_quality_audit


def test_dataset_and_mapreduce_reconciliation():
    df = load_transactions_raw()
    mr_df = load_mapreduce_results_raw()
    assert len(df) == 100_000
    assert df["store_id"].nunique() == 200
    assert int(df["revenue"].sum()) == 2_497_708_920

    info = inspect_pipeline_artifacts(df, mr_df)
    assert info["reconciled"] is True


def test_kpis_and_filters():
    df = load_transactions_raw()
    kpis = compute_kpis(df)
    assert kpis["total_revenue"] == 2_497_708_920
    assert kpis["transactions"] == 100_000
    assert kpis["stores"] == 200

    sub = filter_transactions(df, categories=["Electronics"])
    assert not sub.empty
    assert (sub["category"] == "Electronics").all()


def test_rankings_and_data_quality():
    df = load_transactions_raw()
    stores = compute_store_rankings(df)
    cats = compute_category_analytics(df)
    prods = compute_product_analytics(df)
    assert len(stores) == 200
    assert stores.iloc[0]["store_id"] == "S155"
    assert len(cats) == 5
    assert len(prods) == 20

    audit = run_data_quality_audit(df)
    assert audit["status"] == "Healthy"
    assert audit["completeness_pct"] == 100.0
