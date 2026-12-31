"""Unit tests for AI/ML modules, simulator, market basket, and report generation."""

from __future__ import annotations

from src.ai_analyst import SUGGESTED_QUESTIONS, answer_business_question
from src.analytics import compute_category_analytics, compute_kpis, compute_store_rankings
from src.anomaly_detection import detect_hourly_anomalies, detect_store_anomalies
from src.data_loader import load_transactions_raw
from src.forecasting import run_sales_forecast
from src.inventory_intelligence import compute_inventory_intelligence
from src.market_basket import check_basket_granularity, compute_store_hour_cooccurrence
from src.recommendations import generate_recommendations
from src.report_generator import build_excel_workbook, build_executive_pdf
from src.simulator import simulate_scenario


def test_sales_forecast_validation():
    df = load_transactions_raw()
    res = run_sales_forecast(df, horizon_days=7)
    assert res["status"] == "ok"
    assert len(res["forecast_daily"]) == 7
    assert not res["metrics_df"].empty
    assert {"Hourly MAE (INR)", "Hourly RMSE (INR)"}.issubset(res["metrics_df"].columns)


def test_anomaly_and_inventory_and_basket():
    df = load_transactions_raw()
    store_anom = detect_store_anomalies(df)
    hourly_anom = detect_hourly_anomalies(df)
    assert len(store_anom) == 200
    assert not hourly_anom.empty

    inv = compute_inventory_intelligence(df)
    assert len(inv) == 20
    assert {"abc_class", "velocity_tier", "sim_inventory_status"}.issubset(inv.columns)

    gran = check_basket_granularity(df)
    assert gran["has_baskets"] is False
    co = compute_store_hour_cooccurrence(df, top_n=10)
    assert len(co) == 10


def test_ai_analyst_simulator_recommendations_and_reports():
    df = load_transactions_raw()
    for q in SUGGESTED_QUESTIONS:
        ans = answer_business_question(q, df)
        assert ans["answer"]

    sim = simulate_scenario(df, price_change_pct=5.0, discount_pct=0.0, demand_change_pct=10.0)
    assert sim["status"] == "ok"
    assert sim["simulated_revenue"] > sim["baseline_revenue"]

    recs = generate_recommendations(df)
    assert not recs.empty

    kpis = compute_kpis(df)
    stores = compute_store_rankings(df)
    cats = compute_category_analytics(df)
    pdf_bytes = build_executive_pdf(kpis, stores, cats, recs)
    assert pdf_bytes[:4] == b"%PDF"

    xlsx_bytes = build_excel_workbook({"Stores": stores.head(10), "Categories": cats})
    assert xlsx_bytes[:2] == b"PK"
