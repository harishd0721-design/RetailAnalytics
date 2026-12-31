"""Grounded offline AI Business Analyst backed by real dataset metrics and ML outputs."""

from __future__ import annotations

import pandas as pd

from src.analytics import (
    compute_category_analytics,
    compute_daily_series,
    compute_kpis,
    compute_product_analytics,
    compute_store_rankings,
)
from src.anomaly_detection import detect_hourly_anomalies, detect_store_anomalies
from src.forecasting import run_sales_forecast
from src.recommendations import generate_recommendations


SUGGESTED_QUESTIONS = [
    "Which store generated the highest revenue?",
    "Which products performed poorly?",
    "What are the predicted sales for next week?",
    "Which product categories contribute the most revenue?",
    "Which stores require management attention?",
    "Were there any unusual sales patterns?",
    "What business strategies should management prioritize?",
]


def answer_business_question(query: str, df: pd.DataFrame) -> dict:
    """
    Answer a natural-language business question using deterministic data queries
    over the actual transaction dataset, forecasting, and anomaly detection results.
    Returns dict with keys: answer (str), evidence_df (pd.DataFrame | None), caption (str).
    """
    q = query.strip().lower()
    if df.empty:
        return {
            "answer": "No transaction records are available in the current selection to answer this question.",
            "evidence_df": None,
            "caption": "Empty dataset",
        }

    kpis = compute_kpis(df)
    stores = compute_store_rankings(df)
    products = compute_product_analytics(df)
    categories = compute_category_analytics(df)
    daily = compute_daily_series(df)

    # 1. Highest / top store
    if any(w in q for w in ["highest revenue", "top store", "best store", "leading store", "which store"]):
        if "attention" in q or "worst" in q or "lowest" in q or "poor" in q or "underperform" in q:
            pass
        else:
            top = stores.head(5).copy()
            best = top.iloc[0]
            answer = (
                f"**{best['store_id']}** generated the highest revenue at **INR {best['revenue']:,.0f}** "
                f"across **{best['transactions']:,}** transactions ({best['units']:,} units sold, "
                f"average ticket **INR {best['avg_txn_value']:,.2f}**, representing **{best['revenue_share_pct']:.2f}%** of total revenue)."
            )
            return {
                "answer": answer,
                "evidence_df": top[["rank", "store_id", "revenue", "transactions", "units", "avg_txn_value", "revenue_share_pct"]],
                "caption": "Top 5 stores by observed revenue",
            }

    # 2. Stores requiring management attention / lowest stores
    if any(w in q for w in ["attention", "lowest store", "worst store", "underperform", "weak store"]):
        bottom = stores.tail(10).sort_values("revenue", ascending=True).copy()
        worst = bottom.iloc[0]
        mean_rev = stores["revenue"].mean()
        gap_pct = (worst["revenue"] - mean_rev) / mean_rev * 100.0
        answer = (
            f"**{worst['store_id']}** recorded the lowest revenue at **INR {worst['revenue']:,.0f}** "
            f"({gap_pct:.1f}% vs the 200-store average of INR {mean_rev:,.0f}). "
            f"The bottom 10 stores below show the greatest gap to network average and warrant operational review."
        )
        return {
            "answer": answer,
            "evidence_df": bottom[["rank", "store_id", "revenue", "transactions", "avg_txn_value", "revenue_share_pct"]],
            "caption": "Bottom 10 stores requiring management attention",
        }

    # 3. Poorly performing products
    if any(w in q for w in ["poorly", "worst product", "lowest product", "slow", "underperforming product"]):
        by_rev = products.sort_values("revenue", ascending=True).head(5).copy()
        by_units = products.sort_values("units", ascending=True).head(5).copy()
        lowest_rev = by_rev.iloc[0]
        lowest_unit = by_units.iloc[0]
        answer = (
            f"By **revenue**, **{lowest_rev['product_name']}** ({lowest_rev['category']}) contributed the least at "
            f"**INR {lowest_rev['revenue']:,.0f}** ({lowest_rev['units']:,} units, unit price INR {lowest_rev['unit_price']:,}). "
            f"By **unit volume**, **{lowest_unit['product_name']}** had the fewest units sold (**{lowest_unit['units']:,}** units). "
            f"Note that Grocery items have high unit turnover but low unit prices, so revenue and volume rankings differ."
        )
        return {
            "answer": answer,
            "evidence_df": by_rev[["product_name", "category", "unit_price", "units", "revenue", "revenue_share_pct"]],
            "caption": "Lowest 5 products by observed revenue",
        }

    # 4. Predicted sales for next week / forecast
    if any(w in q for w in ["predict", "forecast", "next week", "future", "projection"]):
        fc = run_sales_forecast(df, horizon_days=7)
        if fc.get("status") != "ok":
            return {
                "answer": fc.get("message", "Insufficient history for forecasting."),
                "evidence_df": None,
                "caption": "Forecasting limitation",
            }
        fc_daily = fc["forecast_daily"]
        total_7d = float(fc_daily["predicted_revenue"].sum())
        lo_80 = float(fc_daily["lower_80"].sum())
        hi_80 = float(fc_daily["upper_80"].sum())
        hist_7d = float(fc["actual_daily"]["actual_revenue"].sum())
        diff_pct = (total_7d - hist_7d) / hist_7d * 100.0 if hist_7d else 0.0
        best_row = fc["metrics_df"].iloc[0]
        answer = (
            f"Using **{fc['best_model']}** (selected by lowest holdout RMSE: **INR {best_row['Hourly RMSE (INR)']:,.2f}**/hr), "
            f"predicted total revenue for the next 7 days is **INR {total_7d:,.0f}** "
            f"(80% prediction interval: **INR {lo_80:,.0f}** to **INR {hi_80:,.0f}**, {diff_pct:+.2f}% vs observed 7-day total of INR {hist_7d:,.0f}).\n\n"
            f"*Limitation:* Only {fc['history_days']} days of history exist in `retail_sales.csv`, so multi-week seasonality cannot be learned."
        )
        return {
            "answer": answer,
            "evidence_df": fc_daily[["date", "predicted_revenue", "lower_80", "upper_80"]],
            "caption": "7-day ML revenue forecast (with 80% prediction interval)",
        }

    # 5. Categories
    if any(w in q for w in ["categor", "contribute", "segment", "department"]):
        top_cat = categories.iloc[0]
        bot_cat = categories.iloc[-1]
        answer = (
            f"**{top_cat['category']}** contributes the most revenue at **INR {top_cat['revenue']:,.0f}** "
            f"(**{top_cat['revenue_share_pct']:.2f}%** of total revenue across {top_cat['transactions']:,} transactions). "
            f"In contrast, **{bot_cat['category']}** contributes **{bot_cat['revenue_share_pct']:.2f}%** of revenue "
            f"(INR {bot_cat['revenue']:,.0f}) despite **{bot_cat['units']:,}** units sold."
        )
        return {
            "answer": answer,
            "evidence_df": categories,
            "caption": "Category revenue breakdown",
        }

    # 6. Unusual sales patterns / anomalies
    if any(w in q for w in ["unusual", "anomal", "spike", "drop", "outlier", "pattern"]):
        store_anom = detect_store_anomalies(df)
        hourly_anom = detect_hourly_anomalies(df)
        flagged_stores = store_anom[store_anom["is_anomaly"]]
        flagged_hours = hourly_anom[hourly_anom["is_anomaly"]] if not hourly_anom.empty else pd.DataFrame()
        answer = (
            f"Isolation Forest + Z-score analysis flagged **{len(flagged_stores)}** stores with unusual multivariate patterns "
            f"and **{len(flagged_hours)}** anomalous hourly windows across the 7-day period.\n\n"
            f"These are statistical deviations (not automatic evidence of fraud) and are ranked by severity below."
        )
        return {
            "answer": answer,
            "evidence_df": flagged_stores[["store_id", "revenue", "rev_zscore", "anomaly_score", "severity", "anomaly_type"]].head(10),
            "caption": "Top flagged store anomalies",
        }

    # 7. Business strategies / recommendations
    if any(w in q for w in ["strateg", "recommend", "priorit", "action", "improve", "management"]):
        recs = generate_recommendations(df)
        top_recs = recs.head(5)
        bullets = "\n".join(
            f"- **[{r['Priority']}] {r['Title']}**: {r['Action']} *(Evidence: {r['Evidence']})*"
            for _, r in top_recs.iterrows()
        )
        answer = f"Based on observed store, product, and anomaly metrics, management should prioritize:\n\n{bullets}"
        return {
            "answer": answer,
            "evidence_df": top_recs[["Priority", "Category", "Title", "Evidence"]],
            "caption": "Top prioritized business recommendations",
        }

    # 8. Fallback: general KPI & daily summary grounded in actual data
    best_day = daily.loc[daily["revenue"].idxmax()]
    answer = (
        f"Here is a grounded summary for the current dataset (**{kpis['transactions']:,}** transactions across **{kpis['stores']}** stores):\n"
        f"- **Total Revenue:** INR {kpis['total_revenue']:,.0f}\n"
        f"- **Average Transaction Value:** INR {kpis['avg_txn_value']:,.2f}\n"
        f"- **Top Store:** {stores.iloc[0]['store_id']} (INR {stores.iloc[0]['revenue']:,.0f})\n"
        f"- **Top Category:** {categories.iloc[0]['category']} ({categories.iloc[0]['revenue_share_pct']:.1f}%)\n"
        f"- **Peak Day:** {best_day['date']} (INR {best_day['revenue']:,.0f})\n\n"
        "Try asking specifically about top/bottom stores, poorly performing products, next week's forecast, anomalies, or management priorities."
    )
    return {
        "answer": answer,
        "evidence_df": daily,
        "caption": "Daily revenue summary",
    }
