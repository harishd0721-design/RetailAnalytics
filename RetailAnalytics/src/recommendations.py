"""Data-driven Smart Business Recommendation Engine."""

from __future__ import annotations

import pandas as pd

from src.analytics import (
    compute_category_analytics,
    compute_product_analytics,
    compute_store_rankings,
)
from src.anomaly_detection import detect_store_anomalies
from src.inventory_intelligence import compute_inventory_intelligence


def generate_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    """Generate prioritized, evidence-backed business recommendations."""
    if df.empty:
        return pd.DataFrame(columns=["Priority", "Category", "Title", "Action", "Evidence"])

    stores = compute_store_rankings(df)
    cats = compute_category_analytics(df)
    prods = compute_product_analytics(df)
    anomalies = detect_store_anomalies(df)
    inv = compute_inventory_intelligence(df)

    recs: list[dict[str, str]] = []

    # 1. Underperforming store intervention
    top_s = stores.iloc[0]
    bot_s = stores.iloc[-1]
    bottom_5_ids = ", ".join(stores.tail(5)["store_id"].tolist())
    recs.append(
        {
            "Priority": "High",
            "Category": "Store Improvement",
            "Title": f"Turnaround Plan for Bottom Stores (led by {bot_s['store_id']})",
            "Action": f"Audit footfall, local product mix, and staffing at {bottom_5_ids}; benchmark merchandising against {top_s['store_id']}.",
            "Evidence": f"{bot_s['store_id']} revenue is INR {bot_s['revenue']:,.0f} vs {top_s['store_id']} at INR {top_s['revenue']:,.0f} ({top_s['revenue']/max(bot_s['revenue'],1):.2f}x gap).",
        }
    )

    # 2. High-value Class-A inventory protection
    class_a = inv[inv["abc_class"].str.startswith("A")]
    class_a_names = ", ".join(class_a["product_name"].head(4).tolist())
    class_a_share = class_a["revenue_share_pct"].sum()
    recs.append(
        {
            "Priority": "High",
            "Category": "Inventory Prioritization",
            "Title": "Protect Availability of Class-A Revenue Drivers",
            "Action": f"Maintain automated safety stock buffers for {class_a_names} across all 200 stores.",
            "Evidence": f"{len(class_a)} Class-A products generate {class_a_share:.1f}% of total revenue.",
        }
    )

    # 3. Anomaly-driven action
    flagged = anomalies[anomalies["is_anomaly"]]
    if not flagged.empty:
        top_anom = flagged.iloc[0]
        recs.append(
            {
                "Priority": "High",
                "Category": "Anomaly Response",
                "Title": f"Review Flagged Store Outlier ({top_anom['store_id']})",
                "Action": top_anom["recommended_action"],
                "Evidence": f"{len(flagged)} stores flagged by Isolation Forest; {top_anom['store_id']} Z-score {top_anom['rev_zscore']:+.2f}σ ({top_anom['anomaly_type']}).",
            }
        )

    # 4. Category promotion & cross-sell
    top_cat = cats.iloc[0]
    bot_cat = cats.iloc[-1]
    recs.append(
        {
            "Priority": "Medium",
            "Category": "Product Promotion",
            "Title": f"Increase Basket Value in High-Volume {bot_cat['category']}",
            "Action": f"Introduce value bundles or minimum-spend thresholds in {bot_cat['category']} while featuring {top_cat['category']} flagship SKUs.",
            "Evidence": f"{bot_cat['category']} has {bot_cat['units']:,} units sold but only {bot_cat['revenue_share_pct']:.2f}% revenue share vs {top_cat['category']} at {top_cat['revenue_share_pct']:.1f}%.",
        }
    )

    # 5. Slow-moving product activation
    slow = prods.sort_values("units", ascending=True).head(3)
    slow_names = ", ".join(slow["product_name"].tolist())
    recs.append(
        {
            "Priority": "Medium",
            "Category": "Sales Performance",
            "Title": "Targeted Promotions for Lower-Turnover SKUs",
            "Action": f"Run time-boxed promotions or end-cap placement for {slow_names} to improve inventory velocity.",
            "Evidence": f"Lowest unit-volume items average {slow['units'].mean():,.0f} units vs network product average of {prods['units'].mean():,.0f}.",
        }
    )

    # 6. Peak-hour resource allocation
    hourly_rev = df.groupby("hour")["revenue"].sum()
    peak_hr = int(hourly_rev.idxmax())
    low_hr = int(hourly_rev.idxmin())
    recs.append(
        {
            "Priority": "Low",
            "Category": "Resource Allocation",
            "Title": f"Align Staffing & Promotions with {peak_hr:02d}:00 Peak Window",
            "Action": f"Schedule peak checkout capacity around {peak_hr:02d}:00 and test off-peak flash offers near {low_hr:02d}:00.",
            "Evidence": f"Hour {peak_hr:02d}:00 generated INR {hourly_rev.max():,.0f} vs INR {hourly_rev.min():,.0f} at {low_hr:02d}:00.",
        }
    )

    return pd.DataFrame(recs)
