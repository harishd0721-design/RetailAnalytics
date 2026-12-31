"""Smart inventory intelligence: observed velocity, ABC classification, and clearly labeled risk simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_inventory_intelligence(
    df: pd.DataFrame,
    assumed_cover_days: int = 7,
    lead_time_days: int = 2,
    safety_factor: float = 1.25,
) -> pd.DataFrame:
    """
    Analyze observed product velocity and ABC revenue importance from actual transactions.
    Because retail_sales.csv does not contain stock-on-hand or supplier lead time,
    stockout/overstock risk is computed using clearly labeled simulated inventory assumptions.
    """
    if df.empty:
        return pd.DataFrame()

    num_days = max(1, int(df["date"].nunique()))
    prod_daily = (
        df.groupby(["product_id", "product_name", "category", "unit_price", "date"], as_index=False)
        .agg(units=("quantity", "sum"), revenue=("revenue", "sum"))
    )

    summary = (
        prod_daily.groupby(["product_id", "product_name", "category", "unit_price"], as_index=False)
        .agg(
            total_units=("units", "sum"),
            total_revenue=("revenue", "sum"),
            daily_units_mean=("units", "mean"),
            daily_units_std=("units", "std"),
            active_days=("date", "nunique"),
        )
    )
    summary["daily_units_std"] = summary["daily_units_std"].fillna(0.0)
    summary["daily_units_avg"] = summary["total_units"] / num_days
    summary["cv_demand"] = np.where(
        summary["daily_units_avg"] > 0,
        summary["daily_units_std"] / summary["daily_units_avg"],
        0.0,
    )

    # Sort by revenue for ABC classification
    summary = summary.sort_values("total_revenue", ascending=False).reset_index(drop=True)
    summary["revenue_share_pct"] = summary["total_revenue"] / summary["total_revenue"].sum() * 100.0
    summary["cum_revenue_pct"] = summary["revenue_share_pct"].cumsum()

    def _abc(cum_pct: float) -> str:
        if cum_pct <= 70.0:
            return "A (High Value)"
        if cum_pct <= 90.0:
            return "B (Medium Value)"
        return "C (Low Value)"

    summary["abc_class"] = summary["cum_revenue_pct"].apply(_abc)

    # Velocity classification (actual observed units/day quantiles)
    q_high = summary["daily_units_avg"].quantile(0.70)
    q_low = summary["daily_units_avg"].quantile(0.30)

    def _velocity(u: float) -> str:
        if u >= q_high:
            return "Fast-Moving"
        if u <= q_low:
            return "Slow-Moving"
        return "Steady-Moving"

    summary["velocity_tier"] = summary["daily_units_avg"].apply(_velocity)

    # Simulated inventory parameters (explicitly labeled as simulated)
    summary["sim_assumed_stock_units"] = (summary["daily_units_avg"] * assumed_cover_days).round(0).astype(int)
    summary["sim_reorder_point_units"] = (
        summary["daily_units_avg"] * lead_time_days * safety_factor
    ).round(0).astype(int)
    summary["sim_7d_demand_forecast"] = (summary["daily_units_avg"] * 7).round(0).astype(int)

    def _risk(row: pd.Series) -> str:
        if row["sim_assumed_stock_units"] <= row["sim_reorder_point_units"]:
            return "Stockout Risk (Simulated)"
        if row["sim_assumed_stock_units"] > row["daily_units_avg"] * 14:
            return "Overstock Risk (Simulated)"
        return "Balanced (Simulated)"

    summary["sim_inventory_status"] = summary.apply(_risk, axis=1)

    def _strategy(row: pd.Series) -> str:
        if row["abc_class"].startswith("A") and row["velocity_tier"] == "Fast-Moving":
            return "Priority replenishment; maintain safety buffer and automated reorder triggers."
        if row["abc_class"].startswith("A"):
            return "High-margin/value item; monitor demand closely to avoid lost high-ticket sales."
        if row["velocity_tier"] == "Slow-Moving":
            return "Adopt lean/just-in-time stocking; bundle or promote to accelerate turnover."
        return "Standard periodic replenishment aligned with 7-day rolling demand."

    summary["recommended_strategy"] = summary.apply(_strategy, axis=1)
    return summary
