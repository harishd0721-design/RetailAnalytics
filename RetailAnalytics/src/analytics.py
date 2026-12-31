"""Executive BI analytics, filtering, period comparisons, and heatmap builders."""

from __future__ import annotations

from datetime import date, timedelta
import pandas as pd


def filter_transactions(
    df: pd.DataFrame,
    date_range: tuple[date, date] | None = None,
    stores: list[str] | None = None,
    categories: list[str] | None = None,
    products: list[str] | None = None,
) -> pd.DataFrame:
    """Filter transactions by date range, store IDs, categories, and product names."""
    mask = pd.Series(True, index=df.index)
    if date_range and len(date_range) == 2:
        start_d, end_d = date_range
        mask &= (df["date"] >= start_d) & (df["date"] <= end_d)
    if stores:
        mask &= df["store_id"].isin(stores)
    if categories:
        mask &= df["category"].isin(categories)
    if products:
        mask &= df["product_name"].isin(products)
    return df.loc[mask].copy()


def compute_kpis(df: pd.DataFrame, full_df: pd.DataFrame | None = None) -> dict[str, float | int | str | None]:
    """Compute executive KPIs and previous-period or split-period comparison deltas."""
    if df.empty:
        return {
            "total_revenue": 0,
            "transactions": 0,
            "stores": 0,
            "products": 0,
            "avg_txn_value": 0.0,
            "total_units": 0,
            "rev_growth_pct": None,
            "txn_growth_pct": None,
            "atv_growth_pct": None,
            "comparison_label": "No data in selection",
        }

    total_rev = int(df["revenue"].sum())
    txns = int(len(df))
    stores = int(df["store_id"].nunique())
    products = int(df["product_name"].nunique())
    total_units = int(df["quantity"].sum())
    atv = float(total_rev / txns) if txns else 0.0

    # Previous-period comparison:
    # 1. If full_df is provided and there is a preceding window of equal length in full_df, compare against it.
    # 2. Otherwise, split the selected window into second half vs first half (if >= 2 days).
    rev_growth_pct: float | None = None
    txn_growth_pct: float | None = None
    atv_growth_pct: float | None = None
    comparison_label = "Insufficient dates for period comparison"

    min_d = df["date"].min()
    max_d = df["date"].max()
    span_days = (max_d - min_d).days + 1

    prev_df = pd.DataFrame()
    if full_df is not None and not full_df.empty:
        prev_end = min_d - timedelta(days=1)
        prev_start = prev_end - timedelta(days=span_days - 1)
        cand = full_df[(full_df["date"] >= prev_start) & (full_df["date"] <= prev_end)]
        if not cand.empty:
            prev_df = cand
            comparison_label = f"vs prior {span_days}d ({prev_start} to {prev_end})"

    if prev_df.empty and span_days >= 2:
        daily_dates = sorted(df["date"].unique())
        mid = len(daily_dates) // 2
        if mid >= 1:
            first_half = df[df["date"].isin(daily_dates[:mid])]
            second_half = df[df["date"].isin(daily_dates[mid:])]
            if not first_half.empty and not second_half.empty:
                # Compare daily average of second half vs first half to normalize uneven day counts
                h1_rev_day = first_half["revenue"].sum() / len(daily_dates[:mid])
                h2_rev_day = second_half["revenue"].sum() / len(daily_dates[mid:])
                h1_txn_day = len(first_half) / len(daily_dates[:mid])
                h2_txn_day = len(second_half) / len(daily_dates[mid:])
                h1_atv = first_half["revenue"].mean()
                h2_atv = second_half["revenue"].mean()
                rev_growth_pct = ((h2_rev_day - h1_rev_day) / h1_rev_day * 100.0) if h1_rev_day else None
                txn_growth_pct = ((h2_txn_day - h1_txn_day) / h1_txn_day * 100.0) if h1_txn_day else None
                atv_growth_pct = ((h2_atv - h1_atv) / h1_atv * 100.0) if h1_atv else None
                comparison_label = f"2nd half ({len(daily_dates[mid:])}d avg) vs 1st half ({len(daily_dates[:mid])}d avg)"
    elif not prev_df.empty:
        prev_rev = prev_df["revenue"].sum()
        prev_txns = len(prev_df)
        prev_atv = prev_rev / prev_txns if prev_txns else 0.0
        rev_growth_pct = ((total_rev - prev_rev) / prev_rev * 100.0) if prev_rev else None
        txn_growth_pct = ((txns - prev_txns) / prev_txns * 100.0) if prev_txns else None
        atv_growth_pct = ((atv - prev_atv) / prev_atv * 100.0) if prev_atv else None

    return {
        "total_revenue": total_rev,
        "transactions": txns,
        "stores": stores,
        "products": products,
        "avg_txn_value": atv,
        "total_units": total_units,
        "rev_growth_pct": rev_growth_pct,
        "txn_growth_pct": txn_growth_pct,
        "atv_growth_pct": atv_growth_pct,
        "comparison_label": comparison_label,
    }


def compute_store_rankings(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate store-level revenue, transactions, units, and average ticket."""
    if df.empty:
        return pd.DataFrame(columns=["store_id", "revenue", "transactions", "units", "avg_txn_value", "rank"])
    agg = (
        df.groupby("store_id", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            transactions=("transaction_id", "count"),
            units=("quantity", "sum"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    agg["avg_txn_value"] = agg["revenue"] / agg["transactions"]
    agg["rank"] = range(1, len(agg) + 1)
    agg["revenue_share_pct"] = agg["revenue"] / agg["revenue"].sum() * 100.0
    return agg


def compute_product_analytics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate product-level revenue, units sold, transactions, and category."""
    if df.empty:
        return pd.DataFrame(
            columns=["product_id", "product_name", "category", "unit_price", "units", "revenue", "transactions"]
        )
    agg = (
        df.groupby(["product_id", "product_name", "category", "unit_price"], as_index=False)
        .agg(
            units=("quantity", "sum"),
            revenue=("revenue", "sum"),
            transactions=("transaction_id", "count"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    agg["revenue_share_pct"] = agg["revenue"] / agg["revenue"].sum() * 100.0
    return agg


def compute_category_analytics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate category-level revenue, units, and transaction counts."""
    if df.empty:
        return pd.DataFrame(columns=["category", "revenue", "units", "transactions", "revenue_share_pct"])
    agg = (
        df.groupby("category", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            units=("quantity", "sum"),
            transactions=("transaction_id", "count"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    agg["revenue_share_pct"] = agg["revenue"] / agg["revenue"].sum() * 100.0
    return agg


def compute_daily_series(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily revenue, transactions, units, and DoD growth %."""
    if df.empty:
        return pd.DataFrame(columns=["date", "revenue", "transactions", "units", "growth_pct"])
    daily = (
        df.groupby("date", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            transactions=("transaction_id", "count"),
            units=("quantity", "sum"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily["growth_pct"] = daily["revenue"].pct_change() * 100.0
    return daily


def compute_day_hour_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot table of revenue by Date (rows) x Hour (0..23 columns)."""
    if df.empty:
        return pd.DataFrame()
    pivot = (
        df.groupby(["date", "hour"])["revenue"]
        .sum()
        .unstack(fill_value=0)
        .sort_index()
    )
    pivot.index = pivot.index.astype(str)
    return pivot


def compute_store_category_heatmap(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Pivot table of revenue for Top N Stores x Categories."""
    if df.empty:
        return pd.DataFrame()
    top_stores = (
        df.groupby("store_id")["revenue"]
        .sum()
        .nlargest(top_n)
        .index
    )
    sub = df[df["store_id"].isin(top_stores)]
    pivot = (
        sub.groupby(["store_id", "category"])["revenue"]
        .sum()
        .unstack(fill_value=0)
    )
    pivot = pivot.loc[top_stores]
    return pivot


def generate_executive_insights(df: pd.DataFrame) -> list[str]:
    """Generate concise, data-grounded executive insights from the filtered dataset."""
    if df.empty:
        return ["No transactions match the current filter selection."]

    stores = compute_store_rankings(df)
    cats = compute_category_analytics(df)
    prods = compute_product_analytics(df)
    daily = compute_daily_series(df)
    hourly = df.groupby("hour")["revenue"].sum()

    top_store = stores.iloc[0]
    bot_store = stores.iloc[-1]
    top_cat = cats.iloc[0]
    top_prod_rev = prods.iloc[0]
    top_prod_qty = prods.sort_values("units", ascending=False).iloc[0]
    peak_hour = int(hourly.idxmax())
    peak_hour_rev = int(hourly.max())
    best_day = daily.loc[daily["revenue"].idxmax()]

    insights = [
        f"**Top Store:** `{top_store['store_id']}` leads with **INR {top_store['revenue']:,.0f}** across {top_store['transactions']:,} transactions ({top_store['revenue_share_pct']:.2f}% of revenue).",
        f"**Lowest Store:** `{bot_store['store_id']}` recorded **INR {bot_store['revenue']:,.0f}** ({(top_store['revenue'] / max(bot_store['revenue'], 1)):.2f}x gap vs top store).",
        f"**Dominant Category:** **{top_cat['category']}** drives **{top_cat['revenue_share_pct']:.1f}%** of total revenue (INR {top_cat['revenue']:,.0f}).",
        f"**Top Revenue Product vs Top Volume Product:** **{top_prod_rev['product_name']}** leads revenue (INR {top_prod_rev['revenue']:,.0f}), while **{top_prod_qty['product_name']}** leads units sold ({top_prod_qty['units']:,} units).",
        f"**Peak Trading Window:** Hour **{peak_hour:02d}:00** generated the highest hourly revenue (INR {peak_hour_rev:,.0f}); best single day was **{best_day['date']}** (INR {best_day['revenue']:,.0f}).",
    ]
    return insights
