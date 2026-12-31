"""Executive BI Dashboard page."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics import (
    compute_category_analytics,
    compute_daily_series,
    compute_day_hour_heatmap,
    compute_kpis,
    compute_product_analytics,
    compute_store_category_heatmap,
    compute_store_rankings,
    filter_transactions,
    generate_executive_insights,
)
from src.config import format_inr
from src.data_loader import load_transactions
from src.report_generator import df_to_csv_bytes
from src.ui_helpers import style_plotly_fig

df = load_transactions()

min_date = df["date"].min()
max_date = df["date"].max()
all_stores = sorted(df["store_id"].unique().tolist())
all_categories = sorted(df["category"].unique().tolist())
all_products = sorted(df["product_name"].unique().tolist())


def _reset_filters() -> None:
    st.session_state["exec_date_range"] = (min_date, max_date)
    st.session_state["exec_categories"] = []
    st.session_state["exec_stores"] = []
    st.session_state["exec_products"] = []


# Filter toolbar
with st.container(border=True):
    f1, f2, f3, f4, f5 = st.columns([2, 2, 2, 2, 1], vertical_alignment="bottom")
    with f1:
        date_val = st.date_input(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="exec_date_range",
        )
    with f2:
        selected_cats = st.multiselect(
            "Categories",
            options=all_categories,
            default=[],
            placeholder="All categories",
            key="exec_categories",
        )
    with f3:
        selected_stores = st.multiselect(
            "Stores",
            options=all_stores,
            default=[],
            placeholder="All 200 stores",
            key="exec_stores",
        )
    with f4:
        selected_products = st.multiselect(
            "Products",
            options=all_products,
            default=[],
            placeholder="All 20 products",
            key="exec_products",
        )
    with f5:
        st.button("Reset", icon=":material/restart_alt:", on_click=_reset_filters, width="stretch")

date_range = date_val if isinstance(date_val, tuple) and len(date_val) == 2 else (min_date, max_date)
filtered = filter_transactions(
    df,
    date_range=date_range,
    stores=selected_stores or None,
    categories=selected_cats or None,
    products=selected_products or None,
)

if filtered.empty:
    st.warning("No transactions match the selected filters. Adjust or reset the filters above.", icon=":material/filter_alt_off:")
    st.stop()

kpis = compute_kpis(filtered, full_df=df)
daily = compute_daily_series(filtered)
stores_df = compute_store_rankings(filtered)
cats_df = compute_category_analytics(filtered)
prods_df = compute_product_analytics(filtered)

# KPI Row
rev_spark = daily["revenue"].tolist() if len(daily) > 1 else None
txn_spark = daily["transactions"].tolist() if len(daily) > 1 else None
rev_delta = f"{kpis['rev_growth_pct']:+.2f}%" if kpis["rev_growth_pct"] is not None else None
txn_delta = f"{kpis['txn_growth_pct']:+.2f}%" if kpis["txn_growth_pct"] is not None else None
atv_delta = f"{kpis['atv_growth_pct']:+.2f}%" if kpis["atv_growth_pct"] is not None else None

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Total revenue",
    format_inr(kpis["total_revenue"], compact=True),
    delta=rev_delta,
    delta_description=str(kpis["comparison_label"]),
    help=f"Exact observed revenue: INR {kpis['total_revenue']:,.0f}",
    chart_data=rev_spark,
    border=True,
    height="stretch",
)
k2.metric(
    "Transactions",
    f"{kpis['transactions']:,}",
    delta=txn_delta,
    delta_description=str(kpis["comparison_label"]),
    chart_data=txn_spark,
    chart_type="bar",
    border=True,
    height="stretch",
)
k3.metric(
    "Avg transaction value",
    f"INR {kpis['avg_txn_value']:,.2f}",
    delta=atv_delta,
    delta_description=str(kpis["comparison_label"]),
    border=True,
    height="stretch",
)
k4.metric(
    "Active stores",
    f"{kpis['stores']:,}",
    help="Distinct stores with transactions in current selection",
    border=True,
    height="stretch",
)
k5.metric(
    "Total units sold",
    f"{kpis['total_units']:,}",
    help=f"Across {kpis['products']} distinct products",
    border=True,
    height="stretch",
)

# Executive Insights
with st.container(border=True):
    st.subheader("Executive business insights", icon=":material/insights:")
    for item in generate_executive_insights(filtered):
        st.markdown(f"- {item}")

# Charts Row 1: Daily Trend & Category Breakdown
c_left, c_right = st.columns([3, 2])
with c_left:
    with st.container(border=True):
        st.subheader("Daily revenue & transaction trend")
        fig_daily = go.Figure()
        fig_daily.add_trace(
            go.Scatter(
                x=daily["date"].astype(str),
                y=daily["revenue"],
                mode="lines+markers",
                name="Revenue (INR)",
                line=dict(width=3),
            )
        )
        fig_daily.update_yaxes(title_text="Revenue (INR)")
        fig_daily.update_xaxes(title_text="Date")
        style_plotly_fig(fig_daily, height=340)
        st.plotly_chart(fig_daily, width="stretch", alt="Daily revenue trend across selected dates")

with c_right:
    with st.container(border=True):
        st.subheader("Category revenue share")
        fig_cat = px.bar(
            cats_df,
            x="revenue",
            y="category",
            orientation="h",
            text=cats_df["revenue_share_pct"].map(lambda x: f"{x:.1f}%"),
            color="category",
        )
        fig_cat.update_layout(showlegend=False, yaxis={"categoryorder": "total ascending"})
        fig_cat.update_xaxes(title_text="Revenue (INR)")
        fig_cat.update_yaxes(title_text="")
        style_plotly_fig(fig_cat, height=340)
        st.plotly_chart(fig_cat, width="stretch", alt="Category revenue breakdown showing Electronics leading")

# Charts Row 2: Store Rankings & Product Analytics
s_left, s_right = st.columns(2)
with s_left:
    with st.container(border=True):
        st.subheader("Top 10 vs bottom 10 stores")
        view_mode = st.segmented_control(
            "Store ranking view",
            ["Top 10 stores", "Bottom 10 stores", "All stores table"],
            default="Top 10 stores",
            label_visibility="collapsed",
            key="exec_store_view",
        )
        if view_mode == "All stores table":
            st.dataframe(
                stores_df,
                width="stretch",
                hide_index=True,
                height=320,
                alt="Complete store performance ranking table",
            )
        else:
            subset = stores_df.head(10) if view_mode == "Top 10 stores" else stores_df.tail(10).sort_values("revenue")
            fig_st = px.bar(
                subset,
                x="store_id",
                y="revenue",
                text_auto=".3s",
            )
            fig_st.update_xaxes(title_text="Store ID")
            fig_st.update_yaxes(title_text="Revenue (INR)")
            style_plotly_fig(fig_st, height=320)
            st.plotly_chart(fig_st, width="stretch", alt=f"{view_mode} by observed revenue")

with s_right:
    with st.container(border=True):
        st.subheader("Product revenue vs units sold")
        top_labels = prods_df["product_name"].where(prods_df["revenue"] >= prods_df["revenue"].nlargest(6).min(), "")
        fig_prod = px.scatter(
            prods_df,
            x="units",
            y="revenue",
            size="unit_price",
            color="category",
            hover_name="product_name",
            hover_data={"unit_price": ":,.0f", "revenue": ":,.0f", "units": ":,"},
            text=top_labels,
        )
        fig_prod.update_traces(textposition="top center")
        fig_prod.update_xaxes(title_text="Units sold")
        fig_prod.update_yaxes(title_text="Revenue (INR)", range=[-2e7, float(prods_df["revenue"].max()) * 1.16])
        style_plotly_fig(fig_prod, height=360)
        st.plotly_chart(fig_prod, width="stretch", alt="Product revenue versus units sold colored by category")

# Heatmaps Row
h_left, h_right = st.columns(2)
with h_left:
    with st.container(border=True):
        st.subheader("Day × hour revenue heatmap")
        hm_dh = compute_day_hour_heatmap(filtered)
        if not hm_dh.empty:
            fig_hm1 = px.imshow(
                hm_dh,
                labels=dict(x="Hour of day", y="Date", color="Revenue (INR)"),
                aspect="auto",
                color_continuous_scale="Purp",
            )
            style_plotly_fig(fig_hm1, height=330)
            st.plotly_chart(fig_hm1, width="stretch", alt="Heatmap of revenue by date and hour of day")

with h_right:
    with st.container(border=True):
        st.subheader("Top 15 stores × category revenue heatmap")
        hm_sc = compute_store_category_heatmap(filtered, top_n=15)
        if not hm_sc.empty:
            fig_hm2 = px.imshow(
                hm_sc,
                labels=dict(x="Category", y="Store ID", color="Revenue (INR)"),
                aspect="auto",
                color_continuous_scale="Teal",
            )
            style_plotly_fig(fig_hm2, height=330)
            st.plotly_chart(fig_hm2, width="stretch", alt="Heatmap of top 15 stores against product categories")

# Downloadable Analytical Data
with st.container(border=True):
    st.subheader("Download analytical tables", icon=":material/download:")
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        "Store rankings (CSV)",
        data=df_to_csv_bytes(stores_df),
        file_name="store_rankings.csv",
        mime="text/csv",
        width="stretch",
    )
    d2.download_button(
        "Product analytics (CSV)",
        data=df_to_csv_bytes(prods_df),
        file_name="product_analytics.csv",
        mime="text/csv",
        width="stretch",
    )
    d3.download_button(
        "Category analytics (CSV)",
        data=df_to_csv_bytes(cats_df),
        file_name="category_analytics.csv",
        mime="text/csv",
        width="stretch",
    )
    d4.download_button(
        "Daily sales (CSV)",
        data=df_to_csv_bytes(daily),
        file_name="daily_sales_filtered.csv",
        mime="text/csv",
        width="stretch",
    )
