"""Smart Inventory Intelligence page."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.data_loader import load_transactions
from src.inventory_intelligence import compute_inventory_intelligence
from src.report_generator import df_to_csv_bytes
from src.ui_helpers import style_plotly_fig

df = load_transactions()

st.info(
    "**Data Transparency:** `retail_sales.csv` records transaction sales (`quantity`, `unit_price`) without warehouse "
    "`stock_on_hand` or supplier `lead_time` fields. Velocity, ABC tiers, and demand forecasts below are **actual observed metrics**; "
    "stockout/overstock risk columns use **clearly labeled simulated inventory parameters** configurable below.",
    icon=":material/inventory_2:",
)

with st.container(border=True):
    s1, s2, s3 = st.columns(3)
    with s1:
        cover_days = st.slider("Simulated assumed stock cover (days)", 1, 21, 7, key="inv_cover")
    with s2:
        lead_time = st.slider("Simulated supplier lead time (days)", 1, 10, 2, key="inv_lead")
    with s3:
        safety_factor = st.slider("Simulated safety stock multiplier", 1.0, 2.5, 1.25, 0.05, key="inv_safety")

inv_df = compute_inventory_intelligence(
    df,
    assumed_cover_days=cover_days,
    lead_time_days=lead_time,
    safety_factor=safety_factor,
)

fast_cnt = int((inv_df["velocity_tier"] == "Fast-Moving").sum())
slow_cnt = int((inv_df["velocity_tier"] == "Slow-Moving").sum())
class_a_cnt = int(inv_df["abc_class"].str.startswith("A").sum())
risk_cnt = int(inv_df["sim_inventory_status"].str.contains("Risk").sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Fast-moving SKUs (observed)", f"{fast_cnt}", border=True, height="stretch")
k2.metric("Slow-moving SKUs (observed)", f"{slow_cnt}", border=True, height="stretch")
k3.metric("Class-A value drivers", f"{class_a_cnt}", border=True, height="stretch")
k4.metric("Simulated risk SKUs", f"{risk_cnt}", border=True, height="stretch")

c_left, c_right = st.columns(2)
with c_left:
    with st.container(border=True):
        st.subheader("Product velocity vs total revenue (ABC tiers)")
        fig = px.scatter(
            inv_df,
            x="daily_units_avg",
            y="total_revenue",
            color="abc_class",
            symbol="velocity_tier",
            hover_name="product_name",
            size="unit_price",
        )
        fig.update_xaxes(title_text="Observed daily units sold")
        fig.update_yaxes(title_text="Total revenue (INR)")
        style_plotly_fig(fig, height=350)
        st.plotly_chart(fig, width="stretch", alt="Product daily unit velocity versus total revenue by ABC class")

with c_right:
    with st.container(border=True):
        st.subheader("7-day product demand projection (observed run-rate)")
        fig_bar = px.bar(
            inv_df.sort_values("sim_7d_demand_forecast", ascending=True),
            x="sim_7d_demand_forecast",
            y="product_name",
            orientation="h",
            color="velocity_tier",
        )
        fig_bar.update_xaxes(title_text="Projected 7-day units")
        fig_bar.update_yaxes(title_text="")
        style_plotly_fig(fig_bar, height=350)
        st.plotly_chart(fig_bar, width="stretch", alt="Projected 7-day unit demand by product")

with st.container(border=True):
    st.subheader("Inventory prioritization & stocking strategy table")
    st.dataframe(
        inv_df[
            [
                "product_id",
                "product_name",
                "category",
                "abc_class",
                "velocity_tier",
                "daily_units_avg",
                "total_revenue",
                "sim_7d_demand_forecast",
                "sim_assumed_stock_units",
                "sim_reorder_point_units",
                "sim_inventory_status",
                "recommended_strategy",
            ]
        ],
        width="stretch",
        hide_index=True,
        alt="Inventory intelligence matrix with ABC class, velocity tier, and simulated risk status",
    )
    st.download_button(
        "Download inventory analysis (CSV)",
        data=df_to_csv_bytes(inv_df),
        file_name="inventory_intelligence.csv",
        mime="text/csv",
    )
