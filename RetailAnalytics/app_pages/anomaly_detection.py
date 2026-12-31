"""Intelligent Anomaly Detection page."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.anomaly_detection import (
    detect_daily_alerts,
    detect_hourly_anomalies,
    detect_product_anomalies,
    detect_store_anomalies,
)
from src.data_loader import load_transactions
from src.report_generator import df_to_csv_bytes
from src.ui_helpers import style_plotly_fig

df = load_transactions()

with st.container(border=True):
    c1, c2 = st.columns(2)
    with c1:
        contamination = st.slider("Isolation Forest contamination", 0.01, 0.15, 0.05, 0.01, key="anom_contam")
    with c2:
        z_thresh = st.slider("Hourly Z-score threshold", 1.5, 3.5, 2.0, 0.1, key="anom_z")

store_anom = detect_store_anomalies(df, contamination=contamination)
hourly_anom = detect_hourly_anomalies(df, z_threshold=z_thresh)
daily_alerts = detect_daily_alerts(df, drop_pct_threshold=-1.0)
prod_anom = detect_product_anomalies(df)

flagged_stores = store_anom[store_anom["is_anomaly"]]
flagged_hours = hourly_anom[hourly_anom["is_anomaly"]] if not hourly_anom.empty else hourly_anom
flagged_prods = prod_anom[prod_anom["is_anomaly"]] if not prod_anom.empty else prod_anom
critical_count = int((store_anom["severity"] == "Critical").sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Flagged store outliers", f"{len(flagged_stores)} / {len(store_anom)}", border=True, height="stretch")
k2.metric("Critical severity stores", f"{critical_count}", border=True, height="stretch")
k3.metric("Anomalous hourly windows", f"{len(flagged_hours)}", border=True, height="stretch")
k4.metric("Product-day demand spikes/drops", f"{len(flagged_prods)}", border=True, height="stretch")

st.info(
    "Statistical and Isolation Forest anomalies represent **unusual observations** deviating from historical patterns, "
    "not automatic evidence of fraud or operational failure.",
    icon=":material/policy:",
)

# Hourly Anomaly Timeline
with st.container(border=True):
    st.subheader("Hourly revenue anomaly timeline")
    fig_h = go.Figure()
    normal_h = hourly_anom[~hourly_anom["is_anomaly"]]
    anom_h = hourly_anom[hourly_anom["is_anomaly"]]
    fig_h.add_trace(
        go.Scatter(x=hourly_anom["ds"], y=hourly_anom["revenue"], mode="lines", name="Hourly revenue", line=dict(width=2))
    )
    fig_h.add_trace(
        go.Scatter(
            x=anom_h["ds"],
            y=anom_h["revenue"],
            mode="markers",
            name="Flagged anomaly",
            marker=dict(size=10, color="#DC2626", symbol="diamond"),
            text=anom_h["direction"] + " (" + anom_h["severity"] + ")",
        )
    )
    fig_h.update_xaxes(title_text="Timestamp")
    fig_h.update_yaxes(title_text="Revenue (INR)")
    style_plotly_fig(fig_h, height=340)
    st.plotly_chart(fig_h, width="stretch", alt="Hourly revenue timeline highlighting flagged spikes and drops")

# Store Outlier Scatter & Daily Alerts
left, right = st.columns([3, 2])
with left:
    with st.container(border=True):
        st.subheader("Store multivariate anomaly map (Isolation Forest)")
        fig_s = px.scatter(
            store_anom,
            x="transactions",
            y="revenue",
            color="severity",
            hover_name="store_id",
            hover_data=["anomaly_score", "rev_zscore", "anomaly_type"],
            color_discrete_map={"Critical": "#DC2626", "High": "#EA580C", "Medium": "#CA8A04", "Low": "#0F9D8A"},
        )
        fig_s.update_xaxes(title_text="Transactions")
        fig_s.update_yaxes(title_text="Total revenue (INR)")
        style_plotly_fig(fig_s, height=340)
        st.plotly_chart(fig_s, width="stretch", alt="Store revenue versus transactions colored by anomaly severity")

with right:
    with st.container(border=True):
        st.subheader("Daily sales drop monitor")
        st.caption("Days with Day-over-Day decline >= 1.0% are highlighted; original Hadoop threshold was >= 10% (none >= 10%).")
        st.dataframe(
            daily_alerts,
            width="stretch",
            hide_index=True,
            height=300,
            alt="Daily revenue and day-over-day change percentages",
        )

# Detailed Flagged Store Anomalies Table + Export
with st.container(border=True):
    st.subheader("Flagged store anomalies & recommended actions")
    display_cols = [
        "store_id",
        "revenue",
        "transactions",
        "avg_txn_value",
        "rev_zscore",
        "anomaly_score",
        "severity",
        "anomaly_type",
        "explanation",
        "recommended_action",
    ]
    st.dataframe(
        flagged_stores[display_cols] if not flagged_stores.empty else store_anom[display_cols].head(10),
        width="stretch",
        hide_index=True,
        alt="Detailed anomaly scores, explanations, and recommended actions by store",
    )
    st.download_button(
        "Download full store anomaly report (CSV)",
        data=df_to_csv_bytes(store_anom),
        file_name="store_anomaly_report.csv",
        mime="text/csv",
    )
