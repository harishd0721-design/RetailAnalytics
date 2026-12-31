"""AI-Powered Sales Forecasting page."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.config import format_inr
from src.data_loader import load_transactions
from src.forecasting import run_sales_forecast
from src.report_generator import df_to_csv_bytes
from src.ui_helpers import style_plotly_fig

df = load_transactions()

stores_list = ["All Stores"] + sorted(df["store_id"].unique().tolist())
products_list = ["All Products"] + sorted(df["product_name"].unique().tolist())

with st.container(border=True):
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        horizon_label = st.segmented_control(
            "Forecast horizon",
            ["7 days", "15 days", "30 days"],
            default="7 days",
            required=True,
            key="fc_horizon",
        )
    with c2:
        selected_store = st.selectbox("Store scope", stores_list, index=0, key="fc_store")
    with c3:
        selected_product = st.selectbox("Product scope", products_list, index=0, key="fc_product")

horizon_days = int(horizon_label.split()[0])

@st.cache_data(ttl="1h", max_entries=24, show_spinner="Training time-validated forecasting models...")
def _cached_forecast(horizon: int, store: str, product: str) -> dict:
    return run_sales_forecast(df, horizon_days=horizon, store_id=store, product_name=product)

res = _cached_forecast(horizon_days, selected_store, selected_product)

if res["status"] != "ok":
    st.warning(res["message"], title="Insufficient historical coverage", icon=":material/info:")
    st.stop()

metrics_df = res["metrics_df"]
actual_daily = res["actual_daily"]
fc_daily = res["forecast_daily"]
val_df = res["validation_df"]
hourly_profile = res["hourly_profile"]

best_row = metrics_df.iloc[0]
total_fc_rev = float(fc_daily["predicted_revenue"].sum())
lo_80 = float(fc_daily["lower_80"].sum())
hi_80 = float(fc_daily["upper_80"].sum())

# KPI summary
k1, k2, k3, k4 = st.columns(4)
k1.metric("Selected best ML model", res["best_model"], border=True, height="stretch")
k2.metric(
    f"Projected {horizon_days}d revenue",
    format_inr(total_fc_rev, compact=True),
    help=f"80% interval: {format_inr(lo_80)} to {format_inr(hi_80)}",
    border=True,
    height="stretch",
)
k3.metric("Holdout RMSE (hourly)", f"INR {best_row['Hourly RMSE (INR)']:,.2f}", border=True, height="stretch")
k4.metric("Holdout MAE (hourly)", f"INR {best_row['Hourly MAE (INR)']:,.2f}", border=True, height="stretch")

# Actual vs Forecasted Daily Chart with 80% / 95% Prediction Intervals
with st.container(border=True):
    st.subheader(f"Observed vs {horizon_days}-day revenue forecast ({res['scope']})")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=actual_daily["date"].astype(str),
            y=actual_daily["actual_revenue"],
            mode="lines+markers",
            name="Actual observed revenue",
            line=dict(width=3),
        )
    )
    # 95% interval band
    fc_dates = fc_daily["date"].astype(str).tolist()
    fig.add_trace(
        go.Scatter(
            x=fc_dates + fc_dates[::-1],
            y=fc_daily["upper_95"].tolist() + fc_daily["lower_95"].tolist()[::-1],
            fill="toself",
            fillcolor="rgba(79, 70, 229, 0.12)",
            line=dict(color="rgba(255,255,255,0)"),
            name="95% prediction interval",
        )
    )
    # 80% interval band
    fig.add_trace(
        go.Scatter(
            x=fc_dates + fc_dates[::-1],
            y=fc_daily["upper_80"].tolist() + fc_daily["lower_80"].tolist()[::-1],
            fill="toself",
            fillcolor="rgba(79, 70, 229, 0.22)",
            line=dict(color="rgba(255,255,255,0)"),
            name="80% prediction interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=fc_daily["predicted_revenue"],
            mode="lines+markers",
            name=f"Forecast ({res['best_model']})",
            line=dict(width=3, dash="dash"),
        )
    )
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Daily revenue (INR)")
    style_plotly_fig(fig, height=390)
    st.plotly_chart(fig, width="stretch", alt="Actual observed revenue and multi-day ML forecast with prediction intervals")

# Validation & Model Comparison
v_left, v_right = st.columns([2, 3])
with v_left:
    with st.container(border=True):
        st.subheader("Model validation vs baseline")
        st.caption(f"Chronological split: {res['train_hours']}h train / {res['test_hours']}h holdout test (no future leakage).")
        st.dataframe(metrics_df, width="stretch", hide_index=True, alt="Forecasting model MAE and RMSE comparison")

with v_right:
    with st.container(border=True):
        st.subheader("Holdout validation: actual vs predicted (hourly)")
        fig_val = go.Figure()
        fig_val.add_trace(go.Scatter(x=val_df["ds"], y=val_df["actual_revenue"], mode="lines", name="Actual"))
        fig_val.add_trace(go.Scatter(x=val_df["ds"], y=val_df["best_ml_pred"], mode="lines", name=res["best_model"]))
        fig_val.add_trace(go.Scatter(x=val_df["ds"], y=val_df["baseline_pred"], mode="lines", name="24h Baseline", line=dict(dash="dot")))
        fig_val.update_xaxes(title_text="Timestamp")
        fig_val.update_yaxes(title_text="Hourly revenue (INR)")
        style_plotly_fig(fig_val, height=320)
        st.plotly_chart(fig_val, width="stretch", alt="Holdout validation comparing actual hourly revenue against ML and baseline")

# Peak Demand Hours & Limitations
p_left, p_right = st.columns(2)
with p_left:
    with st.container(border=True):
        st.subheader("Intraday demand pattern & peak hours")
        peak_str = ", ".join(f"{h:02d}:00" for h in res["peak_hours"])
        st.markdown(f"**Identified high-demand hours:** {peak_str}")
        fig_hr = go.Figure(
            go.Bar(x=hourly_profile["hour"], y=hourly_profile["avg_hourly_revenue"], name="Avg hourly revenue")
        )
        fig_hr.update_xaxes(title_text="Hour of day (0-23)")
        fig_hr.update_yaxes(title_text="Avg revenue (INR)")
        style_plotly_fig(fig_hr, height=280)
        st.plotly_chart(fig_hr, width="stretch", alt="Average hourly revenue profile identifying peak trading hours")

with p_right:
    with st.container(border=True):
        st.subheader("Model limitations & uncertainty")
        st.info(
            f"- **Historical Window:** Only **{res['history_days']} days** (168 hours) of data exist in `retail_sales.csv`. "
            "While intraday (24h) patterns are captured, multi-week, monthly, or holiday seasonality cannot be learned.\n"
            "- **Extrapolation Risk:** 15-day and 30-day forecasts rely on iterative multi-step prediction; uncertainty intervals widen over longer horizons.\n"
            "- **Granularity:** Sparse store+product combinations may have zero-inflated hourly series, reducing tree/linear model accuracy.",
            icon=":material/info:",
        )
        st.download_button(
            "Download forecast table (CSV)",
            data=df_to_csv_bytes(fc_daily),
            file_name=f"sales_forecast_{horizon_days}d.csv",
            mime="text/csv",
            width="stretch",
        )
