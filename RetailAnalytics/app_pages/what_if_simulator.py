"""What-If Business Scenario Simulator page."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.config import format_inr
from src.data_loader import load_transactions
from src.simulator import simulate_scenario
from src.ui_helpers import style_plotly_fig

df = load_transactions()
categories = ["All Categories"] + sorted(df["category"].unique().tolist())

st.info(
    "**Simulation Disclaimer:** Scenario outputs below are deterministic sensitivity estimates based on your chosen "
    "assumptions. They are **not** guaranteed future outcomes.",
    icon=":material/science:",
)

with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        cat_scope = st.selectbox("Category scope", categories, index=0, key="sim_cat")
        price_chg = st.slider("Product price change (%)", -30.0, 30.0, 0.0, 1.0, key="sim_price")
    with c2:
        discount = st.slider("Promotional discount (%)", 0.0, 40.0, 0.0, 1.0, key="sim_disc")
        demand_chg = st.slider("Expected demand change (%)", -40.0, 50.0, 10.0, 1.0, key="sim_demand")
    with c3:
        vol_mult = st.slider("Estimated sales volume multiplier", 0.5, 2.0, 1.0, 0.05, key="sim_vol")
        base_total = float(df["revenue"].sum() if cat_scope == "All Categories" else df[df["category"] == cat_scope]["revenue"].sum())
        target_rev = st.number_input(
            "Revenue target (INR)",
            min_value=0.0,
            value=round(base_total * 1.10, 0),
            step=1_000_000.0,
            key="sim_target",
        )

res = simulate_scenario(
    df,
    price_change_pct=price_chg,
    discount_pct=discount,
    demand_change_pct=demand_chg,
    volume_multiplier=vol_mult,
    target_revenue=target_rev,
    category_filter=cat_scope,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Baseline revenue (observed)", format_inr(res["baseline_revenue"], compact=True), border=True, height="stretch")
k2.metric(
    "Simulated revenue",
    format_inr(res["simulated_revenue"], compact=True),
    delta=f"{res['revenue_delta_pct']:+.2f}%",
    border=True,
    height="stretch",
)
k3.metric(
    "Simulated units",
    f"{res['simulated_units']:,}",
    delta=f"{res['simulated_units'] - res['baseline_units']:+,}",
    border=True,
    height="stretch",
)
k4.metric(
    "Gap to target",
    format_inr(res["target_gap"], compact=True),
    delta="On Target" if res["target_gap"] >= 0 else "Below Target",
    border=True,
    height="stretch",
)

left, right = st.columns([3, 2])
with left:
    with st.container(border=True):
        st.subheader("Before vs after category revenue comparison")
        cat_comp = res["category_comparison"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=cat_comp["category"], y=cat_comp["baseline_revenue"], name="Baseline (Observed)"))
        fig.add_trace(go.Bar(x=cat_comp["category"], y=cat_comp["simulated_revenue"], name="Simulated"))
        fig.update_layout(barmode="group")
        fig.update_yaxes(title_text="Revenue (INR)")
        style_plotly_fig(fig, height=340)
        st.plotly_chart(fig, width="stretch", alt="Baseline versus simulated revenue by category")

with right:
    with st.container(border=True):
        st.subheader("Opportunities, risks & assumptions")
        st.markdown("**Explicit Simulation Assumptions**")
        st.markdown(
            f"- Effective price factor: **{res['effective_price_factor']:.3f}x**\n"
            f"- Effective volume factor: **{res['effective_volume_factor']:.3f}x**\n"
            f"- Scope: **{res['scope']}**"
        )
        st.markdown("**Opportunities**")
        for op in res["opportunities"]:
            st.markdown(f"- :green[{op}]")
        st.markdown("**Risks**")
        for rk in res["risks"]:
            st.markdown(f"- :orange[{rk}]")
