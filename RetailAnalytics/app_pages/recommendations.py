"""Smart Business Recommendation Engine page."""

from __future__ import annotations

import streamlit as st

from src.data_loader import load_transactions
from src.recommendations import generate_recommendations
from src.report_generator import df_to_csv_bytes

df = load_transactions()
recs = generate_recommendations(df)

priority_filter = st.pills(
    "Filter by priority",
    ["High", "Medium", "Low"],
    selection_mode="multi",
    default=["High", "Medium", "Low"],
    key="rec_priority_filter",
)

filtered_recs = recs[recs["Priority"].isin(priority_filter)] if priority_filter else recs

badge_color = {"High": "red", "Medium": "orange", "Low": "blue"}

for _, row in filtered_recs.iterrows():
    with st.container(border=True):
        top = st.container(horizontal=True, vertical_alignment="center")
        with top:
            st.badge(row["Priority"], color=badge_color.get(row["Priority"], "gray"))
            st.badge(row["Category"], color="violet")
            st.markdown(f"**{row['Title']}**")
        st.markdown(f"**Recommended Action:** {row['Action']}")
        st.caption(f"Supporting Data Evidence: {row['Evidence']}")

st.download_button(
    "Download recommendations (CSV)",
    data=df_to_csv_bytes(filtered_recs),
    file_name="business_recommendations.csv",
    mime="text/csv",
)
