"""Market Basket Analysis page."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.data_loader import load_transactions
from src.market_basket import check_basket_granularity, compute_store_hour_cooccurrence
from src.report_generator import df_to_csv_bytes
from src.ui_helpers import style_plotly_fig

df = load_transactions()
granularity = check_basket_granularity(df)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total transaction rows", f"{granularity['total_rows']:,}", border=True, height="stretch")
k2.metric("Unique transaction IDs", f"{granularity['unique_transactions']:,}", border=True, height="stretch")
k3.metric("Multi-item baskets", f"{granularity['multi_item_baskets']:,}", border=True, height="stretch")
k4.metric("Max items per receipt", f"{granularity['max_items_per_txn']}", border=True, height="stretch")

if not granularity["has_baskets"]:
    st.warning(
        granularity["explanation"],
        title="Formal Apriori / FP-Growth Market Basket Analysis Unavailable",
        icon=":material/info:",
    )

with st.container(border=True):
    st.subheader("Exploratory store-hour co-occurrence analysis")
    st.caption(
        "Disclaimer: Because customer receipt baskets are absent, the table below measures **store-hour co-occurrence** "
        "(products purchased in the same store within the same 1-hour window). It is **not** customer-level basket association."
    )
    top_n = st.slider("Top co-occurring pairs to display", 5, 30, 15, key="mba_topn")
    co_df = compute_store_hour_cooccurrence(df, top_n=top_n)

    if not co_df.empty:
        co_df["Pair"] = co_df["Product A"] + " + " + co_df["Product B"]
        fig = px.bar(
            co_df.sort_values("Co-occurring Store-Hours", ascending=True),
            x="Co-occurring Store-Hours",
            y="Pair",
            orientation="h",
            color="Window Lift",
            color_continuous_scale="Teal",
        )
        fig.update_yaxes(title_text="")
        style_plotly_fig(fig, height=380)
        st.plotly_chart(fig, width="stretch", alt="Top product pairs co-occurring in the same store-hour window")
        st.dataframe(co_df.drop(columns=["Pair"]), width="stretch", hide_index=True, alt="Exploratory store-hour co-occurrence metrics")
        st.download_button(
            "Download exploratory co-occurrence table (CSV)",
            data=df_to_csv_bytes(co_df.drop(columns=["Pair"])),
            file_name="exploratory_store_hour_cooccurrence.csv",
            mime="text/csv",
        )
