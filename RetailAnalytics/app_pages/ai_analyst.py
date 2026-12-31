"""AI Business Analyst conversational assistant page."""

from __future__ import annotations

import streamlit as st

from src.ai_analyst import SUGGESTED_QUESTIONS, answer_business_question
from src.data_loader import load_transactions

df = load_transactions()

if "ai_chat_history" not in st.session_state:
    st.session_state["ai_chat_history"] = [
        {
            "role": "assistant",
            "content": (
                "Hello! I am the **RetailAnalytics AI Business Analyst**. Every answer I provide is grounded directly "
                "in the 100,000-transaction dataset, Hadoop MapReduce aggregates, forecasting models, and anomaly detector. "
                "Select a quick question below or type your own."
            ),
            "evidence_df": None,
            "caption": None,
        }
    ]

with st.container(border=True):
    st.markdown("**Quick executive questions**")
    cols = st.columns(2)
    for idx, q in enumerate(SUGGESTED_QUESTIONS):
        if cols[idx % 2].button(q, key=f"quick_q_{idx}", width="stretch"):
            st.session_state["ai_pending_prompt"] = q

for msg in st.session_state["ai_chat_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("evidence_df") is not None and not msg["evidence_df"].empty:
            if msg.get("caption"):
                st.caption(msg["caption"])
            st.dataframe(msg["evidence_df"], width="stretch", hide_index=True, alt="Supporting numerical evidence")

user_prompt = st.chat_input("Ask about stores, products, categories, forecasts, anomalies, or strategy...")
prompt_to_run = st.session_state.pop("ai_pending_prompt", None) or user_prompt

if prompt_to_run:
    st.session_state["ai_chat_history"].append(
        {"role": "user", "content": prompt_to_run, "evidence_df": None, "caption": None}
    )
    with st.chat_message("user"):
        st.markdown(prompt_to_run)

    result = answer_business_question(prompt_to_run, df)
    st.session_state["ai_chat_history"].append(
        {
            "role": "assistant",
            "content": result["answer"],
            "evidence_df": result["evidence_df"],
            "caption": result["caption"],
        }
    )
    with st.chat_message("assistant"):
        st.markdown(result["answer"])
        if result["evidence_df"] is not None and not result["evidence_df"].empty:
            st.caption(result["caption"])
            st.dataframe(result["evidence_df"], width="stretch", hide_index=True, alt="Supporting numerical evidence")
