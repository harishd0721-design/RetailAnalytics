"""Big Data Engineering Monitor (Hadoop HDFS & MapReduce) page."""

from __future__ import annotations

import streamlit as st

from src.big_data_monitor import inspect_pipeline_artifacts
from src.data_loader import load_mapreduce_results, load_transactions

df = load_transactions()
mr_df = load_mapreduce_results()
info = inspect_pipeline_artifacts(df, mr_df)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Raw dataset size", f"{info['csv_size_mb']} MB", border=True, height="stretch")
k2.metric("Records processed", f"{info['records_processed']:,}", border=True, height="stretch")
k3.metric("Aggregated MapReduce keys", f"{info['mr_keys_count']:,}", border=True, height="stretch")
k4.metric(
    "Hadoop vs CSV reconciliation",
    "100% Matched" if info["reconciled"] else "Mismatch",
    border=True,
    height="stretch",
)

with st.container(border=True):
    st.subheader("End-to-end Big Data & AI architecture")
    st.mermaid_chart(
        """
        flowchart LR
            A["retail_sales.csv<br/>(100,000 txns)"] --> B["Hadoop HDFS<br/>(/retail/input)"]
            B --> C["mapper.py<br/>(Emit Key|Name, Val)"]
            C --> D["Shuffle & Sort<br/>(Hadoop Streaming)"]
            D --> E["reducer.py<br/>(Sum Aggregations)"]
            E --> F["results.txt<br/>(278 Keys)"]
            A --> G["AI / ML Engine<br/>(Forecast + Isolation Forest)"]
            F --> H["Streamlit Cloud<br/>(RetailAnalytics AI)"]
            G --> H
        """,
        alt="End-to-end Big Data and AI pipeline architecture from retail_sales.csv through Hadoop HDFS and MapReduce to Streamlit",
    )

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.subheader("Hadoop MapReduce reconciliation")
        st.dataframe(
            info["reconciliation_df"],
            width="stretch",
            hide_index=True,
            alt="Exact reconciliation between Hadoop results.txt and retail_sales.csv",
        )
        st.subheader("Hadoop cluster runtime telemetry")
        st.info(
            "**Recorded in repository (`streaming.args`):**\n"
            f"- Input path: `/retail/input`\n"
            f"- Output path: `/retail/output-20261227-215641`\n\n"
            "**Unavailable telemetry (not fabricated):** Live HDFS NameNode/DataNode memory, YARN container CPU, "
            "and MapReduce job execution duration are not stored in the repository and are unavailable in cloud mode.",
            icon=":material/info:",
        )

with right:
    with st.container(border=True):
        st.subheader("Pipeline stage breakdown")
        st.markdown(
            "1. **Ingestion (`generate_dataset.py` -> `retail_sales.csv`):** 100,000 retail transactions across 200 stores and 20 SKUs.\n"
            "2. **HDFS Storage (`/retail/input`):** Distributed block storage for fault-tolerant batch reads.\n"
            "3. **Map (`mapper.py`):** Validates 8-column CSV rows, filters invalid quantities/prices, emits `STORE|`, `PRODUCT|`, `CATEGORY|`, `HOUR|`, `DAY|`, and `TOTAL|` keys.\n"
            "4. **Shuffle & Sort:** Hadoop Streaming groups identical keys and sorts them lexicographically.\n"
            "5. **Reduce (`reducer.py`):** Streams sorted keys and sums integer values into `results.txt`.\n"
            "6. **AI & BI Layer:** Precomputed Hadoop outputs + cached pandas/scikit-learn models power Streamlit Cloud without requiring a live Hadoop cluster."
        )

with st.expander("Inspect Hadoop Streaming scripts (mapper.py, reducer.py, streaming.args)", on_change="rerun") as exp:
    if exp.open:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**`mapper.py`**")
            st.code(info["mapper_code"], language="python")
        with c2:
            st.markdown("**`reducer.py`**")
            st.code(info["reducer_code"], language="python")
            st.markdown("**`streaming.args`**")
            st.code("\n".join(info["streaming_args"]), language="text")
