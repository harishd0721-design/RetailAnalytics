"""Data Quality Monitoring & Automated Report Generation page."""

from __future__ import annotations

import streamlit as st

from src.analytics import (
    compute_category_analytics,
    compute_kpis,
    compute_product_analytics,
    compute_store_rankings,
)
from src.anomaly_detection import detect_store_anomalies
from src.data_loader import load_transactions
from src.data_quality import run_data_quality_audit
from src.forecasting import run_sales_forecast
from src.inventory_intelligence import compute_inventory_intelligence
from src.recommendations import generate_recommendations
from src.report_generator import (
    build_excel_workbook,
    build_executive_pdf,
    df_to_csv_bytes,
)

df = load_transactions()
audit = run_data_quality_audit(df)

st.subheader("Data quality audit", icon=":material/verified:")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Overall quality status", audit["status"], border=True, height="stretch")
k2.metric("Dataset completeness", f"{audit['completeness_pct']:.2f}%", border=True, height="stretch")
k3.metric("Missing / null cells", f"{audit['total_nulls']}", border=True, height="stretch")
k4.metric("Duplicate / invalid rows", f"{audit['exact_dupes'] + audit['invalid_qty'] + audit['invalid_price']}", border=True, height="stretch")

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.markdown("**Validation checks**")
        st.dataframe(audit["checks_df"], width="stretch", hide_index=True, alt="Data quality validation checklist")
with c2:
    with st.container(border=True):
        st.markdown("**Schema & data type audit**")
        st.dataframe(audit["dtype_df"], width="stretch", hide_index=True, alt="Column data types and unique value counts")

st.download_button(
    "Download data quality validation report (CSV)",
    data=df_to_csv_bytes(audit["checks_df"]),
    file_name="data_quality_report.csv",
    mime="text/csv",
)

st.subheader("Automated executive report center", icon=":material/description:")
with st.container(border=True):
    st.markdown(
        "Generate and download multi-format analytical reports containing actual KPIs, store/product rankings, "
        "ML forecasting metrics, anomaly findings, inventory intelligence, and business recommendations."
    )
    kpis = compute_kpis(df)
    stores_df = compute_store_rankings(df)
    prods_df = compute_product_analytics(df)
    cats_df = compute_category_analytics(df)
    anom_df = detect_store_anomalies(df)
    inv_df = compute_inventory_intelligence(df)
    recs_df = generate_recommendations(df)
    fc_res = run_sales_forecast(df, horizon_days=7)
    fc_metrics = fc_res.get("metrics_df") if fc_res.get("status") == "ok" else None
    fc_daily = fc_res.get("forecast_daily") if fc_res.get("status") == "ok" else None

    excel_sheets = {
        "Store_Performance": stores_df,
        "Product_Performance": prods_df,
        "Category_Summary": cats_df,
        "Anomaly_Detection": anom_df,
        "Inventory_Intelligence": inv_df,
        "Recommendations": recs_df,
        "Data_Quality": audit["checks_df"],
    }
    if fc_daily is not None:
        excel_sheets["Forecast_7D"] = fc_daily

    pdf_bytes = build_executive_pdf(
        kpis=kpis,
        top_stores=stores_df,
        categories=cats_df,
        recommendations=recs_df,
        forecast_metrics=fc_metrics,
        anomaly_count=int(anom_df["is_anomaly"].sum()) if not anom_df.empty else 0,
    )
    excel_bytes = build_excel_workbook(excel_sheets)

    b1, b2, b3 = st.columns(3)
    b1.download_button(
        "Download Executive PDF Report",
        data=pdf_bytes,
        file_name="RetailAnalytics_AI_Executive_Report.pdf",
        mime="application/pdf",
        type="primary",
        width="stretch",
    )
    b2.download_button(
        "Download Full Excel Workbook (.xlsx)",
        data=excel_bytes,
        file_name="RetailAnalytics_AI_Full_Workbook.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
    b3.download_button(
        "Download Store Performance (CSV)",
        data=df_to_csv_bytes(stores_df),
        file_name="store_performance_report.csv",
        mime="text/csv",
        width="stretch",
    )
