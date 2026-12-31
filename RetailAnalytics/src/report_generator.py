"""Automated report generation in CSV, multi-sheet Excel (.xlsx), and PDF (.pdf)."""

from __future__ import annotations

from io import BytesIO
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def build_excel_workbook(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Create a multi-sheet Excel (.xlsx) workbook in memory using openpyxl."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            safe_name = name[:31]  # Excel sheet name limit
            frame.to_excel(writer, sheet_name=safe_name, index=False)
    buf.seek(0)
    return buf.getvalue()


def build_executive_pdf(
    kpis: dict,
    top_stores: pd.DataFrame,
    categories: pd.DataFrame,
    recommendations: pd.DataFrame,
    forecast_metrics: pd.DataFrame | None = None,
    anomaly_count: int = 0,
) -> bytes:
    """Generate a formatted executive summary PDF using reportlab."""
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("RetailAnalytics AI — Executive Intelligence Report", styles["Title"]))
    elements.append(Paragraph("Big Data Analytics (Hadoop HDFS & MapReduce) + AI/ML Decision Support", styles["Normal"]))
    elements.append(Spacer(1, 12))

    # KPI Summary
    elements.append(Paragraph("1. Executive Key Performance Indicators", styles["Heading2"]))
    kpi_data = [
        ["Metric", "Observed Value"],
        ["Total Revenue", f"INR {kpis['total_revenue']:,.0f}"],
        ["Total Transactions", f"{kpis['transactions']:,}"],
        ["Active Stores", f"{kpis['stores']:,}"],
        ["Average Transaction Value", f"INR {kpis['avg_txn_value']:,.2f}"],
        ["Total Units Sold", f"{kpis['total_units']:,}"],
        ["Flagged Store Anomalies", f"{anomaly_count}"],
    ]
    t_kpi = Table(kpi_data, colWidths=[220, 260])
    t_kpi.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4F46E5")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
            ]
        )
    )
    elements.append(t_kpi)
    elements.append(Spacer(1, 14))

    # Category Summary
    if not categories.empty:
        elements.append(Paragraph("2. Category Revenue Breakdown", styles["Heading2"]))
        cat_rows = [["Category", "Revenue (INR)", "Units", "Share (%)"]]
        for _, r in categories.iterrows():
            cat_rows.append([str(r["category"]), f"{r['revenue']:,.0f}", f"{r['units']:,}", f"{r['revenue_share_pct']:.2f}%"])
        t_cat = Table(cat_rows, colWidths=[140, 140, 100, 100])
        t_cat.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ]
            )
        )
        elements.append(t_cat)
        elements.append(Spacer(1, 14))

    # Top 5 Stores
    if not top_stores.empty:
        elements.append(Paragraph("3. Top 5 Stores by Revenue", styles["Heading2"]))
        st_rows = [["Rank", "Store ID", "Revenue (INR)", "Transactions", "Avg Ticket (INR)"]]
        for _, r in top_stores.head(5).iterrows():
            st_rows.append([str(r["rank"]), str(r["store_id"]), f"{r['revenue']:,.0f}", f"{r['transactions']:,}", f"{r['avg_txn_value']:,.2f}"])
        t_st = Table(st_rows, colWidths=[50, 80, 130, 100, 120])
        t_st.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ]
            )
        )
        elements.append(t_st)
        elements.append(Spacer(1, 14))

    # Forecast Model Validation
    if forecast_metrics is not None and not forecast_metrics.empty:
        elements.append(Paragraph("4. Sales Forecasting Model Validation (Holdout)", styles["Heading2"]))
        fc_rows = [["Model", "Hourly MAE (INR)", "Hourly RMSE (INR)", "Beats Baseline"]]
        for _, r in forecast_metrics.iterrows():
            fc_rows.append([str(r["Model"]), f"{r['Hourly MAE (INR)']:,.2f}", f"{r['Hourly RMSE (INR)']:,.2f}", str(r["Beats Baseline"])])
        t_fc = Table(fc_rows, colWidths=[180, 110, 110, 80])
        t_fc.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ]
            )
        )
        elements.append(t_fc)
        elements.append(Spacer(1, 14))

    # Top Recommendations
    if not recommendations.empty:
        elements.append(Paragraph("5. Prioritized Business Recommendations", styles["Heading2"]))
        for _, r in recommendations.head(5).iterrows():
            elements.append(
                Paragraph(
                    f"<b>[{r['Priority']}] {r['Title']}</b>: {r['Action']} <i>(Evidence: {r['Evidence']})</i>",
                    styles["Normal"],
                )
            )
            elements.append(Spacer(1, 6))

    doc.build(elements)
    buf.seek(0)
    return buf.getvalue()
