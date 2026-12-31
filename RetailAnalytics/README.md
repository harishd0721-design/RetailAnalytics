# RetailAnalytics AI — Intelligent Retail Decision Support System

**Developer:** Harish D  
**Live Deployment:** https://harish-retailanalytics.streamlit.app/  
**GitHub Repository:** https://github.com/harishd0721-design/RetailAnalytics

RetailAnalytics AI upgrades a Hadoop HDFS & MapReduce retail analytics pipeline into a modular, production-oriented **Big Data + AI/ML Business Intelligence Platform** deployed on Streamlit Community Cloud.

---

## System Architecture

```mermaid
flowchart LR
    A["retail_sales.csv<br/>(100,000 txns · 200 stores)"] --> B["Hadoop HDFS<br/>(/retail/input)"]
    B --> C["mapper.py<br/>(Emit Key|Name, Value)"]
    C --> D["Shuffle & Sort<br/>(Hadoop Streaming)"]
    D --> E["reducer.py<br/>(Aggregate Sums)"]
    E --> F["results.txt<br/>(278 Keys)"]
    A --> G["AI & ML Engine<br/>(Forecasting · Isolation Forest · ABC)"]
    F --> H["Streamlit Multipage App<br/>(RetailAnalytics AI)"]
    G --> H
```

---

## Key Capabilities

1. **Executive BI Dashboard:** Interactive KPIs with period-over-period comparisons, Plotly visualizations, Day × Hour & Store × Category heatmaps, multi-dimensional filters (date, category, store, product), light/dark theme support, and CSV exports.
2. **AI-Powered Sales Forecasting:** Time-based train/test validation (strict chronological split, no future leakage) comparing Ridge Regression, Random Forest, and Gradient Boosting against a 24-hour Seasonal Naive baseline using MAE and RMSE, with 7/15/30-day projections and 80%/95% prediction intervals.
3. **Intelligent Anomaly Detection:** Multivariate Isolation Forest + statistical Z-score detection across stores, hourly windows, and product-day demand with severity classification, explanations, and recommended actions.
4. **Smart Inventory Intelligence:** Observed SKU velocity tiers (Fast/Steady/Slow-Moving), ABC revenue classification, and a clearly labeled interactive stockout/overstock risk simulator.
5. **Market Basket Analysis:** Programmatic basket-granularity check explaining why formal Apriori/FP-Growth is not applicable (1 item per `transaction_id`), paired with an exploratory store-hour co-occurrence view.
6. **AI Business Analyst:** Conversational assistant grounded 100% in actual project data, ML outputs, and supporting evidence tables with zero paid API dependency.
7. **What-If Business Simulator:** Interactive price, promotional discount, and demand sensitivity modeling with before/after charts and explicit assumptions.
8. **Smart Business Recommendation Engine:** Prioritized (`High` / `Medium` / `Low`) action plan backed by quantitative evidence.
9. **Big Data Engineering Monitor:** Full Hadoop HDFS/MapReduce pipeline visualization, script inspection, and exact reconciliation between `results.txt` and `retail_sales.csv`.
10. **Data Quality & Automated Reports:** Completeness/schema/duplicate/validity audit plus downloadable **PDF**, **Excel (.xlsx)**, and **CSV** executive reports.

---

## Project Structure

```text
RetailAnalytics/
├── .streamlit/config.toml        # Dual light/dark BI theme
├── app_pages/                    # Streamlit multipage views
│   ├── executive_dashboard.py
│   ├── sales_forecasting.py
│   ├── anomaly_detection.py
│   ├── inventory_intelligence.py
│   ├── market_basket.py
│   ├── ai_analyst.py
│   ├── what_if_simulator.py
│   ├── recommendations.py
│   ├── big_data_monitor.py
│   └── data_quality_reports.py
├── src/                          # Modular analytics, ML & reporting engine
│   ├── config.py
│   ├── data_loader.py
│   ├── analytics.py
│   ├── forecasting.py
│   ├── anomaly_detection.py
│   ├── inventory_intelligence.py
│   ├── market_basket.py
│   ├── ai_analyst.py
│   ├── simulator.py
│   ├── recommendations.py
│   ├── big_data_monitor.py
│   ├── data_quality.py
│   ├── report_generator.py
│   └── ui_helpers.py
├── tests/                        # Pytest unit & Streamlit AppTest suite
├── reports/                      # Pre-generated CSV & Matplotlib reports
├── mapper.py                     # Hadoop Streaming Mapper
├── reducer.py                    # Hadoop Streaming Reducer
├── streaming.args                # Hadoop Streaming CLI arguments
├── generate_dataset.py           # Synthetic 100k transaction generator
├── retail_sales.csv              # 100,000 retail transactions
├── results.txt                   # Precomputed Hadoop MapReduce output
├── dashboard.py                  # Original standalone Matplotlib report script
├── Business Decisions.txt        # Original executive summary
├── streamlit_app.py              # Main Streamlit entrypoint
└── requirements.txt              # Cloud-compatible dependencies
```

---

## Local Installation & Running

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Running Automated Tests

```bash
pytest -v
```

### Running Hadoop MapReduce Locally (Linux/WSL/Hadoop Streaming)

```bash
cat retail_sales.csv | python mapper.py | sort | python reducer.py > results_verified.txt
```

---

## Known Limitations & Transparency

- **7-Day History:** `retail_sales.csv` spans `2026-12-01` to `2026-12-07` (168 hours). Intraday cycles are modeled, but multi-week/annual seasonality cannot be learned; 15-day and 30-day forecasts carry higher extrapolation uncertainty.
- **Single-Item Transactions:** Each `transaction_id` contains 1 product row, so formal customer-level Apriori/FP-Growth is not applicable without fabricating baskets.
- **Inventory Stock Levels:** Warehouse stock-on-hand and supplier lead times are not present in `retail_sales.csv`; stockout/overstock risk relies on clearly labeled simulated parameters.
- **Cloud Independence:** Precomputed Hadoop outputs (`results.txt`) and `retail_sales.csv` are bundled in the repository so Streamlit Community Cloud operates independently of any local Hadoop server.

---

## Streamlit Community Cloud Deployment

- **Repository:** `harishd0721-design/RetailAnalytics`
- **Main file path:** `streamlit_app.py`
- **Python version:** 3.11 / 3.12
- **Public URL:** https://harish-retailanalytics.streamlit.app/
