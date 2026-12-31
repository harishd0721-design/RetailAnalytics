"""Interactive What-If Business Scenario Simulator."""

from __future__ import annotations

import pandas as pd


def simulate_scenario(
    df: pd.DataFrame,
    price_change_pct: float = 0.0,
    discount_pct: float = 0.0,
    demand_change_pct: float = 0.0,
    volume_multiplier: float = 1.0,
    target_revenue: float | None = None,
    category_filter: str = "All Categories",
) -> dict:
    """
    Simulate revenue and unit impact under explicit user-defined price, discount,
    and demand assumptions. Returns baseline vs simulated comparisons.
    """
    if df.empty:
        return {"status": "empty"}

    sub = df if category_filter == "All Categories" else df[df["category"] == category_filter]
    if sub.empty:
        return {"status": "empty"}

    base_rev = float(sub["revenue"].sum())
    base_units = int(sub["quantity"].sum())
    base_txns = int(len(sub))
    base_atv = base_rev / base_txns if base_txns else 0.0

    # Effective unit price factor: (1 + price_change) * (1 - discount)
    effective_price_factor = (1.0 + price_change_pct / 100.0) * (1.0 - discount_pct / 100.0)
    # Effective volume factor: (1 + demand_change) * volume_multiplier
    effective_volume_factor = max(0.0, (1.0 + demand_change_pct / 100.0) * volume_multiplier)

    sim_rev = base_rev * effective_price_factor * effective_volume_factor
    sim_units = int(round(base_units * effective_volume_factor))
    sim_atv = base_atv * effective_price_factor * effective_volume_factor

    rev_delta = sim_rev - base_rev
    rev_delta_pct = (rev_delta / base_rev * 100.0) if base_rev else 0.0

    cat_df = (
        sub.groupby("category", as_index=False)
        .agg(baseline_revenue=("revenue", "sum"), baseline_units=("quantity", "sum"))
        .sort_values("baseline_revenue", ascending=False)
    )
    cat_df["simulated_revenue"] = cat_df["baseline_revenue"] * effective_price_factor * effective_volume_factor
    cat_df["revenue_delta"] = cat_df["simulated_revenue"] - cat_df["baseline_revenue"]

    target_gap = (sim_rev - target_revenue) if target_revenue is not None else None

    opportunities: list[str] = []
    risks: list[str] = []
    if discount_pct > 0 and demand_change_pct > discount_pct:
        opportunities.append("Promotional volume lift exceeds discount dilution, driving net top-line expansion.")
    if price_change_pct > 0 and demand_change_pct >= -2.0:
        opportunities.append("Price increase with resilient demand improves average transaction value.")
    if discount_pct >= 15.0:
        risks.append("Deep discounting (>=15%) may erode gross margin if unit costs are fixed.")
    if price_change_pct >= 10.0 and demand_change_pct >= 0:
        risks.append("Assuming zero demand drop after a >=10% price hike may be optimistic; validate price elasticity.")
    if effective_volume_factor >= 1.25:
        risks.append("Volume surge >=25% increases stockout risk for Fast-Moving and Class-A SKUs.")
    if not opportunities:
        opportunities.append("Baseline sensitivity provides a controlled benchmark for pricing and promo planning.")
    if not risks:
        risks.append("Simulation assumes uniform elasticity across all products in the selected scope.")

    return {
        "status": "ok",
        "scope": category_filter,
        "baseline_revenue": base_rev,
        "simulated_revenue": sim_rev,
        "revenue_delta": rev_delta,
        "revenue_delta_pct": rev_delta_pct,
        "baseline_units": base_units,
        "simulated_units": sim_units,
        "baseline_atv": base_atv,
        "simulated_atv": sim_atv,
        "effective_price_factor": effective_price_factor,
        "effective_volume_factor": effective_volume_factor,
        "target_revenue": target_revenue,
        "target_gap": target_gap,
        "category_comparison": cat_df,
        "opportunities": opportunities,
        "risks": risks,
    }
