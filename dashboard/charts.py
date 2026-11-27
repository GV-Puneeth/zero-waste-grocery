"""Reusable Plotly chart builders for the Zero-Waste Grocery dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _empty_figure(title: str, x_label: str, y_label: str) -> go.Figure:
    """Create a consistent empty Plotly figure scaffold."""
    fig = go.Figure()
    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title=y_label,
        template="plotly_white",
    )
    return fig


def build_daily_sales_chart(sales_df: pd.DataFrame | None = None) -> go.Figure:
    """Build an interactive time-series chart of observed daily units sold."""
    if sales_df is None or sales_df.empty:
        return _empty_figure("Observed Daily Sales (24 Months)", "Date", "Units Sold")

    fig = px.line(
        sales_df,
        x="date",
        y="units_sold",
        title="Observed Daily Sales (24 Months)",
        labels={"date": "Date", "units_sold": "Observed Units Sold"},
        template="plotly_white",
    )
    fig.update_traces(line_color="#1f77b4", line_width=1.8)
    fig.update_layout(hovermode="x unified", margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_store_inventory_chart(store_inv_df: pd.DataFrame | None = None) -> go.Figure:
    """Build a bar chart comparing active inventory units across Mysuru stores."""
    if store_inv_df is None or store_inv_df.empty:
        return _empty_figure("Store-Wise Inventory", "Store", "Units on Hand")

    fig = px.bar(
        store_inv_df,
        x="store_name",
        y="total_units",
        color="store_name",
        text="total_units",
        title="Store-Wise Inventory (Active Units on Hand)",
        labels={"store_name": "Mysuru Store", "total_units": "Units on Hand"},
        template="plotly_white",
    )
    fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
    fig.update_layout(showlegend=False, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_category_inventory_chart(category_inv_df: pd.DataFrame | None = None) -> go.Figure:
    """Build a bar chart comparing active inventory units across product categories."""
    if category_inv_df is None or category_inv_df.empty:
        return _empty_figure("Category-Wise Inventory", "Category", "Units on Hand")

    fig = px.bar(
        category_inv_df,
        x="category",
        y="total_units",
        color="category",
        text="total_units",
        title="Category-Wise Inventory",
        labels={"category": "Product Category", "total_units": "Units on Hand"},
        template="plotly_white",
    )
    fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
    fig.update_layout(showlegend=False, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_demand_forecast_chart(
    history_df: pd.DataFrame | None = None,
    forecast_df: pd.DataFrame | None = None,
    title: str = "Observed Demand & 7-Day Probabilistic Forecast (P10 / P50 / P90)",
) -> go.Figure:
    """Plot recent observed sales history alongside 7-day P10/P50/P90 forecast cone."""
    has_hist = history_df is not None and not history_df.empty
    has_fcst = forecast_df is not None and not forecast_df.empty
    if not has_hist and not has_fcst:
        return _empty_figure(title=title, x_label="Date", y_label="Units")

    fig = go.Figure()

    if has_hist:
        hist = history_df.sort_values("date").tail(45)
        fig.add_trace(
            go.Scatter(
                x=hist["date"],
                y=hist["units_sold"],
                mode="lines+markers",
                name="Observed Sales",
                line=dict(color="#1f77b4", width=2.0),
                marker=dict(size=4),
            )
        )

    if has_fcst:
        fcst = (
            forecast_df.groupby("forecast_date", as_index=False)[["p10_demand", "p50_demand", "p90_demand"]]
            .sum()
            .sort_values("forecast_date")
        )
        fig.add_trace(
            go.Scatter(
                x=fcst["forecast_date"],
                y=fcst["p90_demand"],
                mode="lines",
                name="P90 (Upper)",
                line=dict(width=0),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fcst["forecast_date"],
                y=fcst["p10_demand"],
                mode="lines",
                name="P10–P90 Range",
                fill="tonexty",
                fillcolor="rgba(44, 160, 44, 0.20)",
                line=dict(width=0),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fcst["forecast_date"],
                y=fcst["p50_demand"],
                mode="lines+markers",
                name="P50 Forecast (Median)",
                line=dict(color="#2ca02c", width=2.6),
                marker=dict(size=6),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Demand (Units)",
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def build_store_forecast_chart(forecasts_df: pd.DataFrame | None = None) -> go.Figure:
    """Plot 7-day cumulative P50 demand forecast by Mysuru store with P10-P90 intervals."""
    if forecasts_df is None or forecasts_df.empty:
        return _empty_figure("7-Day Store-Wise Demand Forecast", "Mysuru Store", "7-Day Forecasted Units")

    grouped = (
        forecasts_df.groupby(["store_id", "store_name"], as_index=False)[
            ["p10_demand", "p50_demand", "p90_demand"]
        ]
        .sum()
        .sort_values("p50_demand", ascending=False)
    )
    fig = go.Figure(
        data=[
            go.Bar(
                x=grouped["store_name"],
                y=grouped["p50_demand"],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=(grouped["p90_demand"] - grouped["p50_demand"]).clip(lower=0.0),
                    arrayminus=(grouped["p50_demand"] - grouped["p10_demand"]).clip(lower=0.0),
                ),
                marker_color="#2ca02c",
                text=grouped["p50_demand"].round(0),
                textposition="outside",
                name="7-Day P50 Demand",
            )
        ]
    )
    fig.update_layout(
        title="Store-Wise 7-Day Demand Forecast (P50 with P10–P90 Range)",
        xaxis_title="Mysuru Store",
        yaxis_title="7-Day Forecasted Units",
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def build_product_forecast_chart(forecasts_df: pd.DataFrame | None = None) -> go.Figure:
    """Plot 7-day cumulative P50 demand forecast by grocery product colored by category."""
    if forecasts_df is None or forecasts_df.empty:
        return _empty_figure("7-Day Product-Wise Demand Forecast", "Product", "7-Day Forecasted Units")

    grouped = (
        forecasts_df.groupby(["sku_id", "product_name", "category"], as_index=False)[
            ["p10_demand", "p50_demand", "p90_demand"]
        ]
        .sum()
        .sort_values("p50_demand", ascending=False)
    )
    fig = px.bar(
        grouped,
        x="product_name",
        y="p50_demand",
        color="category",
        text="p50_demand",
        title="Product-Wise 7-Day Demand Forecast (P50 Total Units)",
        labels={
            "product_name": "Product",
            "p50_demand": "7-Day P50 Forecast (Units)",
            "category": "Category",
        },
        template="plotly_white",
    )
    fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_spoilage_risk_chart(risk_df: pd.DataFrame | None = None) -> go.Figure:
    """Build a visual breakdown of inventory nearing expiry by product and urgency."""
    if risk_df is None or risk_df.empty:
        return _empty_figure(
            title="Products Nearing Expiry",
            x_label="Product",
            y_label="Units Nearing Expiry",
        )

    grouped = (
        risk_df.groupby(["product_name", "category"], as_index=False)["quantity_on_hand"]
        .sum()
        .sort_values("quantity_on_hand", ascending=False)
    )
    fig = px.bar(
        grouped,
        x="product_name",
        y="quantity_on_hand",
        color="category",
        text="quantity_on_hand",
        title="Units Nearing Expiry by Product",
        labels={"product_name": "Product", "quantity_on_hand": "Units on Hand", "category": "Category"},
        template="plotly_white",
    )
    fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_waste_recovery_chart(metrics_df: pd.DataFrame | None = None) -> go.Figure:
    """Build a visual comparison of baseline waste vs. agent-recovered value."""
    fig = _empty_figure(
        title="Waste Mitigation & Value Recovery",
        x_label="Period",
        y_label="Value (INR)",
    )
    if metrics_df is None or metrics_df.empty:
        return fig
    return fig


# ---------------------------------------------------------------------------
# Phase 4: Monte Carlo Risk Engine Charts
# ---------------------------------------------------------------------------

_RISK_COLOURS: dict[str, str] = {
    "GREEN": "#2ecc71",
    "YELLOW": "#f1c40f",
    "ORANGE": "#e67e22",
    "RED": "#e74c3c",
}

_RISK_ORDER = ["GREEN", "YELLOW", "ORANGE", "RED"]


def build_risk_distribution_chart(risk_df: pd.DataFrame | None = None) -> go.Figure:
    """Donut chart showing count of GREEN/YELLOW/ORANGE/RED store-product pairs."""
    if risk_df is None or risk_df.empty or "risk_category" not in risk_df.columns:
        return _empty_figure("Monte Carlo Risk Distribution", "Risk Category", "Count")

    counts = risk_df["risk_category"].value_counts().reindex(_RISK_ORDER, fill_value=0)
    labels = [f"{cat}" for cat in counts.index]
    colors = [_RISK_COLOURS[cat] for cat in counts.index]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=counts.values,
            hole=0.55,
            marker_colors=colors,
            textinfo="label+value",
            hovertemplate="%{label}: %{value} pairs (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(
        title="Monte Carlo Risk Category Distribution (84 Store × Product Pairs)",
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
        showlegend=True,
    )
    return fig


def build_store_risk_chart(risk_df: pd.DataFrame | None = None) -> go.Figure:
    """Stacked bar showing GREEN/YELLOW/ORANGE/RED counts by Mysuru store."""
    if risk_df is None or risk_df.empty or "store_name" not in risk_df.columns:
        return _empty_figure("Store-Wise Risk Summary", "Store", "Pair Count")

    pivot = (
        risk_df.groupby(["store_name", "risk_category"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=_RISK_ORDER, fill_value=0)
    )

    fig = go.Figure()
    for cat in _RISK_ORDER:
        if cat in pivot.columns:
            fig.add_trace(
                go.Bar(
                    name=cat,
                    x=pivot.index.tolist(),
                    y=pivot[cat].tolist(),
                    marker_color=_RISK_COLOURS[cat],
                    hovertemplate=f"<b>%{{x}}</b><br>{cat}: %{{y}} pairs<extra></extra>",
                )
            )

    fig.update_layout(
        title="Store-Wise Risk Category Breakdown",
        xaxis_title="Mysuru Store",
        yaxis_title="Number of Products",
        barmode="stack",
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
        legend_title="Risk Category",
    )
    return fig


def build_product_spoilage_chart(risk_df: pd.DataFrame | None = None) -> go.Figure:
    """Bar chart of average spoilage probability by product across all stores."""
    if risk_df is None or risk_df.empty or "product_name" not in risk_df.columns:
        return _empty_figure("Product Spoilage Probability", "Product", "Avg Spoilage Probability")

    grouped = (
        risk_df.groupby(["product_name", "category"], as_index=False)["spoilage_probability"]
        .mean()
        .sort_values("spoilage_probability", ascending=False)
    )

    fig = px.bar(
        grouped,
        x="product_name",
        y="spoilage_probability",
        color="category",
        text=grouped["spoilage_probability"].apply(lambda v: f"{v:.1%}"),
        title="Product-Wise Average Spoilage Probability (across all stores)",
        labels={
            "product_name": "Product",
            "spoilage_probability": "Avg Spoilage Probability",
            "category": "Category",
        },
        template="plotly_white",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(tickformat=".0%", range=[0, min(1.05, grouped["spoilage_probability"].max() * 1.25)])
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_financial_risk_chart(risk_df: pd.DataFrame | None = None) -> go.Figure:
    """Grouped bar: expected spoilage cost + lost revenue by Mysuru store (INR)."""
    if risk_df is None or risk_df.empty or "store_name" not in risk_df.columns:
        return _empty_figure("Financial Risk Exposure (INR)", "Store", "INR")

    grouped = risk_df.groupby("store_name", as_index=False).agg(
        expected_spoilage_cost=("expected_spoilage_cost", "sum"),
        expected_lost_revenue=("expected_lost_revenue", "sum"),
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Expected Spoilage Cost",
            x=grouped["store_name"].tolist(),
            y=grouped["expected_spoilage_cost"].tolist(),
            marker_color="#e74c3c",
            hovertemplate="<b>%{x}</b><br>Spoilage: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Expected Lost Revenue",
            x=grouped["store_name"].tolist(),
            y=grouped["expected_lost_revenue"].tolist(),
            marker_color="#e67e22",
            hovertemplate="<b>%{x}</b><br>Lost Revenue: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Expected Financial Risk by Store (7-Day Monte Carlo Horizon)",
        xaxis_title="Mysuru Store",
        yaxis_title="Expected Cost / Revenue Loss (INR)",
        barmode="group",
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def build_expiry_timeline_chart(risk_df: pd.DataFrame | None = None) -> go.Figure:
    """Bar chart of units expiring in 1d / 3d / 7d by product."""
    if risk_df is None or risk_df.empty or "expiring_1d_units" not in risk_df.columns:
        return _empty_figure("Expiry Timeline by Product", "Product", "Units Expiring")

    grouped = risk_df.groupby("product_name", as_index=False).agg(
        expiring_1d=("expiring_1d_units", "sum"),
        expiring_3d=("expiring_3d_units", "sum"),
        expiring_7d=("expiring_7d_units", "sum"),
    ).sort_values("expiring_7d", ascending=False)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Expires in 1 Day",
        x=grouped["product_name"].tolist(),
        y=grouped["expiring_1d"].tolist(),
        marker_color="#e74c3c",
        hovertemplate="<b>%{x}</b><br>≤1d: %{y:,.0f} units<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="Expires in 3 Days",
        x=grouped["product_name"].tolist(),
        y=grouped["expiring_3d"].tolist(),
        marker_color="#e67e22",
        hovertemplate="<b>%{x}</b><br>≤3d: %{y:,.0f} units<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="Expires in 7 Days",
        x=grouped["product_name"].tolist(),
        y=grouped["expiring_7d"].tolist(),
        marker_color="#f1c40f",
        hovertemplate="<b>%{x}</b><br>≤7d: %{y:,.0f} units<extra></extra>",
    ))
    fig.update_layout(
        title="Units Nearing Expiry by Product (from Observed Lots)",
        xaxis_title="Product",
        yaxis_title="Units Expiring",
        barmode="group",
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def build_scenario_comparison_chart(comparison_df: pd.DataFrame | None = None) -> go.Figure:
    """Compare average stockout probability by product: No-Replenishment vs Policy-Replenishment."""
    if comparison_df is None or comparison_df.empty or "product_name" not in comparison_df.columns:
        return _empty_figure(
            "Scenario Comparison: Stockout Probability",
            "Product",
            "Avg Stockout Probability",
        )

    grouped = (
        comparison_df.groupby("product_name", as_index=False)
        .agg(
            no_repl_stockout_prob=("no_repl_stockout_prob", "mean"),
            policy_stockout_prob=("policy_stockout_prob", "mean"),
        )
        .sort_values("no_repl_stockout_prob", ascending=False)
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="No Replenishment",
            x=grouped["product_name"].tolist(),
            y=grouped["no_repl_stockout_prob"].tolist(),
            marker_color="#95a5a6",
            hovertemplate="<b>%{x}</b><br>No Replenishment: %{y:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Policy-Based Replenishment",
            x=grouped["product_name"].tolist(),
            y=grouped["policy_stockout_prob"].tolist(),
            marker_color="#2ecc71",
            hovertemplate="<b>%{x}</b><br>Policy Replenishment: %{y:.1%}<extra></extra>",
        )
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    fig.update_layout(
        title="7-Day Stockout Probability by Product: No-Replenishment vs Policy-Based Replenishment",
        xaxis_title="Product",
        yaxis_title="Average Stockout Probability",
        barmode="group",
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


# ---------------------------------------------------------------------------
# Phase 5: Human-Supervised Agent Recommendation Charts
# ---------------------------------------------------------------------------

_APPROVAL_COLOURS: dict[str, str] = {
    "PENDING": "#f39c12",
    "APPROVED": "#2ecc71",
    "REJECTED": "#e74c3c",
}


def build_agent_role_breakdown_chart(recs_df: pd.DataFrame | None = None) -> go.Figure:
    """Plot recommendation count and expected INR recovery across the 5 specialized agents."""
    if recs_df is None or recs_df.empty or "agent_role" not in recs_df.columns:
        return _empty_figure("Recommendations by Specialized Agent", "Agent Role", "Count")

    grouped = (
        recs_df.groupby("agent_role", as_index=False)
        .agg(
            rec_count=("recommendation_id", "count"),
            recovery_inr=("expected_recovery_value", "sum"),
        )
        .sort_values("rec_count", ascending=False)
    )
    grouped["agent_label"] = grouped["agent_role"].str.title() + " Agent"

    fig = px.bar(
        grouped,
        x="agent_label",
        y="rec_count",
        color="agent_label",
        text="rec_count",
        custom_data=["recovery_inr"],
        title="Recommendations by Specialized AI Agent",
        labels={"agent_label": "Specialized Agent", "rec_count": "Recommendations"},
        template="plotly_white",
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Recommendations: %{y}<br>Expected Recovery: ₹%{customdata[0]:,.0f}<extra></extra>",
    )
    fig.update_layout(showlegend=False, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_approval_status_chart(recs_df: pd.DataFrame | None = None) -> go.Figure:
    """Donut chart displaying human review governance status (PENDING / APPROVED / REJECTED)."""
    if recs_df is None or recs_df.empty or "approval_status" not in recs_df.columns:
        return _empty_figure("Human Approval Governance Status", "Status", "Count")

    order = ["PENDING", "APPROVED", "REJECTED"]
    counts = recs_df["approval_status"].value_counts().reindex(order, fill_value=0)
    fig = go.Figure(
        go.Pie(
            labels=order,
            values=counts.values,
            hole=0.55,
            marker_colors=[_APPROVAL_COLOURS[s] for s in order],
            textinfo="label+value",
            hovertemplate="%{label}: %{value} recommendations (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(
        title="Human-in-the-Loop Review Status",
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig
