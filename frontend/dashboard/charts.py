"""Reusable theme-adaptive (Light Mode & Dark Mode) Plotly chart builders."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.styles import ThemePalette, get_theme_palette

_RISK_ORDER = ["GREEN", "YELLOW", "ORANGE", "RED"]


def _risk_colours(p: ThemePalette) -> dict[str, str]:
    return {
        "GREEN": p.primary_green,
        "YELLOW": p.color_warning,
        "ORANGE": "#EA580C" if p.mode == "light" else "#F97316",
        "RED": p.color_critical,
    }


def _approval_colours(p: ThemePalette) -> dict[str, str]:
    return {
        "PENDING": p.color_warning,
        "APPROVED": p.primary_green,
        "REJECTED": p.color_critical,
    }


def _apply_chart_style(
    fig: go.Figure,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    height: int = 360,
    horizontal_legend: bool = True,
    theme_mode: str | None = None,
) -> go.Figure:
    """Apply cohesive Light Mode or Dark Mode surface, axes, gridline, legend, and tooltip styling."""
    p = get_theme_palette(theme_mode)
    layout_kwargs: dict = {
        "template": p.plotly_template,
        "paper_bgcolor": p.bg_card,
        "plot_bgcolor": p.bg_card,
        "font": {"color": p.text_primary, "size": 13},
        "height": height,
        "margin": {"l": 20, "r": 20, "t": 66 if horizontal_legend else 54, "b": 32},
        "hoverlabel": {
            "bgcolor": p.chart_tooltip_bg,
            "bordercolor": p.chart_tooltip_border,
            "font": {"color": p.chart_tooltip_fg, "size": 13},
        },
        "xaxis": {
            "tickfont": {"color": p.text_secondary, "size": 12},
            "title_font": {"color": p.text_secondary, "size": 12},
            "gridcolor": p.chart_grid_x,
            "linecolor": p.border_card,
            "zerolinecolor": p.border_card,
            "automargin": True,
        },
        "yaxis": {
            "tickfont": {"color": p.text_secondary, "size": 12},
            "title_font": {"color": p.text_secondary, "size": 12},
            "gridcolor": p.chart_grid_y,
            "linecolor": p.border_card,
            "zerolinecolor": p.border_card,
            "automargin": True,
        },
    }
    if title is not None:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"color": p.text_primary, "size": 15},
            "x": 0.01,
            "xanchor": "left",
        }
    if x_label is not None:
        layout_kwargs["xaxis"]["title"] = x_label
    if y_label is not None:
        layout_kwargs["yaxis"]["title"] = y_label
    if horizontal_legend:
        layout_kwargs["legend"] = {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "font": {"color": p.text_primary, "size": 12},
            "bgcolor": "rgba(0,0,0,0)",
            "title_text": "",
        }
    else:
        layout_kwargs["legend"] = {
            "font": {"color": p.text_primary, "size": 12},
            "bgcolor": "rgba(0,0,0,0)",
        }

    fig.update_layout(**layout_kwargs)
    return fig


# Backward-compatible alias
_apply_dark_chart_style = _apply_chart_style


def _empty_figure(title: str, x_label: str, y_label: str, theme_mode: str | None = None) -> go.Figure:
    """Create a consistent empty Plotly figure scaffold in the active theme."""
    fig = go.Figure()
    return _apply_chart_style(
        fig,
        title=title,
        x_label=x_label,
        y_label=y_label,
        height=320,
        theme_mode=theme_mode,
    )


# ---------------------------------------------------------------------------
# Operational & Forecasting Charts
# ---------------------------------------------------------------------------


def build_daily_sales_chart(
    sales_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
    title: str = "Observed Historical Daily Sales",
) -> go.Figure:
    """Build an interactive time-series chart of observed daily units sold."""
    p = get_theme_palette(theme_mode)
    if sales_df is None or sales_df.empty:
        return _empty_figure(title, "Date", "Observed Units Sold", theme_mode=p.mode)

    fig = px.line(
        sales_df,
        x="date",
        y="units_sold",
        labels={"date": "Date", "units_sold": "Observed Units Sold"},
    )
    fig.update_traces(
        line_color=p.color_info,
        line_width=2.2,
        hovertemplate="<b>%{x}</b><br>Observed Sales: %{y:,.0f} units<extra></extra>",
    )
    fig.update_layout(hovermode="x unified")
    return _apply_chart_style(
        fig,
        title=title,
        x_label="",
        y_label="Observed Units Sold",
        height=350,
        theme_mode=p.mode,
    )


def build_store_inventory_chart(
    store_inv_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Build a bar chart comparing active inventory units across Mysuru stores."""
    p = get_theme_palette(theme_mode)
    if store_inv_df is None or store_inv_df.empty:
        return _empty_figure("Store-Wise Inventory", "Store", "Units on Hand", theme_mode=p.mode)

    fig = px.bar(
        store_inv_df,
        x="store_name",
        y="total_units",
        text="total_units",
    )
    fig.update_traces(
        marker_color=p.color_info,
        texttemplate="%{text:,.0f}",
        textposition="outside",
        textfont_color=p.text_primary,
    )
    max_y = float(store_inv_df["total_units"].max())
    fig.update_yaxes(range=[0, max(10.0, max_y * 1.2)])
    fig.update_layout(showlegend=False)
    return _apply_chart_style(
        fig,
        title="Store-Wise Inventory (Active Units on Hand)",
        x_label="",
        y_label="Units on Hand",
        theme_mode=p.mode,
    )


def build_category_inventory_chart(
    category_inv_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Build a bar chart comparing active inventory units across product categories."""
    p = get_theme_palette(theme_mode)
    if category_inv_df is None or category_inv_df.empty:
        return _empty_figure("Category-Wise Inventory", "Category", "Units on Hand", theme_mode=p.mode)

    fig = px.bar(
        category_inv_df,
        x="category",
        y="total_units",
        color="category",
        text="total_units",
        color_discrete_sequence=list(p.category_palette),
    )
    fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside", textfont_color=p.text_primary)
    max_y = float(category_inv_df["total_units"].max())
    fig.update_yaxes(range=[0, max(10.0, max_y * 1.2)])
    fig.update_layout(showlegend=False)
    return _apply_chart_style(
        fig,
        title="Category-Wise Inventory",
        x_label="",
        y_label="Units on Hand",
        theme_mode=p.mode,
    )


def build_demand_forecast_chart(
    history_df: pd.DataFrame | None = None,
    forecast_df: pd.DataFrame | None = None,
    title: str = "Observed Demand & 7-Day Probabilistic Forecast (P10 / P50 / P90)",
    theme_mode: str | None = None,
) -> go.Figure:
    """Plot recent observed sales history alongside 7-day P10/P50/P90 forecast cone."""
    p = get_theme_palette(theme_mode)
    has_hist = history_df is not None and not history_df.empty
    has_fcst = forecast_df is not None and not forecast_df.empty
    if not has_hist and not has_fcst:
        return _empty_figure(title=title, x_label="Date", y_label="Units", theme_mode=p.mode)

    fig = go.Figure()
    if has_hist:
        hist = history_df.sort_values("date").tail(45)
        fig.add_trace(
            go.Scatter(
                x=hist["date"],
                y=hist["units_sold"],
                mode="lines+markers",
                name="Observed Sales",
                line=dict(color=p.color_info, width=2.0),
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
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fcst["forecast_date"],
                y=fcst["p10_demand"],
                mode="lines",
                name="P10–P90 Range",
                fill="tonexty",
                fillcolor=p.cone_fill,
                line=dict(width=0),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fcst["forecast_date"],
                y=fcst["p50_demand"],
                mode="lines+markers",
                name="P50 Forecast (Median)",
                line=dict(color=p.primary_green, width=2.8),
                marker=dict(size=6),
            )
        )

    fig.update_layout(hovermode="x unified")
    return _apply_chart_style(fig, title=title, x_label="", y_label="Demand (Units)", theme_mode=p.mode)


def build_store_forecast_chart(
    forecasts_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Plot 7-day cumulative P50 demand forecast by Mysuru store with P10-P90 intervals."""
    p = get_theme_palette(theme_mode)
    if forecasts_df is None or forecasts_df.empty:
        return _empty_figure("7-Day Store-Wise Demand Forecast", "Mysuru Store", "7-Day Forecasted Units", theme_mode=p.mode)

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
                    color=p.text_secondary,
                    array=(grouped["p90_demand"] - grouped["p50_demand"]).clip(lower=0.0),
                    arrayminus=(grouped["p50_demand"] - grouped["p10_demand"]).clip(lower=0.0),
                ),
                marker_color=p.primary_green,
                text=grouped["p50_demand"].round(0),
                texttemplate="%{text:,.0f}",
                textposition="outside",
                textfont_color=p.text_primary,
                name="7-Day Expected Sales",
            )
        ]
    )
    max_y = float(grouped["p90_demand"].max())
    fig.update_yaxes(range=[0, max(10.0, max_y * 1.18)])
    return _apply_chart_style(
        fig,
        title="Store-Wise 7-Day Demand Forecast",
        x_label="",
        y_label="7-Day Forecasted Units",
        theme_mode=p.mode,
    )


def build_product_forecast_chart(
    forecasts_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Plot 7-day cumulative P50 demand forecast by grocery product colored by category."""
    p = get_theme_palette(theme_mode)
    if forecasts_df is None or forecasts_df.empty:
        return _empty_figure("7-Day Product-Wise Demand Forecast", "Product", "7-Day Forecasted Units", theme_mode=p.mode)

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
        color_discrete_sequence=list(p.category_palette),
    )
    fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside", textfont_color=p.text_primary)
    max_y = float(grouped["p50_demand"].max())
    fig.update_yaxes(range=[0, max(10.0, max_y * 1.2)])
    return _apply_chart_style(
        fig,
        title="Product-Wise 7-Day Demand Forecast",
        x_label="",
        y_label="7-Day Forecasted Units",
        theme_mode=p.mode,
    )


def build_spoilage_risk_chart(
    risk_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Build a visual breakdown of inventory nearing expiry by product."""
    p = get_theme_palette(theme_mode)
    if risk_df is None or risk_df.empty:
        return _empty_figure("Products Nearing Expiry", "Product", "Units Nearing Expiry", theme_mode=p.mode)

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
        color_discrete_sequence=[p.color_warning, p.color_critical, p.color_info],
    )
    fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside", textfont_color=p.text_primary)
    max_y = float(grouped["quantity_on_hand"].max())
    fig.update_yaxes(range=[0, max(10.0, max_y * 1.22)])
    return _apply_chart_style(
        fig,
        title="Units Approaching Expiry by Product",
        x_label="",
        y_label="Units on Hand",
        theme_mode=p.mode,
    )


def build_waste_recovery_chart(
    metrics_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Build a visual comparison of baseline waste vs. agent-recovered value."""
    fig = _empty_figure("Waste Mitigation & Value Recovery", "Period", "Value (INR)", theme_mode=theme_mode)
    if metrics_df is None or metrics_df.empty:
        return fig
    return fig


# ---------------------------------------------------------------------------
# Phase 4: Monte Carlo Risk Engine Charts
# ---------------------------------------------------------------------------


def build_risk_distribution_chart(
    risk_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Donut chart showing count of GREEN/YELLOW/ORANGE/RED store-product pairs."""
    p = get_theme_palette(theme_mode)
    if risk_df is None or risk_df.empty or "risk_category" not in risk_df.columns:
        return _empty_figure("Risk Distribution", "Risk Category", "Count", theme_mode=p.mode)

    colours = _risk_colours(p)
    counts = risk_df["risk_category"].value_counts().reindex(_RISK_ORDER, fill_value=0)
    fig = go.Figure(
        go.Pie(
            labels=list(counts.index),
            values=counts.values,
            hole=0.58,
            marker=dict(colors=[colours[c] for c in counts.index], line=dict(color=p.bg_card, width=2)),
            textinfo="label+value",
            textfont=dict(color=p.text_primary, size=12),
            hovertemplate="%{label}: %{value} items (%{percent})<extra></extra>",
        )
    )
    return _apply_chart_style(fig, title="Risk Tier Breakdown", horizontal_legend=True, theme_mode=p.mode)


def build_store_risk_chart(
    risk_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Stacked bar showing GREEN/YELLOW/ORANGE/RED counts by Mysuru store."""
    p = get_theme_palette(theme_mode)
    if risk_df is None or risk_df.empty or "store_name" not in risk_df.columns:
        return _empty_figure("Store-Wise Risk Summary", "Store", "Pair Count", theme_mode=p.mode)

    colours = _risk_colours(p)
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
                    marker_color=colours[cat],
                    hovertemplate=f"<b>%{{x}}</b><br>{cat}: %{{y}} items<extra></extra>",
                )
            )
    fig.update_layout(barmode="stack")
    return _apply_chart_style(
        fig,
        title="Store-Wise Risk Breakdown",
        x_label="",
        y_label="Number of Products",
        theme_mode=p.mode,
    )


def build_product_spoilage_chart(
    risk_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Bar chart of average spoilage probability by product across all stores."""
    p = get_theme_palette(theme_mode)
    if risk_df is None or risk_df.empty or "product_name" not in risk_df.columns:
        return _empty_figure("Product Spoilage Probability", "Product", "Avg Spoilage Probability", theme_mode=p.mode)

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
        color_discrete_sequence=list(p.category_palette),
    )
    fig.update_traces(textposition="outside", textfont_color=p.text_primary)
    fig.update_yaxes(
        tickformat=".0%",
        range=[0, min(1.12, max(0.15, float(grouped["spoilage_probability"].max()) * 1.25))],
    )
    return _apply_chart_style(
        fig,
        title="Average Spoilage Risk by Product",
        x_label="",
        y_label="Spoilage Probability",
        theme_mode=p.mode,
    )


def build_financial_risk_chart(
    risk_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Grouped bar: expected spoilage cost + lost revenue by Mysuru store (INR)."""
    p = get_theme_palette(theme_mode)
    if risk_df is None or risk_df.empty or "store_name" not in risk_df.columns:
        return _empty_figure("Financial Risk Exposure (INR)", "Store", "INR", theme_mode=p.mode)

    grouped = risk_df.groupby("store_name", as_index=False).agg(
        expected_spoilage_cost=("expected_spoilage_cost", "sum"),
        expected_lost_revenue=("expected_lost_revenue", "sum"),
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Spoilage Cost",
            x=grouped["store_name"].tolist(),
            y=grouped["expected_spoilage_cost"].tolist(),
            marker_color=p.color_critical,
            hovertemplate="<b>%{x}</b><br>Spoilage: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Missed Sales",
            x=grouped["store_name"].tolist(),
            y=grouped["expected_lost_revenue"].tolist(),
            marker_color=p.color_warning,
            hovertemplate="<b>%{x}</b><br>Missed Sales: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    return _apply_chart_style(
        fig,
        title="Expected Financial Risk by Store (₹)",
        x_label="",
        y_label="INR (₹)",
        theme_mode=p.mode,
    )


def build_expiry_timeline_chart(
    risk_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Bar chart of units expiring in 1d / 3d / 7d by product."""
    p = get_theme_palette(theme_mode)
    if risk_df is None or risk_df.empty or "expiring_1d_units" not in risk_df.columns:
        return _empty_figure("Expiry Timeline by Product", "Product", "Units Expiring", theme_mode=p.mode)

    grouped = (
        risk_df.groupby("product_name", as_index=False)
        .agg(
            expiring_1d=("expiring_1d_units", "sum"),
            expiring_3d=("expiring_3d_units", "sum"),
            expiring_7d=("expiring_7d_units", "sum"),
        )
        .sort_values("expiring_7d", ascending=False)
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Expires in 1 Day",
            x=grouped["product_name"].tolist(),
            y=grouped["expiring_1d"].tolist(),
            marker_color=p.color_critical,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Expires in 3 Days",
            x=grouped["product_name"].tolist(),
            y=grouped["expiring_3d"].tolist(),
            marker_color=p.color_warning,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Expires in 7 Days",
            x=grouped["product_name"].tolist(),
            y=grouped["expiring_7d"].tolist(),
            marker_color=p.color_info,
        )
    )
    fig.update_layout(barmode="group")
    return _apply_chart_style(
        fig,
        title="Units Approaching Expiry by Window",
        x_label="",
        y_label="Units",
        theme_mode=p.mode,
    )


def build_scenario_comparison_chart(
    comparison_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Compare average stockout probability by product: Without Restocking vs Smart Restocking."""
    p = get_theme_palette(theme_mode)
    if comparison_df is None or comparison_df.empty or "product_name" not in comparison_df.columns:
        return _empty_figure("Stockout Risk Comparison", "Product", "Empty-Shelf Risk", theme_mode=p.mode)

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
            name="Without Restocking",
            x=grouped["product_name"].tolist(),
            y=grouped["no_repl_stockout_prob"].tolist(),
            marker_color=p.color_critical,
            hovertemplate="<b>%{x}</b><br>Without Restocking: %{y:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="With Smart Restocking",
            x=grouped["product_name"].tolist(),
            y=grouped["policy_stockout_prob"].tolist(),
            marker_color=p.primary_green,
            hovertemplate="<b>%{x}</b><br>Smart Restocking: %{y:.1%}<extra></extra>",
        )
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1.08])
    fig.update_layout(barmode="group")
    return _apply_chart_style(
        fig,
        title="7-Day Empty-Shelf Risk by Product: Without Restocking vs. Smart Restocking",
        x_label="",
        y_label="Empty-Shelf Probability",
        theme_mode=p.mode,
    )


# ---------------------------------------------------------------------------
# Phase 5 & Store-Owner Primary SaaS Charts
# ---------------------------------------------------------------------------


def build_agent_role_breakdown_chart(
    recs_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Plot recommendation count and expected INR recovery by action category."""
    p = get_theme_palette(theme_mode)
    if recs_df is None or recs_df.empty or "agent_role" not in recs_df.columns:
        return _empty_figure("Recommendations by Category", "Category", "Count", theme_mode=p.mode)

    role_labels = {
        "demand": "Demand Agent",
        "freshness": "Freshness Agent",
        "transfer": "Transfer Agent",
        "markdown": "Markdown Agent",
        "replenishment": "Replenishment Agent",
    }
    grouped = (
        recs_df.groupby("agent_role", as_index=False)
        .agg(
            rec_count=("recommendation_id", "count"),
            recovery_inr=("expected_recovery_value", "sum"),
        )
        .sort_values("rec_count", ascending=False)
    )
    grouped["agent_label"] = grouped["agent_role"].map(role_labels).fillna(grouped["agent_role"].str.title())

    fig = px.bar(
        grouped,
        x="agent_label",
        y="rec_count",
        color="agent_label",
        text="rec_count",
        custom_data=["recovery_inr"],
        color_discrete_sequence=list(p.category_palette),
    )
    fig.update_traces(
        textposition="outside",
        textfont_color=p.text_primary,
        hovertemplate="<b>%{x}</b><br>Actions: %{y}<br>Projected Benefit: ₹%{customdata[0]:,.0f}<extra></extra>",
    )
    max_y = float(grouped["rec_count"].max())
    fig.update_yaxes(range=[0, max(5.0, max_y * 1.24)])
    fig.update_layout(showlegend=False)
    return _apply_chart_style(
        fig,
        title="Recommendations by AI Agent",
        x_label="",
        y_label="Count",
        theme_mode=p.mode,
    )


def build_approval_status_chart(
    recs_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Donut chart displaying human review governance status (PENDING / APPROVED / REJECTED)."""
    p = get_theme_palette(theme_mode)
    if recs_df is None or recs_df.empty or "approval_status" not in recs_df.columns:
        return _empty_figure("Review Status", "Status", "Count", theme_mode=p.mode)

    colours = _approval_colours(p)
    order = ["PENDING", "APPROVED", "REJECTED"]
    counts = recs_df["approval_status"].value_counts().reindex(order, fill_value=0)
    fig = go.Figure(
        go.Pie(
            labels=order,
            values=counts.values,
            hole=0.58,
            marker=dict(colors=[colours[s] for s in order], line=dict(color=p.bg_card, width=2)),
            textinfo="label+value",
            textfont=dict(color=p.text_primary, size=12),
            hovertemplate="%{label}: %{value} actions (%{percent})<extra></extra>",
        )
    )
    return _apply_chart_style(fig, title="Approval Review Status", horizontal_legend=True, theme_mode=p.mode)


def build_simple_store_health_chart(
    store_inv_df: pd.DataFrame | None = None,
    risk_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Clean bar chart showing healthy vs. needs-attention products per Mysuru store."""
    p = get_theme_palette(theme_mode)
    if risk_df is not None and not risk_df.empty and "store_name" in risk_df.columns:
        df = risk_df.copy()
        df["health_group"] = (
            df["risk_category"]
            .map(
                {
                    "GREEN": "Healthy",
                    "YELLOW": "Watch Soon",
                    "ORANGE": "Watch Soon",
                    "RED": "Urgent Today",
                }
            )
            .fillna("Watch Soon")
        )
        piv = (
            df.groupby(["store_name", "health_group"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=["Healthy", "Watch Soon", "Urgent Today"], fill_value=0)
        )
        fig = go.Figure()
        palette = {
            "Healthy": p.primary_green,
            "Watch Soon": p.color_warning,
            "Urgent Today": p.color_critical,
        }
        for col in ["Healthy", "Watch Soon", "Urgent Today"]:
            fig.add_trace(
                go.Bar(
                    name=col,
                    x=piv.index.tolist(),
                    y=piv[col].tolist(),
                    marker_color=palette[col],
                    hovertemplate=f"<b>%{{x}}</b><br>{col}: %{{y}} products<extra></extra>",
                )
            )
        fig.update_layout(barmode="stack")
        return _apply_chart_style(
            fig,
            title="Store Shelf Health Across Mysuru",
            x_label="",
            y_label="Number of Products",
            height=350,
            theme_mode=p.mode,
        )

    return build_store_inventory_chart(store_inv_df, theme_mode=p.mode)


def build_simple_demand_chart(
    history_df: pd.DataFrame | None = None,
    forecast_df: pd.DataFrame | None = None,
    product_label: str = "All Products",
    theme_mode: str | None = None,
) -> go.Figure:
    """Plain-language 7-day sales forecast chart clearly distinguishing Observed History vs. P10/P50/P90 Forecast."""
    p = get_theme_palette(theme_mode)
    has_hist = history_df is not None and not history_df.empty
    has_fcst = forecast_df is not None and not forecast_df.empty
    title = f"Observed Daily Sales vs. 7-Day LightGBM Forecast (P10 / P50 / P90) — {product_label}"
    if not has_hist and not has_fcst:
        return _empty_figure(title=title, x_label="Date", y_label="Units", theme_mode=p.mode)

    fig = go.Figure()
    if has_hist:
        hist = history_df.sort_values("date").tail(21)
        fig.add_trace(
            go.Scatter(
                x=hist["date"],
                y=hist["units_sold"],
                mode="lines+markers",
                name="Observed Historical Sales",
                line=dict(color=p.color_info, width=2.3),
                marker=dict(size=5, color=p.color_info),
                hovertemplate="Observed Sales: %{y:,.0f} units<extra></extra>",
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
                name="P90 Upper Forecast",
                line=dict(color=p.primary_green, width=1.0, dash="dot"),
                hovertemplate="P90 High Forecast: %{y:,.0f} units<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fcst["forecast_date"],
                y=fcst["p10_demand"],
                mode="lines",
                name="P10–P90 Uncertainty Band (80%)",
                fill="tonexty",
                fillcolor=p.cone_fill,
                line=dict(color=p.primary_green, width=1.0, dash="dot"),
                hovertemplate="P10 Low Forecast: %{y:,.0f} units<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fcst["forecast_date"],
                y=fcst["p50_demand"],
                mode="lines+markers",
                name="P50 Expected Forecast (Median)",
                line=dict(color=p.primary_green, width=3.0),
                marker=dict(size=7, color=p.primary_green),
                hovertemplate="P50 Median Forecast: %{y:,.0f} units<extra></extra>",
            )
        )

    fig.update_layout(hovermode="x unified")
    return _apply_chart_style(
        fig,
        title=title,
        x_label="",
        y_label="Units per Day",
        height=380,
        theme_mode=p.mode,
    )


def build_stock_vs_demand_chart(
    stock_vs_demand_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Compare current shelf stock against expected 7-day customer demand per product."""
    p = get_theme_palette(theme_mode)
    if stock_vs_demand_df is None or stock_vs_demand_df.empty:
        return _empty_figure("Current Shelf Stock vs. Next 7 Days Demand", "Product", "Units", theme_mode=p.mode)

    df = stock_vs_demand_df.sort_values("expected_7d_demand", ascending=False)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Current Stock on Shelf",
            x=df["product_name"].tolist(),
            y=df["current_stock"].tolist(),
            marker_color=p.color_info,
            hovertemplate="<b>%{x}</b><br>Current Stock: %{y:,.0f} units<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Expected 7-Day Demand",
            x=df["product_name"].tolist(),
            y=df["expected_7d_demand"].tolist(),
            marker_color=p.primary_green,
            hovertemplate="<b>%{x}</b><br>Expected 7-Day Sales: %{y:,.0f} units<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    return _apply_chart_style(
        fig,
        title="Current Shelf Stock vs. Expected 7-Day Customer Demand",
        x_label="",
        y_label="Units",
        height=370,
        theme_mode=p.mode,
    )


def build_simple_restocking_comparison_chart(
    comparison_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Plain-language chart comparing missed sales & risk Without Restocking vs. Smart Regular Restocking."""
    p = get_theme_palette(theme_mode)
    if comparison_df is None or comparison_df.empty or "store_name" not in comparison_df.columns:
        return _empty_figure("Benefits of Regular Restocking", "Store", "INR (₹)", theme_mode=p.mode)

    single_store = comparison_df["store_name"].nunique() == 1 and "category" in comparison_df.columns
    group_col = "category" if single_store else "store_name"
    grouped = (
        comparison_df.groupby(group_col, as_index=False)
        .agg(
            without_restock_loss=("no_repl_total_exposure", "sum"),
            with_smart_restock_loss=("policy_total_exposure", "sum"),
        )
        .sort_values("without_restock_loss", ascending=False)
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Without Regular Restocking",
            x=grouped[group_col].tolist(),
            y=grouped["without_restock_loss"].tolist(),
            marker_color=p.color_critical,
            hovertemplate="<b>%{x}</b><br>Risk Without Restocking: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="With Smart Regular Restocking",
            x=grouped[group_col].tolist(),
            y=grouped["with_smart_restock_loss"].tolist(),
            marker_color=p.primary_green,
            hovertemplate="<b>%{x}</b><br>Remaining Risk with Smart Restocking: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    chart_title = (
        f"7-Day Revenue & Waste Risk by Category — {comparison_df['store_name'].iloc[0]}"
        if single_store
        else "7-Day Revenue & Waste Risk: Without Restocking vs. Smart Regular Restocking"
    )
    return _apply_chart_style(
        fig,
        title=chart_title,
        x_label="",
        y_label="Estimated Risk Value (₹)",
        height=370,
        theme_mode=p.mode,
    )


def build_store_performance_chart(
    perf_df: pd.DataFrame | None = None,
    theme_mode: str | None = None,
) -> go.Figure:
    """Plot projected benefit (INR) by Mysuru store, separating Authorized (Approved) vs. Pending Review."""
    p = get_theme_palette(theme_mode)
    title = "Projected Benefit by Store: Authorized vs. Pending Review (₹)"
    if perf_df is None or perf_df.empty or "store_name" not in perf_df.columns:
        return _empty_figure(title, "Store", "Projected Benefit (₹)", theme_mode=p.mode)

    has_split = {"approved_benefit_inr", "pending_benefit_inr"}.issubset(perf_df.columns)
    if has_split:
        ordered = perf_df.assign(
            _total=perf_df["approved_benefit_inr"] + perf_df["pending_benefit_inr"]
        ).sort_values("_total", ascending=False)
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Authorized (Approved)",
                x=ordered["store_name"].tolist(),
                y=ordered["approved_benefit_inr"].tolist(),
                marker_color=p.primary_green,
                hovertemplate="<b>%{x}</b><br>Authorized (Approved): ₹%{y:,.0f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Pending Review",
                x=ordered["store_name"].tolist(),
                y=ordered["pending_benefit_inr"].tolist(),
                marker_color=p.color_warning,
                hovertemplate="<b>%{x}</b><br>Pending Review: ₹%{y:,.0f}<extra></extra>",
            )
        )
        max_y = float(
            max(
                ordered["approved_benefit_inr"].max(),
                ordered["pending_benefit_inr"].max(),
                0.0,
            )
        )
        fig.update_yaxes(range=[0, max(100.0, max_y * 1.25)])
        fig.update_layout(barmode="group")
        return _apply_chart_style(
            fig,
            title=title,
            x_label="",
            y_label="Projected Benefit (₹)",
            height=350,
            theme_mode=p.mode,
        )

    val_col = "projected_benefit_inr" if "projected_benefit_inr" in perf_df.columns else "money_recovered_inr"
    ordered = perf_df.sort_values(val_col, ascending=False)
    fig = px.bar(
        ordered,
        x="store_name",
        y=val_col,
        text=ordered[val_col].apply(lambda v: f"₹{v:,.0f}"),
    )
    fig.update_traces(
        marker_color=p.primary_green,
        textposition="outside",
        textfont_color=p.text_primary,
        hovertemplate="<b>%{x}</b><br>Projected Benefit: ₹%{y:,.0f}<extra></extra>",
    )
    max_y = float(ordered[val_col].max()) if not ordered.empty else 100.0
    fig.update_yaxes(range=[0, max(100.0, max_y * 1.24)])
    fig.update_layout(showlegend=False)
    return _apply_chart_style(
        fig,
        title=title,
        x_label="",
        y_label="Projected Benefit (₹)",
        height=350,
        theme_mode=p.mode,
    )


def build_single_store_category_health_chart(
    risk_df: pd.DataFrame | None = None,
    store_label: str = "Assigned Store",
    theme_mode: str | None = None,
) -> go.Figure:
    """Stacked bar showing Healthy vs. Watch Soon vs. Urgent Today products by category for one store."""
    p = get_theme_palette(theme_mode)
    title = f"Shelf Health by Category — {store_label}"
    if risk_df is None or risk_df.empty or "category" not in risk_df.columns:
        return _empty_figure(title, "Category", "Number of Products", theme_mode=p.mode)

    df = risk_df.copy()
    df["health_group"] = (
        df["risk_category"]
        .map(
            {
                "GREEN": "Healthy",
                "YELLOW": "Watch Soon",
                "ORANGE": "Watch Soon",
                "RED": "Urgent Today",
            }
        )
        .fillna("Watch Soon")
    )
    piv = (
        df.groupby(["category", "health_group"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Healthy", "Watch Soon", "Urgent Today"], fill_value=0)
    )
    fig = go.Figure()
    palette = {
        "Healthy": p.primary_green,
        "Watch Soon": p.color_warning,
        "Urgent Today": p.color_critical,
    }
    for col in ["Healthy", "Watch Soon", "Urgent Today"]:
        fig.add_trace(
            go.Bar(
                name=col,
                x=piv.index.tolist(),
                y=piv[col].tolist(),
                marker_color=palette[col],
                hovertemplate=f"<b>%{{x}}</b><br>{col}: %{{y}} products<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack")
    return _apply_chart_style(
        fig,
        title=title,
        x_label="",
        y_label="Number of Products",
        height=350,
        theme_mode=p.mode,
    )


def build_category_performance_chart(
    cat_perf_df: pd.DataFrame | None = None,
    store_label: str = "Assigned Store",
    theme_mode: str | None = None,
) -> go.Figure:
    """Plot projected benefit (INR) by product category, separating Authorized vs. Pending Review."""
    p = get_theme_palette(theme_mode)
    title = f"Projected Benefit by Category: Authorized vs. Pending — {store_label}"
    if cat_perf_df is None or cat_perf_df.empty or "category" not in cat_perf_df.columns:
        return _empty_figure(title, "Category", "Projected Benefit (₹)", theme_mode=p.mode)

    has_split = {"approved_benefit_inr", "pending_benefit_inr"}.issubset(cat_perf_df.columns)
    if has_split:
        ordered = cat_perf_df.assign(
            _total=cat_perf_df["approved_benefit_inr"] + cat_perf_df["pending_benefit_inr"]
        ).sort_values("_total", ascending=False)
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Authorized (Approved)",
                x=ordered["category"].tolist(),
                y=ordered["approved_benefit_inr"].tolist(),
                marker_color=p.primary_green,
                hovertemplate="<b>%{x}</b><br>Authorized (Approved): ₹%{y:,.0f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Pending Review",
                x=ordered["category"].tolist(),
                y=ordered["pending_benefit_inr"].tolist(),
                marker_color=p.color_warning,
                hovertemplate="<b>%{x}</b><br>Pending Review: ₹%{y:,.0f}<extra></extra>",
            )
        )
        max_y = float(
            max(
                ordered["approved_benefit_inr"].max(),
                ordered["pending_benefit_inr"].max(),
                0.0,
            )
        )
        fig.update_yaxes(range=[0, max(100.0, max_y * 1.25)])
        fig.update_layout(barmode="group")
        return _apply_chart_style(
            fig,
            title=title,
            x_label="",
            y_label="Projected Benefit (₹)",
            height=350,
            theme_mode=p.mode,
        )

    val_col = "projected_benefit_inr" if "projected_benefit_inr" in cat_perf_df.columns else "money_recovered_inr"
    ordered = cat_perf_df.sort_values(val_col, ascending=False)
    fig = px.bar(
        ordered,
        x="category",
        y=val_col,
        color="category",
        text=ordered[val_col].apply(lambda v: f"₹{v:,.0f}"),
        color_discrete_sequence=list(p.category_palette),
    )
    fig.update_traces(
        textposition="outside",
        textfont_color=p.text_primary,
        hovertemplate="<b>%{x}</b><br>Projected Benefit: ₹%{y:,.0f}<extra></extra>",
    )
    max_y = float(ordered[val_col].max()) if not ordered.empty else 100.0
    fig.update_yaxes(range=[0, max(100.0, max_y * 1.25)])
    fig.update_layout(showlegend=False)
    return _apply_chart_style(
        fig,
        title=title,
        x_label="",
        y_label="Projected Benefit (₹)",
        height=350,
        theme_mode=p.mode,
    )
