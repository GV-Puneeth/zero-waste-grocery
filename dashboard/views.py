"""Modular view renderers for each page in the Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from config.settings import Settings
from dashboard.charts import (
    build_category_inventory_chart,
    build_daily_sales_chart,
    build_demand_forecast_chart,
    build_expiry_timeline_chart,
    build_financial_risk_chart,
    build_product_forecast_chart,
    build_product_spoilage_chart,
    build_risk_distribution_chart,
    build_scenario_comparison_chart,
    build_spoilage_risk_chart,
    build_store_forecast_chart,
    build_store_inventory_chart,
    build_store_risk_chart,
    build_waste_recovery_chart,
)
from dashboard.layout import configure_page, render_sidebar
from data.simulator import RetailDataSimulator, SimulationConfig
from database.connection import DatabaseConnection
from database.db import (
    has_simulated_data,
    load_dashboard_snapshot,
    load_latest_forecast_run,
    load_latest_forecasts_df,
    load_latest_risk_assessments,
    load_latest_scenario_comparisons,
    load_observed_sales_detail_df,
    load_risk_run_metadata,
    load_stores_df,
)
from forecasting.predict import generate_seven_day_forecasts
from forecasting.train import train_quantile_forecaster
from risk_engine.pipeline import run_monte_carlo_scenario_comparison


def _ensure_data_ready(db: DatabaseConnection, settings: Settings) -> None:
    """Prompt or generate Mysuru simulated data when SQLite has not been populated yet."""
    if has_simulated_data(db):
        return

    st.warning("No simulated store or sales records found in SQLite yet.")
    if st.button("Generate 24-Month Mysuru Retail Dataset", type="primary"):
        with st.spinner("Simulating 6 Mysuru stores, 14 products, and 24 months of daily history..."):
            simulator = RetailDataSimulator(
                SimulationConfig(seed=settings.forecast.random_seed)
            )
            simulator.simulate(persist_csv=True, persist_db=True, db_path=db.db_path)
        st.rerun()


def _render_overview(snapshot: dict[str, Any], selected_store_id: str | None, lookahead_days: int) -> None:
    """Render live observed operational KPIs, store/category inventory, sales, and expiry alerts."""
    del selected_store_id
    st.header("Zero-Waste Grocery Control Tower (Mysuru Network)")
    st.caption(
        f"Displaying strictly observed operational data as of {snapshot['latest_date']} "
        "(ground-truth records remain isolated for evaluation only)."
    )

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Mysuru Stores", snapshot["stores_count"])
    col2.metric("Grocery Products", snapshot["products_count"])
    col3.metric("Total Inventory", f"{snapshot['total_inventory_units']:,.0f} units")
    col4.metric(
        "Latest Daily Sales",
        f"{snapshot['latest_daily_sales']:,.0f} units",
        delta=f"Avg {snapshot['avg_daily_sales']:,.0f}/day",
    )
    col5.metric(
        f"Nearing Expiry (≤{lookahead_days}d)",
        f"{snapshot['expiring_units']:,.0f} units",
        delta=f"{snapshot['expiring_batches_count']} lots / {snapshot['expiring_sku_count']} SKUs",
        delta_color="off",
    )

    st.plotly_chart(build_daily_sales_chart(snapshot["daily_sales_df"]))

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(build_store_inventory_chart(snapshot["store_inventory_df"]))
    with chart_col2:
        st.plotly_chart(build_category_inventory_chart(snapshot["category_inventory_df"]))

    st.subheader(f"Products Nearing Expiry (Within {lookahead_days} Days)")
    expiring_df = snapshot["nearing_expiry_df"]
    if expiring_df.empty:
        st.info("No active observable lots are expiring within the selected lookahead window.")
    else:
        st.plotly_chart(build_spoilage_risk_chart(expiring_df))
        st.dataframe(expiring_df, hide_index=True)

    with st.expander("Mysuru Stores (6) & Product Catalog (14)", expanded=False):
        tab_stores, tab_products, tab_inv = st.tabs(["6 Mysuru Stores", "14 Products", "Store & Category Summary"])
        with tab_stores:
            st.dataframe(snapshot["stores_df"], hide_index=True)
        with tab_products:
            display_cols = [
                "sku_id",
                "name",
                "category",
                "unit",
                "purchase_price",
                "selling_price",
                "shelf_life_days",
                "storage_requirements",
            ]
            st.dataframe(snapshot["products_df"][display_cols], hide_index=True)
        with tab_inv:
            st.write("**Store-Wise Inventory**")
            st.dataframe(snapshot["store_inventory_df"], hide_index=True)
            st.write("**Category-Wise Inventory**")
            st.dataframe(snapshot["category_inventory_df"], hide_index=True)


def _render_demand_forecasting(
    db: DatabaseConnection,
    snapshot: dict[str, Any],
    selected_store_id: str | None,
) -> None:
    """Render LightGBM P10/P50/P90 7-day demand forecasts, metrics, and training status."""
    st.header("Probabilistic Demand Forecasting (LightGBM Quantile)")
    st.caption(
        "Trained strictly on observed historical data with chronological train/val/test splits "
        "(ground truth excluded)."
    )

    latest_run = load_latest_forecast_run(db)
    all_forecasts_df = load_latest_forecasts_df(db)

    ctrl_col1, ctrl_col2 = st.columns([3, 1])
    with ctrl_col1:
        if latest_run is not None:
            st.success(
                f"Model Status: **Trained** (`{latest_run['model_version']}`) | "
                f"Run `{latest_run['run_id']}` | "
                f"Train `{latest_run['train_start']} → {latest_run['train_end']}` | "
                f"Val `{latest_run['val_start']} → {latest_run['val_end']}` | "
                f"Test `{latest_run['test_start']} → {latest_run['test_end']}`"
            )
        else:
            st.warning("Model Status: Not trained yet. Train LightGBM quantile models to generate 7-day forecasts.")
    with ctrl_col2:
        button_label = "Retrain & Forecast (7d)" if latest_run is not None else "Train & Forecast (7d)"
        if st.button(button_label, type="primary"):
            with st.spinner("Training P10/P50/P90 LightGBM models and generating 7-day forecasts..."):
                out = train_quantile_forecaster(db_path=db.db_path)
                generate_seven_day_forecasts(horizon_days=7, db_path=db.db_path, run_id=out.run_id)
            st.rerun()

    if latest_run is None or all_forecasts_df.empty:
        st.plotly_chart(build_demand_forecast_chart(snapshot["daily_sales_df"]))
        return

    # Accuracy metrics vs. same-weekday baseline (evaluated strictly on eligible observed test records)
    st.subheader("Model Accuracy Metrics (Observed Chronological Test Split)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("MAE (P50)", f"{latest_run['mae']:.2f}", delta=f"Baseline {latest_run['baseline_mae']:.2f}", delta_color="inverse")
    m2.metric("RMSE (P50)", f"{latest_run['rmse']:.2f}", delta=f"Baseline {latest_run['baseline_rmse']:.2f}", delta_color="inverse")
    m3.metric("WAPE (P50)", f"{latest_run['wmape'] * 100:.2f}%", delta=f"Baseline {latest_run['baseline_wmape'] * 100:.2f}%", delta_color="inverse")
    m4.metric("Mean Pinball Loss", f"{latest_run['mean_pinball_loss']:.2f}")
    m5.metric("P10–P90 Coverage", f"{latest_run['coverage_80pct'] * 100:.1f}%")

    st.caption(
        f"Quantile Pinball Loss — P10: `{latest_run['pinball_p10']:.3f}` | "
        f"P50: `{latest_run['pinball_p50']:.3f}` | "
        f"P90: `{latest_run['pinball_p90']:.3f}` | "
        f"Eligible uncensored test rows: `{latest_run['eligible_test_rows']:,}` "
        f"(excluded stockout-censored test rows: `{latest_run['censored_test_rows']:,}`)."
    )

    # Interactive SKU drill-down on the forecasting view
    products_df = snapshot["products_df"]
    sku_options: dict[str, str | None] = {"All 14 Products (Aggregate)": None}
    for _, row in products_df.iterrows():
        sku_options[f"{row['name']} ({row['sku_id']})"] = str(row["sku_id"])
    selected_sku_label = st.selectbox("Product Filter for Trend Chart", options=list(sku_options.keys()), index=0)
    selected_sku_id = sku_options[selected_sku_label]

    filtered_forecasts = all_forecasts_df.copy()
    if selected_store_id:
        filtered_forecasts = filtered_forecasts[filtered_forecasts["store_id"] == selected_store_id]
    if selected_sku_id:
        filtered_forecasts = filtered_forecasts[filtered_forecasts["sku_id"] == selected_sku_id]

    if selected_sku_id:
        detail_df = load_observed_sales_detail_df(db, store_id=selected_store_id, limit_days=45)
        detail_df = detail_df[detail_df["sku_id"] == selected_sku_id]
        hist_trend = (
            detail_df.assign(date=pd.to_datetime(detail_df["date"]))
            .groupby("date", as_index=False)["observed_units_sold"]
            .sum()
            .rename(columns={"observed_units_sold": "units_sold"})
        )
    else:
        hist_trend = snapshot["daily_sales_df"]

    st.plotly_chart(build_demand_forecast_chart(hist_trend, filtered_forecasts))

    # 7-Day Forecast Totals KPIs
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("7-Day Forecast Records", f"{len(filtered_forecasts):,}")
    f2.metric("7-Day P10 Total", f"{filtered_forecasts['p10_demand'].sum():,.0f} units")
    f3.metric("7-Day P50 Total", f"{filtered_forecasts['p50_demand'].sum():,.0f} units")
    f4.metric("7-Day P90 Total", f"{filtered_forecasts['p90_demand'].sum():,.0f} units")

    # Store-wise & Product-wise 7-day forecast charts
    fc_col1, fc_col2 = st.columns(2)
    with fc_col1:
        st.plotly_chart(build_store_forecast_chart(all_forecasts_df))
    with fc_col2:
        store_scoped_forecasts = (
            all_forecasts_df[all_forecasts_df["store_id"] == selected_store_id]
            if selected_store_id
            else all_forecasts_df
        )
        st.plotly_chart(build_product_forecast_chart(store_scoped_forecasts))

    tab_daily, tab_store_agg, tab_prod_agg = st.tabs(
        ["7-Day Store-SKU Forecasts", "Store-Wise 7-Day Summary", "Product-Wise 7-Day Summary"]
    )
    with tab_daily:
        display_df = filtered_forecasts.copy()
        display_df["forecast_date"] = pd.to_datetime(display_df["forecast_date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(display_df, hide_index=True)
    with tab_store_agg:
        store_summary = (
            all_forecasts_df.groupby(["store_id", "store_name"], as_index=False)[
                ["p10_demand", "p50_demand", "p90_demand"]
            ]
            .sum()
            .round(1)
            .sort_values("p50_demand", ascending=False)
        )
        st.dataframe(store_summary, hide_index=True)
    with tab_prod_agg:
        prod_summary = (
            store_scoped_forecasts.groupby(["sku_id", "product_name", "category"], as_index=False)[
                ["p10_demand", "p50_demand", "p90_demand"]
            ]
            .sum()
            .round(1)
            .sort_values("p50_demand", ascending=False)
        )
        st.dataframe(prod_summary, hide_index=True)


def _render_spoilage_risk(
    db: DatabaseConnection,
    snapshot: dict[str, Any],
    selected_store_id: str | None,
    lookahead_days: int,
) -> None:
    """Render Phase 4 Monte Carlo spoilage/stockout risk and replenishment scenario comparison."""
    st.header("Monte Carlo Spoilage & Stockout Risk Engine")
    st.caption(
        "Evaluates 1,000+ FEFO inventory trajectories over a 7-day LightGBM quantile forecast horizon, "
        "comparing No-Replenishment vs Policy-Based Replenishment on identical demand samples "
        "(strictly observed inputs only)."
    )

    ctrl_col1, ctrl_col2 = st.columns([3, 1])
    meta = load_risk_run_metadata(db, scenario="policy_replenishment")
    with ctrl_col1:
        if meta is not None:
            st.success(
                f"Latest Risk Run: `{meta['run_id']}` | "
                f"Simulations: `{int(meta['simulation_count']):,}` | "
                f"Active Scenario: `{meta.get('scenario', 'policy_replenishment')}`"
            )
        else:
            st.warning("No Monte Carlo risk run found yet. Click the button to run paired scenario simulations.")
    with ctrl_col2:
        if st.button("Run Risk Simulation", type="primary"):
            with st.spinner("Simulating No-Replenishment and Policy-Replenishment scenarios across 84 pairs..."):
                run_monte_carlo_scenario_comparison(db_path=db.db_path, n_simulations=1_000, seed=42)
            st.rerun()

    expiring_df = snapshot["nearing_expiry_df"]
    if meta is None:
        st.plotly_chart(build_spoilage_risk_chart(expiring_df))
        st.subheader(f"Active Lots Expiring Within {lookahead_days} Days")
        st.dataframe(expiring_df, hide_index=True)
        return

    filter_col1, filter_col2, filter_col3 = st.columns(3)
    scenario_options = {
        "Policy-Based Replenishment (Realistic)": "policy_replenishment",
        "No Replenishment (Baseline Upper Bound)": "no_replenishment",
    }
    with filter_col1:
        selected_scenario_label = st.selectbox("Inventory Scenario", options=list(scenario_options.keys()), index=0)
    selected_scenario = scenario_options[selected_scenario_label]

    categories = ["All Categories"] + sorted(snapshot["products_df"]["category"].unique().tolist())
    with filter_col2:
        selected_cat_label = st.selectbox("Product Category", options=categories, index=0)
    selected_category = None if selected_cat_label == "All Categories" else selected_cat_label

    with filter_col3:
        selected_risk_levels = st.multiselect(
            "Risk Tier Filter",
            options=["RED", "ORANGE", "YELLOW", "GREEN"],
            default=["RED", "ORANGE", "YELLOW", "GREEN"],
        )

    risk_df = load_latest_risk_assessments(
        db,
        store_id=selected_store_id,
        category=selected_category,
        scenario=selected_scenario,
    )
    if selected_risk_levels and not risk_df.empty:
        risk_df = risk_df[risk_df["risk_category"].isin(selected_risk_levels)]

    comparison_df = load_latest_scenario_comparisons(
        db,
        store_id=selected_store_id,
        category=selected_category,
    )

    if not comparison_df.empty:
        st.subheader("Scenario Impact Summary (Identical Monte Carlo Demand Samples)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Avg Stockout Prob (Policy)",
            f"{comparison_df['policy_stockout_prob'].mean() * 100:.1f}%",
            delta=f"-{comparison_df['stockout_prob_reduction'].mean() * 100:.1f} pp vs No-Repl",
            delta_color="inverse",
        )
        c2.metric(
            "Avg Spoilage Prob (Policy)",
            f"{comparison_df['policy_spoilage_prob'].mean() * 100:.1f}%",
            delta=f"{comparison_df['spoilage_prob_delta'].mean() * 100:+.1f} pp vs No-Repl",
            delta_color="inverse",
        )
        c3.metric(
            "Lost Revenue Saved (7d)",
            f"₹{comparison_df['lost_revenue_saved'].sum():,.0f}",
            delta=f"Policy Lost: ₹{comparison_df['policy_lost_revenue'].sum():,.0f}",
            delta_color="normal",
        )
        c4.metric(
            "Net Risk Exposure Saved",
            f"₹{comparison_df['net_exposure_reduction'].sum():,.0f}",
            delta=f"Scheduled: {comparison_df['scheduled_receipt_units'].sum():,.0f} units",
            delta_color="off",
        )

    if not risk_df.empty:
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("RED Pairs", int((risk_df["risk_category"] == "RED").sum()))
        k2.metric("ORANGE Pairs", int((risk_df["risk_category"] == "ORANGE").sum()))
        k3.metric("YELLOW Pairs", int((risk_df["risk_category"] == "YELLOW").sum()))
        k4.metric("GREEN Pairs", int((risk_df["risk_category"] == "GREEN").sum()))
        k5.metric("Expected Spoilage Cost", f"₹{risk_df['expected_spoilage_cost'].sum():,.0f}")
        k6.metric("Expected Lost Revenue", f"₹{risk_df['expected_lost_revenue'].sum():,.0f}")

    tab_risk, tab_comp, tab_lots = st.tabs(
        [
            "Active Scenario Risk Analysis",
            "No-Replenishment vs Policy Comparison",
            f"Observable Expiring Lots (≤{lookahead_days}d)",
        ]
    )

    with tab_risk:
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.plotly_chart(build_risk_distribution_chart(risk_df))
        with r_col2:
            st.plotly_chart(build_store_risk_chart(risk_df))

        r_col3, r_col4 = st.columns(2)
        with r_col3:
            st.plotly_chart(build_product_spoilage_chart(risk_df))
        with r_col4:
            st.plotly_chart(build_financial_risk_chart(risk_df))

        st.plotly_chart(build_expiry_timeline_chart(risk_df))
        st.dataframe(risk_df, hide_index=True)

    with tab_comp:
        if comparison_df.empty:
            st.info("Run the latest paired simulation to generate scenario comparison metrics.")
        else:
            st.plotly_chart(build_scenario_comparison_chart(comparison_df))
            st.dataframe(comparison_df, hide_index=True)

    with tab_lots:
        st.plotly_chart(build_spoilage_risk_chart(expiring_df))
        st.dataframe(expiring_df, hide_index=True)


def _render_agents_placeholder() -> None:
    """Preserve non-fake placeholder for Gemini agents until agent phase."""
    st.header("Agentic AI Recommendations (Gemini)")
    st.info(
        "Gemini agents (`InventoryAgent`, `PricingAgent`, `RedistributionAgent`) are not implemented "
        "in this phase. No synthetic recommendations are generated."
    )


def _render_evaluation_placeholder() -> None:
    """Preserve non-fake placeholder for ground-truth business evaluation phase."""
    st.header("Forecast & Business Impact Evaluation")
    st.info(
        "Ground-truth evaluation and waste-reduction ROI backtesting will run in the dedicated evaluation phase. "
        "Ground-truth demand, spoilage, and lost-sales tables remain strictly isolated in SQLite."
    )
    st.plotly_chart(build_waste_recovery_chart())


def render_dashboard(settings: Settings) -> None:
    """Configure page layout, render navigation, and display live observed telemetry."""
    configure_page(settings.app.name)
    selected_page = render_sidebar(settings)
    db = DatabaseConnection(settings.database.sqlite_path)

    _ensure_data_ready(db, settings)
    if not has_simulated_data(db):
        return

    stores_df = load_stores_df(db)
    store_options = {"All Mysuru Stores": None}
    for _, row in stores_df.iterrows():
        store_options[f"{row['store_name']} ({row['store_id']})"] = str(row["store_id"])

    with st.sidebar:
        st.divider()
        st.subheader("Observed Data Filters")
        selected_store_label = st.selectbox("Store", options=list(store_options.keys()), index=0)
        lookahead_days = st.slider("Expiry Lookahead (days)", min_value=1, max_value=14, value=3)

    selected_store_id = store_options[selected_store_label]
    snapshot = load_dashboard_snapshot(db, lookahead_days=lookahead_days, store_id=selected_store_id)

    if selected_page == "Overview":
        _render_overview(snapshot, selected_store_id, lookahead_days)
    elif selected_page == "Demand Forecasting":
        _render_demand_forecasting(db, snapshot, selected_store_id)
    elif selected_page == "Spoilage Risk":
        _render_spoilage_risk(db, snapshot, selected_store_id, lookahead_days)
    elif selected_page == "Agent Decisions":
        _render_agents_placeholder()
    elif selected_page == "Evaluation":
        _render_evaluation_placeholder()
