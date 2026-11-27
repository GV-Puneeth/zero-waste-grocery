"""Modular view renderers for each page in the Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from config.settings import Settings
from dashboard.charts import (
    build_agent_role_breakdown_chart,
    build_approval_status_chart,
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
    load_agent_run_summary,
    load_dashboard_snapshot,
    load_latest_agent_recommendations,
    load_latest_forecast_run,
    load_latest_forecasts_df,
    load_latest_risk_assessments,
    load_latest_scenario_comparisons,
    load_observed_sales_detail_df,
    load_risk_run_metadata,
    load_stores_df,
    update_recommendation_approval,
)
from forecasting.predict import generate_seven_day_forecasts
from forecasting.train import train_quantile_forecaster
from orchestrator.workflow import ZeroWasteOrchestrator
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


def _render_agent_decisions(
    db: DatabaseConnection,
    settings: Settings,
    selected_store_id: str | None,
) -> None:
    """Render Phase 5 five-agent advisory dashboard and strict human-in-the-loop review controls."""
    import json

    st.header("Five-Agent AI Advisory & Human Approval Center")
    st.caption(
        "Human-in-the-Loop Governance: All recommendations start as **PENDING**. "
        "Approving or rejecting records review status only — agents never auto-execute transfers, "
        "modify inventory, apply markdowns, or create purchase orders. All quantities and INR values "
        "are computed deterministically in Python."
    )

    api_status = "Configured" if settings.gemini.is_configured else "Deterministic Fallback Mode"
    ctrl_col1, ctrl_col2 = st.columns([3, 1])
    run_summary = load_agent_run_summary(db)
    with ctrl_col1:
        if run_summary is not None:
            st.success(
                f"Latest Run: `{run_summary['run_id']}` | "
                f"Gemini Model: `{settings.gemini.model}` ({api_status}) | "
                f"Gemini Verified: `{int(run_summary['gemini_verified_count'])}` | "
                f"Fallback: `{int(run_summary['fallback_count'])}`"
            )
        else:
            st.info(
                f"Gemini Model: `{settings.gemini.model}` ({api_status}). "
                "Run the five-agent advisory cycle to generate PENDING recommendations."
            )
    with ctrl_col2:
        if st.button("Run 5-Agent Advisory Cycle", type="primary"):
            with st.spinner("Running Demand, Freshness, Transfer, Markdown, and Replenishment agents..."):
                orchestrator = ZeroWasteOrchestrator.from_settings(settings=settings, db_path=db.db_path)
                orchestrator.run_advisory_cycle(store_id=selected_store_id, persist_db=True, persist_csv=True)
            st.rerun()

    if run_summary is None:
        return

    f_col1, f_col2 = st.columns(2)
    role_options = {
        "All 5 Specialized Agents": None,
        "Demand Agent": "demand",
        "Freshness Agent": "freshness",
        "Transfer Agent": "transfer",
        "Markdown Agent": "markdown",
        "Replenishment Agent": "replenishment",
    }
    status_options = {
        "All Review Statuses": None,
        "PENDING": "PENDING",
        "APPROVED": "APPROVED",
        "REJECTED": "REJECTED",
    }
    with f_col1:
        selected_role_label = st.selectbox("Filter by Agent", options=list(role_options.keys()), index=0)
    with f_col2:
        selected_status_label = st.selectbox("Filter by Approval Status", options=list(status_options.keys()), index=0)

    all_recs_df = load_latest_agent_recommendations(db, store_id=selected_store_id)
    filtered_df = load_latest_agent_recommendations(
        db,
        store_id=selected_store_id,
        agent_role=role_options[selected_role_label],
        approval_status=status_options[selected_status_label],
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Total Advisories", int(len(all_recs_df)))
    k2.metric("Pending Review", int((all_recs_df["approval_status"] == "PENDING").sum()) if not all_recs_df.empty else 0)
    k3.metric("Approved", int((all_recs_df["approval_status"] == "APPROVED").sum()) if not all_recs_df.empty else 0)
    k4.metric("Rejected", int((all_recs_df["approval_status"] == "REJECTED").sum()) if not all_recs_df.empty else 0)
    k5.metric(
        "Expected Waste Saved",
        f"{all_recs_df['expected_waste_reduction_units'].sum():,.1f} u" if not all_recs_df.empty else "0.0 u",
    )
    k6.metric(
        "Expected Value Recovery",
        f"₹{all_recs_df['expected_recovery_value'].sum():,.0f}" if not all_recs_df.empty else "₹0",
    )

    ch_col1, ch_col2 = st.columns(2)
    with ch_col1:
        st.plotly_chart(build_agent_role_breakdown_chart(all_recs_df))
    with ch_col2:
        st.plotly_chart(build_approval_status_chart(all_recs_df))

    tab_review, tab_table = st.tabs(["Human Review & Approval Queue", "All Structured Recommendations"])

    with tab_review:
        if filtered_df.empty:
            st.info("No recommendations match the current filter selection.")
        else:
            rec_labels = {
                f"[{row['approval_status']}] {row['recommendation_id']} | {row['agent_role'].upper()} | {row['summary']}": row
                for _, row in filtered_df.iterrows()
            }
            chosen_label = st.selectbox("Select Recommendation to Inspect & Review", options=list(rec_labels.keys()))
            chosen = rec_labels[chosen_label]

            st.markdown(f"**Summary:** {chosen['summary']}")
            st.markdown(f"**Explanation & Rationale:** {chosen['rationale']}")
            st.caption(
                f"Store: `{chosen['store_name']} ({chosen['store_id']})` | "
                f"Product: `{chosen['product_name']} ({chosen['sku_id']})` | "
                f"Batch: `{chosen['batch_id']}` | "
                f"Action: `{chosen['action_type']}` | "
                f"Source: `{chosen['generation_source']}` | "
                f"Confidence: `{float(chosen['confidence']):.0%}`"
            )

            with st.expander("Deterministic Python Parameters & Validation Audit Flags", expanded=False):
                try:
                    st.json(json.loads(chosen["parameters_json"]))
                except Exception:
                    st.code(str(chosen["parameters_json"]))
                st.write("Validation Flags:", chosen["validation_flags_json"])

            rev_col1, rev_col2, rev_col3, rev_col4 = st.columns([2, 3, 1, 1])
            with rev_col1:
                reviewer_name = st.text_input("Reviewer Name", value=chosen["approved_by"] or "Mysuru Ops Manager")
            with rev_col2:
                review_notes = st.text_input("Review Notes", value=chosen["review_notes"] or "")
            with rev_col3:
                if st.button("Approve", type="primary", key=f"approve_{chosen['recommendation_id']}"):
                    update_recommendation_approval(
                        db,
                        recommendation_id=str(chosen["recommendation_id"]),
                        approval_status="APPROVED",
                        approved_by=reviewer_name,
                        review_notes=review_notes,
                    )
                    st.rerun()
            with rev_col4:
                if st.button("Reject", key=f"reject_{chosen['recommendation_id']}"):
                    update_recommendation_approval(
                        db,
                        recommendation_id=str(chosen["recommendation_id"]),
                        approval_status="REJECTED",
                        approved_by=reviewer_name,
                        review_notes=review_notes,
                    )
                    st.rerun()

    with tab_table:
        display_cols = [
            "recommendation_id",
            "approval_status",
            "agent_role",
            "store_name",
            "product_name",
            "batch_id",
            "action_type",
            "expected_waste_reduction_units",
            "expected_recovery_value",
            "confidence",
            "generation_source",
            "summary",
            "approved_by",
            "reviewed_at",
        ]
        present_cols = [c for c in display_cols if c in filtered_df.columns]
        st.dataframe(filtered_df[present_cols] if not filtered_df.empty else filtered_df, hide_index=True)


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
    db = DatabaseConnection(settings.database.sqlite_path)
    latest_fc = load_latest_forecasts_df(db)
    active_horizon_days = int(latest_fc["forecast_date"].nunique()) if not latest_fc.empty else 7
    selected_page = render_sidebar(settings, active_horizon_days=active_horizon_days)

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
        _render_agent_decisions(db, settings, selected_store_id)
    elif selected_page == "Evaluation":
        _render_evaluation_placeholder()
