"""Role-aware dark SaaS view renderers for Admin and Store User dashboards."""

from __future__ import annotations

import html
import json
from typing import Any

import pandas as pd
import streamlit as st

from config.settings import Settings
from dashboard.alerts import (
    ALERT_CATEGORY_LABELS,
    ALERT_EXCESS_INVENTORY,
    ALERT_INCREASING_DEMAND,
    ALERT_LOW_INVENTORY,
    ALERT_NEAR_EXPIRY,
    SEVERITY_CRITICAL,
    SEVERITY_WARNING,
    StoreAlert,
    build_store_alerts,
    summarize_alert_counts,
)
from dashboard.auth import (
    SELECTED_STORE_STATE_KEY,
    UserSession,
    get_authenticated_user,
    render_login_screen,
    resolve_authorized_store_id,
)
from dashboard.charts import (
    build_agent_role_breakdown_chart,
    build_approval_status_chart,
    build_category_performance_chart,
    build_product_forecast_chart,
    build_risk_distribution_chart,
    build_scenario_comparison_chart,
    build_simple_demand_chart,
    build_simple_restocking_comparison_chart,
    build_simple_store_health_chart,
    build_single_store_category_health_chart,
    build_spoilage_risk_chart,
    build_stock_vs_demand_chart,
    build_store_forecast_chart,
    build_store_performance_chart,
    build_store_risk_chart,
)
from dashboard.layout import configure_page, render_sidebar
from dashboard.styles import (
    build_recommendation_impact_metrics,
    build_recommendation_title,
    classify_recommendation_priority,
    format_inr,
    friendly_action_category,
    friendly_recommendation_details,
    get_agent_identity,
    inject_saas_styles,
    render_agent_roster_strip,
    render_alert_card,
    render_alert_summary_strip,
    render_comparison_card,
    render_decision_recorded_bar,
    render_empty_state,
    render_governance_workflow_banner,
    render_info_notice,
    render_priority_card,
    render_recommendation_card,
    render_section_header,
    render_trend_card,
    render_user_registration_card,
    render_welcome_banner,
)
from data.simulator import RetailDataSimulator, SimulationConfig
from database.connection import DatabaseConnection
from database.db import (
    count_pending_user_registrations,
    has_simulated_data,
    list_app_users_df,
    load_agent_run_summary,
    load_all_active_inventory_lots,
    load_dashboard_snapshot,
    load_latest_agent_recommendations,
    load_latest_forecast_run,
    load_latest_forecasts_df,
    load_latest_risk_assessments,
    load_latest_scenario_comparisons,
    load_observed_sales_detail_df,
    load_risk_run_metadata,
    load_stores_df,
    review_user_registration,
    update_recommendation_approval,
)
from forecasting.predict import generate_seven_day_forecasts
from forecasting.train import train_quantile_forecaster
from orchestrator.workflow import ZeroWasteOrchestrator
from risk_engine.pipeline import run_monte_carlo_scenario_comparison


def _ensure_data_ready(db: DatabaseConnection, settings: Settings, user: UserSession) -> None:
    """Prompt to initialize simulated store data only when SQLite is empty."""
    if has_simulated_data(db):
        return

    st.warning("Store data has not been initialized yet.")
    if user.is_admin and st.button("Load Mysuru Store Data", type="primary"):
        with st.spinner("Setting up 6 Mysuru stores and 14 grocery products..."):
            simulator = RetailDataSimulator(SimulationConfig(seed=settings.forecast.random_seed))
            simulator.simulate(persist_csv=True, persist_db=True, db_path=db.db_path)
        st.rerun()


def _parse_params_json(raw_json: Any) -> dict[str, Any]:
    if isinstance(raw_json, dict):
        return raw_json
    try:
        return json.loads(str(raw_json or "{}"))
    except Exception:
        return {}


def _render_overview_store_selector(
    user: UserSession,
    store_options: dict[str, str | None],
    authorized_store_id: str | None,
) -> None:
    """Render Overview store selector for Admin, or locked store indicator for Store Users."""
    if user.is_admin:
        id_to_label = {sid: label for label, sid in store_options.items()}
        expected_label = id_to_label.get(authorized_store_id, next(iter(store_options.keys())))
        if (
            "zw_overview_store_select" not in st.session_state
            or st.session_state["zw_overview_store_select"] not in store_options
        ):
            st.session_state["zw_overview_store_select"] = expected_label

        def _on_overview_store_change() -> None:
            chosen_lbl = st.session_state["zw_overview_store_select"]
            chosen_sid = store_options.get(chosen_lbl)
            st.session_state[SELECTED_STORE_STATE_KEY] = chosen_sid
            st.session_state["zw_sidebar_store_select"] = chosen_lbl

        sel_col, info_col = st.columns([1.3, 2.7], vertical_alignment="bottom")
        with sel_col:
            st.selectbox(
                "Select Store View",
                options=list(store_options.keys()),
                key="zw_overview_store_select",
                on_change=_on_overview_store_change,
            )
        with info_col:
            scope_desc = (
                "Comparing all 6 Mysuru grocery stores side by side. Select any individual store on the left to inspect its shelves."
                if authorized_store_id is None
                else f"Showing live shelf stock, active alerts, and projected savings opportunities for {expected_label}."
            )
            st.markdown(
                f'<div class="zw-scope-note">🏪 {html.escape(scope_desc)}</div>',
                unsafe_allow_html=True,
            )
    else:
        store_lbl = user.assigned_store_name or user.assigned_store_id or "Assigned Store"
        st.markdown(
            f'<div class="zw-scope-note" style="margin-bottom:0.65rem;">'
            f"🔒 <strong>Assigned Store Scope:</strong> Showing live shelf stock, alerts, and actions for "
            f"<strong>{html.escape(store_lbl)}</strong> only.</div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# 1. OVERVIEW
# ---------------------------------------------------------------------------


def _render_overview(
    db: DatabaseConnection,
    user: UserSession,
    store_options: dict[str, str | None],
    snapshot: dict[str, Any],
    authorized_store_id: str | None,
    store_title: str,
    lookahead_days: int,
    alerts: list[StoreAlert],
    alert_counts: dict[str, int],
) -> None:
    """Home page answering in 10 seconds: store status, alerts, urgent items, waste, and savings."""
    _render_overview_store_selector(user, store_options, authorized_store_id)

    risk_df = load_latest_risk_assessments(db, store_id=authorized_store_id, scenario="policy_replenishment")
    recs_df = load_latest_agent_recommendations(db, store_id=authorized_store_id)
    expiring_df = snapshot["nearing_expiry_df"]

    if not risk_df.empty:
        attention_count = int((risk_df["risk_category"].isin(["RED", "ORANGE", "YELLOW"])).sum())
        expected_waste_units = float(risk_df["expected_waste_units"].sum())
        expected_waste_cost = float(risk_df["expected_spoilage_cost"].sum())
    else:
        attention_count = int(snapshot["expiring_sku_count"])
        expected_waste_units = float(snapshot["expiring_units"] * 0.25)
        expected_waste_cost = float(expiring_df["at_risk_cost_value"].sum() * 0.25) if not expiring_df.empty else 0.0

    if not recs_df.empty:
        norm_status = recs_df["approval_status"].fillna("PENDING").astype(str).str.strip().str.upper()
        pending_recs = recs_df[norm_status == "PENDING"].copy()
        approved_recs = recs_df[norm_status == "APPROVED"].copy()
    else:
        pending_recs = pd.DataFrame()
        approved_recs = pd.DataFrame()

    pending_projected_inr = (
        float(pending_recs["expected_recovery_value"].sum()) if not pending_recs.empty else 0.0
    )
    approved_projected_inr = (
        float(approved_recs["expected_recovery_value"].sum()) if not approved_recs.empty else 0.0
    )
    pending_actions = int(len(pending_recs))

    k1, k2, k3, k4 = st.columns(4, gap="small")
    k1.metric(
        "🎯 Items Needing Attention",
        f"{attention_count}",
        delta=f"{pending_actions} pending review" if pending_actions > 0 else "No pending actions",
        delta_color="off",
    )
    k2.metric(
        f"⏳ Near-Expiry Stock (≤{lookahead_days}d)",
        f"{snapshot['expiring_units']:,.0f} units",
        delta=f"{snapshot['expiring_batches_count']} active batches",
        delta_color="off",
    )
    k3.metric(
        "📉 Expected Food Waste (7d)",
        f"{expected_waste_units:,.0f} units",
        delta=f"At-risk: {format_inr(expected_waste_cost)}",
        delta_color="inverse",
    )
    k4.metric(
        "🌿 Projected Benefit (Pending)",
        format_inr(pending_projected_inr),
        delta=f"Authorized: {format_inr(approved_projected_inr)}",
        delta_color="normal",
    )

    # --- Alerts & Notifications Summary Section on Overview ---
    hdr_col, btn_col = st.columns([3.3, 1.0], vertical_alignment="bottom")
    with hdr_col:
        render_section_header(
            "Alerts & Notifications",
            "Immediate operational signals across low stock, excess stock, near-expiry batches, and rising shopper demand.",
        )
    with btn_col:
        st.button(
            "Open All Alerts →",
            key="overview_open_alerts_btn",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"zw_active_page": "Alerts & Notifications"}),
        )

    render_alert_summary_strip(alert_counts)
    if alerts:
        # Show up to 3 top diverse alerts on Overview so managers see urgent highlights right away
        shown_alerts: list[StoreAlert] = []
        seen_cats: set[str] = set()
        for a in alerts:
            if a.category not in seen_cats and len(shown_alerts) < 3:
                shown_alerts.append(a)
                seen_cats.add(a.category)
        for a in alerts:
            if len(shown_alerts) >= 3:
                break
            if a not in shown_alerts:
                shown_alerts.append(a)
        for alert in shown_alerts:
            render_alert_card(
                icon=alert.icon,
                headline=alert.headline,
                category_label=alert.category_label,
                severity=alert.severity,
                message=alert.message,
                recommended_action=alert.recommended_action,
                metric_badge=alert.metric_badge,
            )
    else:
        render_empty_state(
            "No active inventory or freshness alerts",
            "Stock levels, expiry dates, and customer demand look balanced right now.",
        )

    # --- Today's Priority (PENDING recommendations only) ---
    render_section_header(
        "Today's Priority",
        "Top pending recommendations awaiting manager review today. Approving records manager authorization only — store staff must still carry out physical transfers, shelf discounts, and supplier orders.",
    )

    if not pending_recs.empty:
        top_priorities = pending_recs.sort_values(
            ["expected_recovery_value", "expected_waste_reduction_units"],
            ascending=False,
        ).head(4)
        pri_cols = st.columns(2, gap="small")
        for idx, (_, row) in enumerate(top_priorities.iterrows()):
            params = _parse_params_json(row.get("parameters_json"))
            icon, cat_label = friendly_action_category(row["action_type"], row["agent_role"])
            problem_txt, action_txt, _ = friendly_recommendation_details(row, params)
            benefit = float(row["expected_recovery_value"])
            is_urgent = benefit >= 250 or str(row["agent_role"]) in {"markdown", "transfer", "freshness"}
            with pri_cols[idx % 2]:
                render_priority_card(
                    title_text=f"{icon} {row['product_name']} — {row['store_name']}",
                    problem_text=problem_txt,
                    action_text=f"{cat_label}: {action_txt}",
                    is_urgent=is_urgent,
                    benefit_inr=benefit,
                )
    elif not recs_df.empty:
        render_empty_state(
            "No pending priority recommendations right now",
            "All generated recommendations in this view have been reviewed. Ensure store staff complete any authorized shelf actions.",
        )
    elif not expiring_df.empty:
        pri_cols = st.columns(2, gap="small")
        for idx, (_, row) in enumerate(expiring_df.head(4).iterrows()):
            dte = int(row["days_to_expiry"])
            day_label = "Expires Tomorrow" if dte <= 1 else f"{dte} days left"
            with pri_cols[idx % 2]:
                render_priority_card(
                    title_text=f"🥬 {row['product_name']} — {row['store_name']}",
                    problem_text=f"{float(row['quantity_on_hand']):.0f} units on shelf ({day_label}).",
                    action_text=_plain_expiry_action(dte),
                    is_urgent=(dte <= 1),
                    benefit_inr=float(row["at_risk_cost_value"]),
                )
    else:
        render_empty_state(
            "All shelves look healthy today",
            "No urgent near-expiry items or critical stock shortages right now.",
        )

    # --- Role-Aware Shelf Health Chart & Advanced Details ---
    render_section_header(
        "Store Shelf Health",
        "Breakdown of healthy, watch-soon, and urgent products based on 7-day spoilage and stockout simulations.",
    )
    if user.is_admin and authorized_store_id is None:
        st.plotly_chart(build_simple_store_health_chart(snapshot["store_inventory_df"], risk_df))
        with st.expander("Advanced Details (All 6 Stores & Product Inventory Summary)", expanded=False):
            t1, t2 = st.tabs(["Stores Overview", "Product Catalog"])
            with t1:
                st.dataframe(snapshot["store_inventory_df"], hide_index=True)
            with t2:
                st.dataframe(snapshot["products_df"], hide_index=True)
    else:
        st.plotly_chart(build_single_store_category_health_chart(risk_df, store_label=store_title))
        with st.expander(f"Advanced Details ({store_title} Inventory & Product Catalog)", expanded=False):
            t1, t2 = st.tabs(["Store Category Summary", "Product Catalog"])
            with t1:
                st.dataframe(snapshot["category_inventory_df"], hide_index=True)
            with t2:
                st.dataframe(snapshot["products_df"], hide_index=True)


# ---------------------------------------------------------------------------
# 2. ALERTS & NOTIFICATIONS
# ---------------------------------------------------------------------------


def _render_alerts_and_notifications(
    user: UserSession,
    alerts: list[StoreAlert],
    alert_counts: dict[str, int],
    store_title: str,
) -> None:
    """Dedicated filterable Alerts & Notifications center for non-technical store managers."""
    st.subheader(f"Alerts & Notifications — {store_title}")
    st.caption(
        "Simple, real-time notifications generated from your current shelf stock, expiry dates, and upcoming 7-day customer demand."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Low Inventory", f"{alert_counts.get(ALERT_LOW_INVENTORY, 0)}")
    k2.metric("Excess Inventory", f"{alert_counts.get(ALERT_EXCESS_INVENTORY, 0)}")
    k3.metric("Near-Expiry Products", f"{alert_counts.get(ALERT_NEAR_EXPIRY, 0)}")
    k4.metric("Increasing Demand", f"{alert_counts.get(ALERT_INCREASING_DEMAND, 0)}")

    cat_filter_map: dict[str, str | None] = {
        "All Alert Types": None,
        f"🚨 {ALERT_CATEGORY_LABELS[ALERT_LOW_INVENTORY]}": ALERT_LOW_INVENTORY,
        f"📦 {ALERT_CATEGORY_LABELS[ALERT_EXCESS_INVENTORY]}": ALERT_EXCESS_INVENTORY,
        f"⏰ {ALERT_CATEGORY_LABELS[ALERT_NEAR_EXPIRY]}": ALERT_NEAR_EXPIRY,
        f"📈 {ALERT_CATEGORY_LABELS[ALERT_INCREASING_DEMAND]}": ALERT_INCREASING_DEMAND,
    }
    sev_filter_map: dict[str, str | None] = {
        "All Urgency Levels": None,
        "🔴 Urgent Today": SEVERITY_CRITICAL,
        "🟠 Needs Attention": SEVERITY_WARNING,
    }

    f1, f2 = st.columns(2)
    with f1:
        selected_cat_lbl = st.selectbox(
            "Alert Category",
            options=list(cat_filter_map.keys()),
            key="alerts_category_filter",
        )
    with f2:
        selected_sev_lbl = st.selectbox(
            "Urgency Level",
            options=list(sev_filter_map.keys()),
            key="alerts_severity_filter",
        )

    target_cat = cat_filter_map[selected_cat_lbl]
    target_sev = sev_filter_map[selected_sev_lbl]

    filtered = [
        a
        for a in alerts
        if (target_cat is None or a.category == target_cat)
        and (target_sev is None or a.severity == target_sev)
    ]

    if not filtered:
        render_empty_state(
            "No alerts match this filter",
            "Try selecting 'All Alert Types' or check another category.",
        )
        return

    total_filtered = len(filtered)
    if total_filtered > 15:
        if "alerts_page_limit" in st.session_state:
            st.session_state["alerts_page_limit"] = max(
                6, min(int(st.session_state["alerts_page_limit"]), total_filtered)
            )
        max_shown = int(
            st.slider(
                "Alerts shown on page",
                min_value=6,
                max_value=total_filtered,
                value=min(15, total_filtered),
                key="alerts_page_limit",
            )
        )
    else:
        max_shown = total_filtered

    shown_alerts = filtered[:max_shown]
    urgent_in_view = sum(1 for a in filtered if a.severity == SEVERITY_CRITICAL)
    st.markdown(
        f'<div class="zw-filter-summary-bar">'
        f"<span>Showing <strong>{len(shown_alerts)}</strong> of <strong>{total_filtered}</strong> matching alerts "
        f"({len(alerts)} total in scope)</span>"
        f"<span><strong>{urgent_in_view}</strong> urgent today</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    for alert in shown_alerts:
        render_alert_card(
            icon=alert.icon,
            headline=alert.headline,
            category_label=alert.category_label,
            severity=alert.severity,
            message=alert.message,
            recommended_action=alert.recommended_action,
            metric_badge=alert.metric_badge,
            store_name=alert.store_name,
            product_category=alert.product_category,
        )

    with st.expander("View Alerts as Summary Table", expanded=False):
        tbl = pd.DataFrame(
            [
                {
                    "Urgency": "Urgent" if a.severity == SEVERITY_CRITICAL else "Needs Attention",
                    "Alert Type": a.category_label,
                    "Product": a.product_name,
                    "Store": a.store_name,
                    "Key Detail": a.metric_badge,
                    "Recommended Action": a.recommended_action,
                }
                for a in filtered
            ]
        )
        st.dataframe(tbl, hide_index=True)


# ---------------------------------------------------------------------------
# 3. DEMAND & STOCK
# ---------------------------------------------------------------------------


def _render_demand_and_stock(
    db: DatabaseConnection,
    user: UserSession,
    snapshot: dict[str, Any],
    authorized_store_id: str | None,
) -> None:
    """Plain-language customer demand trends, current stock vs. demand, and 7-day forecast."""
    st.subheader("Customer Demand & Shelf Stock")
    st.caption("See which items shoppers are buying more of, and check if current shelf stock covers the next 7 days.")

    latest_run = load_latest_forecast_run(db)
    scoped_fc = load_latest_forecasts_df(db, store_id=authorized_store_id)

    if scoped_fc.empty:
        st.warning("7-day customer demand forecast is not ready yet.")
        if user.is_admin and st.button("Generate 7-Day Demand Forecast", type="primary"):
            with st.spinner("Preparing 7-day demand forecast..."):
                out = train_quantile_forecaster(db_path=db.db_path)
                generate_seven_day_forecasts(horizon_days=7, db_path=db.db_path, run_id=out.run_id)
            st.rerun()
        return

    recent_sales = load_observed_sales_detail_df(db, store_id=authorized_store_id, limit_days=14)
    recent_daily_by_sku = (
        recent_sales.groupby("sku_id", as_index=False)["observed_units_sold"].sum()
        if not recent_sales.empty
        else pd.DataFrame(columns=["sku_id", "observed_units_sold"])
    )
    n_recent_days = max(1, int(pd.to_datetime(recent_sales["date"]).nunique())) if not recent_sales.empty else 14
    recent_daily_by_sku["recent_7d_equiv"] = (recent_daily_by_sku["observed_units_sold"] / n_recent_days) * 7.0

    lots_df = load_all_active_inventory_lots(db, store_id=authorized_store_id)
    stock_by_sku = (
        lots_df.groupby("sku_id", as_index=False)["observed_remaining_qty"].sum().rename(
            columns={"observed_remaining_qty": "current_stock"}
        )
        if not lots_df.empty
        else pd.DataFrame(columns=["sku_id", "current_stock"])
    )

    prod_fc = (
        scoped_fc.groupby(["sku_id", "product_name", "category"], as_index=False)[
            ["p10_demand", "p50_demand", "p90_demand"]
        ]
        .sum()
        .rename(columns={"p50_demand": "expected_7d_demand"})
    )
    merged = (
        prod_fc.merge(recent_daily_by_sku[["sku_id", "recent_7d_equiv"]], on="sku_id", how="left")
        .merge(stock_by_sku, on="sku_id", how="left")
        .fillna({"recent_7d_equiv": 0.0, "current_stock": 0.0})
    )
    merged["pct_change"] = (
        (merged["expected_7d_demand"] - merged["recent_7d_equiv"])
        / merged["recent_7d_equiv"].clip(lower=1.0)
        * 100.0
    )

    rising_df = merged[merged["pct_change"] >= 8.0].sort_values("pct_change", ascending=False)
    slowing_df = merged[merged["pct_change"] <= -8.0].sort_values("pct_change", ascending=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Expected Sales (Next 7d)", f"{merged['expected_7d_demand'].sum():,.0f} units")
    c2.metric("Current Stock on Shelf", f"{merged['current_stock'].sum():,.0f} units")
    c3.metric("Demand Changes", f"{len(rising_df)} rising • {len(slowing_df)} slowing")

    col_up, col_down = st.columns(2)
    with col_up:
        st.markdown("#### 📈 Increasing Demand")
        if rising_df.empty:
            st.caption("No sharp demand increases expected this week — steady customer buying.")
        else:
            for _, r in rising_df.head(4).iterrows():
                detail_html = (
                    f"Expected: <strong>{r['expected_7d_demand']:,.0f} units</strong> over 7 days "
                    f"• On shelf now: {r['current_stock']:,.0f} units"
                )
                render_trend_card(
                    product_name=str(r["product_name"]),
                    badge_text=f"+{r['pct_change']:.0f}% demand",
                    detail_text=detail_html,
                    is_rising=True,
                )

    with col_down:
        st.markdown("#### 📉 Decreasing Demand")
        if slowing_df.empty:
            st.caption("No significant demand drops expected this week.")
        else:
            for _, r in slowing_df.head(4).iterrows():
                detail_html = (
                    f"Expected: <strong>{r['expected_7d_demand']:,.0f} units</strong> over 7 days "
                    "• Order lightly to avoid leftover stock"
                )
                render_trend_card(
                    product_name=str(r["product_name"]),
                    badge_text=f"{r['pct_change']:.0f}% slower",
                    detail_text=detail_html,
                    is_rising=False,
                )

    st.plotly_chart(build_stock_vs_demand_chart(merged))

    st.markdown("#### 7-Day Sales Forecast")
    products_df = snapshot["products_df"]
    sku_options: dict[str, str | None] = {"All 14 Products": None}
    for _, row in products_df.iterrows():
        sku_options[str(row["name"])] = str(row["sku_id"])
    selected_sku_label = st.selectbox(
        "Choose Product",
        options=list(sku_options.keys()),
        index=0,
        key="demand_product_filter",
    )
    selected_sku_id = sku_options[selected_sku_label]

    chart_fc = scoped_fc[scoped_fc["sku_id"] == selected_sku_id] if selected_sku_id else scoped_fc
    if selected_sku_id:
        detail_df = load_observed_sales_detail_df(db, store_id=authorized_store_id, limit_days=28)
        detail_df = detail_df[detail_df["sku_id"] == selected_sku_id]
        hist_trend = (
            detail_df.assign(date=pd.to_datetime(detail_df["date"]))
            .groupby("date", as_index=False)["observed_units_sold"]
            .sum()
            .rename(columns={"observed_units_sold": "units_sold"})
        )
    else:
        hist_trend = snapshot["daily_sales_df"]

    st.plotly_chart(build_simple_demand_chart(hist_trend, chart_fc, product_label=selected_sku_label))
    st.caption(
        "The green line shows expected daily customer sales for the next 7 days; "
        "the shaded green band shows the typical range between quieter and busier shopping days."
    )

    with st.expander("Advanced Details (Forecast Model Metrics & Tables)", expanded=False):
        if user.is_admin and st.button("Update 7-Day Forecast Model"):
            with st.spinner("Updating demand forecast..."):
                out = train_quantile_forecaster(db_path=db.db_path)
                generate_seven_day_forecasts(horizon_days=7, db_path=db.db_path, run_id=out.run_id)
            st.rerun()

        if latest_run is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("MAE", f"{latest_run['mae']:.2f}")
            m2.metric("RMSE", f"{latest_run['rmse']:.2f}")
            m3.metric("WAPE", f"{latest_run['wmape'] * 100:.1f}%")

            m4, m5, m6 = st.columns(3)
            m4.metric("Pinball Loss", f"{latest_run['mean_pinball_loss']:.2f}")
            m5.metric("Range Coverage", f"{latest_run['coverage_80pct'] * 100:.1f}%")
            m6.metric("Forecast Rows", f"{len(scoped_fc):,}")

        if user.is_admin and authorized_store_id is None:
            fc_c1, fc_c2 = st.columns(2)
            with fc_c1:
                st.plotly_chart(build_store_forecast_chart(scoped_fc))
            with fc_c2:
                st.plotly_chart(build_product_forecast_chart(scoped_fc))
            t_stock, t_store, t_daily = st.tabs(
                ["Stock vs. Demand Table", "By Store", "Daily Quantiles (P10/P50/P90)"]
            )
            with t_stock:
                clean_tbl = merged[["product_name", "category", "current_stock", "expected_7d_demand", "pct_change"]].copy()
                clean_tbl.columns = ["Product", "Category", "Current Stock", "Expected 7d Sales", "Trend (%)"]
                st.dataframe(clean_tbl.round(1), hide_index=True)
            with t_store:
                st_sum = (
                    scoped_fc.groupby(["store_name"], as_index=False)[["p10_demand", "p50_demand", "p90_demand"]]
                    .sum()
                    .round(1)
                )
                st.dataframe(st_sum, hide_index=True)
            with t_daily:
                st.dataframe(scoped_fc, hide_index=True)
        else:
            st.plotly_chart(build_product_forecast_chart(scoped_fc))
            t_stock, t_cat, t_daily = st.tabs(
                ["Stock vs. Demand Table", "By Category", "Daily Quantiles (P10/P50/P90)"]
            )
            with t_stock:
                clean_tbl = merged[["product_name", "category", "current_stock", "expected_7d_demand", "pct_change"]].copy()
                clean_tbl.columns = ["Product", "Category", "Current Stock", "Expected 7d Sales", "Trend (%)"]
                st.dataframe(clean_tbl.round(1), hide_index=True)
            with t_cat:
                cat_sum = (
                    scoped_fc.groupby(["category"], as_index=False)[["p10_demand", "p50_demand", "p90_demand"]]
                    .sum()
                    .round(1)
                )
                st.dataframe(cat_sum, hide_index=True)
            with t_daily:
                st.dataframe(scoped_fc, hide_index=True)


# ---------------------------------------------------------------------------
# 4. PREVENT FOOD WASTE
# ---------------------------------------------------------------------------


def _plain_expiry_action(days_to_expiry: int) -> str:
    """Return a clear store-owner action for an approaching-expiry batch."""
    if days_to_expiry <= 1:
        return "Apply 30%–50% clearance discount today; donate unsold packs by evening"
    if days_to_expiry == 2:
        return "Place at front of display and offer 15%–25% quick-sale discount"
    return "Move to front of shelf (sell oldest packs first)"


def _render_prevent_food_waste(
    db: DatabaseConnection,
    user: UserSession,
    snapshot: dict[str, Any],
    authorized_store_id: str | None,
    store_title: str,
    lookahead_days: int,
) -> None:
    """Show products approaching expiry with clear risk badges and plain recommended actions."""
    st.subheader("Prevent Food Waste")
    st.caption("Track items approaching expiry so your team can sell, discount, or transfer them before they spoil.")

    expiring_df = snapshot["nearing_expiry_df"].copy()
    recs_df = load_latest_agent_recommendations(db, store_id=authorized_store_id)
    risk_df = load_latest_risk_assessments(db, store_id=authorized_store_id, scenario="policy_replenishment")
    comparison_df = load_latest_scenario_comparisons(db, store_id=authorized_store_id)

    batch_action_map: dict[str, str] = {}
    if not recs_df.empty:
        for _, r in recs_df.iterrows():
            b_id = str(r["batch_id"])
            if b_id != "ALL" and b_id not in batch_action_map:
                params = _parse_params_json(r.get("parameters_json"))
                _, act_txt, _ = friendly_recommendation_details(r, params)
                batch_action_map[b_id] = act_txt

    f1, f2 = st.columns(2)
    categories = ["All Categories"] + sorted(snapshot["products_df"]["category"].unique().tolist())
    with f1:
        selected_cat = st.selectbox(
            "Product Category",
            options=categories,
            index=0,
            key="waste_category_filter",
        )
    with f2:
        urgency_filter = st.selectbox(
            "Urgency Level",
            options=["All Near-Expiry Items", "Urgent (Expires Tomorrow)", "Watch Soon (2+ Days Left)"],
            index=0,
            key="waste_urgency_filter",
        )

    if selected_cat != "All Categories" and not expiring_df.empty:
        expiring_df = expiring_df[expiring_df["category"] == selected_cat]
    if not expiring_df.empty:
        if urgency_filter == "Urgent (Expires Tomorrow)":
            expiring_df = expiring_df[expiring_df["days_to_expiry"] <= 1]
        elif urgency_filter == "Watch Soon (2+ Days Left)":
            expiring_df = expiring_df[expiring_df["days_to_expiry"] >= 2]

    urgent_units = (
        float(expiring_df.loc[expiring_df["days_to_expiry"] <= 1, "quantity_on_hand"].sum())
        if not expiring_df.empty
        else 0.0
    )
    total_exp_units = float(expiring_df["quantity_on_hand"].sum()) if not expiring_df.empty else 0.0
    at_risk_value = float(expiring_df["at_risk_cost_value"].sum()) if not expiring_df.empty else 0.0

    k1, k2, k3 = st.columns(3)
    k1.metric("Urgent (Expires Tomorrow)", f"{urgent_units:,.0f} units")
    k2.metric(f"Total Expiring (≤{lookahead_days}d)", f"{total_exp_units:,.0f} units")
    k3.metric("Stock Value to Protect", format_inr(at_risk_value))

    if expiring_df.empty:
        render_empty_state(
            "No products approaching expiry in this view",
            f"All stocked items have more than {lookahead_days} days of freshness remaining.",
        )
    else:
        st.plotly_chart(build_spoilage_risk_chart(expiring_df))

        st.markdown("#### Items Approaching Expiry")
        owner_rows: list[dict[str, Any]] = []
        for _, row in expiring_df.iterrows():
            dte = int(row["days_to_expiry"])
            b_id = str(row["batch_id"])
            risk_label = "🔴 Urgent" if dte <= 1 else ("🟠 Warning" if dte <= 2 else "🟡 Watch")
            days_txt = (
                f"Tomorrow ({row['expiry_date']})"
                if dte == 1
                else (f"Today ({row['expiry_date']})" if dte <= 0 else f"{dte} days ({row['expiry_date']})")
            )
            action_str = batch_action_map.get(b_id) or _plain_expiry_action(dte)
            owner_rows.append(
                {
                    "Product": row["product_name"],
                    "Store": row["store_name"],
                    "Available Quantity": f"{float(row['quantity_on_hand']):.0f} units",
                    "Days Remaining": days_txt,
                    "Risk Level": risk_label,
                    "Recommended Action": action_str,
                }
            )
        st.dataframe(pd.DataFrame(owner_rows), hide_index=True)

    with st.expander("Advanced Details (Spoilage Risk Simulation & Metrics)", expanded=False):
        if user.is_admin and st.button("Refresh Spoilage & Stockout Simulation"):
            with st.spinner("Updating 7-day shelf risk simulation..."):
                run_monte_carlo_scenario_comparison(db_path=db.db_path, n_simulations=1_000, seed=42)
            st.rerun()

        meta = load_risk_run_metadata(db, scenario="policy_replenishment", store_id=authorized_store_id)
        if meta is not None and not risk_df.empty:
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("RED Items", int((risk_df["risk_category"] == "RED").sum()))
            r2.metric("ORANGE Items", int((risk_df["risk_category"] == "ORANGE").sum()))
            r3.metric("YELLOW Items", int((risk_df["risk_category"] == "YELLOW").sum()))
            r4.metric("GREEN Items", int((risk_df["risk_category"] == "GREEN").sum()))

            r5, r6, r7 = st.columns(3)
            r5.metric("Avg Spoilage Risk", f"{risk_df['spoilage_probability'].mean() * 100:.1f}%")
            r6.metric("Avg Stockout Risk", f"{risk_df['stockout_probability'].mean() * 100:.1f}%")
            r7.metric("Expected Waste Cost", format_inr(risk_df["expected_spoilage_cost"].sum()))

            ch1, ch2 = st.columns(2)
            with ch1:
                st.plotly_chart(build_risk_distribution_chart(risk_df))
            with ch2:
                if user.is_admin and authorized_store_id is None:
                    st.plotly_chart(build_store_risk_chart(risk_df))
                else:
                    st.plotly_chart(build_single_store_category_health_chart(risk_df, store_label=store_title))

            st.dataframe(risk_df, hide_index=True)
        if not comparison_df.empty:
            st.dataframe(comparison_df, hide_index=True)


# ---------------------------------------------------------------------------
# 5. AI RECOMMENDATIONS
# ---------------------------------------------------------------------------


def _record_recommendation_decision(
    db: DatabaseConnection,
    recommendation_id: str,
    decision_status: str,
    reviewer_identity: str,
    sql_store_lock: str | None,
) -> None:
    """Persist human recommendation review decision before the Streamlit rerun renders."""
    update_recommendation_approval(
        db,
        recommendation_id=recommendation_id,
        approval_status=decision_status,
        approved_by=reviewer_identity,
        store_id=sql_store_lock,
    )


def _render_ai_recommendations(
    db: DatabaseConnection,
    settings: Settings,
    user: UserSession,
    authorized_store_id: str | None,
) -> None:
    """Executive 5-Agent decision-support interface with human authorization & RBAC controls."""
    head_col1, head_col2 = st.columns([3.2, 1.0], vertical_alignment="center")
    with head_col1:
        st.subheader("AI Agent Recommendations & Human Authorization")
        st.caption(
            "Coordinate five specialized Gemini agents across demand, freshness, transfers, markdowns, and replenishment. "
            "All figures below are projected model estimates — approval records manager authorization only."
        )
    with head_col2:
        if user.is_admin and st.button(
            "↻ Refresh Recommendations",
            key="recs_refresh_btn",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Running 5-agent Gemini & deterministic validation cycle across Mysuru stores..."):
                orchestrator = ZeroWasteOrchestrator.from_settings(settings=settings, db_path=db.db_path)
                orchestrator.run_advisory_cycle(store_id=None, persist_db=True, persist_csv=True)
            st.rerun()

    render_governance_workflow_banner()

    all_recs_df = load_latest_agent_recommendations(db, store_id=authorized_store_id)
    if all_recs_df.empty:
        render_empty_state(
            "No recommendations available right now",
            "All store actions have been reviewed or no new recommendations are needed.",
        )
        return

    all_recs_df["approval_status"] = (
        all_recs_df["approval_status"].fillna("PENDING").astype(str).str.strip().str.upper()
    )
    all_recs_df["agent_role_norm"] = (
        all_recs_df["agent_role"].fillna("demand").astype(str).str.strip().str.lower()
    )

    pending_mask = all_recs_df["approval_status"] == "PENDING"
    approved_mask = all_recs_df["approval_status"] == "APPROVED"
    rejected_mask = all_recs_df["approval_status"] == "REJECTED"
    pending_cnt = int(pending_mask.sum())
    approved_cnt = int(approved_mask.sum())
    rejected_cnt = int(rejected_mask.sum())
    pending_inr = float(all_recs_df.loc[pending_mask, "expected_recovery_value"].sum())
    approved_inr = float(all_recs_df.loc[approved_mask, "expected_recovery_value"].sum())
    pending_waste_u = float(all_recs_df.loc[pending_mask, "expected_waste_reduction_units"].sum())
    approved_waste_u = float(all_recs_df.loc[approved_mask, "expected_waste_reduction_units"].sum())

    k1, k2, k3, k4 = st.columns(4, gap="small")
    k1.metric(
        "Pending Review",
        f"{pending_cnt}",
        delta=f"~{pending_waste_u:,.0f} units projected",
        delta_color="off",
    )
    k2.metric(
        "Authorized (Approved)",
        f"{approved_cnt}",
        delta=f"~{approved_waste_u:,.0f} units • {rejected_cnt} rejected",
        delta_color="off",
    )
    k3.metric(
        "Projected Benefit (Pending)",
        format_inr(pending_inr),
        delta="Estimated • Awaiting manager review",
        delta_color="off",
    )
    k4.metric(
        "Projected Benefit (Approved)",
        format_inr(approved_inr),
        delta="Authorized • Staff execution required",
        delta_color="normal",
    )

    # --- 5-Agent Intelligence Overview Strip ---
    total_by_role = all_recs_df.groupby("agent_role_norm")["recommendation_id"].count().to_dict()
    pending_by_role = (
        all_recs_df[pending_mask].groupby("agent_role_norm")["recommendation_id"].count().to_dict()
        if pending_cnt > 0
        else {}
    )
    render_section_header(
        "Specialized AI Agent Roster",
        "Each recommendation is proposed by one of five specialized agents and verified by deterministic inventory, expiry, and margin guardrails.",
    )
    render_agent_roster_strip(total_by_role=total_by_role, pending_by_role=pending_by_role)

    # --- Filter, Store Scope, Priority & Search Toolbar ---
    render_section_header(
        "Review & Authorize Recommendations",
        "Filter by specialized AI agent, store, review status, priority, or product search.",
    )
    action_filter_map = {
        "All Action Types": None,
        "📈 Demand Agent — Demand & Censoring": "demand",
        "🥬 Freshness Agent — Shelf-Life & FEFO": "freshness",
        "🚚 Transfer Agent — Store Redistribution": "transfer",
        "🏷️ Markdown Agent — Clearance Discounts": "markdown",
        "📦 Replenishment Agent — Restock Orders": "replenishment",
    }
    status_filter_map = {
        "All Statuses": None,
        "Waiting for Review (Pending)": "PENDING",
        "Approved": "APPROVED",
        "Rejected": "REJECTED",
    }
    priority_filter_map = {
        "All Priorities": None,
        "🔴 Urgent Priority": "URGENT",
        "🟠 High Priority": "HIGH",
        "🔵 Advisory": "STANDARD",
    }

    if (
        "recs_action_type_filter" not in st.session_state
        or st.session_state["recs_action_type_filter"] not in action_filter_map
    ):
        st.session_state["recs_action_type_filter"] = "All Action Types"

    if (
        "recs_status_filter" not in st.session_state
        or st.session_state["recs_status_filter"] not in status_filter_map
    ):
        st.session_state["recs_status_filter"] = (
            "Waiting for Review (Pending)" if pending_cnt > 0 else "All Statuses"
        )

    if (
        "recs_priority_filter" not in st.session_state
        or st.session_state["recs_priority_filter"] not in priority_filter_map
    ):
        st.session_state["recs_priority_filter"] = "All Priorities"

    store_filter_id: str | None = authorized_store_id
    if user.is_admin and authorized_store_id is None:
        stores_lookup_df = load_stores_df(db, store_id=None)
        rec_store_map: dict[str, str | None] = {"All 6 Mysuru Stores": None}
        for _, s_row in stores_lookup_df.iterrows():
            rec_store_map[str(s_row["store_name"])] = str(s_row["store_id"])
        if (
            "recs_store_filter" not in st.session_state
            or st.session_state["recs_store_filter"] not in rec_store_map
        ):
            st.session_state["recs_store_filter"] = "All 6 Mysuru Stores"

        f1, f2, f3, f4 = st.columns([1.35, 1.15, 1.0, 1.1], gap="small")
        with f1:
            chosen_type_label = st.selectbox(
                "AI Agent",
                options=list(action_filter_map.keys()),
                key="recs_action_type_filter",
            )
        with f2:
            chosen_status_label = st.selectbox(
                "Review Status",
                options=list(status_filter_map.keys()),
                key="recs_status_filter",
            )
        with f3:
            chosen_priority_label = st.selectbox(
                "Priority",
                options=list(priority_filter_map.keys()),
                key="recs_priority_filter",
            )
        with f4:
            chosen_rec_store_lbl = st.selectbox(
                "Store",
                options=list(rec_store_map.keys()),
                key="recs_store_filter",
            )
            store_filter_id = rec_store_map[chosen_rec_store_lbl]
    else:
        f1, f2, f3 = st.columns([1.45, 1.25, 1.1], gap="small")
        with f1:
            chosen_type_label = st.selectbox(
                "AI Agent",
                options=list(action_filter_map.keys()),
                key="recs_action_type_filter",
            )
        with f2:
            chosen_status_label = st.selectbox(
                "Review Status",
                options=list(status_filter_map.keys()),
                key="recs_status_filter",
            )
        with f3:
            chosen_priority_label = st.selectbox(
                "Priority",
                options=list(priority_filter_map.keys()),
                key="recs_priority_filter",
            )

    search_query = st.text_input(
        "Search Recommendations",
        key="recs_search_query",
        placeholder="Search by product, store, category, batch ID, or recommendation ID...",
        label_visibility="collapsed",
    ).strip()

    filtered_df = load_latest_agent_recommendations(
        db,
        store_id=store_filter_id,
        agent_role=action_filter_map[chosen_type_label],
        approval_status=status_filter_map[chosen_status_label],
    )

    if not filtered_df.empty:
        filtered_df = filtered_df.copy()
        filtered_df["approval_status"] = (
            filtered_df["approval_status"].fillna("PENDING").astype(str).str.strip().str.upper()
        )
        filtered_df["_parsed_params"] = filtered_df["parameters_json"].apply(_parse_params_json)
        filtered_df["_priority"] = [
            classify_recommendation_priority(r, r["_parsed_params"])
            for _, r in filtered_df.iterrows()
        ]

        target_prio = priority_filter_map[chosen_priority_label]
        if target_prio is not None:
            filtered_df = filtered_df[filtered_df["_priority"] == target_prio]

        if search_query:
            q_low = search_query.lower()
            search_mask = (
                filtered_df["product_name"].astype(str).str.lower().str.contains(q_low, na=False)
                | filtered_df["store_name"].astype(str).str.lower().str.contains(q_low, na=False)
                | filtered_df["category"].astype(str).str.lower().str.contains(q_low, na=False)
                | filtered_df["batch_id"].astype(str).str.lower().str.contains(q_low, na=False)
                | filtered_df["recommendation_id"].astype(str).str.lower().str.contains(q_low, na=False)
                | filtered_df["summary"].astype(str).str.lower().str.contains(q_low, na=False)
                | filtered_df["agent_role"].astype(str).str.lower().str.contains(q_low, na=False)
            )
            filtered_df = filtered_df[search_mask]

    reviewer_identity = f"{user.display_name} ({user.username})"
    sql_store_lock = user.assigned_store_id if not user.is_admin else None

    if filtered_df.empty:
        render_empty_state(
            "All caught up for this filter!",
            "No recommendations match the selected agent, status, priority, or search criteria.",
        )
    else:
        total_filtered = len(filtered_df)
        filt_pending_inr = float(
            filtered_df.loc[filtered_df["approval_status"] == "PENDING", "expected_recovery_value"].sum()
        )
        filt_approved_inr = float(
            filtered_df.loc[filtered_df["approval_status"] == "APPROVED", "expected_recovery_value"].sum()
        )

        if total_filtered > 10:
            prev_limit = int(st.session_state.get("recs_max_cards_slider", min(10, total_filtered)))
            st.session_state["recs_max_cards_slider"] = max(5, min(prev_limit, total_filtered))
            max_cards = st.slider(
                "Recommendations shown on page",
                min_value=5,
                max_value=total_filtered,
                key="recs_max_cards_slider",
            )
        else:
            max_cards = total_filtered

        shown_cnt = min(max_cards, total_filtered)
        st.markdown(
            f'<div class="zw-filter-summary-bar">'
            f"<span>Showing <strong>{shown_cnt}</strong> of <strong>{total_filtered}</strong> matching recommendations</span>"
            f"<span>Projected Pending: <strong>{format_inr(filt_pending_inr)}</strong> &nbsp;•&nbsp; "
            f"Projected Authorized: <strong>{format_inr(filt_approved_inr)}</strong></span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        for _, row in filtered_df.head(max_cards).iterrows():
            rec_id = str(row["recommendation_id"]).strip()
            status = str(row["approval_status"] or "PENDING").strip().upper()
            params = row["_parsed_params"] if "_parsed_params" in row else _parse_params_json(row.get("parameters_json"))
            prio_lvl = str(row["_priority"]) if "_priority" in row else classify_recommendation_priority(row, params)
            _, cat_label = friendly_action_category(row["action_type"], row["agent_role"])
            problem_txt, action_txt, qty_txt = friendly_recommendation_details(row, params)
            benefit = float(row["expected_recovery_value"] or 0.0)
            card_title = build_recommendation_title(row, params)
            impact_cells = build_recommendation_impact_metrics(row, params)
            agent_spec = get_agent_identity(str(row["agent_role"]))

            with st.container():
                render_recommendation_card(
                    header_title=card_title,
                    category_label=cat_label,
                    status=status,
                    problem_text=problem_txt,
                    action_text=action_txt,
                    qty_text=qty_txt,
                    benefit_inr=benefit,
                    agent_role=str(row["agent_role"]),
                    product_name=str(row["product_name"]),
                    product_category=str(row.get("category", "")),
                    store_name=str(row["store_name"]),
                    batch_id=str(row.get("batch_id", "")),
                    recommendation_id=rec_id,
                    priority_level=prio_lvl,
                    generation_source=str(row.get("generation_source", "")),
                    confidence=float(row.get("confidence", 0.0) or 0.0),
                    impact_metrics=impact_cells,
                )

                if status == "PENDING":
                    act_col1, act_col2, act_col3 = st.columns([1.15, 1.05, 3.8], gap="small")
                    with act_col1:
                        st.button(
                            "✓ Approve",
                            key=f"approve_{rec_id}",
                            type="primary",
                            use_container_width=True,
                            on_click=_record_recommendation_decision,
                            args=(db, rec_id, "APPROVED", reviewer_identity, sql_store_lock),
                        )
                    with act_col2:
                        st.button(
                            "✕ Reject",
                            key=f"reject_{rec_id}",
                            use_container_width=True,
                            on_click=_record_recommendation_decision,
                            args=(db, rec_id, "REJECTED", reviewer_identity, sql_store_lock),
                        )
                    with act_col3:
                        with st.expander(f"💡 {agent_spec['name']} Rationale & Validation Details", expanded=False):
                            st.write(row["rationale"])
                            st.caption(
                                f"Agent: {agent_spec['name']} • ID: {rec_id} • "
                                "Approving authorizes store staff to execute this action physically."
                            )
                else:
                    status_col, exp_col = st.columns([2.35, 3.65], gap="small")
                    reviewer_str = str(row.get("approved_by") or "").strip() or "Store Reviewer"
                    reviewed_ts = _format_timestamp_short(row.get("reviewed_at"))
                    if reviewed_ts == "—":
                        reviewed_ts = ""
                    with status_col:
                        render_decision_recorded_bar(
                            status=status,
                            reviewer_str=reviewer_str,
                            reviewed_at_str=reviewed_ts,
                        )
                    with exp_col:
                        with st.expander(f"💡 {agent_spec['name']} Rationale & Audit Details", expanded=False):
                            st.write(row["rationale"])
                            st.caption(
                                f"Reviewed by: {html.escape(reviewer_str)} ({status})"
                                + (f" on {html.escape(reviewed_ts)}" if reviewed_ts else "")
                            )

                st.markdown('<div class="zw-rec-divider"></div>', unsafe_allow_html=True)

    with st.expander("Advanced Details (Recommendation Summary & Audit Log)", expanded=False):
        run_summary = load_agent_run_summary(db, store_id=authorized_store_id)
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Total Records", int(len(all_recs_df)))
        a2.metric("Rejected", rejected_cnt)
        a3.metric(
            "Projected Waste Reduction",
            f"{(pending_waste_u + approved_waste_u):,.1f} units",
        )
        a4.metric(
            "AI Mode",
            "Verified" if (run_summary and int(run_summary.get("gemini_verified_count", 0)) > 0) else "Standard",
        )

        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(
                build_agent_role_breakdown_chart(all_recs_df),
                key="recs_role_breakdown_chart",
            )
        with ch2:
            st.plotly_chart(
                build_approval_status_chart(all_recs_df),
                key="recs_approval_status_chart",
            )

        audit_tbl = all_recs_df[
            [
                "recommendation_id",
                "approval_status",
                "agent_role",
                "store_name",
                "product_name",
                "batch_id",
                "action_type",
                "expected_waste_reduction_units",
                "expected_recovery_value",
                "approved_by",
                "reviewed_at",
            ]
        ].copy()
        audit_tbl["agent_role"] = audit_tbl["agent_role"].apply(lambda r: get_agent_identity(str(r))["name"])
        audit_tbl.columns = [
            "Recommendation ID",
            "Review Status",
            "AI Agent",
            "Store",
            "Product",
            "Batch",
            "Action Code",
            "Projected Waste Reduction (u)",
            "Projected Benefit (₹)",
            "Reviewed By",
            "Reviewed At",
        ]
        st.dataframe(audit_tbl, hide_index=True)


# ---------------------------------------------------------------------------
# 6. PERFORMANCE
# ---------------------------------------------------------------------------


def _render_performance(
    db: DatabaseConnection,
    user: UserSession,
    snapshot: dict[str, Any],
    authorized_store_id: str | None,
    store_title: str,
) -> None:
    """Projected business impact separated by Pending vs. Approved status, plus restocking simulation."""
    st.subheader("Store Performance & Projected Impact")
    st.caption(
        "Compare projected benefits from manager-authorized (approved) vs. pending recommendations, and review 7-day restocking simulations. "
        "Projected figures are estimates — physical stock transfers, shelf price discounts, and supplier orders still require store staff execution."
    )

    recs_df = load_latest_agent_recommendations(db, store_id=authorized_store_id)
    comp_df = load_latest_scenario_comparisons(db, store_id=authorized_store_id)
    risk_df = load_latest_risk_assessments(db, store_id=authorized_store_id, scenario="policy_replenishment")

    if not recs_df.empty:
        norm_status = recs_df["approval_status"].fillna("PENDING").astype(str).str.strip().str.upper()
        approved_recs = recs_df[norm_status == "APPROVED"].copy()
        pending_recs = recs_df[norm_status == "PENDING"].copy()
    else:
        approved_recs = pd.DataFrame()
        pending_recs = pd.DataFrame()

    approved_waste_u = (
        float(approved_recs["expected_waste_reduction_units"].sum()) if not approved_recs.empty else 0.0
    )
    pending_waste_u = (
        float(pending_recs["expected_waste_reduction_units"].sum()) if not pending_recs.empty else 0.0
    )
    approved_benefit_inr = (
        float(approved_recs["expected_recovery_value"].sum()) if not approved_recs.empty else 0.0
    )
    pending_benefit_inr = (
        float(pending_recs["expected_recovery_value"].sum()) if not pending_recs.empty else 0.0
    )

    if not comp_df.empty:
        no_repl_so = float(comp_df["no_repl_stockout_prob"].mean()) * 100.0
        pol_so = float(comp_df["policy_stockout_prob"].mean()) * 100.0
        so_reduction_pp = max(0.0, no_repl_so - pol_so)
        restock_sales_protected = float(comp_df["net_exposure_reduction"].sum())
    else:
        no_repl_so, pol_so, so_reduction_pp, restock_sales_protected = 0.0, 0.0, 0.0, 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Projected Waste Reduction (Approved)",
        f"{approved_waste_u:,.0f} units",
        delta=f"{pending_waste_u:,.0f} units pending review",
        delta_color="off",
    )
    k2.metric(
        "Projected Benefit (Approved)",
        format_inr(approved_benefit_inr),
        delta="Authorized • Staff action required",
        delta_color="off",
    )
    k3.metric(
        "Projected Benefit (Pending)",
        format_inr(pending_benefit_inr),
        delta="Awaiting manager authorization",
        delta_color="off",
    )
    k4.metric(
        "Simulated Stockout Risk Delta",
        f"-{so_reduction_pp:.0f}%",
        delta=f"{no_repl_so:.0f}% → {pol_so:.0f}% with smart restocking",
        delta_color="normal",
    )

    st.markdown("#### Why Smart Regular Restocking Matters (7-Day Comparison)")
    if comp_df.empty:
        render_empty_state(
            "Restocking comparison ready on next simulation",
            "Open Prevent Food Waste → Advanced Details to refresh the 7-day comparison.",
        )
    else:
        without_loss = float(comp_df["no_repl_total_exposure"].sum())
        with_loss = float(comp_df["policy_total_exposure"].sum())
        sc1, sc2 = st.columns(2)
        with sc1:
            render_comparison_card(
                heading="❌ Without Regular Restocking",
                stat_text=f"{format_inr(without_loss)} at risk",
                body_text=(
                    f"Fresh items like milk, bread, and greens run out quickly ({no_repl_so:.0f}% chance of empty shelves), "
                    "leading to missed customer sales."
                ),
                is_positive=False,
            )
        with sc2:
            render_comparison_card(
                heading="✅ With Smart Regular Restocking",
                stat_text=f"{format_inr(restock_sales_protected)} projected risk reduction",
                body_text=(
                    f"Restocking each item on its natural freshness schedule drops simulated empty-shelf risk to {pol_so:.0f}% "
                    f"and lowers projected 7-day exposure to {format_inr(with_loss)}."
                ),
                is_positive=True,
            )

        st.plotly_chart(
            build_simple_restocking_comparison_chart(comp_df),
            key="perf_main_restocking_chart",
        )

    if user.is_admin and authorized_store_id is None:
        st.markdown("#### Store-Wise Projected Impact (All 6 Mysuru Stores)")
        all_stores = snapshot["stores_df"][["store_id", "store_name"]].copy()
        perf_rows: list[dict[str, Any]] = []
        for _, st_row in all_stores.iterrows():
            sid = str(st_row["store_id"])
            sname = str(st_row["store_name"])
            s_risk = risk_df[risk_df["store_id"] == sid] if not risk_df.empty else pd.DataFrame()
            s_app = approved_recs[approved_recs["store_id"] == sid] if not approved_recs.empty else pd.DataFrame()
            s_pnd = pending_recs[pending_recs["store_id"] == sid] if not pending_recs.empty else pd.DataFrame()

            healthy_cnt = int((s_risk["risk_category"] == "GREEN").sum()) if not s_risk.empty else 0
            watch_cnt = int((s_risk["risk_category"] != "GREEN").sum()) if not s_risk.empty else 0
            app_waste = float(s_app["expected_waste_reduction_units"].sum()) if not s_app.empty else 0.0
            pnd_waste = float(s_pnd["expected_waste_reduction_units"].sum()) if not s_pnd.empty else 0.0
            app_inr = float(s_app["expected_recovery_value"].sum()) if not s_app.empty else 0.0
            pnd_inr = float(s_pnd["expected_recovery_value"].sum()) if not s_pnd.empty else 0.0
            perf_rows.append(
                {
                    "store_name": sname,
                    "healthy_products": healthy_cnt,
                    "needs_attention": watch_cnt,
                    "approved_waste_units": round(app_waste, 1),
                    "pending_waste_units": round(pnd_waste, 1),
                    "approved_benefit_inr": round(app_inr, 0),
                    "pending_benefit_inr": round(pnd_inr, 0),
                }
            )

        perf_df = pd.DataFrame(perf_rows)
        st.plotly_chart(build_store_performance_chart(perf_df))

        pretty_perf = pd.DataFrame(
            [
                {
                    "Store": r["store_name"],
                    "Healthy Products": f"🟢 {r['healthy_products']}",
                    "Needs Attention": f"🟠 {r['needs_attention']}" if r["needs_attention"] > 0 else "🟢 0",
                    "Projected Waste Reduction (Approved)": f"{r['approved_waste_units']:.0f} units",
                    "Projected Waste Reduction (Pending)": f"{r['pending_waste_units']:.0f} units",
                    "Projected Benefit (Approved)": format_inr(r["approved_benefit_inr"]),
                    "Projected Benefit (Pending)": format_inr(r["pending_benefit_inr"]),
                }
                for r in perf_rows
            ]
        )
        st.dataframe(pretty_perf, hide_index=True)
    else:
        st.markdown(f"#### Category Projected Impact — {store_title}")
        categories = sorted(snapshot["products_df"]["category"].unique().tolist())
        cat_rows: list[dict[str, Any]] = []
        for cat_name in categories:
            c_risk = risk_df[risk_df["category"] == cat_name] if not risk_df.empty else pd.DataFrame()
            c_app = approved_recs[approved_recs["category"] == cat_name] if not approved_recs.empty else pd.DataFrame()
            c_pnd = pending_recs[pending_recs["category"] == cat_name] if not pending_recs.empty else pd.DataFrame()
            healthy_cnt = int((c_risk["risk_category"] == "GREEN").sum()) if not c_risk.empty else 0
            watch_cnt = int((c_risk["risk_category"] != "GREEN").sum()) if not c_risk.empty else 0
            app_waste = float(c_app["expected_waste_reduction_units"].sum()) if not c_app.empty else 0.0
            pnd_waste = float(c_pnd["expected_waste_reduction_units"].sum()) if not c_pnd.empty else 0.0
            app_inr = float(c_app["expected_recovery_value"].sum()) if not c_app.empty else 0.0
            pnd_inr = float(c_pnd["expected_recovery_value"].sum()) if not c_pnd.empty else 0.0
            cat_rows.append(
                {
                    "category": str(cat_name),
                    "healthy_products": healthy_cnt,
                    "needs_attention": watch_cnt,
                    "approved_waste_units": round(app_waste, 1),
                    "pending_waste_units": round(pnd_waste, 1),
                    "approved_benefit_inr": round(app_inr, 0),
                    "pending_benefit_inr": round(pnd_inr, 0),
                }
            )

        cat_perf_df = pd.DataFrame(cat_rows)
        st.plotly_chart(build_category_performance_chart(cat_perf_df, store_label=store_title))
        pretty_cat = pd.DataFrame(
            [
                {
                    "Category": r["category"],
                    "Healthy Products": f"🟢 {r['healthy_products']}",
                    "Needs Attention": f"🟠 {r['needs_attention']}" if r["needs_attention"] > 0 else "🟢 0",
                    "Projected Waste Reduction (Approved)": f"{r['approved_waste_units']:.0f} units",
                    "Projected Waste Reduction (Pending)": f"{r['pending_waste_units']:.0f} units",
                    "Projected Benefit (Approved)": format_inr(r["approved_benefit_inr"]),
                    "Projected Benefit (Pending)": format_inr(r["pending_benefit_inr"]),
                }
                for r in cat_rows
            ]
        )
        st.dataframe(pretty_cat, hide_index=True)

    with st.expander("Advanced Details (Product-by-Product Restocking Comparison)", expanded=False):
        if not comp_df.empty:
            st.plotly_chart(
                build_scenario_comparison_chart(comp_df),
                key="perf_advanced_product_comparison_chart",
            )
            st.dataframe(comp_df, hide_index=True)
        elif not risk_df.empty:
            st.dataframe(risk_df, hide_index=True)


# ---------------------------------------------------------------------------
# 7. ADMIN USER MANAGEMENT
# ---------------------------------------------------------------------------


def _format_timestamp_short(raw_ts: Any) -> str:
    txt = str(raw_ts or "").strip()
    if not txt:
        return "—"
    return txt.replace("T", " ")[:19] + (" UTC" if "T" in txt else "")


def _render_user_management(db: DatabaseConnection, user: UserSession) -> None:
    """Admin-only User Management workspace for reviewing registrations and viewing store users."""
    if not user.is_admin:
        st.error("Administrator privileges are required to view User Management.")
        return

    st.subheader("User Management & Store Access")
    st.caption(
        "Review pending Store Manager account registrations and audit active user assignments across all 6 Mysuru stores."
    )

    users_df = list_app_users_df(db)
    pending_df = users_df[users_df["account_status"] == "PENDING"].copy() if not users_df.empty else pd.DataFrame()
    active_df = (
        users_df[(users_df["account_status"] == "APPROVED") & (users_df["is_active"] == 1)].copy()
        if not users_df.empty
        else pd.DataFrame()
    )
    store_mgr_count = int((active_df["role"] == "store_user").sum()) if not active_df.empty else 0
    admin_count = int((active_df["role"] == "admin").sum()) if not active_df.empty else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Pending Registrations", f"{len(pending_df)}")
    k2.metric("Active Users", f"{len(active_df)}")
    k3.metric("Active Store Managers", f"{store_mgr_count}")
    k4.metric("Administrators", f"{admin_count}")

    st.markdown("#### Pending Account Registrations")
    if pending_df.empty:
        render_empty_state(
            "No pending account requests",
            "All Store Manager registration requests have been reviewed.",
        )
    else:
        for _, row in pending_df.iterrows():
            uid = int(row["user_id"])
            store_display = str(row["assigned_store_name"] or row["assigned_store_id"] or "Unassigned")
            render_user_registration_card(
                full_name=str(row["display_name"]),
                username=str(row["username"]),
                email=str(row["email"] or ""),
                store_name=store_display,
                created_at=_format_timestamp_short(row["created_at"]),
                status=str(row["account_status"]),
            )
            btn_c1, btn_c2, _ = st.columns([1.15, 1.15, 3.7])
            with btn_c1:
                if st.button(
                    "✓ Approve",
                    key=f"approve_user_{uid}",
                    type="primary",
                    use_container_width=True,
                ):
                    review_user_registration(
                        db,
                        user_id=uid,
                        decision="APPROVED",
                        reviewed_by=user.username,
                    )
                    st.rerun()
            with btn_c2:
                if st.button(
                    "✕ Reject",
                    key=f"reject_user_{uid}",
                    use_container_width=True,
                ):
                    review_user_registration(
                        db,
                        user_id=uid,
                        decision="REJECTED",
                        reviewed_by=user.username,
                    )
                    st.rerun()

    st.markdown("#### Active & Registered Users Directory")
    if not users_df.empty:
        directory_rows: list[dict[str, str]] = []
        for _, r in users_df.iterrows():
            role_txt = "Administrator" if str(r["role"]) == "admin" else "Store Manager"
            store_txt = (
                "All 6 Mysuru Stores"
                if str(r["role"]) == "admin"
                else str(r["assigned_store_name"] or r["assigned_store_id"] or "—")
            )
            status_val = str(r["account_status"]).upper()
            status_txt = (
                "🟢 Approved"
                if status_val == "APPROVED" and int(r["is_active"] or 0) == 1
                else ("🟠 Pending" if status_val == "PENDING" else "🔴 Rejected")
            )
            directory_rows.append(
                {
                    "Full Name": str(r["display_name"]),
                    "Username": str(r["username"]),
                    "Email": str(r["email"] or "—"),
                    "Role": role_txt,
                    "Assigned Store": store_txt,
                    "Status": status_txt,
                    "Created At": _format_timestamp_short(r["created_at"]),
                    "Approved / Reviewed At": _format_timestamp_short(r["approved_at"]),
                    "Reviewed By": str(r["approved_by"] or "—"),
                }
            )
        st.dataframe(pd.DataFrame(directory_rows), hide_index=True)


# ---------------------------------------------------------------------------
# Main Dashboard Entrypoint
# ---------------------------------------------------------------------------


def render_dashboard(settings: Settings) -> None:
    """Configure dark SaaS theme, enforce RBAC authentication, and dispatch views."""
    configure_page(settings.app.name)
    inject_saas_styles()

    db = DatabaseConnection(settings.database.sqlite_path)
    user = get_authenticated_user(db)
    if user is None:
        render_login_screen(db, settings)
        return

    _ensure_data_ready(db, settings, user)
    if not has_simulated_data(db):
        return

    if user.is_admin:
        stores_df = load_stores_df(db, store_id=None)
        store_options: dict[str, str | None] = {"All 6 Mysuru Stores": None}
        for _, row in stores_df.iterrows():
            store_options[str(row["store_name"])] = str(row["store_id"])
        valid_store_ids = {str(sid) for sid in store_options.values() if sid is not None}
    else:
        stores_df = load_stores_df(db, store_id=user.assigned_store_id)
        assigned_name = (
            str(stores_df.iloc[0]["store_name"])
            if not stores_df.empty
            else (user.assigned_store_name or user.assigned_store_id or "Assigned Store")
        )
        store_options = {assigned_name: user.assigned_store_id}
        valid_store_ids = {user.assigned_store_id} if user.assigned_store_id else set()

    requested_store_id = st.session_state.get(SELECTED_STORE_STATE_KEY)
    authorized_store_id = resolve_authorized_store_id(
        user,
        requested_store_id=requested_store_id,
        valid_store_ids=valid_store_ids,
    )
    st.session_state[SELECTED_STORE_STATE_KEY] = authorized_store_id

    latest_fc = load_latest_forecasts_df(db, store_id=authorized_store_id)
    active_horizon_days = int(latest_fc["forecast_date"].nunique()) if not latest_fc.empty else 7

    current_lookahead = int(st.session_state.get("zw_lookahead_days", 3))
    alerts = build_store_alerts(
        db,
        store_id=authorized_store_id,
        lookahead_days=current_lookahead,
    )
    alert_counts = summarize_alert_counts(alerts)

    pending_users_count = count_pending_user_registrations(db) if user.is_admin else 0

    selected_page, sidebar_store_id, lookahead_days = render_sidebar(
        settings,
        active_horizon_days=active_horizon_days,
        store_options=store_options,
        user=user,
        alert_counts=alert_counts,
        pending_users_count=pending_users_count,
    )

    authorized_store_id = resolve_authorized_store_id(
        user,
        requested_store_id=sidebar_store_id,
        valid_store_ids=valid_store_ids,
    )
    if lookahead_days != current_lookahead:
        alerts = build_store_alerts(
            db,
            store_id=authorized_store_id,
            lookahead_days=lookahead_days,
        )
        alert_counts = summarize_alert_counts(alerts)

    snapshot = load_dashboard_snapshot(db, lookahead_days=lookahead_days, store_id=authorized_store_id)
    store_title = (
        next((name for name, sid in store_options.items() if sid == authorized_store_id), "All 6 Mysuru Stores")
        if authorized_store_id
        else "All 6 Mysuru Stores"
    )
    render_welcome_banner(
        store_title=store_title,
        latest_date=str(snapshot["latest_date"]),
        role_label=user.role_badge_label,
    )

    if selected_page == "Overview":
        _render_overview(
            db=db,
            user=user,
            store_options=store_options,
            snapshot=snapshot,
            authorized_store_id=authorized_store_id,
            store_title=store_title,
            lookahead_days=lookahead_days,
            alerts=alerts,
            alert_counts=alert_counts,
        )
    elif selected_page == "Alerts & Notifications":
        _render_alerts_and_notifications(
            user=user,
            alerts=alerts,
            alert_counts=alert_counts,
            store_title=store_title,
        )
    elif selected_page == "Demand & Stock":
        _render_demand_and_stock(db, user, snapshot, authorized_store_id)
    elif selected_page == "Prevent Food Waste":
        _render_prevent_food_waste(db, user, snapshot, authorized_store_id, store_title, lookahead_days)
    elif selected_page == "AI Recommendations":
        _render_ai_recommendations(db, settings, user, authorized_store_id)
    elif selected_page == "Performance":
        _render_performance(db, user, snapshot, authorized_store_id, store_title)
    elif selected_page == "User Management":
        _render_user_management(db, user)
