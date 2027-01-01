"""End-to-end Streamlit AppTest suite for the role-aware SaaS UI."""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from config.settings import get_settings
from dashboard.auth import AUTH_SESSION_KEY, build_user_session
from dashboard.charts import (
    build_approval_status_chart,
    build_category_performance_chart,
    build_risk_distribution_chart,
    build_simple_demand_chart,
    build_simple_restocking_comparison_chart,
    build_simple_store_health_chart,
    build_single_store_category_health_chart,
    build_stock_vs_demand_chart,
    build_store_performance_chart,
)
from dashboard.layout import ADMIN_NAVIGATION_PAGES, NAVIGATION_PAGES
from dashboard.styles import (
    DARK_PALETTE,
    DEFAULT_THEME_MODE,
    LIGHT_PALETTE,
    THEME_STATE_KEY,
    format_inr,
)
from database.connection import DatabaseConnection
from database.db import (
    get_active_user_by_username,
    load_latest_agent_recommendations,
    update_recommendation_approval,
)


def _authenticated_apptest(app_path: Path, username: str = "admin") -> AppTest:
    """Create an AppTest instance pre-authenticated with a verified SQLite user session."""
    settings = get_settings()
    db = DatabaseConnection(settings.database.sqlite_path)
    record = get_active_user_by_username(db, username)
    assert record is not None, f"Seeded user {username!r} missing in SQLite."
    sess = build_user_session(record)
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.session_state[AUTH_SESSION_KEY] = {
        "username": sess.username,
        "role": sess.role,
        "assigned_store_id": sess.assigned_store_id,
        "token": sess.token,
    }
    return at.run()


class RedesignedDashboardUITests(unittest.TestCase):
    """Verify every SaaS section, INR formatting, store filtering, and human approval."""

    def test_indian_rupee_formatter(self) -> None:
        self.assertEqual(format_inr(0), "₹0")
        self.assertEqual(format_inr(425), "₹425")
        self.assertEqual(format_inr(5074.97), "₹5,075")
        self.assertEqual(format_inr(125400), "₹1,25,400")
        self.assertEqual(format_inr(660667), "₹6,60,667")

    def test_all_navigation_sections_render_cleanly_for_admin(self) -> None:
        self.assertEqual(
            NAVIGATION_PAGES,
            (
                "Overview",
                "Alerts & Notifications",
                "Demand & Stock",
                "Prevent Food Waste",
                "AI Recommendations",
                "Performance",
            ),
        )

        app_path = Path(__file__).resolve().parent.parent.parent / "app.py"
        at = _authenticated_apptest(app_path, username="admin")
        self.assertFalse(at.exception, f"Overview failed: {at.exception}")

        # 1. Overview checks: 4 primary KPIs + Alerts summary + Today's Priority + Light Mode default palette CSS
        self.assertEqual(DEFAULT_THEME_MODE, "light")
        self.assertEqual(at.session_state[THEME_STATE_KEY], "light")
        all_md_overview = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Zero-Waste Grocery", all_md_overview)
        self.assertIn("Alerts & Notifications", all_md_overview)
        self.assertIn("Today's Priority", all_md_overview)
        for token in (
            LIGHT_PALETTE.bg_main,
            LIGHT_PALETTE.bg_card,
            LIGHT_PALETTE.border_card,
            LIGHT_PALETTE.primary_green,
            LIGHT_PALETTE.text_primary,
        ):
            self.assertIn(token, all_md_overview)
        self.assertEqual(len(at.metric), 4)

        # 2. Dedicated Alerts & Notifications page: zero blank-line CommonMark code-block breaks & accurate limit
        at.sidebar.radio[0].set_value("Alerts & Notifications").run()
        self.assertFalse(at.exception, f"Alerts & Notifications failed: {at.exception}")
        self.assertEqual(len(at.metric), 4)
        alert_cards_md = [str(m.value) for m in at.markdown if 'class="zw-card ' in str(m.value)]
        self.assertGreater(len(alert_cards_md), 0)
        for card_html in alert_cards_md:
            # Every HTML line must have zero blank lines and zero >=4-space CommonMark code-block indents
            for ln in card_html.splitlines():
                self.assertTrue(ln.strip(), f"Blank line found inside alert card HTML: {card_html!r}")
                self.assertFalse(ln.startswith("    "), f"4-space code-block indent in alert card HTML: {ln!r}")
        if len(at.slider) > 0:
            at.slider(key="alerts_page_limit").set_value(8).run()
            self.assertFalse(at.exception)
            resized_cards = [str(m.value) for m in at.markdown if "Recommended Action:" in str(m.value)]
            self.assertEqual(len(resized_cards), 8)

        # 3. Demand & Stock: plain language, no P10/P50/P90 jargon in primary headings
        at.sidebar.radio[0].set_value("Demand & Stock").run()
        self.assertFalse(at.exception, f"Demand & Stock failed: {at.exception}")
        md_demand = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Increasing Demand", md_demand)
        self.assertIn("Decreasing Demand", md_demand)

        # 4. Prevent Food Waste: near-expiry products & clear columns
        at.sidebar.radio[0].set_value("Prevent Food Waste").run()
        self.assertFalse(at.exception, f"Prevent Food Waste failed: {at.exception}")
        self.assertGreaterEqual(len(at.dataframe), 2)

        # 5. AI Recommendations: actionable cards without internal Python agent class names
        at.sidebar.radio[0].set_value("AI Recommendations").run()
        self.assertFalse(at.exception, f"AI Recommendations failed: {at.exception}")
        md_recs = " ".join(str(m.value) for m in at.markdown)
        for internal_cls in ("DemandAgent", "FreshnessAgent", "ReplenishmentAgent", "MarkdownAgent", "TransferAgent"):
            self.assertNotIn(internal_cls, md_recs)
        self.assertIn("Recommended Action:", md_recs)

        # 6. Performance: waste prevented, money recovered, restocking comparison, store performance
        at.sidebar.radio[0].set_value("Performance").run()
        self.assertFalse(at.exception, f"Performance failed: {at.exception}")
        md_perf = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Without Regular Restocking", md_perf)
        self.assertIn("With Smart Regular Restocking", md_perf)
        self.assertGreaterEqual(len(at.dataframe), 1)

        # 7. Single-store filter works across pages without error
        at.sidebar.selectbox[0].set_value("Mysuru Central").run()
        self.assertFalse(at.exception, f"Single-store Performance failed: {at.exception}")
        at.sidebar.radio[0].set_value("Overview").run()
        self.assertFalse(at.exception, f"Single-store Overview failed: {at.exception}")

    def test_approve_and_reject_buttons_across_pending_approved_and_rejected_statuses(self) -> None:
        import os
        import sqlite3
        import tempfile

        settings = get_settings()
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db_path = Path(tmpdir) / "rec_buttons_test.db"
            src = sqlite3.connect(settings.database.sqlite_path)
            dst = sqlite3.connect(temp_db_path)
            src.backup(dst)
            src.close()
            dst.close()

            prev_db_env = os.environ.get("SQLITE_DB_PATH")
            os.environ["SQLITE_DB_PATH"] = str(temp_db_path)
            get_settings.cache_clear()
            try:
                tdb = DatabaseConnection(temp_db_path)
                pending_before = load_latest_agent_recommendations(tdb, approval_status="PENDING")
                self.assertGreaterEqual(len(pending_before), 2)
                first_id = str(pending_before.iloc[0]["recommendation_id"])
                second_id = str(pending_before.iloc[1]["recommendation_id"])

                app_path = Path(__file__).resolve().parent.parent.parent / "app.py"
                at = _authenticated_apptest(app_path, username="admin")
                at.sidebar.radio[0].set_value("AI Recommendations").run()
                self.assertFalse(at.exception)

                # Switch Review Status filter to "All Statuses" so cards remain in view after status changes
                at.selectbox(key="recs_status_filter").set_value("All Statuses").run()
                self.assertFalse(at.exception)

                # 1. PENDING status: both Approve and Reject buttons MUST be visible and enabled
                btn_keys_initial = {b.key for b in at.button}
                self.assertIn(f"approve_{first_id}", btn_keys_initial)
                self.assertIn(f"reject_{first_id}", btn_keys_initial)
                self.assertIn(f"approve_{second_id}", btn_keys_initial)
                self.assertIn(f"reject_{second_id}", btn_keys_initial)
                self.assertFalse(next(b for b in at.button if b.key == f"approve_{first_id}").disabled)
                self.assertFalse(next(b for b in at.button if b.key == f"reject_{first_id}").disabled)

                # 2. Click Approve on first_id -> immediately updates to APPROVED, hides BOTH buttons, shows Decision Recorded & reviewer
                next(b for b in at.button if b.key == f"approve_{first_id}").click().run()
                self.assertFalse(at.exception)

                btn_keys_after_approve = {b.key for b in at.button}
                self.assertNotIn(f"approve_{first_id}", btn_keys_after_approve)
                self.assertNotIn(f"reject_{first_id}", btn_keys_after_approve)
                md_after_approve = " ".join(str(m.value) for m in at.markdown)
                self.assertIn("Decision Recorded: Approved", md_after_approve)
                self.assertIn("Mysuru Network Admin (admin)", md_after_approve)
                # Pending second_id still shows both buttons
                self.assertIn(f"approve_{second_id}", btn_keys_after_approve)
                self.assertIn(f"reject_{second_id}", btn_keys_after_approve)

                # 3. Click Reject on second_id -> immediately updates to REJECTED, hides BOTH buttons, shows Decision Recorded & reviewer
                next(b for b in at.button if b.key == f"reject_{second_id}").click().run()
                self.assertFalse(at.exception)

                btn_keys_after_reject = {b.key for b in at.button}
                self.assertNotIn(f"approve_{second_id}", btn_keys_after_reject)
                self.assertNotIn(f"reject_{second_id}", btn_keys_after_reject)
                md_after_reject = " ".join(str(m.value) for m in at.markdown)
                self.assertIn("Decision Recorded: Rejected", md_after_reject)
                self.assertIn("Mysuru Network Admin (admin)", md_after_reject)

                # 4. Simulate full browser refresh (brand-new AppTest session against the persisted DB)
                at_refreshed = _authenticated_apptest(app_path, username="admin")
                at_refreshed.sidebar.radio[0].set_value("AI Recommendations").run()
                self.assertFalse(at_refreshed.exception)

                # Under "Approved" filter after refresh: zero Approve/Reject buttons, shows Decision Recorded: Approved + reviewer
                at_refreshed.selectbox(key="recs_status_filter").set_value("Approved").run()
                self.assertFalse(at_refreshed.exception)
                self.assertFalse(
                    any(str(b.key).startswith(("approve_", "reject_")) for b in at_refreshed.button),
                    f"Unexpected action buttons on Approved filter: {[b.key for b in at_refreshed.button]}",
                )
                md_refreshed_approved = " ".join(str(m.value) for m in at_refreshed.markdown)
                self.assertIn("Decision Recorded: Approved", md_refreshed_approved)
                self.assertIn("Reviewed by:", md_refreshed_approved)

                # Under "Rejected" filter after refresh: zero Approve/Reject buttons, shows Decision Recorded: Rejected + reviewer
                at_refreshed.selectbox(key="recs_status_filter").set_value("Rejected").run()
                self.assertFalse(at_refreshed.exception)
                self.assertFalse(
                    any(str(b.key).startswith(("approve_", "reject_")) for b in at_refreshed.button),
                    f"Unexpected action buttons on Rejected filter: {[b.key for b in at_refreshed.button]}",
                )
                md_refreshed_rejected = " ".join(str(m.value) for m in at_refreshed.markdown)
                self.assertIn("Decision Recorded: Rejected", md_refreshed_rejected)
                self.assertIn("Reviewed by:", md_refreshed_rejected)

                # Under "Waiting for Review (Pending)" filter after refresh: every rendered card has both Approve & Reject buttons
                at_refreshed.selectbox(key="recs_status_filter").set_value("Waiting for Review (Pending)").run()
                self.assertFalse(at_refreshed.exception)
                pending_approve_btns = [b for b in at_refreshed.button if str(b.key).startswith("approve_")]
                pending_reject_btns = [b for b in at_refreshed.button if str(b.key).startswith("reject_")]
                self.assertGreater(len(pending_approve_btns), 0)
                self.assertEqual(len(pending_approve_btns), len(pending_reject_btns))
                self.assertNotIn(f"approve_{first_id}", {b.key for b in pending_approve_btns})
                self.assertNotIn(f"reject_{second_id}", {b.key for b in pending_reject_btns})

                # 5. Verify SQLite statuses and reviewer audit metadata persisted accurately
                updated = load_latest_agent_recommendations(tdb)
                row_first = updated.loc[updated["recommendation_id"] == first_id].iloc[0]
                row_second = updated.loc[updated["recommendation_id"] == second_id].iloc[0]
                self.assertEqual(str(row_first["approval_status"]), "APPROVED")
                self.assertEqual(str(row_second["approval_status"]), "REJECTED")
                self.assertIn("admin", str(row_first["approved_by"]))
                self.assertIn("admin", str(row_second["approved_by"]))
            finally:
                if prev_db_env is None:
                    os.environ.pop("SQLITE_DB_PATH", None)
                else:
                    os.environ["SQLITE_DB_PATH"] = prev_db_env
                get_settings.cache_clear()

    def test_light_and_dark_chart_backgrounds_and_axes_match_theme_palettes(self) -> None:
        chart_builders = (
            build_simple_store_health_chart,
            build_single_store_category_health_chart,
            build_category_performance_chart,
            build_store_performance_chart,
            build_simple_demand_chart,
            build_simple_restocking_comparison_chart,
            build_stock_vs_demand_chart,
            build_risk_distribution_chart,
            build_approval_status_chart,
        )

        # Default (Light Mode)
        for builder in chart_builders:
            fig_light = builder()
            self.assertEqual(fig_light.layout.paper_bgcolor, LIGHT_PALETTE.bg_card)
            self.assertEqual(fig_light.layout.plot_bgcolor, LIGHT_PALETTE.bg_card)
            self.assertEqual(fig_light.layout.font.color, LIGHT_PALETTE.text_primary)

        # Explicit Dark Mode
        for builder in chart_builders:
            fig_dark = builder(theme_mode="dark")
            self.assertEqual(fig_dark.layout.paper_bgcolor, DARK_PALETTE.bg_card)
            self.assertEqual(fig_dark.layout.plot_bgcolor, DARK_PALETTE.bg_card)
            self.assertEqual(fig_dark.layout.font.color, DARK_PALETTE.text_primary)

    def test_theme_switcher_defaults_light_switches_dark_and_persists_across_7_pages_and_logout(self) -> None:
        app_path = Path(__file__).resolve().parent.parent.parent / "app.py"

        # 1. Unauthenticated new user lands in Light Mode by default
        at = AppTest.from_file(str(app_path), default_timeout=30).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state[THEME_STATE_KEY], "light")
        login_toggle = at.toggle(key="theme_toggle_login")
        self.assertFalse(login_toggle.value)
        md_login_light = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("LIGHT MODE", md_login_light)
        self.assertIn(LIGHT_PALETTE.bg_main, md_login_light)

        # 2. Switch to Dark Mode on login screen -> persists after 1-click Admin sign-in
        login_toggle.set_value(True).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state[THEME_STATE_KEY], "dark")
        md_login_dark = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("DARK MODE", md_login_dark)
        self.assertIn(DARK_PALETTE.bg_main, md_login_dark)

        at.button(key="quick_admin_login_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state[THEME_STATE_KEY], "dark")
        self.assertTrue(at.sidebar.toggle(key="theme_toggle_sidebar").value)

        # 3. Navigate across ALL 7 pages in Dark Mode -> theme persists & zero exceptions
        for page in ADMIN_NAVIGATION_PAGES:
            at.sidebar.radio[0].set_value(page).run()
            self.assertFalse(at.exception, f"Dark Mode failed on {page}: {at.exception}")
            self.assertEqual(at.session_state[THEME_STATE_KEY], "dark")
            md_page_dark = " ".join(str(m.value) for m in at.markdown)
            self.assertIn(DARK_PALETTE.bg_card, md_page_dark)
            for chart_el in at.get("plotly_chart"):
                self.assertIn(DARK_PALETTE.bg_card.lower(), str(chart_el.proto).lower())

        # 4. Toggle back to Light Mode while on User Management -> stays logged in on User Management!
        at.sidebar.toggle(key="theme_toggle_sidebar").set_value(False).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state[THEME_STATE_KEY], "light")
        self.assertEqual(at.sidebar.radio[0].value, "User Management")
        self.assertIn(AUTH_SESSION_KEY, at.session_state)

        # 5. Navigate across ALL 7 pages in Light Mode -> theme & chart surfaces match LIGHT_PALETTE
        for page in ADMIN_NAVIGATION_PAGES:
            at.sidebar.radio[0].set_value(page).run()
            self.assertFalse(at.exception, f"Light Mode failed on {page}: {at.exception}")
            self.assertEqual(at.session_state[THEME_STATE_KEY], "light")
            md_page_light = " ".join(str(m.value) for m in at.markdown)
            self.assertIn(LIGHT_PALETTE.bg_main, md_page_light)
            for chart_el in at.get("plotly_chart"):
                self.assertIn(LIGHT_PALETTE.bg_card.lower(), str(chart_el.proto).lower())

        # 6. Switch to Dark Mode, then Sign Out -> auth session cleared, Dark Mode preference preserved!
        at.sidebar.toggle(key="theme_toggle_sidebar").set_value(True).run()
        self.assertEqual(at.session_state[THEME_STATE_KEY], "dark")
        at.sidebar.button(key="sidebar_sign_out").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.sidebar.radio), 0)  # Signed out back to login screen
        self.assertEqual(at.session_state[THEME_STATE_KEY], "dark")
        self.assertTrue(at.toggle(key="theme_toggle_login").value)

    def test_login_portal_compact_layout_preserves_form_inputs_and_demo_buttons_across_themes(self) -> None:
        app_path = Path(__file__).resolve().parent.parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=30).run()
        self.assertFalse(at.exception)

        # 1. Verify compact branding card, green top border, custom SVG project logo, unclipped header clearance, and distinct tabs
        md_light = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Zero-Waste Grocery", md_light)
        self.assertIn("<svg", md_light)
        self.assertIn("zw-auth-hero", md_light)
        self.assertIn("zw-auth-divider", md_light)
        self.assertIn("padding-top: 2.35rem !important;", md_light)
        self.assertEqual([t.label for t in at.tabs], ["Sign In", "Create Account"])

        # 2. Populate Sign In and Create Account fields, then switch Light -> Dark -> Light: form state MUST stay intact
        at.text_input(key="login_username").set_value("mysuru_central")
        at.text_input(key="reg_full_name").set_value("Deepa Murthy")
        at.text_input(key="reg_email").set_value("deepa.murthy@store.in")
        at.text_input(key="reg_username").set_value("deepa_saraswathi")
        at.selectbox(key="reg_store_select").set_value("Saraswathipuram")

        at.toggle(key="theme_toggle_login").set_value(True).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state[THEME_STATE_KEY], "dark")
        self.assertEqual(at.text_input(key="login_username").value, "mysuru_central")
        self.assertEqual(at.text_input(key="reg_full_name").value, "Deepa Murthy")
        self.assertEqual(at.text_input(key="reg_email").value, "deepa.murthy@store.in")
        self.assertEqual(at.text_input(key="reg_username").value, "deepa_saraswathi")
        self.assertEqual(at.selectbox(key="reg_store_select").value, "Saraswathipuram")

        at.toggle(key="theme_toggle_login").set_value(False).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state[THEME_STATE_KEY], "light")
        self.assertEqual(at.text_input(key="login_username").value, "mysuru_central")
        self.assertEqual(at.text_input(key="reg_full_name").value, "Deepa Murthy")

        # 3. Verify Try Demo User button works in Light Mode and Admin Login works in Dark Mode
        at.button(key="quick_demo_user_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state[THEME_STATE_KEY], "light")
        self.assertEqual(len(at.sidebar.radio), 1)
        self.assertIn("Mysuru Central", " ".join(str(m.value) for m in at.markdown))

        at.sidebar.button(key="sidebar_sign_out").click().run()
        at.toggle(key="theme_toggle_login").set_value(True).run()
        at.button(key="quick_admin_login_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state[THEME_STATE_KEY], "dark")
        self.assertTrue(any("User Management" in str(opt) for opt in at.sidebar.radio[0].options))

    def test_overview_polish_kpi_icons_banner_alerts_and_sidebar_in_both_themes(self) -> None:
        app_path = Path(__file__).resolve().parent.parent.parent / "app.py"
        at = _authenticated_apptest(app_path, username="admin")
        self.assertFalse(at.exception)

        # 1. Verify 4 Overview KPI cards with meaningful icons and preserved values in Light Mode
        self.assertEqual(len(at.metric), 4)
        metric_labels = [str(m.label) for m in at.metric]
        self.assertTrue(any("Items Needing Attention" in lbl for lbl in metric_labels))
        self.assertTrue(any("Near-Expiry Stock" in lbl for lbl in metric_labels))
        self.assertTrue(any("Expected Food Waste (7d)" in lbl for lbl in metric_labels))
        self.assertTrue(any("Projected Benefit (Pending)" in lbl for lbl in metric_labels))

        # 2. Verify refined header banner, alert summary strip, severity badges, and optimized sidebar CSS
        md_light = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("zw-welcome-banner", md_light)
        self.assertIn("zw-alert-strip", md_light)
        self.assertIn("zw-section-header", md_light)
        self.assertIn("Store Shelf Health", md_light)
        self.assertIn("clamp(244px, 18.2vw, 268px)", md_light)
        sidebar_md = " ".join(str(m.value) for m in at.sidebar.markdown)
        self.assertIn("Zero-Waste Grocery", sidebar_md)

        # 3. Switch Overview to Dark Mode and single-store view -> verify zero regressions or hardcoded hex leaks
        at.sidebar.toggle(key="theme_toggle_sidebar").set_value(True).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state[THEME_STATE_KEY], "dark")
        md_dark = " ".join(str(m.value) for m in at.markdown)
        self.assertIn(DARK_PALETTE.bg_card, md_dark)
        for chart_el in at.get("plotly_chart"):
            self.assertIn(DARK_PALETTE.bg_card.lower(), str(chart_el.proto).lower())

        at.selectbox(key="zw_overview_store_select").set_value("Mysuru Central").run()
        self.assertFalse(at.exception)
        self.assertIn("Zero-Waste Grocery — Mysuru Central", " ".join(str(m.value) for m in at.markdown))

    def test_ai_recommendations_five_agent_identities_filters_search_and_governance_in_both_themes(self) -> None:
        app_path = Path(__file__).resolve().parent.parent.parent / "app.py"

        # 1. Admin view: all 5 AI agents, governance workflow bar, store/priority/search filters
        at = _authenticated_apptest(app_path, username="admin")
        at.sidebar.radio[0].set_value("AI Recommendations").run()
        self.assertFalse(at.exception)

        md_light = " ".join(str(m.value) for m in at.markdown)
        for agent_display_name in (
            "Demand Agent",
            "Freshness Agent",
            "Transfer Agent",
            "Markdown Agent",
            "Replenishment Agent",
        ):
            self.assertIn(agent_display_name, md_light)

        # Verify 3-step Human-in-the-Loop Governance notice & no internal CamelCase class names
        self.assertIn("Human-in-the-Loop AI Governance", md_light)
        self.assertIn("Store Staff Execute Physically", md_light)
        for internal_cls in ("DemandAgent", "FreshnessAgent", "TransferAgent", "MarkdownAgent", "ReplenishmentAgent"):
            self.assertNotIn(internal_cls, md_light)

        # Verify Admin sees AI Agent, Review Status, Priority, Store, and Search controls
        self.assertEqual(len(at.selectbox(key="recs_action_type_filter").options), 6)
        self.assertEqual(len(at.selectbox(key="recs_priority_filter").options), 4)
        self.assertEqual(len(at.selectbox(key="recs_store_filter").options), 7)

        # Filter by Transfer Agent + Priority + Store + Search query in Dark Mode
        at.sidebar.toggle(key="theme_toggle_sidebar").set_value(True).run()
        at.selectbox(key="recs_status_filter").set_value("All Statuses").run()
        at.selectbox(key="recs_action_type_filter").set_value("🚚 Transfer Agent — Store Redistribution").run()
        self.assertFalse(at.exception)
        md_transfer = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Transfer Agent", md_transfer)
        self.assertIn(DARK_PALETTE.bg_card, md_transfer)

        at.text_input(key="recs_search_query").set_value("Tomato").run()
        self.assertFalse(at.exception)
        self.assertIn("Tomato", " ".join(str(m.value) for m in at.markdown))

        # 2. Store User view: Store filter dropdown must NOT appear, and only assigned store appears
        at_store = _authenticated_apptest(app_path, username="mysuru_central")
        at_store.sidebar.radio[0].set_value("AI Recommendations").run()
        self.assertFalse(at_store.exception)
        select_keys = {s.key for s in at_store.selectbox}
        self.assertNotIn("recs_store_filter", select_keys)
        self.assertNotIn("recs_refresh_btn", {b.key for b in at_store.button})

    def test_all_filters_never_render_buttons_for_approved_or_rejected_cards(self) -> None:
        import os
        import sqlite3
        import tempfile

        settings = get_settings()
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db_path = Path(tmpdir) / "filter_matrix_test.db"
            src = sqlite3.connect(settings.database.sqlite_path)
            dst = sqlite3.connect(temp_db_path)
            src.backup(dst)
            src.close()
            dst.close()

            prev_db_env = os.environ.get("SQLITE_DB_PATH")
            os.environ["SQLITE_DB_PATH"] = str(temp_db_path)
            get_settings.cache_clear()
            try:
                tdb = DatabaseConnection(temp_db_path)
                all_rows = load_latest_agent_recommendations(tdb)
                self.assertGreaterEqual(len(all_rows), 3)

                # Ensure at least one APPROVED, one REJECTED, and one PENDING exist in top-ranked cards
                top_three = all_rows.head(3)
                approved_id = str(top_three.iloc[0]["recommendation_id"])
                rejected_id = str(top_three.iloc[1]["recommendation_id"])
                pending_id = str(top_three.iloc[2]["recommendation_id"])

                update_recommendation_approval(
                    tdb,
                    recommendation_id=approved_id,
                    approval_status="APPROVED",
                    approved_by="Priya Nair (admin)",
                )
                update_recommendation_approval(
                    tdb,
                    recommendation_id=rejected_id,
                    approval_status="REJECTED",
                    approved_by="Rohan Shetty (rohan_test)",
                )
                update_recommendation_approval(
                    tdb,
                    recommendation_id=pending_id,
                    approval_status="PENDING",
                )

                app_path = Path(__file__).resolve().parent.parent.parent / "app.py"
                at = _authenticated_apptest(app_path, username="admin")
                at.sidebar.radio[0].set_value("AI Recommendations").run()
                self.assertFalse(at.exception)

                # Under "All Statuses": ONLY pending_id has buttons; approved_id and rejected_id never have buttons
                at.selectbox(key="recs_status_filter").set_value("All Statuses").run()
                self.assertFalse(at.exception)
                all_btn_keys = {b.key for b in at.button}
                self.assertNotIn(f"approve_{approved_id}", all_btn_keys)
                self.assertNotIn(f"reject_{approved_id}", all_btn_keys)
                self.assertNotIn(f"approve_{rejected_id}", all_btn_keys)
                self.assertNotIn(f"reject_{rejected_id}", all_btn_keys)
                self.assertIn(f"approve_{pending_id}", all_btn_keys)
                self.assertIn(f"reject_{pending_id}", all_btn_keys)

                rendered_md = " ".join(str(m.value) for m in at.markdown)
                self.assertIn("Decision Recorded: Approved", rendered_md)
                self.assertIn("Priya Nair (admin)", rendered_md)
                self.assertIn("Decision Recorded: Rejected", rendered_md)
                self.assertIn("Rohan Shetty (rohan_test)", rendered_md)

                # Across every Action Type filter under "Approved" and "Rejected", zero action buttons ever appear
                action_options = list(at.selectbox(key="recs_action_type_filter").options)
                for status_opt in ("Approved", "Rejected"):
                    at.selectbox(key="recs_status_filter").set_value(status_opt).run()
                    for act_opt in action_options:
                        at.selectbox(key="recs_action_type_filter").set_value(act_opt).run()
                        self.assertFalse(at.exception)
                        leaked_btns = [
                            b.key for b in at.button if str(b.key).startswith(("approve_", "reject_"))
                        ]
                        self.assertEqual(
                            leaked_btns,
                            [],
                            f"Buttons leaked under Review Status={status_opt!r}, Action Type={act_opt!r}: {leaked_btns}",
                        )
            finally:
                if prev_db_env is None:
                    os.environ.pop("SQLITE_DB_PATH", None)
                else:
                    os.environ["SQLITE_DB_PATH"] = prev_db_env
                get_settings.cache_clear()

    def test_overview_priorities_show_only_pending_and_benefits_separate_pending_vs_approved(self) -> None:
        import os
        import sqlite3
        import tempfile

        settings = get_settings()
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db_path = Path(tmpdir) / "priority_and_wording_test.db"
            src = sqlite3.connect(settings.database.sqlite_path)
            dst = sqlite3.connect(temp_db_path)
            src.backup(dst)
            src.close()
            dst.close()

            prev_db_env = os.environ.get("SQLITE_DB_PATH")
            os.environ["SQLITE_DB_PATH"] = str(temp_db_path)
            get_settings.cache_clear()
            try:
                tdb = DatabaseConnection(temp_db_path)
                # Scope to STR-01 (Mysuru Central) and inspect its recommendations
                str01_recs = load_latest_agent_recommendations(tdb, store_id="STR-01")
                self.assertGreaterEqual(len(str01_recs), 2)

                # Reset all STR-01 recommendations to PENDING first
                for rid in str01_recs["recommendation_id"].astype(str).tolist():
                    update_recommendation_approval(tdb, recommendation_id=rid, approval_status="PENDING")

                refreshed_str01 = load_latest_agent_recommendations(tdb, store_id="STR-01")
                top_rec = refreshed_str01.sort_values(
                    ["expected_recovery_value", "expected_waste_reduction_units"],
                    ascending=False,
                ).iloc[0]
                top_rec_id = str(top_rec["recommendation_id"])

                app_path = Path(__file__).resolve().parent.parent.parent / "app.py"
                at = _authenticated_apptest(app_path, username="mysuru_central")
                self.assertFalse(at.exception)

                # 1. Approve all STR-01 recommendations -> Overview Today's Priority must NOT show APPROVED items
                for rid in str01_recs["recommendation_id"].astype(str).tolist():
                    update_recommendation_approval(
                        tdb,
                        recommendation_id=rid,
                        approval_status="APPROVED",
                        approved_by="Mysuru Central Manager (mysuru_central)",
                    )
                at_all_approved = _authenticated_apptest(app_path, username="mysuru_central")
                self.assertFalse(at_all_approved.exception)
                md_overview_approved = " ".join(str(m.value) for m in at_all_approved.markdown)
                self.assertIn("No pending priority recommendations right now", md_overview_approved)

                # Leave 1 PENDING and rest APPROVED to verify projected Pending vs. Approved separation
                update_recommendation_approval(
                    tdb,
                    recommendation_id=top_rec_id,
                    approval_status="PENDING",
                )

                # 2. Check AI Recommendations wording & separate Pending vs. Approved metrics
                at_split = _authenticated_apptest(app_path, username="mysuru_central")
                at_split.sidebar.radio[0].set_value("AI Recommendations").run()
                self.assertFalse(at_split.exception)

                rec_metric_labels = [str(m.label) for m in at_split.metric]
                self.assertIn("Pending Review", rec_metric_labels)
                self.assertIn("Authorized (Approved)", rec_metric_labels)
                self.assertIn("Projected Benefit (Pending)", rec_metric_labels)
                self.assertIn("Projected Benefit (Approved)", rec_metric_labels)

                rec_text = " ".join(
                    [str(m.value) for m in at_split.markdown] + [str(c.value) for c in at_split.caption]
                )
                self.assertIn("manager authorization", rec_text.lower())
                self.assertIn("staff", rec_text.lower())
                for misleading_phrase in (
                    "Money Recovered from Actions",
                    "Food Waste Prevented",
                    "Waste Units Saved",
                ):
                    self.assertNotIn(misleading_phrase, rec_text)

                # 3. Check Performance page separates Approved vs. Pending projected benefits & avoids past-tense claims
                at_split.sidebar.radio[0].set_value("Performance").run()
                self.assertFalse(at_split.exception)
                perf_metric_labels = [str(m.label) for m in at_split.metric]
                self.assertIn("Projected Waste Reduction (Approved)", perf_metric_labels)
                self.assertIn("Projected Benefit (Approved)", perf_metric_labels)
                self.assertIn("Projected Benefit (Pending)", perf_metric_labels)
                for misleading_phrase in ("Money Recovered from Actions", "Food Waste Prevented"):
                    self.assertNotIn(misleading_phrase, perf_metric_labels)
            finally:
                if prev_db_env is None:
                    os.environ.pop("SQLITE_DB_PATH", None)
                else:
                    os.environ["SQLITE_DB_PATH"] = prev_db_env
                get_settings.cache_clear()

    def test_polished_demand_waste_performance_and_user_management_views(self) -> None:
        app_path = Path(__file__).resolve().parent.parent.parent / "app.py"
        at = _authenticated_apptest(app_path, username="admin")
        self.assertFalse(at.exception)

        # 1. Demand & Stock: category filter + legend strip + clean HTML cards
        at.sidebar.radio[0].set_value("Demand & Stock").run()
        self.assertFalse(at.exception)
        at.selectbox(key="demand_category_filter").set_value("Dairy").run()
        self.assertFalse(at.exception)
        md_demand = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Shelf Stock vs. 7-Day Forecast", md_demand)
        self.assertIn("zw-legend-strip", md_demand)
        self.assertGreaterEqual(len(at.metric), 9)
        self.assertGreaterEqual(len(at.dataframe), 3)

        # 2. Prevent Food Waste: risk tier strip + FEFO cards + search filter
        at.sidebar.radio[0].set_value("Prevent Food Waste").run()
        self.assertFalse(at.exception)
        md_waste = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("7-Day Monte Carlo Shelf Risk Distribution", md_waste)
        self.assertIn("Critical Risk (RED)", md_waste)
        self.assertNotIn("<pre><code>", md_waste)
        self.assertGreaterEqual(len(at.metric), 10)
        self.assertGreaterEqual(len(at.dataframe), 2)

        at.text_input(key="waste_search_input").set_value("nonexistent_batch_xyz_999").run()
        self.assertFalse(at.exception)
        md_waste_empty = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("No products approaching expiry in this view", md_waste_empty)

        # 3. Performance: observed vs. projected notice, benchmark strip, and charts
        at.sidebar.radio[0].set_value("Performance").run()
        self.assertFalse(at.exception)
        md_perf = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Observed History vs. Simulated Projections", md_perf)
        self.assertIn("Observed Daily Sales Avg", md_perf)
        self.assertIn("Observed Baseline & Forecast Benchmarks", md_perf)
        self.assertGreaterEqual(len(at.get("plotly_chart")), 3)

        # 4. User Management: directory status/role/search filters
        at.sidebar.radio[0].set_value("User Management").run()
        self.assertFalse(at.exception)
        at.selectbox(key="user_dir_role_filter").set_value("Administrator").run()
        self.assertFalse(at.exception)
        at.text_input(key="user_dir_search").set_value("no_such_user_zzz_999").run()
        self.assertFalse(at.exception)
        md_users_empty = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("No user records match these filters", md_users_empty)


if __name__ == "__main__":
    unittest.main()
