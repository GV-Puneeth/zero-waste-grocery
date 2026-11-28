"""End-to-end Streamlit AppTest suite for the role-aware SaaS UI."""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from config.settings import get_settings
from dashboard.auth import AUTH_SESSION_KEY, build_user_session
from dashboard.charts import (
    build_category_performance_chart,
    build_simple_demand_chart,
    build_simple_restocking_comparison_chart,
    build_simple_store_health_chart,
    build_single_store_category_health_chart,
)
from dashboard.layout import NAVIGATION_PAGES
from dashboard.styles import (
    BG_CARD,
    BG_MAIN,
    BG_SIDEBAR,
    BORDER_CARD,
    COLOR_CRITICAL,
    COLOR_GREEN,
    COLOR_WARNING,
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

        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = _authenticated_apptest(app_path, username="admin")
        self.assertFalse(at.exception, f"Overview failed: {at.exception}")

        # 1. Overview checks: 4 primary KPIs + Alerts summary + Today's Priority + dark palette CSS
        all_md_overview = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Zero-Waste Grocery", all_md_overview)
        self.assertIn("Alerts & Notifications", all_md_overview)
        self.assertIn("Today's Priority", all_md_overview)
        for token in (BG_MAIN, BG_SIDEBAR, BG_CARD, BORDER_CARD, COLOR_GREEN, COLOR_WARNING, COLOR_CRITICAL):
            self.assertIn(token, all_md_overview)
        self.assertNotIn("background: #ffffff", all_md_overview.lower())
        self.assertNotIn("#0f172a", all_md_overview.lower())
        self.assertEqual(len(at.metric), 4)

        # 2. Dedicated Alerts & Notifications page
        at.sidebar.radio[0].set_value("Alerts & Notifications").run()
        self.assertFalse(at.exception, f"Alerts & Notifications failed: {at.exception}")
        self.assertEqual(len(at.metric), 4)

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

                app_path = Path(__file__).resolve().parent.parent / "app.py"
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

    def test_dark_chart_backgrounds_match_card_palette(self) -> None:
        for fig in (
            build_simple_store_health_chart(),
            build_single_store_category_health_chart(),
            build_category_performance_chart(),
            build_simple_demand_chart(),
            build_simple_restocking_comparison_chart(),
        ):
            self.assertEqual(fig.layout.paper_bgcolor, BG_CARD)
            self.assertEqual(fig.layout.plot_bgcolor, BG_CARD)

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

                app_path = Path(__file__).resolve().parent.parent / "app.py"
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

                app_path = Path(__file__).resolve().parent.parent / "app.py"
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


if __name__ == "__main__":
    unittest.main()
