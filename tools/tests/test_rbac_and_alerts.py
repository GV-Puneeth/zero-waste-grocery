"""Comprehensive tests for Role-Based Authentication, SQL Store Isolation, Overview Store Selector, and Intelligent Alerts."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from config.settings import get_settings
from dashboard.alerts import (
    ALERT_EXCESS_INVENTORY,
    ALERT_INCREASING_DEMAND,
    ALERT_LOW_INVENTORY,
    ALERT_NEAR_EXPIRY,
    _assert_observed_only,
    build_store_alerts,
    summarize_alert_counts,
)
from dashboard.auth import (
    AUTH_SESSION_KEY,
    LOGIN_RATE_LIMIT_WINDOW_SECONDS,
    MAX_FAILED_LOGIN_ATTEMPTS,
    SELECTED_STORE_STATE_KEY,
    SESSION_TTL_SECONDS,
    build_user_session,
    get_authenticated_user,
    is_login_rate_limited,
    login_user_with_status,
    logout_user,
    reset_login_rate_limiter,
    resolve_authorized_store_id,
)
from database.connection import DatabaseConnection
from database.db import (
    authenticate_user,
    authenticate_user_with_status,
    count_pending_user_registrations,
    get_active_user_by_username,
    list_app_users_df,
    load_agent_run_summary,
    load_all_active_inventory_lots,
    load_dashboard_snapshot,
    load_latest_agent_recommendations,
    load_latest_forecasts_df,
    load_latest_risk_assessments,
    load_latest_scenario_comparisons,
    load_nearing_expiry_batches_df,
    load_stores_df,
    register_store_user,
    review_user_registration,
    update_recommendation_approval,
    upsert_app_user,
)
from database.schema import (
    ensure_database_initialized,
    hash_password,
    initialize_database,
    reset_database_init_cache,
    verify_password,
)


class RBACAndAlertsTests(unittest.TestCase):
    """Verify authentication security, zero UI password exposure, store-level SQL scoping, and deduplicated alerts."""

    def setUp(self) -> None:
        reset_login_rate_limiter()
        self.settings = get_settings()
        self.db = DatabaseConnection(self.settings.database.sqlite_path)
        self.app_path = Path(__file__).resolve().parent.parent.parent / "app.py"

    def test_pbkdf2_password_hashing_and_user_provisioning(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db = DatabaseConnection(Path(tmpdir) / "users_test.db")
            initialize_database(temp_db)

            users_df = list_app_users_df(temp_db)
            self.assertEqual(len(users_df), 8)  # 1 admin + 1 demo_mysuru_central + 6 Mysuru store managers
            self.assertNotIn("password_hash", users_df.columns)

            # Verify PBKDF2 hash uses random salt per call and rejects wrong passwords
            h1 = hash_password("MySecurePass!99")
            h2 = hash_password("MySecurePass!99")
            self.assertNotEqual(h1, h2)
            self.assertTrue(verify_password("MySecurePass!99", h1))
            self.assertFalse(verify_password("WrongPass!99", h1))

            # Create custom store user and authenticate
            upsert_app_user(
                temp_db,
                username="test_mgr_str03",
                password="CustomStore3#Login",
                display_name="Vijayanagar Shift Lead",
                role="store_user",
                assigned_store_id="STR-03",
            )
            ok = authenticate_user(temp_db, "test_mgr_str03", "CustomStore3#Login")
            self.assertIsNotNone(ok)
            assert ok is not None
            self.assertEqual(ok["role"], "store_user")
            self.assertEqual(ok["assigned_store_id"], "STR-03")
            self.assertIsNone(authenticate_user(temp_db, "test_mgr_str03", "wrong"))

            # Invalid role/store combinations must fail
            with self.assertRaises(ValueError):
                upsert_app_user(temp_db, "bad_admin", "Pass#123", "Bad Admin", role="admin", assigned_store_id="STR-01")
            with self.assertRaises(ValueError):
                upsert_app_user(temp_db, "bad_store", "Pass#123", "Bad Store", role="store_user", assigned_store_id=None)

    def test_unauthenticated_login_screen_hides_dashboard_and_never_exposes_passwords(self) -> None:
        at = AppTest.from_file(str(self.app_path), default_timeout=30).run()
        self.assertFalse(at.exception, f"Login screen exception: {at.exception}")

        # Sidebar menu and dashboard KPIs must NOT render when signed out
        self.assertEqual(len(at.sidebar.radio), 0)
        self.assertEqual(len(at.metric), 0)

        # Verify zero default passwords or credential hints appear anywhere in the UI
        rendered_text = " ".join(
            [str(m.value) for m in at.markdown]
            + [str(c.value) for c in at.caption]
            + [str(i.placeholder) for i in at.text_input]
        )
        for forbidden_pwd_substr in ("ZW_Admin", "ZW_Store", "password123", "admin123", "#2026"):
            self.assertNotIn(forbidden_pwd_substr, rendered_text)

        # Wrong password must fail and stay on login screen
        at.text_input(key="login_username").set_value("admin")
        at.text_input(key="login_password").set_value("definitely_wrong_password")
        at.button(key="login_submit").click().run()
        self.assertEqual(len(at.sidebar.radio), 0)
        self.assertTrue(any("Invalid username or password" in str(e.value) for e in at.error))

        # Valid login via form opens the dashboard, and Sign Out returns to login screen
        admin_pwd = os.getenv("ZW_ADMIN_PASSWORD") or "ZW_Admin#2026"
        at.text_input(key="login_username").set_value("admin")
        at.text_input(key="login_password").set_value(admin_pwd)
        at.button(key="login_submit").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.sidebar.radio), 1)
        self.assertEqual(len(at.metric), 4)

        at.sidebar.button(key="sidebar_sign_out").click().run()
        self.assertEqual(len(at.sidebar.radio), 0)
        self.assertEqual(len(at.metric), 0)

    def test_tampered_session_token_is_rejected(self) -> None:
        admin_rec = get_active_user_by_username(self.db, "admin")
        assert admin_rec is not None
        sess = build_user_session(admin_rec)

        at = AppTest.from_file(str(self.app_path), default_timeout=30)
        at.session_state[AUTH_SESSION_KEY] = {
            "username": sess.username,
            "role": "admin",
            "assigned_store_id": None,
            "token": "forged_invalid_hmac_token",
        }
        at.run()
        # Must reject forged token and show login screen
        self.assertEqual(len(at.sidebar.radio), 0)

    def test_admin_overview_store_selector_switches_between_all_and_individual_stores(self) -> None:
        admin_rec = get_active_user_by_username(self.db, "admin")
        assert admin_rec is not None
        sess = build_user_session(admin_rec)

        at = AppTest.from_file(str(self.app_path), default_timeout=30)
        at.session_state[AUTH_SESSION_KEY] = {
            "username": sess.username,
            "role": sess.role,
            "assigned_store_id": sess.assigned_store_id,
            "token": sess.token,
        }
        at.run()
        self.assertFalse(at.exception)

        # Overview store selector must support All 6 Mysuru Stores + all 6 individual stores
        overview_sel = at.selectbox(key="zw_overview_store_select")
        self.assertEqual(
            list(overview_sel.options),
            [
                "All 6 Mysuru Stores",
                "Mysuru Central",
                "Kuvempunagar",
                "Vijayanagar",
                "Hebbal",
                "Saraswathipuram",
                "Jayalakshmipuram",
            ],
        )

        # Switch to Hebbal (STR-04) directly from Overview selector and verify sync + scoped banner
        overview_sel.set_value("Hebbal").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state[SELECTED_STORE_STATE_KEY], "STR-04")
        self.assertEqual(at.sidebar.selectbox[0].value, "Hebbal")
        banner_md = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Zero-Waste Grocery — Hebbal", banner_md)

        # Clicking "Open All Alerts ->" navigates to Alerts & Notifications scoped to Hebbal
        at.button(key="overview_open_alerts_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.sidebar.radio[0].value, "Alerts & Notifications")
        subheaders = " ".join(str(s.value) for s in at.subheader)
        self.assertIn("Hebbal", subheaders)

    def test_store_user_strict_isolation_in_queries_ui_and_approvals(self) -> None:
        store_user_rec = get_active_user_by_username(self.db, "mysuru_central")
        assert store_user_rec is not None
        store_sess = build_user_session(store_user_rec)
        self.assertEqual(store_sess.assigned_store_id, "STR-01")

        # 1. RBAC guard ignores attempts to request None or another store_id
        self.assertEqual(resolve_authorized_store_id(store_sess, None), "STR-01")
        self.assertEqual(resolve_authorized_store_id(store_sess, "STR-05"), "STR-01")

        # 2. SQL-level loaders return strictly STR-01 rows
        snap = load_dashboard_snapshot(self.db, store_id="STR-01")
        self.assertEqual(set(snap["stores_df"]["store_id"]), {"STR-01"})
        self.assertEqual(set(snap["store_inventory_df"]["store_id"]), {"STR-01"})
        self.assertTrue(set(snap["nearing_expiry_df"]["store_id"]).issubset({"STR-01"}))
        self.assertEqual(set(load_all_active_inventory_lots(self.db, store_id="STR-01")["store_id"]), {"STR-01"})
        self.assertEqual(set(load_latest_forecasts_df(self.db, store_id="STR-01")["store_id"]), {"STR-01"})
        self.assertEqual(set(load_latest_risk_assessments(self.db, store_id="STR-01")["store_id"]), {"STR-01"})
        self.assertEqual(set(load_latest_scenario_comparisons(self.db, store_id="STR-01")["store_id"]), {"STR-01"})
        self.assertTrue(set(load_nearing_expiry_batches_df(self.db, store_id="STR-01")["store_id"]).issubset({"STR-01"}))

        s1_summary = load_agent_run_summary(self.db, store_id="STR-01")
        all_summary = load_agent_run_summary(self.db, store_id=None)
        assert s1_summary is not None and all_summary is not None
        self.assertLess(int(s1_summary["total_count"]), int(all_summary["total_count"]))

        # 3. SQL-level approval guard blocks STR-01 user from mutating a STR-02 recommendation
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db_path = Path(tmpdir) / "rbac_approval.db"
            src = sqlite3.connect(self.settings.database.sqlite_path)
            dst = sqlite3.connect(temp_db_path)
            src.backup(dst)
            src.close()
            dst.close()

            tdb = DatabaseConnection(temp_db_path)
            other_recs = load_latest_agent_recommendations(tdb, store_id="STR-02", approval_status="PENDING")
            own_recs = load_latest_agent_recommendations(tdb, store_id="STR-01", approval_status="PENDING")
            self.assertFalse(other_recs.empty)
            self.assertFalse(own_recs.empty)

            other_id = str(other_recs.iloc[0]["recommendation_id"])
            own_id = str(own_recs.iloc[0]["recommendation_id"])

            # Cross-store update must return False and leave STR-02 row PENDING
            blocked = update_recommendation_approval(
                tdb,
                recommendation_id=other_id,
                approval_status="APPROVED",
                approved_by="Mysuru Central Manager (mysuru_central)",
                store_id="STR-01",
            )
            self.assertFalse(blocked)
            verify_other = load_latest_agent_recommendations(tdb, store_id="STR-02")
            self.assertEqual(
                str(verify_other.loc[verify_other["recommendation_id"] == other_id, "approval_status"].iloc[0]),
                "PENDING",
            )

            # Own-store update succeeds
            allowed = update_recommendation_approval(
                tdb,
                recommendation_id=own_id,
                approval_status="APPROVED",
                approved_by="Mysuru Central Manager (mysuru_central)",
                store_id="STR-01",
            )
            self.assertTrue(allowed)

        # 4. Store User UI across all 6 pages never renders store switchers or other stores' data
        other_store_names = ("Kuvempunagar", "Vijayanagar", "Hebbal", "Saraswathipuram", "Jayalakshmipuram")
        at = AppTest.from_file(str(self.app_path), default_timeout=30)
        at.session_state[AUTH_SESSION_KEY] = {
            "username": store_sess.username,
            "role": store_sess.role,
            "assigned_store_id": store_sess.assigned_store_id,
            "token": store_sess.token,
        }
        # Even if session_state tries to point to STR-04, Store User must stay locked to STR-01
        at.session_state[SELECTED_STORE_STATE_KEY] = "STR-04"
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state[SELECTED_STORE_STATE_KEY], "STR-01")
        self.assertEqual(len(at.sidebar.selectbox), 0)  # No sidebar store dropdown for Store User!

        for page in (
            "Overview",
            "Alerts & Notifications",
            "Demand & Stock",
            "Prevent Food Waste",
            "AI Recommendations",
            "Performance",
        ):
            at.sidebar.radio[0].set_value(page).run()
            self.assertFalse(at.exception, f"Store User failed on {page}: {at.exception}")
            # Check dataframes never include rows from other Mysuru stores
            for df_el in at.dataframe:
                df_val = df_el.value
                for col in ("Store", "store_name"):
                    if col in df_val.columns and not df_val.empty:
                        for forbidden_store in other_store_names:
                            self.assertNotIn(
                                forbidden_store,
                                set(df_val[col].astype(str)),
                                f"Store User leaked {forbidden_store} in {page} dataframe!",
                            )

    def test_alerts_engine_covers_four_categories_deduplicates_and_isolates_ground_truth(self) -> None:
        all_alerts = build_store_alerts(self.db, store_id=None, lookahead_days=3)
        counts = summarize_alert_counts(all_alerts)

        # Verify all 4 required categories fire on real Mysuru observed data
        self.assertGreater(counts[ALERT_LOW_INVENTORY], 0)
        self.assertGreater(counts[ALERT_EXCESS_INVENTORY], 0)
        self.assertGreater(counts[ALERT_NEAR_EXPIRY], 0)
        self.assertGreater(counts[ALERT_INCREASING_DEMAND], 0)

        # Strict deduplication: unique alert_id and unique (category, store_id, sku_id)
        self.assertEqual(len(all_alerts), len({a.alert_id for a in all_alerts}))
        self.assertEqual(len(all_alerts), len({(a.category, a.store_id, a.sku_id) for a in all_alerts}))

        # Verify single-store alerts strictly match store_id
        str02_alerts = build_store_alerts(self.db, store_id="STR-02", lookahead_days=3)
        self.assertGreater(len(str02_alerts), 0)
        self.assertTrue(all(a.store_id == "STR-02" for a in str02_alerts))

        # Runtime & static ground-truth isolation checks
        leaked_df = pd.DataFrame({"store_id": ["STR-01"], "true_demand": [42]})
        with self.assertRaises(ValueError):
            _assert_observed_only(leaked_df)

        dashboard_dir = Path(__file__).resolve().parent.parent.parent / "frontend" / "dashboard"
        for py_file in dashboard_dir.glob("*.py"):
            src = py_file.read_text(encoding="utf-8")
            self.assertNotIn("ground_truth_demand", src, f"GT table leaked in {py_file.name}")
            self.assertNotIn("ground_truth_lot_outcomes", src, f"GT table leaked in {py_file.name}")
            self.assertNotIn("load_ground_truth", src, f"GT loader leaked in {py_file.name}")

    def test_one_click_admin_and_demo_user_logins_enforce_roles_and_hide_passwords(self) -> None:
        # 1. Admin one-click quick login
        at = AppTest.from_file(str(self.app_path), default_timeout=30).run()
        self.assertFalse(at.exception)

        # Ensure neither passwords nor PBKDF2 hashes appear anywhere on the login/registration UI
        all_ui_text = " ".join(
            [str(m.value) for m in at.markdown]
            + [str(c.value) for c in at.caption]
            + [str(t.value) for t in at.text_input]
        )
        for secret_token in ("ZW_Admin", "ZW_DemoCentral", "ZW_Store", "pbkdf2_sha256$"):
            self.assertNotIn(secret_token, all_ui_text)

        at.button(key="quick_admin_login_btn").click().run()
        self.assertFalse(at.exception)
        # Admin gets all 6 stores + User Management sidebar item
        self.assertTrue(any("User Management" in str(opt) for opt in at.sidebar.radio[0].options))
        self.assertEqual(len(at.selectbox(key="zw_overview_store_select").options), 7)

        # Sign out back to login portal
        at.sidebar.button(key="sidebar_sign_out").click().run()
        self.assertEqual(len(at.sidebar.radio), 0)

        # 2. Demo Store User one-click login -> strictly locked to Mysuru Central (STR-01)
        at.button(key="quick_demo_user_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state[SELECTED_STORE_STATE_KEY], "STR-01")
        self.assertFalse(any("User Management" in str(opt) for opt in at.sidebar.radio[0].options))
        self.assertEqual(len(at.sidebar.selectbox), 0)  # Store users never get store switchers
        banner_md = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Mysuru Central", banner_md)

    def test_registration_duplicate_rejection_pending_block_and_admin_approval_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db_path = Path(tmpdir) / "reg_flow.db"
            src = sqlite3.connect(self.settings.database.sqlite_path)
            dst = sqlite3.connect(temp_db_path)
            src.backup(dst)
            src.close()
            dst.close()

            tdb = DatabaseConnection(temp_db_path)
            initialize_database(tdb)

            # 1. Public registration creates store_user in PENDING state with created_at timestamp
            created = register_store_user(
                db=tdb,
                full_name="Ananya Rao",
                email="Ananya.Rao@StoreExample.in",
                username="ananya_hebbal",
                password="StrongPassword#2026",
                confirm_password="StrongPassword#2026",
                assigned_store_id="STR-04",
            )
            self.assertEqual(created["role"], "store_user")
            self.assertEqual(created["account_status"], "PENDING")
            self.assertEqual(created["is_active"], 0)
            self.assertTrue(bool(created["created_at"]))
            self.assertEqual(count_pending_user_registrations(tdb), 1)

            # 2. Duplicate username and duplicate email (case-insensitive) must be rejected
            with self.assertRaises(ValueError):
                register_store_user(
                    db=tdb,
                    full_name="Duplicate Username",
                    email="other@storeexample.in",
                    username="ANANYA_HEBBAL",
                    password="StrongPassword#2026",
                    confirm_password="StrongPassword#2026",
                    assigned_store_id="STR-04",
                )
            with self.assertRaises(ValueError):
                register_store_user(
                    db=tdb,
                    full_name="Duplicate Email",
                    email="ananya.rao@storeexample.in",
                    username="different_username",
                    password="StrongPassword#2026",
                    confirm_password="StrongPassword#2026",
                    assigned_store_id="STR-02",
                )

            # 3. Pending user CANNOT authenticate until approved by Admin
            self.assertIsNone(authenticate_user(tdb, "ananya_hebbal", "StrongPassword#2026"))
            prof, status_code = authenticate_user_with_status(tdb, "ananya_hebbal", "StrongPassword#2026")
            self.assertIsNone(prof)
            self.assertEqual(status_code, "pending")
            # Wrong password on pending account must NOT leak pending status
            _, wrong_pw_status = authenticate_user_with_status(tdb, "ananya_hebbal", "WrongPassword#000")
            self.assertEqual(wrong_pw_status, "invalid_credentials")

            # 4. Non-admin store user is forbidden from approving registrations
            with self.assertRaises(PermissionError):
                review_user_registration(
                    tdb,
                    user_id=created["user_id"],
                    decision="APPROVED",
                    reviewed_by="mysuru_central",
                )

            # 5. Admin approves registration -> records approved_at & approved_by, enables authentication
            self.assertTrue(
                review_user_registration(
                    tdb,
                    user_id=created["user_id"],
                    decision="APPROVED",
                    reviewed_by="admin",
                )
            )
            self.assertEqual(count_pending_user_registrations(tdb), 0)

            authed = authenticate_user(tdb, "ananya_hebbal", "StrongPassword#2026")
            self.assertIsNotNone(authed)
            assert authed is not None
            self.assertEqual(authed["role"], "store_user")
            self.assertEqual(authed["assigned_store_id"], "STR-04")

            users_after = list_app_users_df(tdb)
            row_ananya = users_after.loc[users_after["username"] == "ananya_hebbal"].iloc[0]
            self.assertEqual(str(row_ananya["account_status"]), "APPROVED")
            self.assertTrue(bool(str(row_ananya["created_at"]).strip()))
            self.assertTrue(bool(str(row_ananya["approved_at"]).strip()))
            self.assertEqual(str(row_ananya["approved_by"]), "admin")

            # 6. Rejected registration cannot authenticate
            second_user = register_store_user(
                db=tdb,
                full_name="Rejected Applicant",
                email="rejected@storeexample.in",
                username="rejected_applicant",
                password="StrongPassword#2026",
                confirm_password="StrongPassword#2026",
                assigned_store_id="STR-02",
            )
            self.assertTrue(
                review_user_registration(
                    tdb,
                    user_id=second_user["user_id"],
                    decision="REJECTED",
                    reviewed_by="admin",
                )
            )
            self.assertIsNone(authenticate_user(tdb, "rejected_applicant", "StrongPassword#2026"))
            _, rej_status = authenticate_user_with_status(tdb, "rejected_applicant", "StrongPassword#2026")
            self.assertEqual(rej_status, "rejected")

    def test_admin_user_management_ui_and_public_create_account_apptest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db_path = Path(tmpdir) / "ui_reg_test.db"
            src = sqlite3.connect(self.settings.database.sqlite_path)
            dst = sqlite3.connect(temp_db_path)
            src.backup(dst)
            src.close()
            dst.close()

            prev_db_env = os.environ.get("SQLITE_DB_PATH")
            os.environ["SQLITE_DB_PATH"] = str(temp_db_path)
            get_settings.cache_clear()
            try:
                # 1. Public user submits Create Account form in UI
                at = AppTest.from_file(str(self.app_path), default_timeout=30).run()
                self.assertFalse(at.exception)

                at.text_input(key="reg_full_name").set_value("Kiran Gowda")
                at.text_input(key="reg_email").set_value("kiran.gowda@mysurustore.in")
                at.text_input(key="reg_username").set_value("kiran_vijaya")
                at.selectbox(key="reg_store_select").set_value("Vijayanagar")
                at.text_input(key="reg_password").set_value("VijayaPass#2026")
                at.text_input(key="reg_confirm_password").set_value("VijayaPass#2026")
                at.button(key="reg_submit").click().run()
                self.assertFalse(at.exception)
                self.assertTrue(any("Pending Approval" in str(s.value) for s in at.success))

                # 2. Attempting to sign in before Admin approval shows Pending warning & blocks login
                at.text_input(key="login_username").set_value("kiran_vijaya")
                at.text_input(key="login_password").set_value("VijayaPass#2026")
                at.button(key="login_submit").click().run()
                self.assertEqual(len(at.sidebar.radio), 0)
                self.assertTrue(any("pending administrator approval" in str(w.value).lower() for w in at.warning))

                # 3. Admin signs in with 1-click Quick Login, sees User Management (1), and approves Kiran
                at.button(key="quick_admin_login_btn").click().run()
                self.assertFalse(at.exception)
                at.sidebar.radio[0].set_value("User Management").run()
                self.assertFalse(at.exception, f"User Management failed: {at.exception}")

                tdb = DatabaseConnection(temp_db_path)
                pending_df = list_app_users_df(tdb, account_status="PENDING")
                self.assertEqual(len(pending_df), 1)
                kiran_uid = int(pending_df.iloc[0]["user_id"])

                at.button(key=f"approve_user_{kiran_uid}").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(count_pending_user_registrations(tdb), 0)

                # 4. Sign out Admin, then Kiran signs in normally and is strictly locked to Vijayanagar (STR-03)
                at.sidebar.button(key="sidebar_sign_out").click().run()
                at.text_input(key="login_username").set_value("kiran_vijaya")
                at.text_input(key="login_password").set_value("VijayaPass#2026")
                at.button(key="login_submit").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state[SELECTED_STORE_STATE_KEY], "STR-03")
                self.assertFalse(any("User Management" in str(opt) for opt in at.sidebar.radio[0].options))
                banner_md = " ".join(str(m.value) for m in at.markdown)
                self.assertIn("Vijayanagar", banner_md)
            finally:
                if prev_db_env is None:
                    os.environ.pop("SQLITE_DB_PATH", None)
                else:
                    os.environ["SQLITE_DB_PATH"] = prev_db_env
                get_settings.cache_clear()

    def test_production_bootstrap_rejects_default_passwords_and_disables_demo_accounts(self) -> None:
        env_keys = ("APP_ENV", "ZW_ADMIN_PASSWORD", "DEMO_AUTH_ENABLED", "SQLITE_DB_PATH")
        saved_env = {k: os.environ.get(k) for k in env_keys}
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                prod_db_path = Path(tmpdir) / "prod_bootstrap.db"
                os.environ["APP_ENV"] = "production"
                os.environ["DEMO_AUTH_ENABLED"] = "true"  # Must still be forced False in production
                os.environ["SQLITE_DB_PATH"] = str(prod_db_path)

                # 1. Missing ZW_ADMIN_PASSWORD must fail in production
                os.environ.pop("ZW_ADMIN_PASSWORD", None)
                get_settings.cache_clear()
                prod_settings = get_settings()
                self.assertFalse(prod_settings.demo_auth.enabled)
                self.assertEqual(prod_settings.demo_auth.admin_password, "")
                self.assertEqual(prod_settings.demo_auth.demo_user_password, "")

                prod_db = DatabaseConnection(prod_db_path)
                with self.assertRaises(RuntimeError):
                    initialize_database(prod_db, force=True)

                # 2. Known default password ("ZW_Admin#2026") or short password must also fail
                os.environ["ZW_ADMIN_PASSWORD"] = "ZW_Admin#2026"
                with self.assertRaises(RuntimeError):
                    initialize_database(prod_db, force=True)

                os.environ["ZW_ADMIN_PASSWORD"] = "Short#123"
                with self.assertRaises(RuntimeError):
                    initialize_database(prod_db, force=True)

                # 3. Strong explicit password bootstraps ONLY Admin — zero demo or default store accounts
                os.environ["ZW_ADMIN_PASSWORD"] = "ProdSecur3Admin!2026"
                get_settings.cache_clear()
                reset_database_init_cache(prod_db_path)
                initialize_database(prod_db, force=True)

                users_df = list_app_users_df(prod_db)
                self.assertEqual(list(users_df["username"]), ["admin"])
                self.assertNotIn("demo_mysuru_central", set(users_df["username"]))
                self.assertIsNotNone(authenticate_user(prod_db, "admin", "ProdSecur3Admin!2026"))
                self.assertIsNone(authenticate_user(prod_db, "admin", "ZW_Admin#2026"))

                # 4. Production login screen never renders one-click demo buttons
                at = AppTest.from_file(str(self.app_path), default_timeout=30).run()
                self.assertFalse(at.exception)
                btn_keys = {b.key for b in at.button}
                self.assertNotIn("quick_admin_login_btn", btn_keys)
                self.assertNotIn("quick_demo_user_btn", btn_keys)
        finally:
            for k, val in saved_env.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val
            get_settings.cache_clear()

    def test_session_expiry_8h_ttl_and_signature_verification(self) -> None:
        from unittest.mock import patch

        admin_rec = get_active_user_by_username(self.db, "admin")
        assert admin_rec is not None
        base_ts = 1_750_000_000
        sess = build_user_session(admin_rec, issued_at=base_ts)

        fake_state: dict[str, object] = {
            AUTH_SESSION_KEY: {
                "username": sess.username,
                "role": sess.role,
                "assigned_store_id": sess.assigned_store_id,
                "issued_at": sess.issued_at,
                "token": sess.token,
            },
            SELECTED_STORE_STATE_KEY: "STR-01",
        }

        with patch("dashboard.auth.st.session_state", fake_state):
            # 1. Valid within 8 hours (at +1h and exact +8h boundary)
            ok_1h = get_authenticated_user(self.db, now_ts=base_ts + 3600)
            self.assertIsNotNone(ok_1h)
            assert ok_1h is not None
            self.assertEqual(ok_1h.issued_at, base_ts)

            ok_8h = get_authenticated_user(self.db, now_ts=base_ts + SESSION_TTL_SECONDS)
            self.assertIsNotNone(ok_8h)

            # 2. Expired at 8h + 1s -> returns None and logs out session state
            expired = get_authenticated_user(self.db, now_ts=base_ts + SESSION_TTL_SECONDS + 1)
            self.assertIsNone(expired)
            self.assertNotIn(AUTH_SESSION_KEY, fake_state)

            # 3. Tampered issued_at in session_state (mismatching signed token) -> rejected
            fake_state[AUTH_SESSION_KEY] = {
                "username": sess.username,
                "role": sess.role,
                "assigned_store_id": sess.assigned_store_id,
                "issued_at": base_ts + 7200,
                "token": sess.token,
            }
            self.assertIsNone(get_authenticated_user(self.db, now_ts=base_ts + 7200))
            self.assertNotIn(AUTH_SESSION_KEY, fake_state)

            # 4. Forged timestamp prefix with original HMAC digest -> rejected
            _, _, digest_only = sess.token.partition(".")
            fake_state[AUTH_SESSION_KEY] = {
                "username": sess.username,
                "role": sess.role,
                "assigned_store_id": sess.assigned_store_id,
                "issued_at": base_ts + 7200,
                "token": f"{base_ts + 7200}.{digest_only}",
            }
            self.assertIsNone(get_authenticated_user(self.db, now_ts=base_ts + 7200))
            self.assertNotIn(AUTH_SESSION_KEY, fake_state)

    def test_logout_clears_app_owned_state_without_touching_streamlit_internals(self) -> None:
        from unittest.mock import patch

        fake_state: dict[str, object] = {
            AUTH_SESSION_KEY: {"username": "admin", "token": "123.abc"},
            SELECTED_STORE_STATE_KEY: "STR-02",
            "zw_active_page": "Performance",
            "zw_overview_store_select": "Kuvempunagar",
            "zw_sidebar_store_select": "Kuvempunagar",
            "zw_lookahead_days": 7,
            "login_username": "admin",
            "login_password": "secret",
            "reg_full_name": "Test User",
            "reg_email": "test@example.com",
            "recs_status_filter": "Approved",
            "alerts_category_filter": "All Alert Types",
            "demand_product_filter": "Milk",
            "waste_category_filter": "Dairy",
            "perf_main_restocking_chart": {},
            # Simulated Streamlit internal framework keys that MUST survive logout
            "_streamlit_internal_flag": True,
            "$$WIDGET_ID-abc123": "internal_widget",
            "FormSubmitter:signin-Submit": False,
        }

        with patch("dashboard.auth.st.session_state", fake_state):
            logout_user()

        for cleared_key in (
            AUTH_SESSION_KEY,
            SELECTED_STORE_STATE_KEY,
            "zw_active_page",
            "login_username",
            "login_password",
            "reg_full_name",
            "reg_email",
            "recs_status_filter",
            "alerts_category_filter",
            "demand_product_filter",
            "waste_category_filter",
            "perf_main_restocking_chart",
        ):
            self.assertNotIn(cleared_key, fake_state)

        self.assertEqual(fake_state.get("_streamlit_internal_flag"), True)
        self.assertEqual(fake_state.get("$$WIDGET_ID-abc123"), "internal_widget")
        self.assertEqual(fake_state.get("FormSubmitter:signin-Submit"), False)

    def test_failed_login_rate_limiting_blocks_brute_force_and_recovers_after_window(self) -> None:
        from unittest.mock import patch

        reset_login_rate_limiter()
        t0 = 1_750_010_000.0
        fake_state: dict[str, object] = {}
        admin_pwd = os.getenv("ZW_ADMIN_PASSWORD") or "ZW_Admin#2026"

        with patch("dashboard.auth.st.session_state", fake_state):
            for i in range(MAX_FAILED_LOGIN_ATTEMPTS):
                sess, code = login_user_with_status(
                    self.db, "admin", "wrong_pass_attempt", now_ts=t0 + i
                )
                self.assertIsNone(sess)
                self.assertEqual(code, "invalid_credentials")

            self.assertTrue(is_login_rate_limited("admin", now_ts=t0 + 10))

            # 6th attempt inside lockout window is blocked as rate_limited even with valid password
            blocked_sess, blocked_code = login_user_with_status(
                self.db, "admin", admin_pwd, now_ts=t0 + 20
            )
            self.assertIsNone(blocked_sess)
            self.assertEqual(blocked_code, "rate_limited")

            # Other accounts are not locked out by brute-force against "admin"
            self.assertFalse(is_login_rate_limited("mysuru_central", now_ts=t0 + 20))

            # Once lockout window elapses, valid login succeeds again
            recovered_sess, recovered_code = login_user_with_status(
                self.db,
                "admin",
                admin_pwd,
                now_ts=t0 + LOGIN_RATE_LIMIT_WINDOW_SECONDS + 5,
            )
            self.assertIsNotNone(recovered_sess)
            self.assertEqual(recovered_code, "ok")
        reset_login_rate_limiter()

    def test_concurrent_duplicate_registration_integrity_error_handled_gracefully(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            tdb = DatabaseConnection(Path(tmpdir) / "race_reg.db")
            initialize_database(tdb)

            # Simulate a concurrent write winning right between pre-check and INSERT
            real_connect = tdb.connect
            call_count = 0

            def _racing_connect(*args, **kwargs):
                nonlocal call_count
                call_count += 1
                ctx = real_connect(*args, **kwargs)

                class _RaceWrapper:
                    def __enter__(self_inner):
                        conn = ctx.__enter__()
                        real_execute = conn.execute

                        def _patched_execute(sql: str, params=()):
                            if "INSERT INTO app_users" in sql:
                                raise sqlite3.IntegrityError(
                                    "UNIQUE constraint failed: app_users.username"
                                )
                            return real_execute(sql, params)

                        if call_count >= 1:
                            return type(
                                "_ConnProxy",
                                (),
                                {
                                    "execute": staticmethod(_patched_execute),
                                    "__getattr__": lambda _s, name: getattr(conn, name),
                                },
                            )()
                        return conn

                    def __exit__(self_inner, exc_type, exc_val, exc_tb):
                        return ctx.__exit__(exc_type, exc_val, exc_tb)

                return _RaceWrapper()

            with patch.object(tdb, "connect", side_effect=_racing_connect):
                with self.assertRaises(ValueError) as ctx_err:
                    register_store_user(
                        db=tdb,
                        full_name="Race User",
                        email="race.user@mysuru.in",
                        username="race_user_01",
                        password="StrongPassword#2026",
                        confirm_password="StrongPassword#2026",
                        assigned_store_id="STR-01",
                    )
                self.assertIn("already registered", str(ctx_err.exception).lower())

    def test_db_init_once_per_file_replacement_detection_and_readonly_queries(self) -> None:
        import shutil

        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "lifecycle_test.db"
            tdb = DatabaseConnection(db_file)
            reset_database_init_cache(db_file)

            # 1. First call initializes DDL; subsequent calls hit fast cache (return False)
            self.assertTrue(ensure_database_initialized(tdb))
            self.assertFalse(ensure_database_initialized(tdb))

            # Seed one store row and verify normal read queries do NOT re-run initialize_database
            with tdb.connect() as conn:
                conn.execute(
                    "INSERT INTO stores (store_id, store_name, neighborhood, store_format, demand_multiplier, reorder_bias) "
                    "VALUES ('STR-01', 'Mysuru Central', 'Devaraja Mohalla', 'Flagship', 1.25, 1.0);"
                )
            self.assertFalse(ensure_database_initialized(tdb))
            stores = load_stores_df(tdb)
            self.assertEqual(len(stores), 1)

            # 2. Verify read_only=True enforces PRAGMA query_only = ON (blocks writes)
            with tdb.connect(read_only=True) as ro_conn:
                q_only = int(ro_conn.execute("PRAGMA query_only;").fetchone()[0])
                self.assertEqual(q_only, 1)
                with self.assertRaises(sqlite3.OperationalError):
                    ro_conn.execute("DELETE FROM stores;")

            # 3. Deleting the DB file is automatically detected -> re-initializes cleanly
            db_file.unlink()
            self.assertTrue(ensure_database_initialized(tdb))
            self.assertFalse(ensure_database_initialized(tdb))

            # 4. Replacing the DB file in-place with a brand-new uninitialized SQLite file is also detected
            uninit_path = Path(tmpdir) / "uninitialized_replacement.db"
            raw_conn = sqlite3.connect(uninit_path)
            raw_conn.execute("CREATE TABLE dummy_only (id INTEGER PRIMARY KEY);")
            raw_conn.commit()
            raw_conn.close()
            shutil.copyfile(uninit_path, db_file)

            self.assertTrue(ensure_database_initialized(tdb))
            # Verify full schema (including app_users) was restored on the replaced file
            self.assertEqual(len(list_app_users_df(tdb)), 8)


if __name__ == "__main__":
    unittest.main()
